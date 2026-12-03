"""主动补录单个视频（含民间录播/未进官方回放列表视频）的独立后端入口.

设计目标：
  1. 与现有官方回放列表增量机制（ingest-up）完全解耦、零冲突；
  2. 支持传入裸 BV 号或 B 站完整视频链接，自动校验并将归属成员规范化为 4 位正式成员之一；
  3. 默认严格按视频在 B 站的投稿时间（pub_date / pub_ts）插入语料库时间轴（可选手动覆写日期）；
  4. 可一步串联「登记元信息 -> Qwen3-ASR-1.7B 转录 -> 5-Prototype 声纹打分 -> 词表纠错 -> FTS5 优化」，
     也支持 --register-only 仅登记为 pending 交由后续批处理统一转录。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .bilibili_client import BilibiliClient
from .config import AppConfig, PROJECT_ROOT
from .db import CorpusDB, VideoRecord
from .normalizer import run_corpus_normalization
from .voiceprint import run_voiceprint_scoring

ProgressCallback = Callable[[str], None]
QwenRunner = Callable[[str, Optional[Sequence[int]], bool], Dict[str, Any]]
VoiceprintRunner = Callable[[str, Optional[Sequence[int]], bool], Dict[str, Any]]

_BVID_RE = re.compile(r"(BV[0-9A-Za-z]{8,})")
_BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_QWEN_PYTHON = PROJECT_ROOT / ".venv-qwen-asr" / "Scripts" / "python.exe"
DEFAULT_QWEN_SCRIPT = PROJECT_ROOT / "scripts" / "qwen3_backfill.py"


def extract_bvid(video_or_url: str) -> str:
    """从裸 BV 号或 B 站视频链接中提取规范 BV 号."""
    text = (video_or_url or "").strip()
    m = _BVID_RE.search(text)
    if not m:
        raise ValueError(f"无法从输入中解析有效的 B 站 BV 号: {video_or_url!r}")
    return m.group(1)


def parse_override_pub_date(pub_date: str) -> Tuple[str, int]:
    """校验 YYYY-MM-DD 日期并生成对应的北京时间正午 Unix 时间戳."""
    cleaned = (pub_date or "").strip()
    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(hour=12, tzinfo=_BEIJING_TZ)
    except ValueError as exc:
        raise ValueError(f"无效的日期格式 {pub_date!r}，请使用 YYYY-MM-DD（如 2026-11-30）") from exc
    return dt.strftime("%Y-%m-%d"), int(dt.timestamp())


def resolve_target_member_name(
    config: AppConfig,
    *,
    up_name: Optional[str],
    video_uid: Optional[int],
    raw_up_name: str,
) -> Tuple[str, bool]:
    """解析补录视频归属的 4 位成员标准简称，并返回 (canonical_up_name, is_community_upload)."""
    official_member = config.members_by_uid.get(int(video_uid)) if video_uid else None
    is_community = official_member is None

    if up_name and up_name.strip():
        member = config.resolve_member(up_name.strip())
        if member is None:
            valid = " / ".join(m.up_name for m in config.members)
            raise ValueError(f"无法识别归属成员 {up_name!r}，请指定四位成员之一：{valid}")
        return member.up_name, is_community

    if official_member is not None:
        return official_member.up_name, False

    valid = " / ".join(m.up_name for m in config.members)
    raise ValueError(
        f"该视频投稿者为非官方成员账号（{raw_up_name or '未知'} / UID={video_uid or 0}），"
        f"请显式指定归属成员（{valid}），以便按成员检索与声纹归类。"
    )


def register_manual_video(
    db: CorpusDB,
    config: AppConfig,
    video_or_url: str,
    *,
    up_name: Optional[str] = None,
    pages_filter: Optional[Sequence[int]] = None,
    pub_date_override: Optional[str] = None,
    title_override: Optional[str] = None,
    note: str = "",
    force: bool = False,
    client: Optional[BilibiliClient] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """拉取单个 B 站视频元信息并按投稿时间登记到 videos 表（不改动现有增量机制）."""
    db.init_db()
    bvid = extract_bvid(video_or_url)
    override_pair = parse_override_pub_date(pub_date_override) if pub_date_override else None
    page_allow = {int(p) for p in pages_filter} if pages_filter else None

    if up_name and up_name.strip():
        if config.resolve_member(up_name.strip()) is None:
            valid = " / ".join(m.up_name for m in config.members)
            raise ValueError(f"无法识别归属成员 {up_name!r}，请指定四位成员之一：{valid}")

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    own_client = client is None
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=config.request_delay,
        jitter=config.request_jitter,
        max_retries=config.max_retries,
    )
    try:
        emit(f"[1/5] 获取视频详情: {bvid} ...")
        vinfo = bili.get_video_info(bvid)
    finally:
        if own_client:
            bili.close()

    canonical_up, is_community = resolve_target_member_name(
        config,
        up_name=up_name,
        video_uid=vinfo.up_uid,
        raw_up_name=vinfo.raw_up_name,
    )

    if override_pair is not None:
        eff_pub_date, eff_pub_ts = override_pair
    else:
        eff_pub_date, eff_pub_ts = vinfo.pub_date, vinfo.pub_ts

    eff_title = (title_override or "").strip() or vinfo.title

    extra_meta: Dict[str, Any] = {
        "aid": vinfo.aid,
        "desc_snippet": (vinfo.desc or "")[:500],
        "ingest_origin": "manual_backfill",
        "community_upload": is_community,
    }
    if note and note.strip():
        extra_meta["backfill_note"] = note.strip()
    if override_pair is not None:
        extra_meta["orig_pub_date"] = vinfo.pub_date
        extra_meta["orig_pub_ts"] = vinfo.pub_ts

    available_pages = [p.page for p in vinfo.pages]
    selected_pages = [p for p in vinfo.pages if page_allow is None or p.page in page_allow]
    if not selected_pages:
        raise ValueError(
            f"视频 {bvid} 中未找到指定分 P {sorted(page_allow or [])}，远端可用分 P: {available_pages}"
        )

    parts_registered = 0
    parts_skipped = 0
    parts_needing_asr: List[int] = []

    for p in selected_pages:
        existing = db.get_video(vinfo.bvid, p.page)
        if existing and not force:
            st = str(existing.get("subtitle_status") or "")
            lan = str(existing.get("subtitle_lan") or "")
            if st == "ok" and lan == "asr-qwen3-1.7b":
                parts_skipped += 1
                emit(f"  分 P{p.page} 已完成 Qwen3 转录，跳过登记（如需重录请加 --force）")
                continue
            if st in ("pending", "no_subtitle"):
                # 若是尚未转录的已有记录，允许刷新归属成员/投稿时间/备注元信息并纳入本次转录
                part_dur = int(p.duration_sec or vinfo.duration_sec or 0)
                vid_rec = VideoRecord(
                    bvid=vinfo.bvid,
                    page=p.page,
                    cid=p.cid,
                    up_uid=vinfo.up_uid,
                    up_name=canonical_up,
                    raw_up_name=vinfo.raw_up_name,
                    title=eff_title,
                    part_title=p.part_title,
                    pub_date=eff_pub_date,
                    pub_ts=eff_pub_ts,
                    duration_sec=part_dur,
                    subtitle_lan="",
                    subtitle_status="pending",
                    line_count=0,
                    extra_meta=extra_meta,
                )
                db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
                parts_skipped += 1
                parts_needing_asr.append(p.page)
                emit(f"  分 P{p.page} 已在库中（原 status={st}），已同步元信息并纳入本次转录")
                continue
            if st == "ok":
                parts_skipped += 1
                parts_needing_asr.append(p.page)
                emit(f"  分 P{p.page} 为非 Qwen3 字幕（lan={lan}），将纳入本次 Qwen3 升级")
                continue
            if st == "asr_empty":
                parts_skipped += 1
                emit(f"  分 P{p.page} 已标记无有效人声（asr_empty），跳过")
                continue

        part_dur = int(p.duration_sec or vinfo.duration_sec or 0)
        # 若 force=True 且库里已有旧字幕，登记阶段保留旧字幕直到 Qwen3 转录成功再原子替换
        keep_status = (
            str(existing.get("subtitle_status") or "pending")
            if (existing and force and existing.get("subtitle_status") == "ok")
            else "pending"
        )
        keep_lan = str(existing.get("subtitle_lan") or "") if (existing and force) else ""
        vid_rec = VideoRecord(
            bvid=vinfo.bvid,
            page=p.page,
            cid=p.cid,
            up_uid=vinfo.up_uid,
            up_name=canonical_up,
            raw_up_name=vinfo.raw_up_name,
            title=eff_title,
            part_title=p.part_title,
            pub_date=eff_pub_date,
            pub_ts=eff_pub_ts,
            duration_sec=part_dur,
            subtitle_lan=keep_lan,
            subtitle_status=keep_status,
            line_count=int(existing.get("line_count") or 0) if (existing and force) else 0,
            extra_meta=extra_meta,
        )
        db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
        parts_registered += 1
        parts_needing_asr.append(p.page)
        tag = "民间补录" if is_community else "官方单场补录"
        emit(
            f"  已登记 [{tag}]: {canonical_up} {vinfo.bvid} P{p.page} "
            f"(投稿日期 {eff_pub_date}, {part_dur}s, 投稿者={vinfo.raw_up_name}) | {eff_title[:32]}"
        )

    return {
        "bvid": vinfo.bvid,
        "up_name": canonical_up,
        "raw_up_name": vinfo.raw_up_name,
        "up_uid": vinfo.up_uid,
        "community_upload": is_community,
        "title": eff_title,
        "pub_date": eff_pub_date,
        "pub_ts": eff_pub_ts,
        "pages_total_remote": len(vinfo.pages),
        "pages_selected": [p.page for p in selected_pages],
        "parts_registered": parts_registered,
        "parts_skipped": parts_skipped,
        "parts_needing_asr": parts_needing_asr,
    }


def _default_qwen3_runner(
    db: CorpusDB,
    config: AppConfig,
    bvid: str,
    pages: Optional[Sequence[int]],
    force: bool,
    *,
    qwen_python: Path = DEFAULT_QWEN_PYTHON,
    qwen_script: Path = DEFAULT_QWEN_SCRIPT,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """在独立 .venv-qwen-asr 环境中仅针对指定 BV/分 P 执行 Qwen3-ASR-1.7B 转录."""
    if not qwen_python.exists():
        raise RuntimeError(f"未找到 Qwen3-ASR 隔离环境 Python: {qwen_python}")
    if not qwen_script.exists():
        raise RuntimeError(f"未找到 Qwen3-ASR 转录脚本: {qwen_script}")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:64"
    env["ZJ_DB_PATH"] = str(db.db_path)
    if config.bilibili_cookie:
        env["BILIBILI_COOKIE"] = config.bilibili_cookie

    def _run_cmd(page_arg: Optional[int]) -> int:
        cmd = [str(qwen_python), str(qwen_script), "--bvid", bvid]
        if page_arg is not None:
            cmd.extend(["--page", str(int(page_arg))])
        if force:
            cmd.append("--force")
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            cleaned = line.rstrip("\r\n")
            if cleaned and progress_cb:
                progress_cb(cleaned)
        return int(proc.wait())

    # 未限定分 P 时单次加载模型一次跑完全部分 P；限定特定分 P 时逐个精确调用
    if pages is None:
        rc = _run_cmd(None)
        return {"ran": True, "returncode": rc, "pages": None}

    last_rc = 0
    ran_pages: List[int] = []
    for p in pages:
        rc = _run_cmd(int(p))
        ran_pages.append(int(p))
        if rc != 0:
            last_rc = rc
            break
    return {"ran": True, "returncode": last_rc, "pages": ran_pages}


def backfill_manual_video(
    db: CorpusDB,
    config: AppConfig,
    video_or_url: str,
    *,
    up_name: Optional[str] = None,
    pages_filter: Optional[Sequence[int]] = None,
    pub_date_override: Optional[str] = None,
    title_override: Optional[str] = None,
    note: str = "",
    register_only: bool = False,
    skip_voiceprint: bool = False,
    skip_normalize: bool = False,
    skip_optimize: bool = False,
    force: bool = False,
    client: Optional[BilibiliClient] = None,
    qwen_runner: Optional[QwenRunner] = None,
    voiceprint_runner: Optional[VoiceprintRunner] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """主动补录单个视频的完整入口：登记 -> Qwen3-ASR -> 声纹打分 -> 词表纠错 -> FTS5 优化."""

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    reg = register_manual_video(
        db,
        config,
        video_or_url,
        up_name=up_name,
        pages_filter=pages_filter,
        pub_date_override=pub_date_override,
        title_override=title_override,
        note=note,
        force=force,
        client=client,
        progress_cb=progress_cb,
    )
    bvid = str(reg["bvid"])
    selected_pages: List[int] = list(reg["pages_selected"])
    pages_needing_asr: List[int] = list(reg["parts_needing_asr"])

    result: Dict[str, Any] = {
        "status": "ok",
        **reg,
        "register_only": register_only,
        "qwen3": {"ran": False},
        "voiceprint": {"ran": False},
        "normalize": {"ran": False},
        "optimize": {"ran": False},
    }

    if register_only:
        emit("[DONE] 已按 register_only 模式仅完成元信息登记（pending），后续可由 Qwen3 流水线统一转录。")
        result["parts"] = _load_parts_snapshot(db, bvid, selected_pages)
        return result

    # 2. Qwen3-ASR-1.7B 转录（仅作用于本 BV / 指定分 P）
    if pages_needing_asr or force:
        emit(f"[2/5] 启动 Qwen3-ASR-1.7B 转录: {bvid} (分 P={selected_pages}) ...")
        qwen_pages = selected_pages if pages_filter is not None else None
        if qwen_runner is not None:
            q_res = qwen_runner(bvid, qwen_pages, force)
        else:
            q_res = _default_qwen3_runner(
                db, config, bvid, qwen_pages, force, progress_cb=progress_cb
            )
        result["qwen3"] = q_res
        if int(q_res.get("returncode", 0)) != 0:
            result["status"] = "failed"
            result["error"] = f"Qwen3-ASR 转录返回非零退出码: {q_res.get('returncode')}"
            result["parts"] = _load_parts_snapshot(db, bvid, selected_pages)
            return result
    else:
        emit("[2/5] 所选分 P 均已完成 Qwen3 转录，跳过 ASR 阶段。")

    # 3. 5-Prototype CAM++ 声纹打分（仅作用于本 BV / 指定分 P）
    if not skip_voiceprint:
        emit(f"[3/5] 执行 5-Prototype 声纹打分: {bvid} ...")
        sv_pages = selected_pages if pages_filter is not None else None
        if voiceprint_runner is not None:
            result["voiceprint"] = voiceprint_runner(bvid, sv_pages, force)
        else:
            if sv_pages is None:
                sv_summary = run_voiceprint_scoring(
                    db,
                    config,
                    bvid=bvid,
                    force=force,
                    limit=0,
                    progress_cb=progress_cb,
                )
                result["voiceprint"] = {"ran": True, **sv_summary.__dict__}
            else:
                scored = 0
                failed = 0
                errors: List[str] = []
                for p in sv_pages:
                    s = run_voiceprint_scoring(
                        db,
                        config,
                        bvid=bvid,
                        page=int(p),
                        force=force,
                        limit=0,
                        progress_cb=progress_cb,
                    )
                    scored += s.parts_scored
                    failed += s.parts_failed
                    errors.extend(s.errors)
                result["voiceprint"] = {
                    "ran": True,
                    "parts_scored": scored,
                    "parts_failed": failed,
                    "errors": errors,
                }
        if int(result["voiceprint"].get("parts_failed", 0)) > 0:
            result["status"] = "partial_failed"
    else:
        emit("[3/5] 已按参数跳过声纹打分。")

    # 4. 专有名词纠错（FTS5 探针秒级扫描）
    if not skip_normalize:
        emit("[4/5] 执行专有名词纠错 (normalize-corpus) ...")
        norm_res = run_corpus_normalization(db, dry_run=False, progress_cb=progress_cb)
        result["normalize"] = {"ran": True, **norm_res}
    else:
        emit("[4/5] 已按参数跳过词表纠错。")

    # 5. FTS5 索引优化与 WAL 回收
    if not skip_optimize:
        emit("[5/5] 压缩优化 FTS5 索引与回收 WAL (optimize-db) ...")
        opt_res = db.optimize_db()
        result["optimize"] = {"ran": True, **opt_res}
    else:
        emit("[5/5] 已按参数跳过 FTS5 优化。")

    result["parts"] = _load_parts_snapshot(db, bvid, selected_pages)
    emit(f"[DONE] 主动补录完成: {bvid} ({reg['up_name']} / 投稿日期 {reg['pub_date']})")
    return result


def _load_parts_snapshot(
    db: CorpusDB, bvid: str, pages: Sequence[int]
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in pages:
        rec = db.get_video(bvid, int(p))
        if not rec:
            continue
        meta: Dict[str, Any] = {}
        try:
            parsed = json.loads(str(rec.get("extra_meta") or "{}"))
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            pass
        out.append(
            {
                "page": int(rec["page"]),
                "up_name": str(rec["up_name"]),
                "pub_date": str(rec["pub_date"]),
                "pub_ts": int(rec.get("pub_ts") or 0),
                "duration_sec": int(rec.get("duration_sec") or 0),
                "subtitle_status": str(rec.get("subtitle_status") or ""),
                "subtitle_lan": str(rec.get("subtitle_lan") or ""),
                "line_count": int(rec.get("line_count") or 0),
                "voiceprint_status": str(rec.get("voiceprint_status") or "none"),
                "ingest_origin": meta.get("ingest_origin", ""),
            }
        )
    return out
