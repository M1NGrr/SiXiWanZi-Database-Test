"""主动补录单个视频（含民间录播/未进官方回放列表视频）的独立后端入口.

设计目标：
  1. 与现有官方回放列表增量机制（ingest-up / data/incremental_cache.db）完全解耦、零冲突；
  2. 支持传入裸 BV 号或 B 站完整视频链接，自动校验并将归属成员规范化为 4 位正式成员之一；
  3. 默认严格按视频在 B 站的投稿时间（pub_date / pub_ts）插入语料库时间轴（可选手动覆写日期）；
  4. 内置两层轻量查重 + 独立暂存隔离保护：
     - 第一层（零 GPU 预检）：拉取元信息后基于同成员、投稿/标题日期窗口（±2 天）、时长差与标题相似度
       识别主库中疑似已存在的官方回放；
     - 第二层（隔离暂存 + FTS5 文本重合门禁）：完整补录在独立暂存库 data/manual_backfill_staging.db 中执行
       Qwen3-ASR-1.7B 转录，在声纹打分前抽取代表句对主库做 FTS5 查重；若高度重合则拦截挂起等待人工拍板
       （放弃清理零污染 / 强行入库免重跑转录），未重合则继续声纹打分 -> 词表纠错 -> 单事务原子合入主库；
  5. 保持 --register-only 兼容（仅登记为 pending 交由后续批处理统一转录）。
"""

from __future__ import annotations

import inspect
import json
import os
import re
import statistics
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .bilibili_client import BilibiliClient
from .config import AppConfig, PROJECT_ROOT
from .db import CorpusDB, VideoRecord
from .normalizer import run_corpus_normalization
from .search import format_sec_hms
from .sync_delta import VIDEO_COLS
from .tokenizer import tokenize_for_fts, tokenize_list
from .voiceprint import run_voiceprint_scoring

ProgressCallback = Callable[[str], None]
StageCallback = Callable[[str, int, str], None]
QwenRunner = Callable[..., Dict[str, Any]]
VoiceprintRunner = Callable[..., Dict[str, Any]]

_BVID_RE = re.compile(r"(BV[0-9A-Za-z]{8,})")
_QWEN_PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\]")
_BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_QWEN_PYTHON = PROJECT_ROOT / ".venv-qwen-asr" / "Scripts" / "python.exe"
DEFAULT_QWEN_SCRIPT = PROJECT_ROOT / "scripts" / "qwen3_backfill.py"
DEFAULT_MANUAL_STAGING_DB_PATH = PROJECT_ROOT / "data" / "manual_backfill_staging.db"
QWEN3_LAN_TAG = "asr-qwen3-1.7b"

# 标题日期提取正则（按优先级从完整年份到月日）
_DATE_YMD_SEP_RE = re.compile(
    r"(?<!\d)(20[1-3]\d)\s*[年\-./]\s*(0?[1-9]|1[0-2])\s*[月\-./]\s*(0?[1-9]|[12]\d|3[01])(?:\s*日)?(?!\d)"
)
_DATE_YMD8_RE = re.compile(
    r"(?<!\d)(20[1-3]\d)(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)"
)
_DATE_YYMMDD_RE = re.compile(
    r"(?<!\d)(2[0-9]|3[0-5])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)"
)
_DATE_MD_CN_RE = re.compile(
    r"(?<!\d)(0?[1-9]|1[0-2])\s*月\s*(0?[1-9]|[12]\d|3[01])\s*日?(?!\d)"
)
_DATE_MD_DOT_RE = re.compile(
    r"(?<![\d.\-/])(0?[1-9]|1[0-2])[.\-/](0?[1-9]|[12]\d|3[01])(?![\d.\-/])"
)

# 标题归一化清洗（去掉固定模板词、日期、成员名和标点，保留当场主题词）
_TITLE_BOILERPLATE_RE = re.compile(
    r"【[^】]{0,16}(?:回放|录播|补档|直播|切片)[^】]{0,16}】"
    r"|\[[^\]]{0,16}(?:回放|录播|补档|直播|切片)[^\]]{0,16}\]"
    r"|直播回放|民间录播|录播补档|完整版|录播|回放|补档|四禧丸子"
    r"|沐霂是mumu呀|又一充电中|恬豆发芽了|梨安不迷路|沐霂|mumu|又一|恬豆|梨安",
    re.IGNORECASE,
)

# FTS5 查重抽样时剔除的高频套话/礼貌用语（避免不同场次的客套话造成误判）
_DEDUP_FILLER_RE = re.compile(
    r"谢谢(?:大家|老板|宝贝|宝子|舰长|提督|总督|投喂|点赞|关注|送的|的(?:舰长|礼物|花花|小心心|大航海|牛哇|打赏))*"
    r"|感谢(?:大家|老板|舰长|投喂|送的|的(?:舰长|礼物|大航海))*"
    r"|欢迎(?:大家|来到直播间|新来的|回到直播间|光临)*"
    r"|大家(?:晚上好|下午好|早上好|中午好|好啊|好呀|辛苦了|晚安|拜拜)"
    r"|晚上好|下午好|早上好|晚安|拜拜|等一下|稍等一下|哈哈+|呜呜+|嗯+|啊+|哦+",
    re.IGNORECASE,
)


def resolve_staging_db_path(main_db: CorpusDB, staging_db_path: Optional[Path] = None) -> Path:
    """解析单视频补录独立暂存库路径（默认与主库同目录的 manual_backfill_staging.db）."""
    if staging_db_path is not None:
        return Path(staging_db_path)
    return main_db.db_path.parent / "manual_backfill_staging.db"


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


def extract_title_dates(
    title: str,
    *,
    fallback_date: Optional[str] = None,
) -> List[str]:
    """从视频标题中提取合法的 YYYY-MM-DD 日期列表（去重保序）."""
    text = (title or "").strip()
    if not text:
        return []

    fallback_dt: Optional[datetime] = None
    if fallback_date:
        try:
            fallback_dt = datetime.strptime(fallback_date.strip()[:10], "%Y-%m-%d")
        except ValueError:
            fallback_dt = None

    found: List[str] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    def _try_add(year: int, month: int, day: int, span: Tuple[int, int]) -> None:
        try:
            dt = datetime(year, month, day)
        except ValueError:
            return
        iso = dt.strftime("%Y-%m-%d")
        occupied.append(span)
        if iso not in found:
            found.append(iso)

    for m in _DATE_YMD_SEP_RE.finditer(text):
        _try_add(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())

    for m in _DATE_YMD8_RE.finditer(text):
        if _overlaps(*m.span()):
            continue
        _try_add(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())

    for m in _DATE_YYMMDD_RE.finditer(text):
        if _overlaps(*m.span()):
            continue
        _try_add(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3)), m.span())

    if fallback_dt is not None:
        for pat in (_DATE_MD_CN_RE, _DATE_MD_DOT_RE):
            for m in pat.finditer(text):
                if _overlaps(*m.span()):
                    continue
                month, day = int(m.group(1)), int(m.group(2))
                year = fallback_dt.year
                try:
                    cand = datetime(year, month, day)
                except ValueError:
                    continue
                # 跨年补档保护：如 2027-01-02 投稿标题写「12月31日」，自动归为上一年
                if (cand - fallback_dt).days > 45:
                    try:
                        cand = datetime(year - 1, month, day)
                    except ValueError:
                        continue
                _try_add(cand.year, cand.month, cand.day, m.span())

    return found


def _normalize_title_for_similarity(title: str) -> str:
    s = _TITLE_BOILERPLATE_RE.sub("", title or "")
    s = _DATE_YMD_SEP_RE.sub("", s)
    s = _DATE_YMD8_RE.sub("", s)
    s = _DATE_YYMMDD_RE.sub("", s)
    s = _DATE_MD_CN_RE.sub("", s)
    s = _DATE_MD_DOT_RE.sub("", s)
    toks = tokenize_list(s)
    return "".join(toks)


def _title_bigram_similarity(a: str, b: str) -> float:
    na = _normalize_title_for_similarity(a)
    nb = _normalize_title_for_similarity(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if len(na) < 2 or len(nb) < 2:
        sa, sb = set(na), set(nb)
        return round(len(sa & sb) / max(1, len(sa | sb)), 4)
    ba = {na[i : i + 2] for i in range(len(na) - 1)}
    bb = {nb[i : i + 2] for i in range(len(nb) - 1)}
    return round(len(ba & bb) / max(1, len(ba | bb)), 4)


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


def precheck_manual_video(
    db: CorpusDB,
    config: AppConfig,
    video_or_url: str,
    *,
    up_name: Optional[str] = None,
    pages_filter: Optional[Sequence[int]] = None,
    pub_date_override: Optional[str] = None,
    client: Optional[BilibiliClient] = None,
) -> Dict[str, Any]:
    """第一层零 GPU 预检：拉取 B 站元信息并比对主库同成员相近日期/时长/标题场次."""
    db.init_db()
    bvid = extract_bvid(video_or_url)
    override_pair = parse_override_pub_date(pub_date_override) if pub_date_override else None
    page_allow = {int(p) for p in pages_filter} if pages_filter else None

    if up_name and up_name.strip():
        if config.resolve_member(up_name.strip()) is None:
            valid = " / ".join(m.up_name for m in config.members)
            raise ValueError(f"无法识别归属成员 {up_name!r}，请指定四位成员之一：{valid}")

    own_client = client is None
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=config.request_delay,
        jitter=config.request_jitter,
        max_retries=config.max_retries,
    )
    try:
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

    eff_pub_date = override_pair[0] if override_pair is not None else vinfo.pub_date
    available_pages = [p.page for p in vinfo.pages]
    selected_pages = [p for p in vinfo.pages if page_allow is None or p.page in page_allow]
    if not selected_pages:
        raise ValueError(
            f"视频 {bvid} 中未找到指定分 P {sorted(page_allow or [])}，远端可用分 P: {available_pages}"
        )

    selected_dur = sum(int(p.duration_sec or 0) for p in selected_pages) or int(vinfo.duration_sec or 0)
    title_dates = extract_title_dates(vinfo.title, fallback_date=eff_pub_date)

    ref_dates_list: List[str] = []
    for d in [eff_pub_date, vinfo.pub_date, *title_dates]:
        if d and d not in ref_dates_list:
            ref_dates_list.append(d)

    ref_dts: List[datetime] = []
    for d in ref_dates_list:
        try:
            ref_dts.append(datetime.strptime(d[:10], "%Y-%m-%d"))
        except ValueError:
            pass

    already_in_main: List[Dict[str, Any]] = []
    suspected: List[Dict[str, Any]] = []

    with db.session() as conn:
        # 1. 检查同 BV 是否已在主库中存在 ok 分 P
        existing_rows = conn.execute(
            """
            SELECT page, subtitle_status, subtitle_lan, line_count, duration_sec, pub_date, title
              FROM videos
             WHERE bvid = ?
             ORDER BY page ASC
            """,
            (vinfo.bvid,),
        ).fetchall()
        selected_set = {p.page for p in selected_pages}
        for er in existing_rows:
            pg = int(er["page"])
            if pg in selected_set and str(er["subtitle_status"] or "") == "ok":
                already_in_main.append(
                    {
                        "page": pg,
                        "subtitle_lan": str(er["subtitle_lan"] or ""),
                        "line_count": int(er["line_count"] or 0),
                        "duration_sec": int(er["duration_sec"] or 0),
                        "pub_date": str(er["pub_date"] or ""),
                    }
                )

        # 2. 检查主库同成员在参考日期 ±2 天窗口内的已有场次
        if ref_dts:
            win_clauses: List[str] = []
            win_params: List[Any] = [canonical_up, vinfo.bvid]
            for rdt in ref_dts:
                lo = (rdt - timedelta(days=2)).strftime("%Y-%m-%d")
                hi = (rdt + timedelta(days=2)).strftime("%Y-%m-%d")
                win_clauses.append("(pub_date >= ? AND pub_date <= ?)")
                win_params.extend([lo, hi])

            cand_rows = conn.execute(
                f"""
                SELECT bvid,
                       MIN(pub_date) AS pub_date,
                       MAX(title) AS title,
                       COUNT(*) AS page_count,
                       COALESCE(SUM(duration_sec), 0) AS total_duration_sec,
                       COALESCE(SUM(line_count), 0) AS total_lines
                  FROM videos
                 WHERE up_name = ?
                   AND bvid != ?
                   AND subtitle_status = 'ok'
                   AND ({' OR '.join(win_clauses)})
                 GROUP BY bvid
                 ORDER BY pub_date DESC
                """,
                win_params,
            ).fetchall()

            for cr in cand_rows:
                c_bvid = str(cr["bvid"])
                c_pub = str(cr["pub_date"] or "")
                c_title = str(cr["title"] or "")
                c_dur = int(cr["total_duration_sec"] or 0)
                c_pages = int(cr["page_count"] or 0)
                c_lines = int(cr["total_lines"] or 0)

                cand_dates = [c_pub, *extract_title_dates(c_title, fallback_date=c_pub)]
                cand_dts: List[datetime] = []
                for cd in cand_dates:
                    try:
                        cand_dts.append(datetime.strptime(cd[:10], "%Y-%m-%d"))
                    except ValueError:
                        pass
                if not cand_dts:
                    continue

                min_day_diff = min(abs((d1 - d2).days) for d1 in ref_dts for d2 in cand_dts)
                if min_day_diff > 2:
                    continue

                dur_diff_ratio: Optional[float] = None
                if selected_dur > 0 and c_dur > 0:
                    dur_diff_ratio = round(abs(c_dur - selected_dur) / max(c_dur, selected_dur), 4)

                title_sim = _title_bigram_similarity(vinfo.title, c_title)

                reasons: List[str] = []
                if min_day_diff == 0:
                    reasons.append("同日直播")
                else:
                    reasons.append(f"日期相近(差{min_day_diff}天)")
                if dur_diff_ratio is not None:
                    pct = int(round(dur_diff_ratio * 100))
                    if dur_diff_ratio <= 0.15:
                        reasons.append(f"时长高度接近(差{pct}%)")
                    elif dur_diff_ratio <= 0.30:
                        reasons.append(f"时长相近(差{pct}%)")
                if title_sim >= 0.45:
                    reasons.append("标题高度相似")
                elif title_sim >= 0.25:
                    reasons.append("标题部分相似")

                is_high = (
                    (min_day_diff <= 1 and dur_diff_ratio is not None and dur_diff_ratio <= 0.20)
                    or (min_day_diff <= 1 and title_sim >= 0.45)
                    or (min_day_diff == 0 and dur_diff_ratio is not None and dur_diff_ratio <= 0.35)
                )
                is_medium = (
                    min_day_diff == 0
                    or (dur_diff_ratio is not None and dur_diff_ratio <= 0.35)
                    or title_sim >= 0.25
                )
                if not (is_high or is_medium):
                    continue

                suspected.append(
                    {
                        "bvid": c_bvid,
                        "title": c_title,
                        "pub_date": c_pub,
                        "page_count": c_pages,
                        "total_duration_sec": c_dur,
                        "total_lines": c_lines,
                        "min_day_diff": min_day_diff,
                        "dur_diff_ratio": dur_diff_ratio,
                        "title_similarity": title_sim,
                        "severity": "high" if is_high else "medium",
                        "reasons": reasons,
                        "video_url": f"https://www.bilibili.com/video/{c_bvid}/",
                    }
                )

    suspected.sort(
        key=lambda x: (
            0 if x["severity"] == "high" else 1,
            x["min_day_diff"],
            x["dur_diff_ratio"] if x["dur_diff_ratio"] is not None else 1.0,
            -x["title_similarity"],
        )
    )
    suspected = suspected[:5]

    return {
        "bvid": vinfo.bvid,
        "title": vinfo.title,
        "up_name": canonical_up,
        "raw_up_name": vinfo.raw_up_name,
        "up_uid": vinfo.up_uid,
        "community_upload": is_community,
        "pub_date": eff_pub_date,
        "orig_pub_date": vinfo.pub_date,
        "title_dates": title_dates,
        "duration_sec": selected_dur,
        "pages_total_remote": len(vinfo.pages),
        "pages_selected": [p.page for p in selected_pages],
        "already_in_main": already_in_main,
        "has_already_in_main": bool(already_in_main),
        "suspected_duplicates": suspected,
        "has_suspected_duplicate": bool(suspected),
        "needs_confirmation": bool(already_in_main or suspected),
        "video_url": f"https://www.bilibili.com/video/{vinfo.bvid}/",
    }


def check_staged_duplicate_against_main(
    main_db: CorpusDB,
    staging_db: CorpusDB,
    bvid: str,
    up_name: str,
    *,
    pages: Optional[Sequence[int]] = None,
    max_samples: int = 24,
) -> Dict[str, Any]:
    """第二层 FTS5 文本重合门禁：在暂存库转录完成后、声纹打分前与主库做高区分度抽样比对."""
    main_db.init_db()
    staging_db.init_db()

    with staging_db.session() as sconn:
        if pages:
            ph = ", ".join("?" for _ in pages)
            rows = sconn.execute(
                f"""
                SELECT page, start_sec, end_sec, content
                  FROM subtitles
                 WHERE bvid = ? AND page IN ({ph})
                 ORDER BY page ASC, start_sec ASC, id ASC
                """,
                [bvid, *[int(p) for p in pages]],
            ).fetchall()
        else:
            rows = sconn.execute(
                """
                SELECT page, start_sec, end_sec, content
                  FROM subtitles
                 WHERE bvid = ?
                 ORDER BY page ASC, start_sec ASC, id ASC
                """,
                (bvid,),
            ).fetchall()

    def _collect_candidates(min_tokens: int) -> List[Tuple[Dict[str, Any], List[str]]]:
        out: List[Tuple[Dict[str, Any], List[str]]] = []
        for r in rows:
            content = str(r["content"] or "").strip()
            if not content:
                continue
            cleaned = _DEDUP_FILLER_RE.sub("", content)
            cleaned_toks = tokenize_list(cleaned)
            if len(cleaned_toks) < min_tokens:
                continue
            raw_toks = tokenize_list(content)
            if len(raw_toks) < min_tokens:
                continue
            out.append((dict(r), raw_toks))
        return out

    candidates = _collect_candidates(8)
    if len(candidates) < 5:
        candidates = _collect_candidates(5)

    if len(candidates) < 5:
        return {
            "checked": True,
            "is_duplicate": False,
            "reason": "too_few_samples",
            "total_samples": len(candidates),
            "matched_samples": 0,
            "overlap_ratio": 0.0,
            "best_match": None,
            "sample_pairs": [],
        }

    n_samples = min(max_samples, len(candidates))
    sampled: List[Tuple[Dict[str, Any], List[str]]] = []
    if n_samples == len(candidates):
        sampled = candidates
    else:
        for i in range(n_samples):
            idx = int(i * len(candidates) / n_samples)
            sampled.append(candidates[idx])

    # 按候选主库 BV 聚合每条抽样句的命中情况
    hits_by_bvid: Dict[str, Dict[int, Dict[str, Any]]] = {}
    meta_by_bvid: Dict[str, Dict[str, Any]] = {}

    with main_db.session() as mconn:
        for s_idx, (s_row, raw_toks) in enumerate(sampled):
            # 取句子中段核心 8~12 token，避开首尾断句差异
            if len(raw_toks) >= 14:
                core_len = 10
                start_i = (len(raw_toks) - core_len) // 2
                core_toks = raw_toks[start_i : start_i + core_len]
            elif len(raw_toks) >= 10:
                core_toks = raw_toks[1:-1]
            else:
                core_toks = raw_toks

            phrase = " ".join(core_toks).replace('"', '""')
            fts_expr = f'"{phrase}"'
            try:
                mrows = mconn.execute(
                    """
                    SELECT s.bvid, s.page, s.pub_date, s.start_sec, s.content,
                           COALESCE(v.title, '') AS title
                      FROM subtitles_fts f
                      CROSS JOIN subtitles s ON s.id = f.rowid
                      LEFT JOIN videos v ON v.bvid = s.bvid AND v.page = s.page
                     WHERE subtitles_fts MATCH ?
                       AND s.up_name = ?
                       AND s.bvid != ?
                       AND s.is_visible = 1
                     LIMIT 20
                    """,
                    (fts_expr, up_name, bvid),
                ).fetchall()
            except Exception:
                continue

            for mr in mrows:
                mbv = str(mr["bvid"])
                b_hits = hits_by_bvid.setdefault(mbv, {})
                if s_idx in b_hits:
                    continue
                b_hits[s_idx] = {
                    "staged_page": int(s_row["page"]),
                    "staged_start_sec": float(s_row["start_sec"]),
                    "staged_start_hms": format_sec_hms(float(s_row["start_sec"])),
                    "staged_content": str(s_row["content"]),
                    "main_page": int(mr["page"]),
                    "main_start_sec": float(mr["start_sec"]),
                    "main_start_hms": format_sec_hms(float(mr["start_sec"])),
                    "main_content": str(mr["content"]),
                    "delta_sec": round(float(mr["start_sec"]) - float(s_row["start_sec"]), 2),
                }
                if mbv not in meta_by_bvid:
                    meta_by_bvid[mbv] = {
                        "bvid": mbv,
                        "title": str(mr["title"] or ""),
                        "pub_date": str(mr["pub_date"] or ""),
                        "video_url": f"https://www.bilibili.com/video/{mbv}/",
                    }

    if not hits_by_bvid:
        return {
            "checked": True,
            "is_duplicate": False,
            "reason": "no_overlap",
            "total_samples": len(sampled),
            "matched_samples": 0,
            "overlap_ratio": 0.0,
            "best_match": None,
            "sample_pairs": [],
        }

    best_bvid, best_hits_map = max(hits_by_bvid.items(), key=lambda kv: len(kv[1]))
    ordered_hits = [best_hits_map[k] for k in sorted(best_hits_map.keys())]
    matched_samples = len(ordered_hits)
    total_samples = len(sampled)
    overlap_ratio = round(matched_samples / max(1, total_samples), 4)

    deltas = [float(h["delta_sec"]) for h in ordered_hits]
    median_offset = round(float(statistics.median(deltas)), 2) if deltas else 0.0
    time_consistent_hits = sum(1 for d in deltas if abs(d - median_offset) <= 35.0)

    is_duplicate = (matched_samples >= 5) and (
        overlap_ratio >= 0.30 or time_consistent_hits >= 5
    )

    # 均匀抽取最多 5 对代表句供管理员核对
    if len(ordered_hits) <= 5:
        sample_pairs = ordered_hits
    else:
        sample_pairs = [ordered_hits[int(i * len(ordered_hits) / 5)] for i in range(5)]

    best_meta = meta_by_bvid[best_bvid]
    best_match = {
        **best_meta,
        "matched_samples": matched_samples,
        "total_samples": total_samples,
        "overlap_ratio": overlap_ratio,
        "time_consistent_hits": time_consistent_hits,
        "median_offset_sec": median_offset,
    }
    return {
        "checked": True,
        "is_duplicate": is_duplicate,
        "reason": "duplicate_detected" if is_duplicate else "below_threshold",
        "total_samples": total_samples,
        "matched_samples": matched_samples,
        "overlap_ratio": overlap_ratio,
        "best_match": best_match,
        "sample_pairs": sample_pairs,
    }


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
    check_existing_db: Optional[CorpusDB] = None,
    clear_target_bvid_pages: bool = False,
) -> Dict[str, Any]:
    """拉取单个 B 站视频元信息并按投稿时间登记到指定数据库（主库或隔离暂存库）."""
    db.init_db()
    ref_db = check_existing_db or db
    if ref_db is not db:
        ref_db.init_db()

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
        emit(f"[1/6] 获取视频详情: {bvid} ...")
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

    if clear_target_bvid_pages:
        _discard_staged_bvid(db, vinfo.bvid, pages=[p.page for p in selected_pages], vacuum=False)

    parts_registered = 0
    parts_skipped = 0
    parts_needing_asr: List[int] = []

    for p in selected_pages:
        existing = ref_db.get_video(vinfo.bvid, p.page)
        if existing and not force:
            st = str(existing.get("subtitle_status") or "")
            lan = str(existing.get("subtitle_lan") or "")
            if st == "ok" and lan == QWEN3_LAN_TAG:
                parts_skipped += 1
                emit(f"  分 P{p.page} 已完成 Qwen3 转录，跳过登记（如需重录请加 --force）")
                continue
            if st in ("pending", "no_subtitle"):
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
                emit(f"  分 P{p.page} 已在主库中（原 status={st}），已同步元信息并纳入本次转录")
                continue
            if st == "ok":
                # 非 Qwen3 字幕升级为 Qwen3：登记到目标库待转录
                part_dur = int(p.duration_sec or vinfo.duration_sec or 0)
                if db is not ref_db:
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
                emit(f"  分 P{p.page} 为非 Qwen3 字幕（lan={lan}），将纳入本次 Qwen3 升级")
                continue
            if st == "asr_empty":
                parts_skipped += 1
                emit(f"  分 P{p.page} 已标记无有效人声（asr_empty），跳过")
                continue

        part_dur = int(p.duration_sec or vinfo.duration_sec or 0)
        # 若直接写主库且 force=True，保留旧字幕直到转录替换；若写隔离暂存库则直接设为 pending
        if db is ref_db and existing and force and existing.get("subtitle_status") == "ok":
            keep_status = str(existing.get("subtitle_status") or "pending")
            keep_lan = str(existing.get("subtitle_lan") or "")
            keep_lines = int(existing.get("line_count") or 0)
        else:
            keep_status = "pending"
            keep_lan = ""
            keep_lines = 0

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
            line_count=keep_lines,
            extra_meta=extra_meta,
        )
        db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
        parts_registered += 1
        parts_needing_asr.append(p.page)
        tag = "民间补录" if is_community else "官方单场补录"
        dest_tag = "暂存库" if db is not ref_db else "主库"
        emit(
            f"  已登记到{dest_tag} [{tag}]: {canonical_up} {vinfo.bvid} P{p.page} "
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


def _invoke_runner(
    runner: Callable[..., Dict[str, Any]],
    target_db: CorpusDB,
    bvid: str,
    pages: Optional[Sequence[int]],
    force: bool,
) -> Dict[str, Any]:
    """兼容 4 参数 (target_db, bvid, pages, force) 与旧 3 参数 (bvid, pages, force) runner."""
    sig = inspect.signature(runner)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 4:
        return runner(target_db, bvid, pages, force)
    return runner(bvid, pages, force)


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
    stage_cb: Optional[StageCallback] = None,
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

    def _run_cmd(page_arg: Optional[int], idx_offset: int = 0, total_override: Optional[int] = None) -> int:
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
            if cleaned:
                if progress_cb:
                    progress_cb(cleaned)
                if stage_cb:
                    m = _QWEN_PROGRESS_RE.search(cleaned)
                    if m:
                        cur_i = int(m.group(1)) + idx_offset
                        tot_n = total_override or max(1, int(m.group(2)))
                        ratio = min(1.0, max(0.0, cur_i / max(1, tot_n)))
                        pct = int(18 + ratio * 47)
                        stage_cb("transcribing", pct, f"Qwen3-ASR 转录中 ({cur_i}/{tot_n} 分 P)...")
        return int(proc.wait())

    if pages is None:
        rc = _run_cmd(None)
        return {"ran": True, "returncode": rc, "pages": None}

    last_rc = 0
    ran_pages: List[int] = []
    tot_pages = len(pages)
    for i, p in enumerate(pages):
        if stage_cb:
            pct = int(18 + (i / max(1, tot_pages)) * 47)
            stage_cb("transcribing", pct, f"Qwen3-ASR 转录 P{p} ({i + 1}/{tot_pages})...")
        rc = _run_cmd(int(p), idx_offset=i, total_override=tot_pages)
        ran_pages.append(int(p))
        if rc != 0:
            last_rc = rc
            break
    return {"ran": True, "returncode": last_rc, "pages": ran_pages}


def _discard_staged_bvid(
    staging_db: CorpusDB,
    bvid: str,
    *,
    pages: Optional[Sequence[int]] = None,
    vacuum: bool = True,
) -> Dict[str, Any]:
    """清理暂存库中指定 BV（或分 P）的全部记录，并在暂存库清空时回收空间."""
    staging_db.init_db()
    removed_videos = 0
    removed_subtitles = 0
    remaining_videos = 0
    with staging_db.session() as conn:
        if pages:
            ph = ", ".join("?" for _ in pages)
            params: List[Any] = [bvid, *[int(p) for p in pages]]
            removed_subtitles = int(
                conn.execute(
                    f"DELETE FROM subtitles WHERE bvid = ? AND page IN ({ph})", params
                ).rowcount
                or 0
            )
            removed_videos = int(
                conn.execute(
                    f"DELETE FROM videos WHERE bvid = ? AND page IN ({ph})", params
                ).rowcount
                or 0
            )
        else:
            removed_subtitles = int(
                conn.execute("DELETE FROM subtitles WHERE bvid = ?", (bvid,)).rowcount or 0
            )
            removed_videos = int(
                conn.execute("DELETE FROM videos WHERE bvid = ?", (bvid,)).rowcount or 0
            )
        remaining_videos = int(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] or 0)

    if vacuum and remaining_videos == 0:
        try:
            with staging_db.session() as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.execute("VACUUM")
        except Exception:
            pass

    return {
        "bvid": bvid,
        "removed_videos": removed_videos,
        "removed_subtitles": removed_subtitles,
        "remaining_staged_videos": remaining_videos,
    }


def _commit_staged_bvid_to_main(
    main_db: CorpusDB,
    staging_db: CorpusDB,
    bvid: str,
    *,
    pages: Optional[Sequence[int]] = None,
    force: bool = False,
    optimize_main: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """将暂存库中已完成处理的目标 BV 分 P 单事务原子合入主库，并清理暂存记录."""
    main_db.init_db()
    staging_db.init_db()

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    cols_sql = ", ".join(VIDEO_COLS)
    with staging_db.session() as sconn:
        if pages:
            ph = ", ".join("?" for _ in pages)
            vrows = sconn.execute(
                f"SELECT {cols_sql} FROM videos WHERE bvid = ? AND page IN ({ph}) ORDER BY page ASC",
                [bvid, *[int(p) for p in pages]],
            ).fetchall()
        else:
            vrows = sconn.execute(
                f"SELECT {cols_sql} FROM videos WHERE bvid = ? ORDER BY page ASC",
                (bvid,),
            ).fetchall()

        bundle: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
        for vr in vrows:
            vdict = {c: vr[c] for c in VIDEO_COLS}
            srows = sconn.execute(
                """
                SELECT up_name, bvid, page, pub_date,
                       start_sec, end_sec, content, scene_type, is_visible, source,
                       speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC, id ASC
                """,
                (bvid, int(vdict["page"])),
            ).fetchall()
            bundle.append((vdict, [dict(s) for s in srows]))

    if not bundle:
        return {
            "committed_parts": 0,
            "committed_subtitles": 0,
            "skipped_existing_ok": 0,
            "committed_pages": [],
        }

    placeholders = ", ".join("?" for _ in VIDEO_COLS)
    update_assigns = ", ".join(
        f"{c} = excluded.{c}" for c in VIDEO_COLS if c not in ("bvid", "page", "created_at")
    )
    upsert_sql = f"""
        INSERT INTO videos ({cols_sql})
        VALUES ({placeholders})
        ON CONFLICT(bvid, page) DO UPDATE SET
            {update_assigns}
    """

    committed_parts = 0
    committed_subtitles = 0
    skipped_existing_ok = 0
    committed_pages: List[int] = []

    with main_db.session() as mconn:
        for vdict, srows in bundle:
            page = int(vdict["page"])
            existing_main = mconn.execute(
                "SELECT subtitle_status, subtitle_lan FROM videos WHERE bvid = ? AND page = ?",
                (bvid, page),
            ).fetchone()
            if (
                not force
                and existing_main
                and str(existing_main["subtitle_status"] or "") == "ok"
                and str(existing_main["subtitle_lan"] or "") == QWEN3_LAN_TAG
            ):
                skipped_existing_ok += 1
                committed_pages.append(page)
                emit(f"  [跳过保护] 主库已存在 Qwen3 ok 分 P，不覆盖: {bvid} P{page}")
                continue

            mconn.execute("DELETE FROM subtitles WHERE bvid = ? AND page = ?", (bvid, page))
            actual_count = 0
            if srows:
                rows_to_insert = [
                    (
                        str(s["up_name"]),
                        bvid,
                        page,
                        str(s["pub_date"]),
                        round(float(s["start_sec"]), 2),
                        round(float(s["end_sec"]), 2),
                        str(s["content"]),
                        tokenize_for_fts(str(s["content"])),
                        str(s["scene_type"] or "unknown"),
                        int(s["is_visible"] if s["is_visible"] is not None else 1),
                        str(s["source"] or "qwen3_asr"),
                        str(s["speaker_label"] or "unknown"),
                        str(s["speaker_name"] or ""),
                        round(float(s["speaker_sim"]), 4) if s["speaker_sim"] is not None else None,
                        int(s["content_locked"] or 0),
                        int(s["speaker_locked"] or 0),
                    )
                    for s in srows
                ]
                mconn.executemany(
                    """
                    INSERT OR IGNORE INTO subtitles (
                        up_name, bvid, page, pub_date,
                        start_sec, end_sec, content, content_fts,
                        scene_type, is_visible, source, speaker_label, speaker_name, speaker_sim,
                        content_locked, speaker_locked
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                actual_count = int(
                    mconn.execute(
                        "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                        (bvid, page),
                    ).fetchone()[0]
                )

            vdict["line_count"] = actual_count
            vdict["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            mconn.execute(upsert_sql, [vdict.get(c) for c in VIDEO_COLS])
            committed_pages.append(page)
            committed_parts += 1
            committed_subtitles += actual_count
            emit(
                f"  [原子合入主库] {vdict['up_name']} {bvid} P{page} "
                f"({vdict['pub_date']}) +{actual_count} 条字幕"
            )

    _discard_staged_bvid(staging_db, bvid, pages=committed_pages, vacuum=True)

    opt_res: Dict[str, Any] = {"ran": False}
    if optimize_main and committed_parts > 0:
        opt_res = {"ran": True, **main_db.optimize_db()}

    return {
        "committed_parts": committed_parts,
        "committed_subtitles": committed_subtitles,
        "skipped_existing_ok": skipped_existing_ok,
        "committed_pages": committed_pages,
        "optimize": opt_res,
    }


def _finalize_staged_bvid(
    main_db: CorpusDB,
    staging_db: CorpusDB,
    config: AppConfig,
    bvid: str,
    target_pages: Sequence[int],
    *,
    explicit_pages_filter: bool = False,
    skip_voiceprint: bool = False,
    skip_normalize: bool = False,
    skip_optimize: bool = False,
    force: bool = False,
    voiceprint_runner: Optional[VoiceprintRunner] = None,
    progress_cb: Optional[ProgressCallback] = None,
    stage_cb: Optional[StageCallback] = None,
) -> Dict[str, Any]:
    """对暂存库中已完成转录的 BV 执行：声纹打分 -> 词表纠错 -> 原子合入主库 -> FTS5 优化."""

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    def set_stage(stage: str, progress: int, label: str) -> None:
        if stage_cb:
            stage_cb(stage, progress, label)

    out: Dict[str, Any] = {
        "status": "ok",
        "voiceprint": {"ran": False},
        "normalize": {"ran": False},
        "commit": {"ran": False},
        "optimize": {"ran": False},
    }

    sv_pages = list(target_pages) if explicit_pages_filter else None

    # 4. 5-Prototype CAM++ 声纹打分（仅在暂存库上执行）
    if not skip_voiceprint:
        set_stage("voiceprinting", 75, f"5-Prototype CAM++ 声纹打分中 ({bvid})...")
        emit(f"[4/6] 在暂存库执行 5-Prototype 声纹打分: {bvid} ...")
        if voiceprint_runner is not None:
            out["voiceprint"] = _invoke_runner(voiceprint_runner, staging_db, bvid, sv_pages, force)
        else:
            if sv_pages is None:
                sv_summary = run_voiceprint_scoring(
                    staging_db,
                    config,
                    bvid=bvid,
                    force=force,
                    limit=0,
                    progress_cb=progress_cb,
                )
                out["voiceprint"] = {"ran": True, **sv_summary.__dict__}
            else:
                scored = 0
                failed = 0
                errors: List[str] = []
                for idx, p in enumerate(sv_pages):
                    set_stage(
                        "voiceprinting",
                        int(75 + (idx / max(1, len(sv_pages))) * 15),
                        f"声纹打分 P{p} ({idx + 1}/{len(sv_pages)})...",
                    )
                    s = run_voiceprint_scoring(
                        staging_db,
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
                out["voiceprint"] = {
                    "ran": True,
                    "parts_scored": scored,
                    "parts_failed": failed,
                    "errors": errors,
                }
        if int(out["voiceprint"].get("parts_failed", 0)) > 0:
            out["status"] = "partial_failed"
    else:
        emit("[4/6] 已按参数跳过声纹打分。")

    # 5. 专有名词纠错（仅在暂存库执行，毫秒级）
    if not skip_normalize:
        set_stage("normalizing", 92, "执行专有名词词表纠错...")
        emit("[5/6] 在暂存库执行专有名词纠错 (normalize-corpus) ...")
        norm_res = run_corpus_normalization(staging_db, dry_run=False, progress_cb=progress_cb)
        out["normalize"] = {"ran": True, **norm_res}
    else:
        emit("[5/6] 已按参数跳过词表纠错。")

    # 6. 单事务原子合入主库 + 清理暂存库 + 可选 FTS5 优化
    set_stage("committing", 95, "单事务原子合入主库并清理暂存...")
    emit("[6/6] 原子合入主库并清理暂存库...")
    commit_res = _commit_staged_bvid_to_main(
        main_db,
        staging_db,
        bvid,
        pages=target_pages,
        force=force,
        optimize_main=False,
        progress_cb=progress_cb,
    )
    out["commit"] = {"ran": True, **commit_res}

    if not skip_optimize and int(commit_res.get("committed_parts", 0)) > 0:
        set_stage("optimizing", 98, "压缩优化主库 FTS5 索引与 WAL...")
        emit("  压缩优化主库 FTS5 索引与回收 WAL (optimize-db) ...")
        opt_res = main_db.optimize_db()
        out["optimize"] = {"ran": True, **opt_res}
    else:
        emit("  已跳过主库 FTS5 优化。")

    return out


def resolve_staged_backfill(
    main_db: CorpusDB,
    config: AppConfig,
    bvid: str,
    *,
    action: str,
    staging_db: Optional[CorpusDB] = None,
    pages_filter: Optional[Sequence[int]] = None,
    skip_voiceprint: bool = False,
    skip_normalize: bool = False,
    skip_optimize: bool = False,
    force: bool = False,
    voiceprint_runner: Optional[VoiceprintRunner] = None,
    progress_cb: Optional[ProgressCallback] = None,
    stage_cb: Optional[StageCallback] = None,
) -> Dict[str, Any]:
    """人工裁决被 FTS5 查重拦截在暂存库的补录任务：discard（放弃并清理）或 commit（免重跑转录强行入库）."""
    eff_staging = staging_db or CorpusDB(resolve_staging_db_path(main_db))
    eff_staging.init_db()
    act = (action or "").strip().lower()
    if act not in ("discard", "commit"):
        raise ValueError(f"无效的裁决动作 {action!r}，仅支持 'discard' 或 'commit'")

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    def set_stage(stage: str, progress: int, label: str) -> None:
        if stage_cb:
            stage_cb(stage, progress, label)

    if act == "discard":
        clean_res = _discard_staged_bvid(eff_staging, bvid, pages=pages_filter, vacuum=True)
        emit(
            f"[DISCARDED] 已放弃补录并清理暂存库：{bvid} "
            f"(删除暂存分 P={clean_res['removed_videos']}，字幕={clean_res['removed_subtitles']}，主库零改动)"
        )
        set_stage("discarded", 0, f"已放弃 {bvid} 并清理暂存库（主库零改动）")
        return {
            "status": "discarded",
            "bvid": bvid,
            **clean_res,
        }

    # action == "commit"：复用暂存库已转录字幕，跳过 Qwen3 直接执行声纹 + 纠错 + 原子合入
    with eff_staging.session() as sconn:
        if pages_filter:
            ph = ", ".join("?" for _ in pages_filter)
            rows = sconn.execute(
                f"SELECT page, up_name, pub_date, title, subtitle_status FROM videos "
                f"WHERE bvid = ? AND page IN ({ph}) ORDER BY page ASC",
                [bvid, *[int(p) for p in pages_filter]],
            ).fetchall()
        else:
            rows = sconn.execute(
                "SELECT page, up_name, pub_date, title, subtitle_status FROM videos "
                "WHERE bvid = ? ORDER BY page ASC",
                (bvid,),
            ).fetchall()

    if not rows:
        raise ValueError(f"暂存库中未找到待裁决的视频记录: {bvid}")

    staged_pages = [int(r["page"]) for r in rows]
    up_name = str(rows[0]["up_name"] or "")
    pub_date = str(rows[0]["pub_date"] or "")
    title = str(rows[0]["title"] or "")

    emit(
        f"[OVERRIDE] 管理员确认强行入库：{up_name} {bvid} (分 P={staged_pages})，"
        f"直接复用暂存库已转录字幕（免重跑 Qwen3）..."
    )
    fin = _finalize_staged_bvid(
        main_db,
        eff_staging,
        config,
        bvid,
        staged_pages,
        explicit_pages_filter=pages_filter is not None,
        skip_voiceprint=skip_voiceprint,
        skip_normalize=skip_normalize,
        skip_optimize=skip_optimize,
        force=force,
        voiceprint_runner=voiceprint_runner,
        progress_cb=progress_cb,
        stage_cb=stage_cb,
    )
    parts_snap = _load_parts_snapshot(main_db, bvid, staged_pages)
    if fin["status"] == "ok":
        set_stage("done", 100, f"强行入库完成：{up_name} {bvid}")
    else:
        set_stage("failed", 95, f"强行入库结束但有异常 ({fin['status']})")
    emit(f"[DONE] 人工裁决强行入库完成：{bvid} ({up_name} / 投稿日期 {pub_date})")

    return {
        "status": fin["status"],
        "bvid": bvid,
        "up_name": up_name,
        "pub_date": pub_date,
        "title": title,
        "forced_override": True,
        "voiceprint": fin["voiceprint"],
        "normalize": fin["normalize"],
        "commit": fin["commit"],
        "optimize": fin["optimize"],
        "parts": parts_snap,
    }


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
    skip_dedup: bool = False,
    skip_voiceprint: bool = False,
    skip_normalize: bool = False,
    skip_optimize: bool = False,
    force: bool = False,
    staging_db: Optional[CorpusDB] = None,
    client: Optional[BilibiliClient] = None,
    qwen_runner: Optional[QwenRunner] = None,
    voiceprint_runner: Optional[VoiceprintRunner] = None,
    progress_cb: Optional[ProgressCallback] = None,
    stage_cb: Optional[StageCallback] = None,
) -> Dict[str, Any]:
    """主动补录单个视频的完整入口：隔离暂存登记 -> Qwen3-ASR -> FTS5 查重门禁 -> 声纹 -> 纠错 -> 原子合入主库."""

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    def set_stage(stage: str, progress: int, label: str) -> None:
        if stage_cb:
            stage_cb(stage, progress, label)

    # register_only 模式保持原语义：直接登记 pending 到主库供后续批处理统一转录
    if register_only:
        set_stage("registering", 20, "拉取视频元信息并登记待转录...")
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
        emit("[DONE] 已按 register_only 模式仅完成元信息登记（pending），后续可由 Qwen3 流水线统一转录。")
        set_stage("done", 100, f"登记完成：{reg['up_name']} {bvid}")
        return {
            "status": "ok",
            **reg,
            "register_only": True,
            "qwen3": {"ran": False},
            "dedup": {"checked": False},
            "voiceprint": {"ran": False},
            "normalize": {"ran": False},
            "commit": {"ran": False},
            "optimize": {"ran": False},
            "parts": _load_parts_snapshot(db, bvid, selected_pages),
        }

    # 完整补录模式：所有中间态严格隔离在独立暂存库中执行
    eff_staging = staging_db or CorpusDB(resolve_staging_db_path(db))
    eff_staging.init_db()

    set_stage("registering", 10, "获取视频元信息并写入独立暂存库...")
    reg = register_manual_video(
        eff_staging,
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
        check_existing_db=db,
        clear_target_bvid_pages=True,
    )
    bvid = str(reg["bvid"])
    canonical_up = str(reg["up_name"])
    selected_pages = list(reg["pages_selected"])
    pages_needing_asr: List[int] = list(reg["parts_needing_asr"])

    result: Dict[str, Any] = {
        "status": "ok",
        **reg,
        "register_only": False,
        "staging_db_path": str(eff_staging.db_path),
        "qwen3": {"ran": False},
        "dedup": {"checked": False},
        "voiceprint": {"ran": False},
        "normalize": {"ran": False},
        "commit": {"ran": False},
        "optimize": {"ran": False},
    }

    if not pages_needing_asr and not force:
        emit("[DONE] 所选分 P 在主库中均已完成 Qwen3 转录，无需重复处理（如需重录请加 --force）。")
        set_stage("done", 100, f"所选分 P 已在主库中存在：{bvid}")
        result["parts"] = _load_parts_snapshot(db, bvid, selected_pages)
        return result

    target_pages = pages_needing_asr if pages_needing_asr else selected_pages

    # 2. 在隔离暂存库上执行 Qwen3-ASR-1.7B 转录
    set_stage("transcribing", 18, f"Qwen3-ASR-1.7B 转录中（隔离暂存库 · {bvid}）...")
    emit(f"[2/6] 在隔离暂存库启动 Qwen3-ASR-1.7B 转录: {bvid} (分 P={target_pages}) ...")
    qwen_pages = target_pages if (pages_filter is not None or len(target_pages) < len(selected_pages)) else None
    if qwen_runner is not None:
        q_res = _invoke_runner(qwen_runner, eff_staging, bvid, qwen_pages, force)
    else:
        q_res = _default_qwen3_runner(
            eff_staging,
            config,
            bvid,
            qwen_pages,
            force,
            progress_cb=progress_cb,
            stage_cb=stage_cb,
        )
    result["qwen3"] = q_res
    if int(q_res.get("returncode", 0)) != 0:
        result["status"] = "failed"
        result["error"] = f"Qwen3-ASR 转录返回非零退出码: {q_res.get('returncode')}"
        result["parts"] = _load_parts_snapshot(eff_staging, bvid, target_pages)
        set_stage("failed", 65, result["error"])
        return result

    # 3. 第二层 FTS5 文本重合查重门禁（转录后、声纹前）
    if not skip_dedup:
        set_stage("dedup_checking", 70, "正在与主库执行 FTS5 字幕内容查重...")
        emit(f"[3/6] 执行主库 FTS5 文本重合查重（暂存库 vs 主库，成员={canonical_up}）...")
        dedup_report = check_staged_duplicate_against_main(
            db, eff_staging, bvid, canonical_up, pages=target_pages
        )
        result["dedup"] = dedup_report
        if dedup_report.get("is_duplicate"):
            best = dedup_report.get("best_match") or {}
            pct = int(round(float(dedup_report.get("overlap_ratio") or 0.0) * 100))
            msg = (
                f"[BLOCKED] 查重拦截：暂存转录内容与主库 {best.get('bvid')} "
                f"（{best.get('pub_date')} · {str(best.get('title') or '')[:28]}）高度重合"
                f"（命中 {dedup_report.get('matched_samples')}/{dedup_report.get('total_samples')} 句 · {pct}%），"
                f"已暂停声纹与入库等待人工确认（主库未受影响）。"
            )
            emit(msg)
            set_stage(
                "blocked_duplicate",
                70,
                f"查重拦截：与主库 {best.get('bvid')} 高度重合（{pct}%），等待人工裁决",
            )
            result["status"] = "duplicate_blocked"
            result["duplicate_report"] = dedup_report
            result["parts"] = _load_parts_snapshot(eff_staging, bvid, target_pages)
            return result
        else:
            emit(
                f"  [查重通过] 抽样 {dedup_report.get('total_samples', 0)} 句，"
                f"最高命中 {dedup_report.get('matched_samples', 0)} 句"
                f"（重合率 {int(round(float(dedup_report.get('overlap_ratio') or 0.0) * 100))}%），未发现主库重复场次。"
            )
    else:
        emit("[3/6] 已按参数跳过 FTS5 文本重合查重。")

    # 4~6. 声纹打分 -> 词表纠错 -> 单事务原子合入主库 -> FTS5 优化
    fin = _finalize_staged_bvid(
        db,
        eff_staging,
        config,
        bvid,
        target_pages,
        explicit_pages_filter=(pages_filter is not None or len(target_pages) < len(selected_pages)),
        skip_voiceprint=skip_voiceprint,
        skip_normalize=skip_normalize,
        skip_optimize=skip_optimize,
        force=force,
        voiceprint_runner=voiceprint_runner,
        progress_cb=progress_cb,
        stage_cb=stage_cb,
    )
    result["status"] = fin["status"]
    result["voiceprint"] = fin["voiceprint"]
    result["normalize"] = fin["normalize"]
    result["commit"] = fin["commit"]
    result["optimize"] = fin["optimize"]
    result["parts"] = _load_parts_snapshot(db, bvid, selected_pages)

    if result["status"] == "ok":
        set_stage("done", 100, f"主动补录完成：{canonical_up} {bvid}")
    else:
        set_stage("failed", 95, f"主动补录结束但有异常 ({result['status']})")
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
