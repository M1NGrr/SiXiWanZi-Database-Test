"""隔离缓存库增量引擎：所有增量中间态均在缓存库流转，仅彻底完工的分 P 原子合入主库.

核心保证：
  1. 增量发现（stage）对比「主库已完成记录 + 缓存库已有任务」，只把新分 P / 同 BV 追加分 P
     登记到独立缓存库（默认 data/incremental_cache.db），主库全程零写入；
  2. Qwen3-ASR-1.7B 转录、5-Prototype 声纹打分、v1.3 词表纠错全部在缓存库上执行；
  3. 仅满足严格准入门禁的分 P（ok + asr-qwen3-1.7b + line_count>0 + voiceprint_status='done'
     + song_filter_status='done'，以及终态无语音元数据 asr_empty / <15s 碎片 / 歌词洗空分 P）
     才会单事务原子合入主库，且绝不覆盖主库已有 ok 分 P；
  4. 临时暂停、断电或单场失败时，未完成内容安全保留在缓存库，下次同步自动合并续跑。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .bilibili_client import BilibiliClient
from .config import AppConfig, PROJECT_ROOT, load_config
from .db import CorpusDB, VideoRecord
from .sync_delta import VIDEO_COLS
from .tokenizer import tokenize_for_fts

ProgressCallback = Callable[[str], None]

DEFAULT_CACHE_DB_PATH = PROJECT_ROOT / "data" / "incremental_cache.db"
QWEN3_LAN_TAG = "asr-qwen3-1.7b"
MIN_ASR_DURATION_SEC = 15


def get_cache_queue_stats(cache_db: CorpusDB) -> Dict[str, Any]:
    """统计缓存库当前各类待处理与待合入分 P 数量."""
    cache_db.init_db()
    with cache_db.session() as conn:
        pending_asr_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0) AS total_sec
              FROM videos
             WHERE subtitle_status IN ('pending', 'no_subtitle')
               AND (duration_sec = 0 OR duration_sec >= ?)
            """,
            (MIN_ASR_DURATION_SEC,),
        ).fetchone()
        pending_sv_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0) AS total_sec
              FROM videos
             WHERE subtitle_status = 'ok'
               AND line_count > 0
               AND (voiceprint_status IS NULL OR voiceprint_status = '' OR voiceprint_status = 'none')
            """
        ).fetchone()
        pending_song_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0) AS total_sec
              FROM videos
             WHERE subtitle_status = 'ok'
               AND line_count > 0
               AND (song_filter_status IS NULL OR song_filter_status = '' OR song_filter_status = 'none')
            """
        ).fetchone()
        ready_ok_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok'
               AND subtitle_lan = ?
               AND line_count > 0
               AND voiceprint_status = 'done'
               AND song_filter_status = 'done'
            """,
            (QWEN3_LAN_TAG,),
        ).fetchone()
        ready_term_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
              FROM videos
             WHERE subtitle_status = 'asr_empty'
                OR (subtitle_status = 'no_subtitle' AND duration_sec > 0 AND duration_sec < ?)
                OR (subtitle_status = 'ok' AND line_count = 0 AND song_filter_status = 'done')
            """,
            (MIN_ASR_DURATION_SEC,),
        ).fetchone()
        total_parts = int(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] or 0)

    pending_asr = int(pending_asr_row["cnt"] or 0)
    pending_asr_sec = int(pending_asr_row["total_sec"] or 0)
    pending_sv = int(pending_sv_row["cnt"] or 0)
    pending_sv_sec = int(pending_sv_row["total_sec"] or 0)
    pending_song = int(pending_song_row["cnt"] or 0)
    pending_song_sec = int(pending_song_row["total_sec"] or 0)
    ready_ok = int(ready_ok_row["cnt"] or 0)
    ready_ok_lines = int(ready_ok_row["lines"] or 0)
    ready_term = int(ready_term_row["cnt"] or 0)

    return {
        "cache_db_path": str(cache_db.db_path),
        "cache_total_parts": total_parts,
        "pending_asr_parts": pending_asr,
        "pending_asr_hours": round(pending_asr_sec / 3600.0, 2),
        "pending_sv_parts": pending_sv,
        "pending_sv_hours": round(pending_sv_sec / 3600.0, 2),
        "pending_song_parts": pending_song,
        "pending_song_hours": round(pending_song_sec / 3600.0, 2),
        "ready_to_commit_ok_parts": ready_ok,
        "ready_to_commit_ok_lines": ready_ok_lines,
        "ready_to_commit_terminal_parts": ready_term,
        "has_gpu_work": (pending_asr > 0) or (pending_sv > 0) or (pending_song > 0),
        "has_commit_work": (ready_ok > 0) or (ready_term > 0),
    }


def _cache_has_bvid(cache_db: CorpusDB, bvid: str) -> bool:
    with cache_db.session() as conn:
        row = conn.execute(
            "SELECT 1 FROM videos WHERE bvid = ? LIMIT 1",
            (bvid,),
        ).fetchone()
        return row is not None


def stage_incremental_from_ups(
    main_db: CorpusDB,
    cache_db: CorpusDB,
    config: AppConfig,
    *,
    targets: Optional[Sequence[str]] = None,
    limit: int = 10,
    cooldown_every: int = 30,
    cooldown_sec: float = 8.0,
    client: Optional[BilibiliClient] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """对比主库与缓存库，仅将新分 P / 同 BV 追加新分 P 登记到缓存库（主库只读、零写入）."""
    main_db.init_db()
    cache_db.init_db()
    run_id = uuid.uuid4().hex[:12]

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    target_members = (
        [config.resolve_member(t) for t in targets]
        if targets
        else list(config.members)
    )
    members = [m for m in target_members if m is not None]
    eff_limit = None if (limit is not None and int(limit) == 0) else limit

    own_client = client is None
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=config.request_delay,
        jitter=config.request_jitter,
        max_retries=config.max_retries,
    )

    videos_seen = 0
    parts_staged_pending = 0
    parts_staged_short = 0
    parts_skipped_main = 0
    parts_skipped_cache = 0
    parts_failed = 0
    errors: List[str] = []
    fetched_network_videos = 0

    try:
        for member in members:
            up_name = member.up_name
            mid = member.uid
            series_id = member.replay_series_id
            season_id = member.replay_season_id
            try:
                if series_id is not None:
                    briefs = bili.list_series_videos(
                        mid=mid, series_id=series_id, limit=eff_limit
                    )
                elif season_id is not None:
                    briefs = bili.list_season_videos(
                        mid=mid, season_id=season_id, limit=eff_limit
                    )
                else:
                    briefs = bili.list_up_videos(
                        mid=mid, limit=eff_limit, keyword="回放"
                    )
            except Exception as exc:
                parts_failed += 1
                msg = f"[{up_name}] 拉取回放清单失败: {exc}"
                errors.append(msg)
                emit(msg)
                continue

            emit(f"[{up_name}] 扫描最新 {len(briefs)} 场回放（对比主库与缓存库）...")
            for brief in briefs:
                bvid = (brief.bvid or "").strip()
                if not bvid:
                    continue
                videos_seen += 1
                exp_dur = int(brief.duration_sec or 0) or None

                # 秒级跳过：主库该 BV 已完整入库且远端总时长未增长，且缓存库无该 BV 残留
                if main_db.is_bvid_completed(
                    bvid,
                    allow_no_subtitle=True,
                    expected_total_duration=exp_dur,
                ) and not _cache_has_bvid(cache_db, bvid):
                    parts_skipped_main += 1
                    continue

                if exp_dur is not None and main_db.is_bvid_completed(bvid, allow_no_subtitle=True):
                    local_dur = main_db.get_bvid_total_duration(bvid)
                    emit(
                        f"  [{up_name}] 检测到远端总时长增加 ({local_dur}s -> {exp_dur}s)，"
                        f"复检同 BV 新增分 P: {bvid}"
                    )

                if cooldown_every > 0 and fetched_network_videos > 0 and fetched_network_videos % cooldown_every == 0:
                    time.sleep(cooldown_sec)
                fetched_network_videos += 1

                try:
                    vinfo = bili.get_video_info(bvid)
                except Exception as exc:
                    parts_failed += 1
                    msg = f"[{up_name}] {bvid} 获取视频详情失败: {exc}"
                    errors.append(msg)
                    emit(msg)
                    cache_db.log_ingest(run_id, bvid, 0, "failed", msg)
                    continue

                extra_meta = {
                    "aid": vinfo.aid,
                    "desc_snippet": (vinfo.desc or "")[:500],
                }
                for p in vinfo.pages:
                    main_existing = main_db.get_video(vinfo.bvid, p.page)
                    if main_existing and str(main_existing.get("subtitle_status") or "") in (
                        "ok",
                        "asr_empty",
                        "no_subtitle",
                    ):
                        parts_skipped_main += 1
                        continue

                    cache_existing = cache_db.get_video(vinfo.bvid, p.page)
                    if cache_existing and str(cache_existing.get("subtitle_status") or "") in (
                        "ok",
                        "asr_empty",
                        "pending",
                        "no_subtitle",
                    ):
                        parts_skipped_cache += 1
                        continue

                    part_dur = int(p.duration_sec or vinfo.duration_sec or 0)
                    is_short_frag = 0 < part_dur < MIN_ASR_DURATION_SEC
                    status = "no_subtitle" if is_short_frag else "pending"
                    vid_rec = VideoRecord(
                        bvid=vinfo.bvid,
                        page=p.page,
                        cid=p.cid,
                        up_uid=vinfo.up_uid,
                        up_name=up_name,
                        raw_up_name=vinfo.raw_up_name,
                        title=vinfo.title,
                        part_title=p.part_title,
                        pub_date=vinfo.pub_date,
                        pub_ts=vinfo.pub_ts,
                        duration_sec=part_dur,
                        subtitle_lan="",
                        subtitle_status=status,
                        line_count=0,
                        extra_meta=extra_meta,
                    )
                    cache_db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
                    if is_short_frag:
                        parts_staged_short += 1
                        emit(
                            f"  [缓存登记·碎片<{MIN_ASR_DURATION_SEC}s] {up_name} {vinfo.bvid} P{p.page} ({part_dur}s)"
                        )
                    else:
                        parts_staged_pending += 1
                        emit(
                            f"  [缓存登记·待转录] {up_name} {vinfo.bvid} P{p.page} "
                            f"({vinfo.pub_date}, {part_dur}s) | {vinfo.title[:28]}"
                        )
                    cache_db.log_ingest(run_id, vinfo.bvid, p.page, status, "staged in cache_db")
    finally:
        if own_client:
            bili.close()

    queue_stats = get_cache_queue_stats(cache_db)
    return {
        "status": "ok" if parts_failed == 0 else "partial_failed",
        "run_id": run_id,
        "videos_seen": videos_seen,
        "parts_staged_pending": parts_staged_pending,
        "parts_staged_short": parts_staged_short,
        "parts_skipped_main": parts_skipped_main,
        "parts_skipped_cache": parts_skipped_cache,
        "parts_failed": parts_failed,
        "errors": errors,
        "queue": queue_stats,
    }


def commit_completed_from_cache(
    main_db: CorpusDB,
    cache_db: CorpusDB,
    *,
    optimize_main: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """严格按门禁将缓存库中已彻底完工的分 P 原子合入主库，并从缓存库清理已合入条目.

    准入门禁：
      1. 有效转录分 P：subtitle_status='ok' AND subtitle_lan='asr-qwen3-1.7b'
         AND line_count > 0 AND voiceprint_status='done' AND song_filter_status='done'
      2. 终态无语音分 P（防重复下载）：subtitle_status='asr_empty'
         OR (subtitle_status='no_subtitle' AND duration_sec > 0 AND duration_sec < 15)
         OR (subtitle_status='ok' AND line_count = 0 AND song_filter_status='done')
    硬保护：绝不覆盖主库中已存在的 subtitle_status='ok' 分 P。
    """
    main_db.init_db()
    cache_db.init_db()

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    cols_sql = ", ".join(VIDEO_COLS)
    with cache_db.session() as cconn:
        ready_ok_rows = cconn.execute(
            f"""
            SELECT {cols_sql}
              FROM videos
             WHERE subtitle_status = 'ok'
               AND subtitle_lan = ?
               AND line_count > 0
               AND voiceprint_status = 'done'
               AND song_filter_status = 'done'
             ORDER BY pub_date ASC, bvid ASC, page ASC
            """,
            (QWEN3_LAN_TAG,),
        ).fetchall()
        ready_term_rows = cconn.execute(
            f"""
            SELECT {cols_sql}
              FROM videos
             WHERE subtitle_status = 'asr_empty'
                OR (subtitle_status = 'no_subtitle' AND duration_sec > 0 AND duration_sec < ?)
                OR (subtitle_status = 'ok' AND line_count = 0 AND song_filter_status = 'done')
             ORDER BY pub_date ASC, bvid ASC, page ASC
            """,
            (MIN_ASR_DURATION_SEC,),
        ).fetchall()

        bundle: List[Tuple[Dict[str, Any], List[Dict[str, Any]], bool]] = []
        for vr in ready_ok_rows:
            vdict = {c: vr[c] for c in VIDEO_COLS}
            srows = cconn.execute(
                """
                SELECT up_name, bvid, page, pub_date,
                       start_sec, end_sec, content, scene_type, is_visible, source,
                       speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC, id ASC
                """,
                (vdict["bvid"], int(vdict["page"])),
            ).fetchall()
            if not srows:
                # 防御：若字幕表实际为空则拒绝合入，留在缓存库排查
                continue
            bundle.append((vdict, [dict(s) for s in srows], True))

        for vr in ready_term_rows:
            vdict = {c: vr[c] for c in VIDEO_COLS}
            if str(vdict.get("subtitle_status") or "") == "ok" and int(vdict.get("line_count") or 0) == 0:
                vdict["subtitle_status"] = "asr_empty"
            bundle.append((vdict, [], False))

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

    committed_ok_parts = 0
    committed_terminal_parts = 0
    committed_subtitles = 0
    skipped_existing_ok = 0
    committed_keys: List[Tuple[str, int]] = []

    if bundle:
        with main_db.session() as mconn:
            for vdict, srows, is_ok_part in bundle:
                bvid = str(vdict["bvid"])
                page = int(vdict["page"])

                existing_main = mconn.execute(
                    "SELECT subtitle_status FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, page),
                ).fetchone()
                if existing_main and str(existing_main["subtitle_status"] or "") == "ok":
                    # 硬保护：增量同步绝不覆盖主库已有 ok 分 P
                    skipped_existing_ok += 1
                    committed_keys.append((bvid, page))
                    emit(f"  [跳过保护] 主库已存在 ok 分 P，不覆盖: {bvid} P{page}")
                    continue

                # 删除主库中该分 P 可能存在的非 ok 残留，再原子插入完整字幕与元信息
                mconn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (bvid, page),
                )
                actual_count = 0
                if is_ok_part and srows:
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
                if not vdict.get("song_filter_status"):
                    vdict["song_filter_status"] = "none"
                vdict["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                mconn.execute(upsert_sql, [vdict.get(c) for c in VIDEO_COLS])
                committed_keys.append((bvid, page))

                if is_ok_part:
                    committed_ok_parts += 1
                    committed_subtitles += actual_count
                    emit(
                        f"  [原子合入主库] {vdict['up_name']} {bvid} P{page} "
                        f"({vdict['pub_date']}) +{actual_count} 条字幕"
                    )
                else:
                    committed_terminal_parts += 1
                    emit(
                        f"  [同步终态元信息] {vdict['up_name']} {bvid} P{page} "
                        f"({vdict['subtitle_status']})"
                    )

    # 主库事务成功提交后，再从缓存库移除已合入的分 P
    if committed_keys:
        with cache_db.session() as cconn:
            for bvid, page in committed_keys:
                cconn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (bvid, page),
                )
                cconn.execute(
                    "DELETE FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, page),
                )
        conn = cache_db.connect()
        try:
            remaining = int(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] or 0)
            if remaining == 0:
                conn.isolation_level = None
                conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()

    opt_res = None
    if optimize_main and committed_ok_parts > 0:
        opt_res = main_db.optimize_db()

    remaining_stats = get_cache_queue_stats(cache_db)
    return {
        "status": "ok",
        "committed_ok_parts": committed_ok_parts,
        "committed_terminal_parts": committed_terminal_parts,
        "committed_subtitles": committed_subtitles,
        "skipped_existing_ok": skipped_existing_ok,
        "main_optimized": opt_res is not None,
        "cache_remaining": remaining_stats,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sixiwanzi-incremental-staging",
        description="隔离缓存库增量发现、队列查询与严格门禁原子合入工具",
    )
    parser.add_argument("--main-db", default=None, help="主库路径（默认读配置）")
    parser.add_argument("--cache-db", default=str(DEFAULT_CACHE_DB_PATH), help="缓存库路径")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stage = sub.add_parser("stage", help="扫描 B 站最新回放并将主库缺失的新分 P 写入缓存库")
    p_stage.add_argument("--limit", type=int, default=10, help="每位成员检查最近场数（默认 10）")
    p_stage.add_argument("--up", default="all", help="成员简称或 all")

    sub.add_parser("status", help="查看缓存库待处理与待合入队列状态")

    p_commit = sub.add_parser("commit", help="将缓存库中彻底完工的分 P 原子合入主库并清理缓存")
    p_commit.add_argument("--no-optimize", action="store_true", help="合入后跳过主库 FTS5 优化")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    cfg = load_config(db_path=args.main_db)
    main_db = CorpusDB(cfg.db_path)
    cache_db = CorpusDB(Path(args.cache_db))

    if args.cmd == "stage":
        targets = None if args.up.lower() == "all" else [args.up]
        res = stage_incremental_from_ups(
            main_db,
            cache_db,
            cfg,
            targets=targets,
            limit=args.limit,
            progress_cb=lambda m: print(m, file=sys.stderr, flush=True),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("parts_failed", 0) == 0 else 1

    if args.cmd == "status":
        res = get_cache_queue_stats(cache_db)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "commit":
        res = commit_completed_from_cache(
            main_db,
            cache_db,
            optimize_main=not args.no_optimize,
            progress_cb=lambda m: print(m, file=sys.stderr, flush=True),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
