"""增量同步引擎：比对本地与云端数据库清单，仅打包传输新增或变动的分 P（通常仅几百 KB ~ 几 MB），
在云端 SQLite WAL 模式下热写入并自动触发 FTS5 增量索引，零停服、零全量覆盖。"""

from __future__ import annotations

import gzip
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .db import CorpusDB
from .tokenizer import tokenize_for_fts

VIDEO_COLS = (
    "bvid",
    "page",
    "cid",
    "up_uid",
    "up_name",
    "raw_up_name",
    "title",
    "part_title",
    "pub_date",
    "pub_ts",
    "duration_sec",
    "subtitle_lan",
    "subtitle_status",
    "line_count",
    "scene_type",
    "scene_confidence",
    "scene_reason",
    "scene_locked",
    "is_visible",
    "voiceprint_status",
    "song_filter_status",
    "extra_meta",
    "created_at",
    "updated_at",
)


def _part_key(bvid: str, page: int) -> str:
    return f"{bvid}#{int(page)}"


def build_manifest(db: CorpusDB) -> Dict[str, Dict[str, Any]]:
    """导出当前数据库所有分 P 的轻量签名清单（3,300+ 行耗时 <5ms，约 50KB）."""
    db.init_db()
    manifest: Dict[str, Dict[str, Any]] = {}
    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT bvid, page, updated_at, line_count,
                   subtitle_status, scene_type, is_visible, voiceprint_status
              FROM videos
            """
        ).fetchall()
        for r in rows:
            manifest[_part_key(r["bvid"], int(r["page"]))] = {
                "updated_at": str(r["updated_at"] or ""),
                "line_count": int(r["line_count"] or 0),
                "subtitle_status": str(r["subtitle_status"] or ""),
                "scene_type": str(r["scene_type"] or ""),
                "is_visible": int(r["is_visible"] if r["is_visible"] is not None else 1),
                "voiceprint_status": str(r["voiceprint_status"] or "none"),
            }
    return manifest


def _is_part_changed(local_entry: Dict[str, Any], remote_entry: Dict[str, Any] | None) -> bool:
    if remote_entry is None:
        return True
    for field in ("line_count", "subtitle_status", "scene_type", "is_visible", "voiceprint_status"):
        if local_entry.get(field) != remote_entry.get(field):
            return True
    if str(local_entry.get("updated_at") or "") > str(remote_entry.get("updated_at") or ""):
        return True
    return False


def export_delta(
    db: CorpusDB,
    remote_manifest: Dict[str, Dict[str, Any]],
    out_path: str | Path,
    *,
    max_parts: int = 0,
) -> Dict[str, Any]:
    """对比本地库与云端清单，仅导出新增或有改动的分 P 及其字幕到 gzip JSON 补丁包.

    max_parts > 0 时分批导出（防止超大批量清洗后单包 JSON 在低配云主机上反序列化 OOM）。
    """
    local_manifest = build_manifest(db)
    changed_keys: List[Tuple[str, int]] = []
    new_parts = 0
    updated_parts = 0

    for key, loc in local_manifest.items():
        rem = remote_manifest.get(key)
        if _is_part_changed(loc, rem):
            bvid, page_str = key.rsplit("#", 1)
            changed_keys.append((bvid, int(page_str)))
            if rem is None:
                new_parts += 1
            else:
                updated_parts += 1

    changed_keys.sort()
    total_changed = len(changed_keys)
    batch_keys = changed_keys[: int(max_parts)] if max_parts and max_parts > 0 else changed_keys
    parts_remaining = max(0, total_changed - len(batch_keys))
    parts_payload: List[Dict[str, Any]] = []
    total_subtitles = 0

    if batch_keys:
        cols_sql = ", ".join(VIDEO_COLS)
        with db.session() as conn:
            for bvid, page in batch_keys:
                vrow = conn.execute(
                    f"SELECT {cols_sql} FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, page),
                ).fetchone()
                if not vrow:
                    continue
                srows = conn.execute(
                    """
                    SELECT start_sec, end_sec, content, scene_type, is_visible, source,
                           speaker_label, speaker_sim, speaker_name,
                           content_locked, speaker_locked
                      FROM subtitles
                     WHERE bvid = ? AND page = ?
                     ORDER BY start_sec ASC, id ASC
                    """,
                    (bvid, page),
                ).fetchall()
                subs_compact = [
                    [
                        round(float(s["start_sec"]), 2),
                        round(float(s["end_sec"]), 2),
                        str(s["content"]),
                        str(s["scene_type"]),
                        int(s["is_visible"]),
                        str(s["source"]),
                        str(s["speaker_label"] or "unknown"),
                        round(float(s["speaker_sim"]), 4) if s["speaker_sim"] is not None else None,
                        str(s["speaker_name"] or ""),
                        int(s["content_locked"] or 0),
                        int(s["speaker_locked"] or 0),
                    ]
                    for s in srows
                ]
                total_subtitles += len(subs_compact)
                parts_payload.append(
                    {
                        "video": {col: vrow[col] for col in VIDEO_COLS},
                        "subtitles": subs_compact,
                    }
                )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parts_count": len(parts_payload),
        "subtitles_count": total_subtitles,
        "parts": parts_payload,
    }
    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(out, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)

    size_kb = round(out.stat().st_size / 1024.0, 2)
    return {
        "status": "ok",
        "out_path": str(out),
        "local_parts": len(local_manifest),
        "remote_parts": len(remote_manifest),
        "parts_changed": len(parts_payload),
        "parts_total_changed": total_changed,
        "parts_remaining": parts_remaining,
        "parts_new": new_parts,
        "parts_updated": updated_parts,
        "subtitles_exported": total_subtitles,
        "delta_size_kb": size_kb,
    }


def apply_delta(
    db: CorpusDB,
    delta_path: str | Path,
    *,
    optimize: bool = False,
) -> Dict[str, Any]:
    """在云端数据库上热应用增量补丁包（SQLite WAL 事务 + FTS5 触发器自动同步，零停服）."""
    db.init_db()
    path = Path(delta_path)
    if not path.exists():
        raise FileNotFoundError(f"增量补丁文件不存在: {path}")

    with gzip.open(path, "rb") as gz:
        payload = json.loads(gz.read().decode("utf-8"))

    parts = payload.get("parts") or []
    parts_applied = 0
    subtitles_inserted = 0

    if parts:
        placeholders = ", ".join("?" for _ in VIDEO_COLS)
        cols_sql = ", ".join(VIDEO_COLS)
        update_assigns = ", ".join(
            f"{c} = excluded.{c}" for c in VIDEO_COLS if c not in ("bvid", "page", "created_at")
        )
        upsert_sql = f"""
            INSERT INTO videos ({cols_sql})
            VALUES ({placeholders})
            ON CONFLICT(bvid, page) DO UPDATE SET
                {update_assigns}
        """

        with db.session() as conn:
            for item in parts:
                v = item["video"]
                bvid = str(v["bvid"])
                page = int(v["page"])
                up_name = str(v["up_name"])
                pub_date = str(v["pub_date"])
                subs = item.get("subtitles") or []

                # 先删旧字幕（trg_subtitles_ad 自动清理旧 FTS5 条目），再批量写入新字幕（trg_subtitles_ai 自动建索引）
                conn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (bvid, page),
                )
                if subs:
                    rows_to_insert = [
                        (
                            up_name,
                            bvid,
                            page,
                            pub_date,
                            round(float(s[0]), 2),
                            round(float(s[1]), 2),
                            str(s[2]),
                            tokenize_for_fts(str(s[2])),
                            str(s[3]),
                            int(s[4]),
                            str(s[5]),
                            str(s[6]) if len(s) > 6 and s[6] else "unknown",
                            str(s[8]) if len(s) > 8 and s[8] else "",
                            round(float(s[7]), 4) if len(s) > 7 and s[7] is not None else None,
                            int(s[9]) if len(s) > 9 and s[9] is not None else 0,
                            int(s[10]) if len(s) > 10 and s[10] is not None else 0,
                        )
                        for s in subs
                    ]
                    conn.executemany(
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
                        conn.execute(
                            "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                            (bvid, page),
                        ).fetchone()[0]
                    )
                else:
                    actual_count = 0

                v["line_count"] = actual_count
                if not v.get("voiceprint_status"):
                    v["voiceprint_status"] = "none"
                if not v.get("song_filter_status"):
                    v["song_filter_status"] = "none"
                conn.execute(upsert_sql, [v.get(c) for c in VIDEO_COLS])
                parts_applied += 1
                subtitles_inserted += actual_count

        # 默认不自动触发整库 2GB FTS5 全量 optimize（避免云端 2C2G 磁盘卡顿 1~3 分钟）；
        # 仅执行非阻塞 PASSIVE checkpoint，立即对公网读请求生效且零停服
        if optimize:
            with db.session() as conn:
                conn.execute("INSERT INTO subtitles_fts(subtitles_fts) VALUES('optimize');")
                conn.execute("ANALYZE;")

        conn = db.connect()
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        finally:
            conn.close()

    st = db.get_stats()
    return {
        "status": "ok",
        "parts_applied": parts_applied,
        "subtitles_inserted": subtitles_inserted,
        "live_stats": {
            "subtitles_total": st["subtitles_total"],
            "video_parts_ok": st["video_parts_ok"],
            "date_min": st["date_min"],
            "date_max": st["date_max"],
            "latest_updated_at": st.get("latest_updated_at"),
            "db_size_mb": st["db_size_mb"],
        },
    }
