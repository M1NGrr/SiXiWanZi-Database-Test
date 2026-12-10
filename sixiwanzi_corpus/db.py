"""SQLite 数据库连接、建库、事务封装与增量写入工具."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .tokenizer import tokenize_for_fts

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


@dataclass
class VideoRecord:
    bvid: str
    page: int
    up_name: str
    pub_date: str
    cid: Optional[int] = None
    up_uid: Optional[int] = None
    raw_up_name: str = ""
    title: str = ""
    part_title: str = ""
    pub_ts: int = 0
    duration_sec: int = 0
    subtitle_lan: str = ""
    subtitle_status: str = "pending"
    line_count: int = 0
    scene_type: str = "unknown"
    scene_confidence: float = 0.0
    scene_reason: str = ""
    scene_locked: int = 0
    is_visible: int = 1
    voiceprint_status: str = "none"
    song_filter_status: str = "none"
    extra_meta: Dict[str, Any] | str = "{}"


@dataclass
class SubtitleRow:
    up_name: str
    bvid: str
    page: int
    pub_date: str
    start_sec: float
    end_sec: float
    content: str
    scene_type: str = "unknown"
    is_visible: int = 1
    source: str = "bilibili_ai"
    speaker_label: str = "unknown"
    speaker_name: str = ""
    speaker_sim: Optional[float] = None
    content_locked: int = 0
    speaker_locked: int = 0


class CorpusDB:
    """SQLite 语料库访问层（保持纯标准 SQL，便于后续抽象为 PostgreSQL 适配层）."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 60000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.session() as conn:
            conn.executescript(schema_sql)
            self._ensure_schema_migrations(conn)

    @staticmethod
    def _ensure_schema_migrations(conn: sqlite3.Connection) -> None:
        """对已有旧库执行幂等增量列迁移（保证云端与本地平滑升级）."""
        video_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(videos)").fetchall()
        }
        if "voiceprint_status" not in video_cols:
            conn.execute(
                "ALTER TABLE videos ADD COLUMN voiceprint_status TEXT NOT NULL DEFAULT 'none'"
            )
        if "song_filter_status" not in video_cols:
            conn.execute(
                "ALTER TABLE videos ADD COLUMN song_filter_status TEXT NOT NULL DEFAULT 'none'"
            )

        sub_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(subtitles)").fetchall()
        }
        if "speaker_label" not in sub_cols:
            conn.execute(
                "ALTER TABLE subtitles ADD COLUMN speaker_label TEXT NOT NULL DEFAULT 'unknown'"
            )
        if "speaker_name" not in sub_cols:
            conn.execute(
                "ALTER TABLE subtitles ADD COLUMN speaker_name TEXT NOT NULL DEFAULT ''"
            )
        if "speaker_sim" not in sub_cols:
            conn.execute("ALTER TABLE subtitles ADD COLUMN speaker_sim REAL")
        if "content_locked" not in sub_cols:
            conn.execute(
                "ALTER TABLE subtitles ADD COLUMN content_locked INTEGER NOT NULL DEFAULT 0"
            )
        if "speaker_locked" not in sub_cols:
            conn.execute(
                "ALTER TABLE subtitles ADD COLUMN speaker_locked INTEGER NOT NULL DEFAULT 0"
            )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subtitle_resegment_snapshots (
                edit_id     INTEGER PRIMARY KEY,
                bvid        TEXT    NOT NULL,
                page        INTEGER NOT NULL DEFAULT 1,
                before_json TEXT    NOT NULL,
                after_json  TEXT    NOT NULL,
                created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            )
            """
        )

    def get_video(self, bvid: str, page: int = 1) -> Optional[Dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                (bvid, page),
            ).fetchone()
            return dict(row) if row else None

    def get_bvid_total_duration(self, bvid: str) -> int:
        """返回该 BV 号在本地库中所有已登记分 P 的总时长（秒）."""
        with self.session() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(duration_sec), 0) AS total_dur FROM videos WHERE bvid = ?",
                (bvid,),
            ).fetchone()
            return int(row["total_dur"] or 0) if row else 0

    def is_bvid_completed(
        self,
        bvid: str,
        *,
        allow_no_subtitle: bool = True,
        expected_total_duration: Optional[int] = None,
        duration_tolerance_sec: int = 2,
    ) -> bool:
        """判断某个 BV 号是否已完整入库（避免断点续抓时重复请求 /x/web-interface/view）.

        若传入远端视频总时长 expected_total_duration 且明显大于本地已登记分 P 总时长，
        则认为远端可能追加了新分 P，返回 False 以触发详情复检。
        """
        done_statuses = ("ok", "no_subtitle", "asr_empty") if allow_no_subtitle else ("ok", "asr_empty")
        placeholders = ",".join("?" for _ in done_statuses)
        with self.session() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN subtitle_status IN ({placeholders}) THEN 1 ELSE 0 END) AS done,
                       COALESCE(SUM(duration_sec), 0) AS total_dur
                  FROM videos
                 WHERE bvid = ?
                """,
                (*done_statuses, bvid),
            ).fetchone()
            total = int(row["total"] or 0)
            done = int(row["done"] or 0)
            if total <= 0 or total != done:
                return False
            local_dur = int(row["total_dur"] or 0)
            if (
                expected_total_duration is not None
                and expected_total_duration > 0
                and local_dur > 0
                and expected_total_duration > local_dur + max(0, int(duration_tolerance_sec))
            ):
                return False
            return True

    def list_retry_bvids(self, include_no_subtitle: bool = False) -> List[str]:
        """查询需要重试元信息抓取的失败 BV 号列表."""
        statuses = ["failed"]
        if include_no_subtitle:
            statuses.append("no_subtitle")
        placeholders = ",".join("?" for _ in statuses)
        with self.session() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT bvid
                  FROM videos
                 WHERE subtitle_status IN ({placeholders})
                UNION
                SELECT DISTINCT l.bvid
                  FROM ingest_logs l
                 WHERE l.status = 'failed'
                   AND NOT EXISTS (
                       SELECT 1 FROM videos v
                        WHERE v.bvid = l.bvid AND v.subtitle_status IN ('ok', 'pending', 'asr_empty')
                   )
                """,
                statuses,
            ).fetchall()
            return [str(r[0]) for r in rows if r[0]]

    def optimize_db(self) -> Dict[str, Any]:
        """大批量入库完成后压缩 FTS5 倒排段、更新统计信息并回收 WAL，保持百万级检索毫秒响应."""
        with self.session() as conn:
            conn.execute("INSERT INTO subtitles_fts(subtitles_fts) VALUES('optimize');")
            conn.execute("ANALYZE;")
        # 事务提交后再执行 WAL checkpoint，避免与未提交写事务自锁
        conn = self.connect()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()
        size_mb = (
            round(self.db_path.stat().st_size / (1024 * 1024), 3)
            if self.db_path.exists()
            else 0.0
        )
        return {"status": "ok", "db_path": str(self.db_path), "db_size_mb": size_mb}

    def upsert_video(self, conn: sqlite3.Connection, rec: VideoRecord) -> None:
        extra_str = (
            rec.extra_meta
            if isinstance(rec.extra_meta, str)
            else json.dumps(rec.extra_meta, ensure_ascii=False)
        )
        conn.execute(
            """
            INSERT INTO videos (
                bvid, page, cid, up_uid, up_name, raw_up_name,
                title, part_title, pub_date, pub_ts, duration_sec,
                subtitle_lan, subtitle_status, line_count,
                scene_type, scene_confidence, scene_reason, scene_locked,
                is_visible, voiceprint_status, song_filter_status, extra_meta
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?
            )
            ON CONFLICT(bvid, page) DO UPDATE SET
                cid              = COALESCE(excluded.cid, videos.cid),
                up_uid           = COALESCE(excluded.up_uid, videos.up_uid),
                up_name          = excluded.up_name,
                raw_up_name      = CASE WHEN excluded.raw_up_name != '' THEN excluded.raw_up_name ELSE videos.raw_up_name END,
                title            = CASE WHEN excluded.title != '' THEN excluded.title ELSE videos.title END,
                part_title       = CASE WHEN excluded.part_title != '' THEN excluded.part_title ELSE videos.part_title END,
                pub_date         = excluded.pub_date,
                pub_ts           = CASE WHEN excluded.pub_ts > 0 THEN excluded.pub_ts ELSE videos.pub_ts END,
                duration_sec     = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE videos.duration_sec END,
                subtitle_lan     = CASE WHEN excluded.subtitle_lan != '' THEN excluded.subtitle_lan ELSE videos.subtitle_lan END,
                subtitle_status  = CASE
                                       WHEN videos.subtitle_status = 'asr_empty' AND excluded.subtitle_status = 'no_subtitle'
                                       THEN 'asr_empty'
                                       ELSE excluded.subtitle_status
                                   END,
                line_count       = excluded.line_count,
                -- 若已有非 unknown 的锁定场景标签，增量入库不破坏它
                scene_type       = CASE
                                       WHEN videos.scene_locked = 1 THEN videos.scene_type
                                       WHEN excluded.scene_type != 'unknown' THEN excluded.scene_type
                                       ELSE videos.scene_type
                                   END,
                voiceprint_status = CASE
                                        WHEN excluded.voiceprint_status != 'none' THEN excluded.voiceprint_status
                                        ELSE videos.voiceprint_status
                                    END,
                song_filter_status = CASE
                                         WHEN excluded.song_filter_status != 'none' THEN excluded.song_filter_status
                                         ELSE videos.song_filter_status
                                     END,
                extra_meta       = CASE WHEN excluded.extra_meta != '{}' THEN excluded.extra_meta ELSE videos.extra_meta END,
                updated_at       = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
            """,
            (
                rec.bvid,
                rec.page,
                rec.cid,
                rec.up_uid,
                rec.up_name,
                rec.raw_up_name,
                rec.title,
                rec.part_title,
                rec.pub_date,
                rec.pub_ts,
                rec.duration_sec,
                rec.subtitle_lan,
                rec.subtitle_status,
                rec.line_count,
                rec.scene_type,
                rec.scene_confidence,
                rec.scene_reason,
                rec.scene_locked,
                rec.is_visible,
                rec.voiceprint_status,
                rec.song_filter_status,
                extra_str,
            ),
        )

    def save_video_and_subtitles(
        self,
        video: VideoRecord,
        subtitles: Sequence[SubtitleRow],
        *,
        replace_existing: bool = False,
    ) -> Tuple[int, int]:
        """事务性写入视频分 P 元数据与字幕列表，返回 (新增条数, 忽略重复条数)."""
        with self.session() as conn:
            existing = conn.execute(
                "SELECT scene_type, is_visible FROM videos WHERE bvid = ? AND page = ?",
                (video.bvid, video.page),
            ).fetchone()

            effective_scene = video.scene_type
            effective_visible = video.is_visible
            if existing:
                if existing["scene_type"] != "unknown" and video.scene_type == "unknown":
                    effective_scene = existing["scene_type"]
                effective_visible = existing["is_visible"]

            if replace_existing:
                conn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                )

            before_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                ).fetchone()[0]
            )
            rows_to_insert = [
                (
                    s.up_name,
                    s.bvid,
                    s.page,
                    s.pub_date,
                    round(float(s.start_sec), 2),
                    round(float(s.end_sec), 2),
                    s.content,
                    tokenize_for_fts(s.content),
                    effective_scene if s.scene_type == "unknown" else s.scene_type,
                    effective_visible,
                    s.source,
                    s.speaker_label,
                    s.speaker_name,
                    round(float(s.speaker_sim), 4) if s.speaker_sim is not None else None,
                )
                for s in subtitles
            ]

            conn.executemany(
                """
                INSERT OR IGNORE INTO subtitles (
                    up_name, bvid, page, pub_date,
                    start_sec, end_sec, content, content_fts,
                    scene_type, is_visible, source, speaker_label, speaker_name, speaker_sim
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

            total_in_db = int(
                conn.execute(
                    "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                ).fetchone()[0]
            )
            inserted = total_in_db - before_count
            skipped = len(rows_to_insert) - inserted
            video.line_count = total_in_db
            self.upsert_video(conn, video)
            return inserted, skipped

    def log_ingest(
        self, run_id: str, bvid: str, page: int, status: str, detail: str = ""
    ) -> None:
        with self.session() as conn:
            conn.execute(
                """
                INSERT INTO ingest_logs (run_id, bvid, page, status, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, bvid, page, status, detail[:1000]),
            )

    def update_visibility(
        self, bvid: str, page: Optional[int], is_visible: int
    ) -> int:
        val = 1 if is_visible else 0
        with self.session() as conn:
            if page is None:
                cur = conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ?
                    """,
                    (val, bvid),
                )
                conn.execute(
                    "UPDATE subtitles SET is_visible = ? WHERE bvid = ?",
                    (val, bvid),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (val, bvid, page),
                )
                conn.execute(
                    "UPDATE subtitles SET is_visible = ? WHERE bvid = ? AND page = ?",
                    (val, bvid, page),
                )
            return cur.rowcount

    def get_stats(self) -> Dict[str, Any]:
        with self.session() as conn:
            # 全部聚合走轻量 videos 表（仅数千行，<3ms），避免在云端小内存机器上全表扫描数百万行 subtitles
            summary = conn.execute(
                """
                SELECT COUNT(*) AS video_total,
                       COALESCE(SUM(CASE WHEN subtitle_status = 'ok' THEN 1 ELSE 0 END), 0) AS video_ok,
                       COALESCE(SUM(line_count), 0) AS sub_total,
                       COALESCE(SUM(CASE WHEN is_visible = 1 THEN line_count ELSE 0 END), 0) AS sub_visible
                  FROM videos
                """
            ).fetchone()
            video_total = int(summary["video_total"] or 0)
            video_ok = int(summary["video_ok"] or 0)
            sub_total = int(summary["sub_total"] or 0)
            sub_visible = int(summary["sub_visible"] or 0)

            by_up = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT up_name,
                           COUNT(*) AS video_parts,
                           SUM(CASE WHEN subtitle_status = 'ok' THEN 1 ELSE 0 END) AS ok_parts,
                           COALESCE(SUM(line_count), 0) AS subtitle_lines,
                           SUM(CASE WHEN subtitle_status = 'ok' AND is_visible = 1 AND scene_type != 'group' THEN 1 ELSE 0 END) AS solo_parts,
                           COALESCE(SUM(CASE WHEN subtitle_status = 'ok' AND is_visible = 1 AND scene_type != 'group' THEN line_count ELSE 0 END), 0) AS solo_lines
                      FROM videos
                     GROUP BY up_name
                     ORDER BY subtitle_lines DESC, up_name ASC
                    """
                ).fetchall()
            ]
            group_summary = conn.execute(
                """
                SELECT COUNT(*) AS group_parts,
                       COALESCE(SUM(line_count), 0) AS group_lines
                  FROM videos
                 WHERE subtitle_status = 'ok'
                   AND is_visible = 1
                   AND scene_type = 'group'
                """
            ).fetchone()
            date_range = conn.execute(
                """
                SELECT MIN(pub_date) AS min_date,
                       MAX(pub_date) AS max_date
                  FROM videos
                 WHERE subtitle_status = 'ok'
                   AND is_visible = 1
                   AND pub_date != ''
                """
            ).fetchone()
            if not date_range or not date_range["min_date"]:
                date_range = conn.execute(
                    "SELECT MIN(pub_date) AS min_date, MAX(pub_date) AS max_date "
                    "FROM videos WHERE pub_date != ''"
                ).fetchone()
            latest_updated = conn.execute(
                "SELECT MAX(updated_at) AS latest_updated_at FROM videos"
            ).fetchone()
            latest_video_row = conn.execute(
                """
                SELECT bvid, page, up_name, title, pub_date, pub_ts
                  FROM videos
                 WHERE subtitle_status = 'ok'
                   AND is_visible = 1
                   AND pub_date != ''
                 ORDER BY pub_date DESC, pub_ts DESC, updated_at DESC, page ASC
                 LIMIT 1
                """
            ).fetchone()

        latest_video: Optional[Dict[str, Any]] = None
        if latest_video_row:
            lv_bvid = str(latest_video_row["bvid"] or "")
            lv_page = int(latest_video_row["page"] or 1)
            lv_url = (
                f"https://www.bilibili.com/video/{lv_bvid}/?p={lv_page}"
                if lv_page > 1
                else f"https://www.bilibili.com/video/{lv_bvid}/"
            )
            latest_video = {
                "bvid": lv_bvid,
                "page": lv_page,
                "up_name": str(latest_video_row["up_name"] or ""),
                "title": str(latest_video_row["title"] or ""),
                "pub_date": str(latest_video_row["pub_date"] or ""),
                "video_url": lv_url,
            }

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_mb": round(db_size_bytes / (1024 * 1024), 3),
            "video_parts_total": video_total,
            "video_parts_ok": video_ok,
            "subtitles_total": sub_total,
            "subtitles_visible": sub_visible,
            "date_min": date_range["min_date"] if date_range else None,
            "date_max": date_range["max_date"] if date_range else None,
            "latest_updated_at": (
                latest_updated["latest_updated_at"] if latest_updated else None
            ),
            "latest_video": latest_video,
            "by_up": by_up,
            "group_parts": int(group_summary["group_parts"] or 0) if group_summary else 0,
            "group_lines": int(group_summary["group_lines"] or 0) if group_summary else 0,
        }

    def update_part_scene_type(
        self,
        bvid: str,
        page: Optional[int],
        scene_type: str,
        *,
        confidence: float = 0.0,
        reason: str = "",
        locked: Optional[bool] = None,
        force_locked: bool = False,
    ) -> Dict[str, Any]:
        """更新单个分 P 或整部 BV 的单播/团播标签（同步 videos 与 subtitles.scene_type），默认保护 scene_locked=1."""
        norm_scene = (scene_type or "").strip().lower()
        if norm_scene not in ("solo", "group", "unknown"):
            raise ValueError(f"无效的直播形式标签: {scene_type!r}（仅支持 solo / group / unknown）")
        conf_val = round(max(0.0, min(1.0, float(confidence))), 4)
        reason_text = str(reason or "")
        allow_override_locked = force_locked or (locked is not None)

        with self.session() as conn:
            if page is None:
                rows = conn.execute(
                    "SELECT page, scene_type, scene_locked FROM videos WHERE bvid = ? ORDER BY page ASC",
                    (bvid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT page, scene_type, scene_locked FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, int(page)),
                ).fetchall()
            if not rows:
                return {"bvid": bvid, "page": page, "updated_parts": 0, "skipped_locked": 0, "scene_type": norm_scene}

            updated_parts = 0
            skipped_locked = 0
            for r in rows:
                pg = int(r["page"])
                is_locked = int(r["scene_locked"] or 0) == 1
                if is_locked and not allow_override_locked:
                    skipped_locked += 1
                    continue
                new_locked = int(bool(locked)) if locked is not None else int(r["scene_locked"] or 0)
                conn.execute(
                    """
                    UPDATE videos
                       SET scene_type = ?,
                           scene_confidence = ?,
                           scene_reason = ?,
                           scene_locked = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (norm_scene, conf_val, reason_text, new_locked, bvid, pg),
                )
                conn.execute(
                    "UPDATE subtitles SET scene_type = ? WHERE bvid = ? AND page = ?",
                    (norm_scene, bvid, pg),
                )
                updated_parts += 1
            return {
                "bvid": bvid,
                "page": int(page) if page is not None else None,
                "scene_type": norm_scene,
                "updated_parts": updated_parts,
                "skipped_locked": skipped_locked,
            }

    def update_part_voiceprint_scores(
        self,
        bvid: str,
        page: int,
        scores: Sequence[Tuple[Any, ...]],
        *,
        status: str = "done",
        overwrite_locked: bool = False,
        extra_meta_json: Optional[str] = None,
    ) -> int:
        """批量写回某个分 P 的声纹标签、匹配成员名与相似度，默认跳过已人工锁定的条目；可选同步更新 extra_meta."""
        with self.session() as conn:
            affected = 0
            if scores:
                params = []
                for row in scores:
                    sid = int(row[0])
                    label = str(row[1])
                    sim = round(float(row[2]), 4) if row[2] is not None else None
                    spk_name = str(row[3]) if len(row) > 3 and row[3] else ""
                    params.append((label, spk_name, sim, sid))
                sql = (
                    "UPDATE subtitles SET speaker_label = ?, speaker_name = ?, speaker_sim = ? WHERE id = ?"
                    if overwrite_locked
                    else "UPDATE subtitles SET speaker_label = ?, speaker_name = ?, speaker_sim = ? WHERE id = ? AND speaker_locked = 0"
                )
                cur = conn.executemany(sql, params)
                affected = cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(params)
            if extra_meta_json is not None:
                conn.execute(
                    """
                    UPDATE videos
                       SET voiceprint_status = ?,
                           extra_meta = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (status, extra_meta_json, bvid, int(page)),
                )
            else:
                conn.execute(
                    """
                    UPDATE videos
                       SET voiceprint_status = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (status, bvid, int(page)),
                )
            return affected

    def apply_part_song_filter(
        self,
        bvid: str,
        page: int,
        delete_ids: Sequence[int],
        *,
        status: str = "done",
        song_intervals: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """单事务物理删除某分 P 命中纯音乐/歌曲的未锁定字幕，更新 line_count、song_filter_status 与可选的 extra_meta.song_intervals."""
        clean_ids = sorted({int(x) for x in delete_ids if int(x) > 0})
        deleted = 0
        with self.session() as conn:
            self._ensure_schema_migrations(conn)
            if clean_ids:
                for off in range(0, len(clean_ids), 400):
                    chunk = clean_ids[off : off + 400]
                    ph = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"DELETE FROM subtitles WHERE id IN ({ph}) AND bvid = ? AND page = ? AND content_locked = 0",
                        [*chunk, bvid, int(page)],
                    )
                    if cur.rowcount and cur.rowcount > 0:
                        deleted += int(cur.rowcount)

            remaining = int(
                conn.execute(
                    "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                    (bvid, int(page)),
                ).fetchone()[0]
            )

            merged_extra_meta: Optional[str] = None
            if song_intervals is not None:
                from .song_filter import merge_song_intervals_into_extra_meta

                erow = conn.execute(
                    "SELECT extra_meta FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, int(page)),
                ).fetchone()
                raw_extra = erow["extra_meta"] if erow else "{}"
                merged_extra_meta = merge_song_intervals_into_extra_meta(raw_extra, song_intervals)

            if deleted > 0:
                if merged_extra_meta is not None:
                    conn.execute(
                        """
                        UPDATE videos
                           SET line_count = ?,
                               song_filter_status = ?,
                               extra_meta = ?,
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ? AND page = ?
                        """,
                        (remaining, status, merged_extra_meta, bvid, int(page)),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE videos
                           SET line_count = ?,
                               song_filter_status = ?,
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ? AND page = ?
                        """,
                        (remaining, status, bvid, int(page)),
                    )
            else:
                if merged_extra_meta is not None:
                    conn.execute(
                        """
                        UPDATE videos
                           SET song_filter_status = ?,
                               extra_meta = ?
                         WHERE bvid = ? AND page = ?
                        """,
                        (status, merged_extra_meta, bvid, int(page)),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE videos
                           SET song_filter_status = ?
                         WHERE bvid = ? AND page = ?
                        """,
                        (status, bvid, int(page)),
                    )
        return {"bvid": bvid, "page": int(page), "deleted": deleted, "remaining": remaining, "status": status}

    @staticmethod
    def _normalize_speaker_fields(
        speaker_label: str, speaker_name: Optional[str], fallback_up_name: str = ""
    ) -> Tuple[str, str]:
        lbl = (speaker_label or "").strip().lower()
        if lbl not in ("unknown", "host", "mixed", "external"):
            raise ValueError(f"无效的声音来源标签: {speaker_label!r}")
        if lbl in ("external", "unknown"):
            return lbl, ""
        name = (speaker_name or "").strip() or (fallback_up_name or "").strip()
        return lbl, name

    def edit_subtitle(
        self,
        subtitle_id: int,
        *,
        content: Optional[str] = None,
        speaker_label: Optional[str] = None,
        speaker_name: Optional[str] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """人工纠错单条字幕正文和/或声音来源，同步 FTS5、置锁定标记并写入审计日志."""
        with self.session() as conn:
            row = conn.execute(
                """
                SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                       content, speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE id = ?
                """,
                (int(subtitle_id),),
            ).fetchone()
            if not row:
                raise KeyError(f"未找到字幕记录: id={subtitle_id}")

            old_content = str(row["content"])
            old_label = str(row["speaker_label"] or "unknown")
            old_name = str(row["speaker_name"] or "")

            new_content = old_content
            text_changed = False
            if content is not None:
                cleaned = " ".join(str(content).strip().split())
                if not cleaned:
                    raise ValueError("字幕内容不能为空")
                new_content = cleaned
                text_changed = new_content != old_content

            new_label = old_label
            new_name = old_name
            speaker_changed = False
            if speaker_label is not None:
                new_label, new_name = self._normalize_speaker_fields(
                    speaker_label, speaker_name, fallback_up_name=str(row["up_name"] or "")
                )
                speaker_changed = (new_label != old_label) or (new_name != old_name)

            new_content_locked = 1 if (content is not None and (text_changed or int(row["content_locked"] or 0))) else int(row["content_locked"] or 0)
            new_speaker_locked = 1 if (speaker_label is not None) else int(row["speaker_locked"] or 0)

            if not text_changed and not speaker_changed and new_speaker_locked == int(row["speaker_locked"] or 0):
                return {
                    "changed": False,
                    "edit_id": None,
                    "subtitle": dict(row),
                }

            try:
                if text_changed:
                    conn.execute(
                        """
                        UPDATE subtitles
                           SET content = ?,
                               content_fts = ?,
                               speaker_label = ?,
                               speaker_name = ?,
                               content_locked = ?,
                               speaker_locked = ?
                         WHERE id = ?
                        """,
                        (
                            new_content,
                            tokenize_for_fts(new_content),
                            new_label,
                            new_name,
                            new_content_locked,
                            new_speaker_locked,
                            int(subtitle_id),
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE subtitles
                           SET speaker_label = ?,
                               speaker_name = ?,
                               speaker_locked = ?
                         WHERE id = ?
                        """,
                        (new_label, new_name, new_speaker_locked, int(subtitle_id)),
                    )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "修改后的字幕文本与同分 P 相同时间段的另一条字幕完全重复，请检查或保留原句"
                ) from exc

            if text_changed and speaker_changed:
                edit_type = "both"
            elif text_changed:
                edit_type = "text"
            else:
                edit_type = "speaker"

            cur = conn.execute(
                """
                INSERT INTO subtitle_edits (
                    subtitle_id, bvid, page, start_sec, end_sec, edit_type,
                    old_content, new_content,
                    old_speaker_label, old_speaker_name,
                    new_speaker_label, new_speaker_name, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(subtitle_id),
                    str(row["bvid"]),
                    int(row["page"]),
                    float(row["start_sec"]),
                    float(row["end_sec"]),
                    edit_type,
                    old_content,
                    new_content,
                    old_label,
                    old_name,
                    new_label,
                    new_name,
                    str(note or "").strip()[:300],
                ),
            )
            edit_id = int(cur.lastrowid)

            conn.execute(
                """
                UPDATE videos
                   SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                 WHERE bvid = ? AND page = ?
                """,
                (str(row["bvid"]), int(row["page"])),
            )

            updated_row = conn.execute(
                """
                SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                       content, speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE id = ?
                """,
                (int(subtitle_id),),
            ).fetchone()
            return {
                "changed": True,
                "edit_id": edit_id,
                "edit_type": edit_type,
                "subtitle": dict(updated_row),
            }

    def batch_edit_speakers(
        self,
        subtitle_ids: Sequence[int],
        *,
        speaker_label: str,
        speaker_name: Optional[str] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """批量修正多条字幕的声音来源并锁定，适合 Re/观影/团播连续时间段纠错."""
        clean_ids = sorted({int(x) for x in subtitle_ids if int(x) > 0})
        if not clean_ids:
            raise ValueError("请至少选择一条字幕")

        clean_note = str(note or "").strip()[:300]
        updated_count = 0
        touched_parts: set[Tuple[str, int]] = set()
        edit_ids: List[int] = []

        with self.session() as conn:
            ph = ",".join("?" for _ in clean_ids)
            rows = conn.execute(
                f"""
                SELECT id, up_name, bvid, page, start_sec, end_sec, content,
                       speaker_label, speaker_name, speaker_locked
                  FROM subtitles
                 WHERE id IN ({ph})
                 ORDER BY bvid ASC, page ASC, start_sec ASC, id ASC
                """,
                clean_ids,
            ).fetchall()

            for r in rows:
                sid = int(r["id"])
                old_label = str(r["speaker_label"] or "unknown")
                old_name = str(r["speaker_name"] or "")
                new_label, new_name = self._normalize_speaker_fields(
                    speaker_label, speaker_name, fallback_up_name=str(r["up_name"] or "")
                )
                if new_label == old_label and new_name == old_name and int(r["speaker_locked"] or 0) == 1:
                    continue
                conn.execute(
                    """
                    UPDATE subtitles
                       SET speaker_label = ?, speaker_name = ?, speaker_locked = 1
                     WHERE id = ?
                    """,
                    (new_label, new_name, sid),
                )
                cur = conn.execute(
                    """
                    INSERT INTO subtitle_edits (
                        subtitle_id, bvid, page, start_sec, end_sec, edit_type,
                        old_content, new_content,
                        old_speaker_label, old_speaker_name,
                        new_speaker_label, new_speaker_name, note
                    ) VALUES (?, ?, ?, ?, ?, 'speaker', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        str(r["bvid"]),
                        int(r["page"]),
                        float(r["start_sec"]),
                        float(r["end_sec"]),
                        str(r["content"]),
                        str(r["content"]),
                        old_label,
                        old_name,
                        new_label,
                        new_name,
                        clean_note or "批量校对声音来源",
                    ),
                )
                edit_ids.append(int(cur.lastrowid))
                touched_parts.add((str(r["bvid"]), int(r["page"])))
                updated_count += 1

            for bvid, page in touched_parts:
                conn.execute(
                    """
                    UPDATE videos
                       SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (bvid, page),
                )

        return {
            "status": "ok",
            "requested": len(clean_ids),
            "updated": updated_count,
            "touched_parts": len(touched_parts),
            "edit_ids": edit_ids,
        }

    def resegment_subtitles(
        self,
        subtitle_ids: Sequence[int],
        new_segments: Sequence[Dict[str, Any]],
        *,
        note: str = "",
    ) -> Dict[str, Any]:
        """选区重分句（支持合并、拆分、移字改界、微调时间戳、同步改声纹与删除废句），带完整快照可一键回滚."""
        clean_ids = sorted({int(x) for x in subtitle_ids if int(x) > 0})
        if not clean_ids:
            raise ValueError("请至少选择一条字幕")

        cleaned_new: List[Dict[str, Any]] = []
        for idx, seg in enumerate(new_segments or []):
            txt = " ".join(str(seg.get("content") or "").strip().split())
            if not txt:
                raise ValueError(f"第 {idx + 1} 条新字幕正文不能为空（若要删除废句请移除该行）")
            try:
                st = round(float(seg["start_sec"]), 2)
                ed = round(float(seg["end_sec"]), 2)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"第 {idx + 1} 条新字幕起止时间无效") from exc
            if st < 0 or ed < st:
                raise ValueError(f"第 {idx + 1} 条新字幕时间非法：{st}s ~ {ed}s（需满足 0 <= start <= end）")
            cleaned_new.append(
                {
                    "start_sec": st,
                    "end_sec": ed,
                    "content": txt,
                    "speaker_label": str(seg.get("speaker_label") or "unknown").strip(),
                    "speaker_name": seg.get("speaker_name"),
                    "lock_speaker": bool(seg.get("lock_speaker", True)),
                }
            )

        with self.session() as conn:
            self._ensure_schema_migrations(conn)
            ph = ",".join("?" for _ in clean_ids)
            old_rows = conn.execute(
                f"""
                SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                       content, scene_type, is_visible, source,
                       speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE id IN ({ph})
                 ORDER BY start_sec ASC, end_sec ASC, id ASC
                """,
                clean_ids,
            ).fetchall()
            if len(old_rows) != len(clean_ids):
                found_ids = {int(r["id"]) for r in old_rows}
                missing = [i for i in clean_ids if i not in found_ids]
                raise KeyError(f"部分字幕不存在或已被删除: {missing}")

            bvids = {str(r["bvid"]) for r in old_rows}
            pages = {int(r["page"]) for r in old_rows}
            if len(bvids) != 1 or len(pages) != 1:
                raise ValueError("重分句所选字幕必须属于同一场次（相同 BV 号与分 P）")

            bvid = str(old_rows[0]["bvid"])
            page = int(old_rows[0]["page"])
            up_name = str(old_rows[0]["up_name"])
            pub_date = str(old_rows[0]["pub_date"])
            scene_type = str(old_rows[0]["scene_type"] or "unknown")
            is_visible = int(old_rows[0]["is_visible"] if old_rows[0]["is_visible"] is not None else 1)
            source = str(old_rows[0]["source"] or "qwen3_asr")

            # 校验选区在该分 P 时间轴上是连续相邻的，防止跨段误合并中间未选中的字幕
            if len(old_rows) > 1:
                min_st = float(old_rows[0]["start_sec"])
                max_st = float(old_rows[-1]["start_sec"])
                span_rows = conn.execute(
                    """
                    SELECT id
                      FROM subtitles
                     WHERE bvid = ? AND page = ?
                       AND start_sec >= ? AND start_sec <= ?
                     ORDER BY start_sec ASC, end_sec ASC, id ASC
                    """,
                    (bvid, page, min_st, max_st),
                ).fetchall()
                span_ids = [int(r["id"]) for r in span_rows]
                sel_set = set(clean_ids)
                positions = [i for i, sid in enumerate(span_ids) if sid in sel_set]
                if not positions or (positions[-1] - positions[0] + 1) != len(clean_ids):
                    raise ValueError("所选字幕之间夹有未选中的其他字幕，请仅选择连续相邻的字幕进行重分句")

            before_snapshot = [dict(r) for r in old_rows]
            win_start = min(float(r["start_sec"]) for r in old_rows)
            win_end = max(float(r["end_sec"]) for r in old_rows)
            first_old = old_rows[0]

            # 删除原选区行（触发器自动从 subtitles_fts 删除旧词条）
            conn.execute(f"DELETE FROM subtitles WHERE id IN ({ph})", clean_ids)

            inserted_rows: List[Dict[str, Any]] = []
            try:
                for seg in cleaned_new:
                    norm_lbl, norm_name = self._normalize_speaker_fields(
                        seg["speaker_label"], seg["speaker_name"], fallback_up_name=up_name
                    )
                    spk_locked = 1 if (seg["lock_speaker"] and norm_lbl != "unknown") else 0
                    cur = conn.execute(
                        """
                        INSERT INTO subtitles (
                            up_name, bvid, page, pub_date, start_sec, end_sec,
                            content, content_fts, scene_type, is_visible, source,
                            speaker_label, speaker_name, speaker_sim,
                            content_locked, speaker_locked
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, ?)
                        """,
                        (
                            up_name,
                            bvid,
                            page,
                            pub_date,
                            seg["start_sec"],
                            seg["end_sec"],
                            seg["content"],
                            tokenize_for_fts(seg["content"]),
                            scene_type,
                            is_visible,
                            source,
                            norm_lbl,
                            norm_name,
                            spk_locked,
                        ),
                    )
                    new_id = int(cur.lastrowid)
                    new_row = conn.execute(
                        """
                        SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                               content, speaker_label, speaker_name, speaker_sim,
                               content_locked, speaker_locked
                          FROM subtitles
                         WHERE id = ?
                        """,
                        (new_id,),
                    ).fetchone()
                    inserted_rows.append(dict(new_row))
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "新分句中存在完全相同的起止时间与正文（或与同分 P 已有字幕重复），请微调时间或正文后再保存"
                ) from exc

            edit_type = "delete" if not inserted_rows else "resegment"
            old_summary = " ⏎ ".join(str(r["content"]) for r in old_rows)
            new_summary = (
                "（已删除）"
                if not inserted_rows
                else " ⏎ ".join(str(r["content"]) for r in inserted_rows)
            )
            default_note = (
                f"删除 {len(old_rows)} 条字幕"
                if edit_type == "delete"
                else f"重分句：{len(old_rows)} 条 -> {len(inserted_rows)} 条"
            )
            cur_ev = conn.execute(
                """
                INSERT INTO subtitle_edits (
                    subtitle_id, bvid, page, start_sec, end_sec, edit_type,
                    old_content, new_content,
                    old_speaker_label, old_speaker_name,
                    new_speaker_label, new_speaker_name, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(first_old["id"]),
                    bvid,
                    page,
                    win_start,
                    win_end,
                    edit_type,
                    old_summary,
                    new_summary,
                    str(first_old["speaker_label"] or "unknown"),
                    str(first_old["speaker_name"] or ""),
                    str(inserted_rows[0]["speaker_label"]) if inserted_rows else "unknown",
                    str(inserted_rows[0]["speaker_name"]) if inserted_rows else "",
                    str(note or "").strip()[:300] or default_note,
                ),
            )
            edit_id = int(cur_ev.lastrowid)

            conn.execute(
                """
                INSERT INTO subtitle_resegment_snapshots (edit_id, bvid, page, before_json, after_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    edit_id,
                    bvid,
                    page,
                    json.dumps(before_snapshot, ensure_ascii=False),
                    json.dumps([int(r["id"]) for r in inserted_rows], ensure_ascii=False),
                ),
            )

            conn.execute(
                """
                UPDATE videos
                   SET line_count = (SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?),
                       updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                 WHERE bvid = ? AND page = ?
                """,
                (bvid, page, bvid, page),
            )

            return {
                "status": "ok",
                "edit_id": edit_id,
                "edit_type": edit_type,
                "bvid": bvid,
                "page": page,
                "deleted_count": len(old_rows),
                "inserted_count": len(inserted_rows),
                "segments": inserted_rows,
            }

    def list_subtitle_edits(
        self,
        *,
        bvid: Optional[str] = None,
        subtitle_id: Optional[int] = None,
        edit_type: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if bvid:
            clauses.append("e.bvid = ?")
            params.append(bvid.strip())
        if subtitle_id is not None:
            clauses.append("e.subtitle_id = ?")
            params.append(int(subtitle_id))
        if edit_type:
            clauses.append("e.edit_type = ?")
            params.append(edit_type.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limit)))
        off = max(0, int(offset))

        with self.session() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM subtitle_edits e {where_sql}", params).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT e.*,
                       COALESCE(v.up_name, '') AS up_name,
                       COALESCE(v.title, '') AS title,
                       COALESCE(v.pub_date, '') AS pub_date
                  FROM subtitle_edits e
                  LEFT JOIN videos v ON v.bvid = e.bvid AND v.page = e.page
                {where_sql}
                 ORDER BY e.id DESC
                 LIMIT ? OFFSET ?
                """,
                [*params, lim, off],
            ).fetchall()
        return {
            "total": total,
            "limit": lim,
            "offset": off,
            "items": [dict(r) for r in rows],
        }

    def revert_subtitle_edit(self, edit_id: int) -> Dict[str, Any]:
        """根据一条审计记录将对应字幕回滚到修改前状态，并写入一条 revert 审计记录."""
        with self.session() as conn:
            ev = conn.execute(
                "SELECT * FROM subtitle_edits WHERE id = ?",
                (int(edit_id),),
            ).fetchone()
            if not ev:
                raise KeyError(f"未找到校对记录: edit_id={edit_id}")

            ev_type = str(ev["edit_type"])

            # 选区重分句 / 删除的整批无损回滚
            if ev_type in ("resegment", "delete"):
                self._ensure_schema_migrations(conn)
                snap = conn.execute(
                    "SELECT * FROM subtitle_resegment_snapshots WHERE edit_id = ?",
                    (int(edit_id),),
                ).fetchone()
                if not snap:
                    raise KeyError(f"未找到该次重分句/删除的回滚快照: edit_id={edit_id}")
                before_rows = json.loads(str(snap["before_json"]))
                after_ids = [int(x) for x in json.loads(str(snap["after_json"])) if int(x) > 0]
                if after_ids:
                    ph_del = ",".join("?" for _ in after_ids)
                    conn.execute(f"DELETE FROM subtitles WHERE id IN ({ph_del})", after_ids)

                restored_rows: List[Dict[str, Any]] = []
                try:
                    for br in before_rows:
                        orig_id = int(br["id"])
                        id_taken = conn.execute(
                            "SELECT 1 FROM subtitles WHERE id = ?", (orig_id,)
                        ).fetchone()
                        content_str = str(br["content"])
                        fts_str = tokenize_for_fts(content_str)
                        if id_taken is None:
                            conn.execute(
                                """
                                INSERT INTO subtitles (
                                    id, up_name, bvid, page, pub_date, start_sec, end_sec,
                                    content, content_fts, scene_type, is_visible, source,
                                    speaker_label, speaker_name, speaker_sim,
                                    content_locked, speaker_locked
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    orig_id,
                                    str(br["up_name"]),
                                    str(br["bvid"]),
                                    int(br["page"]),
                                    str(br["pub_date"]),
                                    float(br["start_sec"]),
                                    float(br["end_sec"]),
                                    content_str,
                                    fts_str,
                                    str(br.get("scene_type") or "unknown"),
                                    int(br.get("is_visible") if br.get("is_visible") is not None else 1),
                                    str(br.get("source") or "qwen3_asr"),
                                    str(br.get("speaker_label") or "unknown"),
                                    str(br.get("speaker_name") or ""),
                                    br.get("speaker_sim"),
                                    int(br.get("content_locked") or 0),
                                    int(br.get("speaker_locked") or 0),
                                ),
                            )
                            new_rid = orig_id
                        else:
                            rcur = conn.execute(
                                """
                                INSERT INTO subtitles (
                                    up_name, bvid, page, pub_date, start_sec, end_sec,
                                    content, content_fts, scene_type, is_visible, source,
                                    speaker_label, speaker_name, speaker_sim,
                                    content_locked, speaker_locked
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    str(br["up_name"]),
                                    str(br["bvid"]),
                                    int(br["page"]),
                                    str(br["pub_date"]),
                                    float(br["start_sec"]),
                                    float(br["end_sec"]),
                                    content_str,
                                    fts_str,
                                    str(br.get("scene_type") or "unknown"),
                                    int(br.get("is_visible") if br.get("is_visible") is not None else 1),
                                    str(br.get("source") or "qwen3_asr"),
                                    str(br.get("speaker_label") or "unknown"),
                                    str(br.get("speaker_name") or ""),
                                    br.get("speaker_sim"),
                                    int(br.get("content_locked") or 0),
                                    int(br.get("speaker_locked") or 0),
                                ),
                            )
                            new_rid = int(rcur.lastrowid)
                        rrow = conn.execute(
                            """
                            SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                                   content, speaker_label, speaker_name, speaker_sim,
                                   content_locked, speaker_locked
                              FROM subtitles
                             WHERE id = ?
                            """,
                            (new_rid,),
                        ).fetchone()
                        restored_rows.append(dict(rrow))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("回滚后的原始字幕与现有同时间点字幕冲突，无法自动回滚") from exc

                bvid_s = str(ev["bvid"])
                page_i = int(ev["page"])
                new_cur = conn.execute(
                    """
                    INSERT INTO subtitle_edits (
                        subtitle_id, bvid, page, start_sec, end_sec, edit_type,
                        old_content, new_content,
                        old_speaker_label, old_speaker_name,
                        new_speaker_label, new_speaker_name, note
                    ) VALUES (?, ?, ?, ?, ?, 'revert', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(restored_rows[0]["id"]) if restored_rows else int(ev["subtitle_id"]),
                        bvid_s,
                        page_i,
                        float(ev["start_sec"]),
                        float(ev["end_sec"]),
                        str(ev["new_content"]),
                        str(ev["old_content"]),
                        str(ev["new_speaker_label"] or "unknown"),
                        str(ev["new_speaker_name"] or ""),
                        str(ev["old_speaker_label"] or "unknown"),
                        str(ev["old_speaker_name"] or ""),
                        f"回滚校对记录 #{edit_id}",
                    ),
                )
                conn.execute(
                    """
                    UPDATE videos
                       SET line_count = (SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?),
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (bvid_s, page_i, bvid_s, page_i),
                )
                return {
                    "status": "ok",
                    "reverted_edit_id": int(edit_id),
                    "new_edit_id": int(new_cur.lastrowid),
                    "restored_count": len(restored_rows),
                    "subtitle": restored_rows[0] if restored_rows else None,
                    "subtitles": restored_rows,
                }

            sid = int(ev["subtitle_id"])
            cur_sub = conn.execute(
                """
                SELECT id, up_name, bvid, page, start_sec, end_sec,
                       content, speaker_label, speaker_name,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE id = ?
                """,
                (sid,),
            ).fetchone()
            if not cur_sub:
                raise KeyError(f"对应字幕已不存在: subtitle_id={sid}")
            target_content = str(cur_sub["content"])
            target_content_locked = int(cur_sub["content_locked"] or 0)
            target_label = str(cur_sub["speaker_label"] or "unknown")
            target_name = str(cur_sub["speaker_name"] or "")
            target_speaker_locked = int(cur_sub["speaker_locked"] or 0)

            revert_text = ev_type in ("text", "both") or (ev_type == "revert" and ev["old_content"] != ev["new_content"])
            revert_speaker = ev_type in ("speaker", "both") or (
                ev_type == "revert"
                and (ev["old_speaker_label"] != ev["new_speaker_label"] or ev["old_speaker_name"] != ev["new_speaker_name"])
            )

            if revert_text:
                target_content = str(ev["old_content"])
                target_content_locked = 0
            if revert_speaker:
                target_label = str(ev["old_speaker_label"] or "unknown")
                target_name = str(ev["old_speaker_name"] or "")
                target_speaker_locked = 0

            try:
                if revert_text:
                    conn.execute(
                        """
                        UPDATE subtitles
                           SET content = ?,
                               content_fts = ?,
                               speaker_label = ?,
                               speaker_name = ?,
                               content_locked = ?,
                               speaker_locked = ?
                         WHERE id = ?
                        """,
                        (
                            target_content,
                            tokenize_for_fts(target_content),
                            target_label,
                            target_name,
                            target_content_locked,
                            target_speaker_locked,
                            sid,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE subtitles
                           SET speaker_label = ?,
                               speaker_name = ?,
                               speaker_locked = ?
                         WHERE id = ?
                        """,
                        (target_label, target_name, target_speaker_locked, sid),
                    )
            except sqlite3.IntegrityError as exc:
                raise ValueError("回滚后的字幕与同时间点另一条字幕冲突，无法自动回滚") from exc

            new_cur = conn.execute(
                """
                INSERT INTO subtitle_edits (
                    subtitle_id, bvid, page, start_sec, end_sec, edit_type,
                    old_content, new_content,
                    old_speaker_label, old_speaker_name,
                    new_speaker_label, new_speaker_name, note
                ) VALUES (?, ?, ?, ?, ?, 'revert', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    str(cur_sub["bvid"]),
                    int(cur_sub["page"]),
                    float(cur_sub["start_sec"]),
                    float(cur_sub["end_sec"]),
                    str(cur_sub["content"]),
                    target_content,
                    str(cur_sub["speaker_label"] or "unknown"),
                    str(cur_sub["speaker_name"] or ""),
                    target_label,
                    target_name,
                    f"回滚校对记录 #{edit_id}",
                ),
            )
            conn.execute(
                """
                UPDATE videos
                   SET updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                 WHERE bvid = ? AND page = ?
                """,
                (str(cur_sub["bvid"]), int(cur_sub["page"])),
            )

            updated = conn.execute(
                """
                SELECT id, up_name, bvid, page, pub_date, start_sec, end_sec,
                       content, speaker_label, speaker_name, speaker_sim,
                       content_locked, speaker_locked
                  FROM subtitles
                 WHERE id = ?
                """,
                (sid,),
            ).fetchone()
            return {
                "status": "ok",
                "reverted_edit_id": int(edit_id),
                "new_edit_id": int(new_cur.lastrowid),
                "subtitle": dict(updated),
            }

    def list_review_candidates(
        self,
        *,
        mode: str = "uncertain",
        up_name: Optional[str] = None,
        bvid: Optional[str] = None,
        page: Optional[int] = None,
        sim_min: float = 0.40,
        sim_max: float = 0.56,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        include_locked: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """查询集中校对队列：支持声纹置信度灰色边界、含混音、高分无关音轨、按场次时间轴、已校对记录."""
        clauses: List[str] = ["s.is_visible = 1"]
        params: List[Any] = []
        eff_mode = (mode or "uncertain").strip().lower()

        if up_name:
            clauses.append("s.up_name = ?")
            params.append(up_name.strip())
        if bvid:
            clauses.append("s.bvid = ?")
            params.append(bvid.strip())
        if page is not None:
            clauses.append("s.page = ?")
            params.append(int(page))
        if start_sec is not None:
            clauses.append("s.end_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            clauses.append("s.start_sec <= ?")
            params.append(float(end_sec))

        if eff_mode == "uncertain":
            clauses.append(
                "(s.speaker_label = 'mixed' OR (s.speaker_sim IS NOT NULL AND s.speaker_sim >= ? AND s.speaker_sim <= ?))"
            )
            params.extend([float(sim_min), float(sim_max)])
            if not include_locked:
                clauses.append("s.speaker_locked = 0")
            order_sql = "ORDER BY ABS(COALESCE(s.speaker_sim, 0.50) - 0.50) ASC, s.pub_date DESC, s.start_sec ASC"
        elif eff_mode == "mixed":
            clauses.append("s.speaker_label = 'mixed'")
            if not include_locked:
                clauses.append("s.speaker_locked = 0")
            order_sql = "ORDER BY s.pub_date DESC, s.bvid DESC, s.page ASC, s.start_sec ASC"
        elif eff_mode == "external":
            clauses.append("s.speaker_label = 'external'")
            if not include_locked:
                clauses.append("s.speaker_locked = 0")
            order_sql = "ORDER BY COALESCE(s.speaker_sim, -1.0) DESC, s.pub_date DESC, s.start_sec ASC"
        elif eff_mode == "locked":
            clauses.append("(s.speaker_locked = 1 OR s.content_locked = 1)")
            order_sql = "ORDER BY s.pub_date DESC, s.bvid DESC, s.page ASC, s.start_sec ASC"
        elif eff_mode == "timeline":
            if not bvid:
                raise ValueError("按时间轴顺序校对模式必须指定 BV 号")
            order_sql = "ORDER BY s.page ASC, s.start_sec ASC, s.id ASC"
        else:
            raise ValueError(f"不支持的审校模式: {mode!r}")

        where_sql = f"WHERE {' AND '.join(clauses)}"
        lim = max(1, min(200, int(limit)))
        off = max(0, int(offset))

        with self.session() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM subtitles s {where_sql}", params).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT s.id, s.up_name, s.bvid, s.page, s.pub_date,
                       s.start_sec, s.end_sec, s.content, s.source,
                       s.speaker_label, s.speaker_name, s.speaker_sim,
                       s.content_locked, s.speaker_locked,
                       COALESCE(v.title, '') AS title,
                       COALESCE(v.part_title, '') AS part_title
                  FROM subtitles s
                  LEFT JOIN videos v ON v.bvid = s.bvid AND v.page = s.page
                {where_sql}
                {order_sql}
                 LIMIT ? OFFSET ?
                """,
                [*params, lim, off],
            ).fetchall()

        return {
            "mode": eff_mode,
            "total": total,
            "limit": lim,
            "offset": off,
            "items": [dict(r) for r in rows],
        }

    def rebuild_fts(self) -> None:
        """如手动修改过字幕或迁移导入数据，可一键重建 FTS5 索引."""
        with self.session() as conn:
            conn.execute("INSERT INTO subtitles_fts(subtitles_fts) VALUES('rebuild');")
