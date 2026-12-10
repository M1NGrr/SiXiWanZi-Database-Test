"""scripts/extract_song_candidates.py 单元测试."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from scripts.extract_song_candidates import (
    AstLogEntry,
    build_bilibili_jump_url,
    extract_from_ast_intervals,
    extract_gaps_for_part,
    format_hms,
    guess_song_title,
    parse_extra_meta_song_intervals,
    parse_song_clean_log,
    run_extraction,
    write_outputs,
)
from scripts.l25_zbackup_lyrics import (
    merge_l25_into_candidates,
    parse_l25_output_lines,
    prepare_l25_shards,
    select_representative_lyrics,
    summarize_z_rows,
)
from scripts.enrich_songs_l1_comments import (
    match_entries_to_candidates,
    parse_comment_timelines,
)
from scripts.l2_song_batcher import (
    merge_and_write_back,
    parse_l2_output_lines,
    prepare_shards,
)
from sixiwanzi_corpus.db import CorpusDB


def test_parse_song_clean_log_and_override(tmp_path: Path) -> None:
    log_file = tmp_path / "song_clean.log"
    log_file.write_text(
        "\n".join(
            [
                "[02:51:36][SONG] [20/3814] [OK] 梨安 BV168kyzUELh P1: 删 204 / 1529 -> 剩 1325 (歌曲 8 段, 锁保护 0, 热词泄露 0 | prep=10.6s, ast=10.2s)",
                "[02:55:56][SONG] [50/3814] [OK] 沐霂 BV1bHy6zxEco P1: 删 0 / 1174 -> 剩 1174 (歌曲 0 段, 锁保护 0, 热词泄露 0 | prep=5.4s, ast=7.6s)",
                "[03:00:00][SONG] [20/3814] [OK] 梨安 BV168kyzUELh P1: 删 210 / 1529 -> 剩 1319 (歌曲 9 段, 锁保护 0, 热词泄露 0 | prep=9.0s, ast=9.0s)",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_song_clean_log(log_file)
    assert len(parsed) == 2
    assert parsed[("BV168kyzUELh", 1)].ast_spans == 9
    assert parsed[("BV168kyzUELh", 1)].deleted_subs == 210
    assert parsed[("BV1bHy6zxEco", 1)].ast_spans == 0


def test_guess_song_title_patterns() -> None:
    assert guess_song_title(["那送给大家这首《落在生命里的光》。"], ["谢谢大家"]) == "落在生命里的光"
    assert guess_song_title(["下一首唱小手拉大手吧"], []) == "小手拉大手"
    assert guess_song_title(["那我们唱一首歌吧"], ["谢谢"]) == ""
    assert guess_song_title(["来一首什么好呢"], []) == ""
    assert guess_song_title(["送给大家这首歌吧"], []) == ""
    assert guess_song_title(["讲完这首歌的情绪之后"], []) == ""


def test_format_and_jump_url() -> None:
    assert format_hms(65.2) == "01:05"
    assert format_hms(3661.0) == "01:01:01"
    assert build_bilibili_jump_url("BV168kyzUELh", 2, 100.0, lead_sec=5) == "https://www.bilibili.com/video/BV168kyzUELh?p=2&t=95"
    assert build_bilibili_jump_url("BV168kyzUELh", 1, 2.0, lead_sec=5) == "https://www.bilibili.com/video/BV168kyzUELh?p=1&t=0"


def test_extract_gaps_for_part_middle_and_edges() -> None:
    subs = [
        (120.0, 125.0, "欢迎来到今天的歌回！"),
        (130.0, 134.0, "那送给大家这首《晴天》。"),
        # 216 秒空洞：134.0 -> 350.0
        (350.0, 354.0, "唱完啦，好久没唱《晴天》了。"),
        (360.0, 365.0, "拜拜大家明天见！"),
    ]
    meta = {
        "bvid": "BV1TEST12345",
        "page": 1,
        "up_name": "梨安",
        "pub_date": "2026-12-01",
        "title": "【直播回放】生日歌回 2026年12月01日",
        "part_title": "0-生日歌回",
        "duration_sec": 500,
    }
    ast_entry = AstLogEntry("BV1TEST12345", 1, deleted_subs=50, orig_subs=60, remaining_subs=10, ast_spans=5)

    cands = extract_gaps_for_part(subs, video_meta=meta, ast_entry=ast_entry, min_gap_sec=60.0, include_edges=False)
    assert len(cands) == 1
    c = cands[0]
    assert c.edge_kind == "middle"
    assert c.start_sec == 134.0
    assert c.end_sec == 350.0
    assert c.duration_sec == 216.0
    assert c.guessed_title == "晴天"
    assert c.tier == "high"
    assert c.bilibili_url.endswith("?p=1&t=129")

    cands_edges = extract_gaps_for_part(subs, video_meta=meta, ast_entry=ast_entry, min_gap_sec=60.0, include_edges=True)
    assert [x.edge_kind for x in cands_edges] == ["opening", "middle", "ending"]


def test_run_extraction_end_to_end_and_outputs(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    db = CorpusDB(db_path)
    db.init_db()

    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO videos (bvid, page, up_name, title, part_title, pub_date, pub_ts, duration_sec, subtitle_status, line_count, is_visible)
            VALUES
              ('BV1SONG00001', 1, '梨安', '【直播回放】生日歌回', '0-生日歌回', '2026-12-03', 1796256000, 1000, 'ok', 2, 1),
              ('BV1ZERO00002', 1, '沐霂', '【直播回放】日常杂谈', '0-日常杂谈', '2026-12-02', 1796169600, 1000, 'ok', 2, 1)
            """
        )
        conn.execute(
            """
            INSERT INTO subtitles (up_name, bvid, page, pub_date, start_sec, end_sec, content, content_fts, is_visible)
            VALUES
              ('梨安', 'BV1SONG00001', 1, '2026-12-03', 100.0, 105.0, '下面带来《小手拉大手》', '下 面 带 来 小 手 拉 大 手', 1),
              ('梨安', 'BV1SONG00001', 1, '2026-12-03', 320.0, 325.0, '送给大家！', '送 给 大 家', 1),
              ('沐霂', 'BV1ZERO00002', 1, '2026-12-02', 100.0, 105.0, '我去倒杯水', '我 去 倒 杯 水', 1),
              ('沐霂', 'BV1ZERO00002', 1, '2026-12-02', 320.0, 325.0, '回来啦', '回 来 啦', 1)
            """
        )

    log_file = tmp_path / "song_clean.log"
    log_file.write_text(
        "\n".join(
            [
                "[02:00:00][SONG] [1/2] [OK] 梨安 BV1SONG00001 P1: 删 40 / 42 -> 剩 2 (歌曲 4 段, 锁保护 0, 热词泄露 0)",
                "[02:00:05][SONG] [2/2] [OK] 沐霂 BV1ZERO00002 P1: 删 0 / 2 -> 剩 2 (歌曲 0 段, 锁保护 0, 热词泄露 0)",
            ]
        ),
        encoding="utf-8",
    )

    cands, summary = run_extraction(
        db_path=db_path,
        song_log_path=log_file,
        min_gap_sec=60.0,
    )
    assert summary["skipped_zero_ast_parts"] == 1
    assert len(cands) == 1
    assert cands[0].bvid == "BV1SONG00001"
    assert cands[0].guessed_title == "小手拉大手"
    assert cands[0].tier == "high"

    out_prefix = tmp_path / "out" / "candidates"
    json_path, csv_path = write_outputs(cands, summary, out_prefix)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["summary"]["total_candidates"] == 1
    assert data["candidates"][0]["guessed_title"] == "小手拉大手"

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 1
    assert rows[0]["guessed_title"] == "小手拉大手"
    assert rows[0]["bilibili_url"].endswith("?p=1&t=100")


def test_l1_parse_comment_timelines_and_match() -> None:
    msgs = [
        "\n".join(
            [
                "16:36 胆小鬼",
                "27:10 星晴",
                "112:25 大眠",
                "",
                "2",
                "22:34 日不落",
                "54:20 下等马 返场",
            ]
        ),
        "03:14 美女出现[又一小日常_两眼闪光]\n18:16 笑死",
    ]
    entries = parse_comment_timelines(msgs)
    assert len(entries) == 7
    assert any(e.page == 1 and e.sec == 112 * 60 + 25 and e.clean_title == "大眠" for e in entries)
    assert any(e.page == 2 and e.sec == 22 * 60 + 34 and e.clean_title == "日不落" for e in entries)

    candidates = [
        {"bvid": "BV1TEST", "page": 1, "start_sec": 16 * 60 + 40, "end_sec": 20 * 60, "is_song_session": True},
        {"bvid": "BV1TEST", "page": 1, "start_sec": 27 * 60 + 15, "end_sec": 31 * 60, "is_song_session": True},
        {"bvid": "BV1TEST", "page": 2, "start_sec": 22 * 60 + 40, "end_sec": 26 * 60, "is_song_session": True},
        {"bvid": "BV1TEST", "page": 1, "start_sec": 3 * 60 + 15, "end_sec": 5 * 60, "is_song_session": False},
    ]
    matches = match_entries_to_candidates(candidates, {"BV1TEST": entries})
    assert matches[0]["l1_confirmed"] is True and matches[0]["l1_title"] == "胆小鬼"
    assert matches[1]["l1_confirmed"] is True and matches[1]["l1_title"] == "星晴"
    assert matches[2]["l1_confirmed"] is True and matches[2]["l1_title"] == "日不落"
    # “美女出现”为杂谈词，绝不能作为 L1 确认歌名
    assert matches[3]["l1_confirmed"] is False and matches[3]["l1_title"] == ""


def test_l2_prepare_parse_and_merge_writeback(tmp_path: Path) -> None:
    cand_json = tmp_path / "song_candidates.json"
    l1_json = tmp_path / "l1_enriched.json"
    shard_dir = tmp_path / "shards"
    sess_prefix = tmp_path / "song_sessions_candidates"

    cands = [
        {
            "tier": "high", "score": 12, "up_name": "又一", "pub_date": "2025-09-10",
            "bvid": "BV1A", "page": 1, "video_title": "【直播回放】唱歌时间到 2025年09月10日20点场",
            "part_title": "0-唱歌", "start_sec": 1000.0, "end_sec": 1200.0, "duration_sec": 200.0,
            "start_hms": "16:40", "end_hms": "20:00", "edge_kind": "middle",
            "guessed_title": "", "before_text": "唱一下", "after_text": "好听",
            "before_lines": ["唱一下"], "after_lines": ["好听"],
            "bilibili_url": "https://www.bilibili.com/video/BV1A?p=1&t=995",
            "is_song_session": True, "ast_spans": 8, "ast_deleted_subs": 80, "signals": ["歌回标题"],
        },
        {
            "tier": "high", "score": 10, "up_name": "梨安", "pub_date": "2026-12-04",
            "bvid": "BV1B", "page": 3, "video_title": "【直播回放】生日歌回",
            "part_title": "2-生日歌回", "start_sec": 4772.0, "end_sec": 5032.0, "duration_sec": 260.0,
            "start_hms": "01:19:32", "end_hms": "01:23:52", "edge_kind": "middle",
            "guessed_title": "科普了", "before_text": "送给大家一首开普勒", "after_text": "送给大家科普了",
            "before_lines": ["送给大家一首开普勒"], "after_lines": ["送给大家科普了"],
            "bilibili_url": "https://www.bilibili.com/video/BV1B?p=3&t=4767",
            "is_song_session": True, "ast_spans": 11, "ast_deleted_subs": 200, "signals": ["歌回标题"],
        },
        {
            "tier": "medium", "score": 5, "up_name": "沐霂", "pub_date": "2026-11-01",
            "bvid": "BV1C", "page": 1, "video_title": "【直播回放】杂谈",
            "part_title": "0-杂谈", "start_sec": 600.0, "end_sec": 720.0, "duration_sec": 120.0,
            "start_hms": "10:00", "end_hms": "12:00", "edge_kind": "middle",
            "guessed_title": "拿个外卖", "before_text": "我去拿个外卖马上回来", "after_text": "回来了好饿",
            "before_lines": ["我去拿个外卖马上回来"], "after_lines": ["回来了好饿"],
            "bilibili_url": "https://www.bilibili.com/video/BV1C?p=1&t=595",
            "is_song_session": False, "ast_spans": 1, "ast_deleted_subs": 5, "signals": ["常见曲长"],
        },
    ]
    cand_json.write_text(json.dumps({"summary": {}, "candidates": cands}, ensure_ascii=False), encoding="utf-8")
    l1_json.write_text(
        json.dumps(
            {"matches": {"0": {"l1_confirmed": True, "l1_title": "胆小鬼", "comment_cue": "996s 胆小鬼"}}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    manifest = prepare_shards(candidates_path=cand_json, l1_path=l1_json, shard_dir=shard_dir, chunk_size=10)
    assert manifest["skipped_l1_confirmed"] == 1
    assert manifest["todo_count"] == 2
    assert manifest["shard_count"] == 1

    # 模拟子 Agent 输出紧凑 TSV
    out_text = """
ID|IS_SONG|TITLE|ARTIST|NOTE|CONF
1|1|开普勒|孙燕姿||H
2|0||||U
"""
    parsed, bad = parse_l2_output_lines(out_text)
    assert not bad
    assert parsed[1]["llm_title"] == "开普勒"
    assert parsed[2]["llm_is_song"] == "0"
    (shard_dir / "out_01.tsv").write_text(out_text, encoding="utf-8")

    summary = merge_and_write_back(
        candidates_path=cand_json, l1_path=l1_json, shard_dir=shard_dir, sessions_prefix=sess_prefix
    )
    assert summary["missing_l2_count"] == 0
    assert summary["pred_titled_total"] == 2
    assert summary["pred_by_source"]["l1_comment"] == 1
    assert summary["pred_by_source"]["l2_llm"] == 1
    assert summary["pred_by_source"]["none"] == 1

    with cand_json.with_suffix(".csv").open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert [r["pred_title"] for r in rows] == ["胆小鬼", "开普勒", ""]
    assert [r["pred_artist"] for r in rows] == ["", "孙燕姿", ""]
    assert rows[2]["llm_is_song"] == "0"


def test_dual_track_extra_meta_song_intervals(tmp_path: Path) -> None:
    assert parse_extra_meta_song_intervals("{}") is None
    assert parse_extra_meta_song_intervals('{"song_intervals": []}') == []
    assert len(parse_extra_meta_song_intervals('{"song_intervals": [{"start_sec": 10, "end_sec": 90, "kind": "song"}]}') or []) == 1

    db_path = tmp_path / "dual.db"
    db = CorpusDB(db_path)
    db.init_db()
    with db.session() as conn:
        # 1) 新增量且含精确 song_intervals（1 首 song + 1 段 instrumental）
        meta_song = json.dumps(
            {
                "aid": 1,
                "song_intervals": [
                    {"start_sec": 100.0, "end_sec": 310.0, "kind": "song", "avg_singing": 0.25},
                    {"start_sec": 400.0, "end_sec": 520.0, "kind": "instrumental", "avg_singing": 0.01},
                ],
            }
        )
        # 2) 新增量确认 0 首歌曲（[] 应直接跳过，即使有字幕长空洞也不误报）
        meta_empty = json.dumps({"aid": 2, "song_intervals": []})
        conn.execute(
            """
            INSERT INTO videos (bvid, page, up_name, title, part_title, pub_date, pub_ts, duration_sec, subtitle_status, line_count, is_visible, extra_meta)
            VALUES
              ('BV1NEWSONG1', 1, '沐霂', '【直播回放】深夜唱歌', '0-深夜唱歌', '2026-12-10', 1796860800, 800, 'ok', 2, 1, ?),
              ('BV1NEWZERO2', 1, '又一', '【直播回放】杂谈挂机', '0-杂谈挂机', '2026-12-10', 1796860700, 800, 'ok', 2, 1, ?)
            """,
            (meta_song, meta_empty),
        )
        conn.execute(
            """
            INSERT INTO subtitles (up_name, bvid, page, pub_date, start_sec, end_sec, content, content_fts, is_visible)
            VALUES
              ('沐霂', 'BV1NEWSONG1', 1, '2026-12-10', 80.0, 92.0, '下面带来一首《七里香》', '下 面 带 来 一 首 七 里 香', 1),
              ('沐霂', 'BV1NEWSONG1', 1, '2026-12-10', 315.0, 320.0, '唱完啦！', '唱 完 啦', 1),
              ('又一', 'BV1NEWZERO2', 1, '2026-12-10', 50.0, 55.0, '我去倒水', '我 去 倒 水', 1),
              ('又一', 'BV1NEWZERO2', 1, '2026-12-10', 300.0, 305.0, '回来了', '回 来 了', 1)
            """
        )

    cands, summary = run_extraction(db_path=db_path, song_log_path=None, min_gap_sec=60.0)
    assert summary["ast_meta_parts"] == 1
    assert summary["ast_meta_empty_skipped_parts"] == 1
    assert len(cands) == 1
    assert cands[0].bvid == "BV1NEWSONG1"
    assert cands[0].detect_source == "ast_extra_meta"
    assert cands[0].ast_kind == "song"
    assert cands[0].guessed_title == "七里香"
    assert cands[0].bilibili_url.endswith("?p=1&t=92")

    # 开启 include_instrumental 应同时带出 instrumental 段
    cands_all, _ = run_extraction(
        db_path=db_path, song_log_path=None, min_gap_sec=60.0, include_instrumental=True
    )
    assert len(cands_all) == 2


def test_l25_zbackup_lyrics_summary_and_merge(tmp_path: Path) -> None:
    info = summarize_z_rows(
        [
            ("嗯", "host", 0.6),
            ("四禧丸子 上舰 舰长 提督 虚拟区 SC 电池 弹幕 虚环", "external", 0.1),
            ("每个动作每个表情到最后一定会依然爱你", "host", 0.72),
            ("依然无法忘记我依然爱你", "host", 0.68),
            ("谁在窗外看着流星", "external", 0.2),
        ]
    )
    assert info["line_count"] == 4
    assert info["host_cnt"] == 3
    assert info["host_ratio"] == 0.75
    assert "依然爱你" in info["lyrics_snippet"]
    assert "虚环" not in info["lyrics_snippet"]

    cand_json = tmp_path / "song_candidates.json"
    cache_json = tmp_path / "l25_cache.json"
    shard_dir = tmp_path / "l25_shards"
    sess_prefix = tmp_path / "song_sessions_candidates"

    cands = [
        {
            "tier": "high", "score": 9, "up_name": "沐霂", "pub_date": "2026-12-05",
            "bvid": "BV1Z1", "page": 1, "video_title": "【直播回放】小唱一会",
            "part_title": "0-小唱", "start_sec": 100.0, "end_sec": 320.0, "duration_sec": 220.0,
            "start_hms": "01:40", "end_hms": "05:20", "edge_kind": "middle",
            "guessed_title": "", "before_text": "好来", "after_text": "好听",
            "before_lines": ["好来"], "after_lines": ["好听"],
            "bilibili_url": "https://www.bilibili.com/video/BV1Z1?p=1&t=95",
            "is_song_session": True, "ast_spans": 5, "ast_deleted_subs": 60, "signals": ["歌回标题"],
            "pred_title": "", "pred_artist": "", "pred_note": "", "pred_confidence": "U",
            "pred_source": "none", "llm_is_song": "1", "l1_title": "", "comment_cue": "",
        },
        {
            "tier": "medium", "score": 5, "up_name": "沐霂", "pub_date": "2026-12-05",
            "bvid": "BV1Z1", "page": 1, "video_title": "【直播回放】看番",
            "part_title": "0-看番", "start_sec": 500.0, "end_sec": 620.0, "duration_sec": 120.0,
            "start_hms": "08:20", "end_hms": "10:20", "edge_kind": "middle",
            "guessed_title": "", "before_text": "看个OP", "after_text": "太燃了",
            "before_lines": ["看个OP"], "after_lines": ["太燃了"],
            "bilibili_url": "https://www.bilibili.com/video/BV1Z1?p=1&t=495",
            "is_song_session": False, "ast_spans": 2, "ast_deleted_subs": 20, "signals": ["标准曲长"],
            "pred_title": "", "pred_artist": "", "pred_note": "", "pred_confidence": "U",
            "pred_source": "none", "llm_is_song": "1", "l1_title": "", "comment_cue": "",
        },
    ]
    cand_json.write_text(json.dumps({"summary": {}, "candidates": cands}, ensure_ascii=False), encoding="utf-8")
    cache_json.write_text(
        json.dumps(
            {
                "0": info,
                "1": {"line_count": 6, "host_ratio": 0.05, "lyrics_snippet": "いつか失ったエモーション / 我穿越了"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    m = prepare_l25_shards(candidates_path=cand_json, cache_path=cache_json, shard_dir=shard_dir, chunk_size=10)
    assert m["todo_count"] == 2
    assert m["shard_count"] == 1

    out_txt = "ID|MODE|TITLE|ARTIST|NOTE|CONF\n0|S|依然爱你|王力宏||H\n1|P|EXCITE|三浦大知|动画OP|H\n"
    parsed, bad = parse_l25_output_lines(out_txt)
    assert not bad and parsed[0]["perform_type"] == "host_sing" and parsed[1]["perform_type"] == "playback"
    (shard_dir / "out_01.tsv").write_text(out_txt, encoding="utf-8")

    summary = merge_l25_into_candidates(
        candidates_path=cand_json, cache_path=cache_json, shard_dir=shard_dir, sessions_prefix=sess_prefix
    )
    assert summary["l25_newly_titled"] == 2
    assert summary["perform_type_dist"]["host_sing"] == 1
    assert summary["perform_type_dist"]["playback"] == 1

    with cand_json.with_suffix(".csv").open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert rows[0]["pred_title"] == "依然爱你" and rows[0]["perform_type"] == "host_sing" and rows[0]["pred_source"] == "l25_zlyrics"
    assert rows[1]["pred_title"] == "EXCITE" and rows[1]["perform_type"] == "playback"


def test_song_interval_voiceprint_scoring_and_roundtrip(tmp_path: Path) -> None:
    import numpy as np

    from sixiwanzi_corpus.song_filter import serialize_song_intervals
    from sixiwanzi_corpus.voiceprint import (
        _score_prefetched_part,
        sample_song_interval_windows,
        summarize_song_interval_voiceprint,
    )

    # 1. 采样窗测试：240s 歌曲避开首尾 12s，最多 10 个 4s 窗
    wins_long = sample_song_interval_windows(100.0, 340.0, win_sec=4.0, max_windows=10, edge_pad_sec=12.0)
    assert len(wins_long) == 10
    assert wins_long[0][0] >= 112.0 and wins_long[-1][1] <= 328.0
    wins_short = sample_song_interval_windows(10.0, 22.0, win_sec=4.0, max_windows=10, edge_pad_sec=12.0)
    assert len(wins_short) >= 1

    # 2. 汇总测试：合唱与纯播歌区分
    members = ["沐霂", "又一", "恬豆", "梨安"]
    thrs = {"host_thr": 0.45}
    duet_sims = [
        [0.62, 0.20, 0.10, 0.10],
        [0.58, 0.25, 0.10, 0.10],
        [0.20, 0.65, 0.10, 0.10],
        [0.18, 0.60, 0.10, 0.10],
        [0.25, 0.30, 0.10, 0.10],
    ]
    duet_res = summarize_song_interval_voiceprint(duet_sims, members, thrs)
    assert duet_res["sv_windows"] == 5
    assert duet_res["sv_host_ratio"] == 0.8
    assert duet_res["sv_singers"] == ["沐霂", "又一"]

    bgm_sims = [[0.22, 0.18, 0.15, 0.10]] * 6
    bgm_res = summarize_song_interval_voiceprint(bgm_sims, members, thrs)
    assert bgm_res["sv_host_ratio"] == 0.0
    assert bgm_res["sv_singers"] == []

    # 3. 端到端测试：_score_prefetched_part 回填 extra_meta.song_intervals -> serialize 保留 -> extract_song_candidates 读出
    db_path = tmp_path / "sv_song.db"
    db = CorpusDB(db_path)
    db.init_db()
    init_meta = json.dumps(
        {
            "aid": 999,
            "song_intervals": [
                {"start_sec": 100.0, "end_sec": 300.0, "kind": "song", "avg_singing": 0.32, "avg_music": 0.88, "avg_speech": 0.04},
                {"start_sec": 400.0, "end_sec": 490.0, "kind": "instrumental", "avg_singing": 0.01, "avg_music": 0.90, "avg_speech": 0.01},
            ],
        },
        ensure_ascii=False,
    )
    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO videos (bvid, page, up_name, title, part_title, pub_date, pub_ts, duration_sec, subtitle_status, line_count, is_visible, extra_meta)
            VALUES ('BV1SVSONG01', 1, '又一', '【直播回放】深夜歌回', '0-深夜歌回', '2026-12-10', 1796860800, 600, 'ok', 2, 1, ?)
            """,
            (init_meta,),
        )
        conn.execute(
            """
            INSERT INTO subtitles (up_name, bvid, page, pub_date, start_sec, end_sec, content, content_fts, is_visible)
            VALUES
              ('又一', 'BV1SVSONG01', 1, '2026-12-10', 80.0, 90.0, '下面带来《月牙湾》', '下 面 带 来 月 牙 湾', 1),
              ('又一', 'BV1SVSONG01', 1, '2026-12-10', 308.0, 314.0, '唱完啦', '唱 完 啦', 1)
            """
        )
        sub_rows = conn.execute("SELECT id, start_sec, end_sec, content FROM subtitles ORDER BY start_sec").fetchall()

    # 构造伪 ONNX 批量引擎：所有向量都指向“又一”方向 (dim 1 = 1.0)
    vp_mat = np.eye(4, 192, dtype=np.float32)

    class _FakeOnnxEngine:
        def compute_batch_from_fbanks(self, fbanks, *, batch_size=64):
            out = np.zeros((len(fbanks), 192), dtype=np.float32)
            if len(fbanks):
                out[:, 1] = 1.0
            return out

    fake_pack = {
        "whole_fbanks": [np.zeros((150, 80), dtype=np.float32) for _ in sub_rows],
        "whole_meta": [(int(r["id"]), float(r["start_sec"]), float(r["end_sec"])) for r in sub_rows],
        "skip_meta": [],
        "win_fbanks": [],
        "win_owners": [],
        "song_win_fbanks": [np.zeros((150, 80), dtype=np.float32) for _ in range(6)],
        "song_win_owners": [0] * 6,
    }
    res = _score_prefetched_part(
        db,
        "BV1SVSONG01",
        1,
        "又一",
        sub_rows,
        engine_kind="onnx_gpu",
        engine=_FakeOnnxEngine(),
        vp_mat=vp_mat,
        member_names=members,
        thrs={"host_thr": 0.45, "peak_thr": 0.55, "smooth_floor": 0.35, "strong_neighbor": 0.55, "neighbor_gap": 4.0},
        precomputed_pack=fake_pack,
        raw_extra_meta=init_meta,
    )
    assert res["song_intervals_scored"] == 1

    vid = db.get_video("BV1SVSONG01", 1)
    assert vid is not None
    saved_meta = json.loads(vid["extra_meta"])
    assert saved_meta["aid"] == 999
    iv0 = saved_meta["song_intervals"][0]
    assert iv0["sv_windows"] == 6
    assert iv0["sv_host_ratio"] == 1.0
    assert iv0["sv_singers"] == ["又一"]
    # 确认 serialize_song_intervals 重序列化时不会丢弃 sv_* 字段
    reserialized = serialize_song_intervals(saved_meta["song_intervals"])
    assert reserialized[0]["sv_singers"] == ["又一"]
    assert reserialized[0]["sv_host_ratio"] == 1.0

    # 确认 extract_song_candidates 双轨读取能完整带出 sv_* 字段
    cands, _ = run_extraction(db_path=db_path, song_log_path=None, min_gap_sec=60.0)
    assert len(cands) == 1
    assert cands[0].detect_source == "ast_extra_meta"
    assert cands[0].sv_host_ratio == 1.0
    assert cands[0].sv_singers == ["又一"]
    assert any("声纹真唱(又一" in sig for sig in cands[0].signals)



