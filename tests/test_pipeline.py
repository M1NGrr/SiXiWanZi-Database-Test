"""端到端自动化测试：建库、清洗、增量去重、FTS5 中文检索、声纹识别、人工校对与 FastAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from sixiwanzi_corpus.bilibili_client import VideoInfo, VideoPageInfo
from sixiwanzi_corpus.cleaner import clean_bcc_payload, clean_srt_text
from sixiwanzi_corpus.config import load_config
from sixiwanzi_corpus.db import CorpusDB
from sixiwanzi_corpus.ingest import ingest_bvids, ingest_local_file, seed_demo_data
from sixiwanzi_corpus.normalizer import (
    apply_domain_corrections,
    build_fuzzy_fts_query,
    run_corpus_normalization,
)
from sixiwanzi_corpus.search import SearchQuery, SearchService
from sixiwanzi_corpus.wbi import extract_wbi_keys, sign_wbi_params


def test_wbi_signing_deterministic() -> None:
    nav = {
        "wbi_img": {
            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
        }
    }
    img_key, sub_key = extract_wbi_keys(nav)
    assert img_key == "7cd084941338484aae1ad9425b84077c"
    assert sub_key == "4932caff0ff746eab6f01bf08b70ac45"
    signed = sign_wbi_params(
        {"bvid": "BV1xx411c7mD", "cid": 123456, "note": "a!b'c(d)e*"},
        img_key,
        sub_key,
        timestamp=1700000000,
    )
    assert signed["wts"] == "1700000000"
    assert signed["note"] == "abcde"
    assert len(signed["w_rid"]) == 32


def test_cleaner_bcc_and_srt() -> None:
    raw_bcc = {
        "body": [
            {"from": 10.126, "to": 12.5, "content": "  沐霂\u200b今天  唱什么 &amp; 聊天  "},
            {"from": 10.13, "to": 12.5, "content": "沐霂今天 唱什么 & 聊天"},  # 完全重复去重
            {"from": 13.0, "to": 14.0, "content": "[音乐]"},
            {"from": 15.0, "to": 14.0, "content": "..."},  # 纯标点噪声
            {"from": -2.0, "to": -1.0, "content": "负时间校正"},
        ]
    }
    cleaned = clean_bcc_payload(raw_bcc)
    assert len(cleaned) == 2
    assert cleaned[0].start_sec == 0.0
    assert cleaned[0].end_sec == 0.0
    assert cleaned[0].content == "负时间校正"
    assert cleaned[1].start_sec == 10.13
    assert cleaned[1].content == "沐霂今天 唱什么 & 聊天"

    # 校验繁转简归一化
    trad = clean_bcc_payload({"body": [{"from": 1.0, "to": 2.0, "content": "元宵節快樂，看我手語！"}]})
    assert trad[0].content == "元宵节快乐，看我手语！"

    srt = (
        "1\n00:01:02,500 --> 00:01:05,250\n你好，四禧丸子！\n\n"
        "2\n00:01:06,000 --> 00:01:08,000\n（掌声）\n"
    )
    srt_items = clean_srt_text(srt)
    assert len(srt_items) == 1
    assert srt_items[0].start_sec == 62.5
    assert srt_items[0].end_sec == 65.25
    assert srt_items[0].content == "你好，四禧丸子！"


def test_full_pipeline_search_tagging_dedup_and_clips(tmp_path: Path) -> None:
    db_file = tmp_path / "test_corpus.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)

    # 1. 首次写入 demo 数据 + 重复写入验证去重
    first = seed_demo_data(db)
    assert first["videos"] == 4
    assert first["lines_inserted"] >= 20
    assert first["lines_duplicate"] == 0

    second = seed_demo_data(db)
    assert second["lines_inserted"] == 0
    assert second["lines_duplicate"] == first["lines_inserted"]

    # 2. 中文 1字 / 2字 / 长短语 / 英文 / 多关键词 / 过滤 / 分页 / 上下文检索
    svc = SearchService(db)

    # 2字热词 + 跨 UP 命中
    r_heihua = svc.search(SearchQuery(q="黑话"))
    assert r_heihua["pagination"]["total"] == 4

    # 3字中文精确检索 + UP 过滤
    r_xiu = svc.search(SearchQuery(q="羞死了", up_names=["梨安"]))
    assert r_xiu["pagination"]["total"] == 1
    assert r_xiu["items"][0]["bvid"] == "BV1DEMO000004"

    # 1字中文检索
    r_one = svc.search(SearchQuery(q="笑", limit=2, offset=0))
    assert r_one["pagination"]["total"] >= 3
    assert len(r_one["items"]) == 2
    assert r_one["pagination"]["has_more"] is True

    # 英文混排检索
    r_en = svc.search(SearchQuery(q="MUMU", fuzzy=False))
    assert r_en["pagination"]["total"] == 1
    assert r_en["items"][0]["up_name"] == "恬豆"

    # 多词 AND + 日期过滤 + 上下文
    r_multi = svc.search(
        SearchQuery(
            q="卧底 大梨老师",
            date_from="2025-08-01",
            date_to="2025-08-31",
            context_lines=1,
        )
    )
    assert r_multi["pagination"]["total"] == 1
    hit = r_multi["items"][0]
    assert len(hit["context_before"]) == 1
    assert len(hit["context_after"]) == 1

    # 软隐藏 is_visible = 0 默认不可见，include_hidden=True 可见
    db.update_visibility("BV1DEMO000004", 1, 0)
    assert svc.search(SearchQuery(q="羞死了", up_names=["梨安"]))["pagination"]["total"] == 0
    assert (
        svc.search(SearchQuery(q="羞死了", up_names=["梨安"], include_hidden=True))[
            "pagination"
        ]["total"]
        == 1
    )

    # 校验时间窗口上下文读取
    win = svc.get_subtitle_window("BV1DEMO000001", 1)
    assert len(win["items"]) >= 2


def test_local_import_and_mocked_bvid_incremental_ingest(tmp_path: Path) -> None:
    db_file = tmp_path / "ingest.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)

    # 本地 BCC JSON 导入
    bcc_path = tmp_path / "sample_bcc.json"
    bcc_path.write_text(
        json.dumps(
            {
                "body": [
                    {"from": 1.0, "to": 3.5, "content": "欢迎来到测试直播回放"},
                    {"from": 4.0, "to": 6.5, "content": "今天状态很不错"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ins, dup = ingest_local_file(
        db,
        bcc_path,
        up_name="沐霂",
        bvid="BV1LOCAL00001",
        page=1,
        pub_date="2025-02-01",
        title="本地测试回放",
    )
    assert (ins, dup) == (2, 0)

    # 模拟 B 站客户端拉取多 P 视频元信息并登记为待 Qwen3-ASR 转录状态（不再拉取 B 站 ai-zh 字幕）
    class FakeBiliClient:
        def get_video_info(self, bvid: str) -> VideoInfo:
            return VideoInfo(
                bvid=bvid,
                aid=99999,
                title="【直播回放】模拟抓取测试",
                desc="测试简介",
                up_uid=1878154667,
                raw_up_name="沐霂是MUMU呀",
                pub_ts=1739500000,
                pub_date="2025-02-14",
                duration_sec=3600,
                pages=[
                    VideoPageInfo(page=1, cid=111, part_title="P1 上半场", duration_sec=1800),
                    VideoPageInfo(page=2, cid=222, part_title="P2 下半场", duration_sec=1800),
                ],
            )

    fake = FakeBiliClient()
    s1 = ingest_bvids(db, cfg, ["BV1MOCK000001"], client=fake)  # type: ignore[arg-type]
    assert s1.parts_registered == 2
    assert s1.parts_failed == 0
    assert db.get_video("BV1MOCK000001", 1)["subtitle_status"] == "pending"
    assert db.get_video("BV1MOCK000001", 2)["subtitle_status"] == "pending"

    # 再次增量运行：已登记为 pending 的分 P 直接跳过，不重复登记
    s2 = ingest_bvids(db, cfg, ["BV1MOCK000001"], client=fake)  # type: ignore[arg-type]
    assert s2.parts_registered == 0
    assert s2.parts_skipped == 2

    # 当 P1 完成 Qwen3 转录(ok) 且 P2 判定为无有效人声(asr_empty) 后，整部 BV 被秒级预判跳过
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET subtitle_status = 'ok', subtitle_lan = 'asr-qwen3-1.7b' WHERE bvid = 'BV1MOCK000001' AND page = 1"
        )
        conn.execute(
            "UPDATE videos SET subtitle_status = 'asr_empty', subtitle_lan = 'asr-qwen3-1.7b' WHERE bvid = 'BV1MOCK000001' AND page = 2"
        )
    assert db.is_bvid_completed("BV1MOCK000001", allow_no_subtitle=True) is True
    assert db.is_bvid_completed("BV1MOCK000001", allow_no_subtitle=False) is True
    s3 = ingest_bvids(db, cfg, ["BV1MOCK000001"], client=fake)  # type: ignore[arg-type]
    assert s3.parts_skipped == 1
    assert db.get_video("BV1MOCK000001", 2)["subtitle_status"] == "asr_empty"

    assert db.optimize_db()["status"] == "ok"


def test_fastapi_endpoints_public_and_admin_separation(tmp_path: Path) -> None:
    db_file = tmp_path / "api.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)

    # 1. 云端公网只读模式（enable_admin=False）：不暴露任何 admin 接口或调试页
    pub_app = create_app(db_path=db_file, enable_admin=False)
    pub_client = TestClient(pub_app)
    assert pub_client.get("/api/v1/health").status_code == 200
    assert pub_client.get("/api/v1/members").status_code == 200
    assert pub_client.get("/debug").status_code == 404
    assert pub_client.get("/api/v1/admin/auth/status").status_code == 404
    assert pub_client.patch(
        "/api/v1/admin/videos/BV1DEMO000001/visibility",
        json={"page": 1, "is_visible": 0},
    ).status_code == 404

    st = pub_client.get("/api/v1/stats").json()
    assert "db_path" not in st  # 公网统计不暴露服务器本地磁盘路径
    assert st["video_parts_total"] == 4
    assert st["subtitles_total"] >= 20
    assert st["latest_video"] is not None
    assert st["latest_video"]["bvid"].startswith("BV1")
    assert st["latest_video"]["video_url"].startswith("https://www.bilibili.com/video/")
    assert isinstance(st["announcements"], list)
    ann_res = pub_client.get("/api/v1/announcements")
    assert ann_res.status_code == 200
    assert any("四禧丸子" in item["content"] for item in ann_res.json()["items"])

    sr = pub_client.get("/api/v1/search", params={"q": "黑话", "up_name": "沐霂,梨安"}).json()
    assert sr["pagination"]["total"] == 2
    # 校验规范化的 B 站空降 URL（带尾部斜杠、单 P 不带冗余 p=1）
    first_item = sr["items"][0]
    assert first_item["jump_url"].startswith(f"https://www.bilibili.com/video/{first_item['bvid']}/?t=")
    assert first_item["video_url"] == f"https://www.bilibili.com/video/{first_item['bvid']}/"

    # 2. 本地运维模式（enable_admin=True）：允许调用 /api/v1/admin/* 与 /debug
    loc_app = create_app(db_path=db_file, enable_admin=True)
    loc_client = TestClient(loc_app)
    assert loc_client.get("/debug").status_code == 200

    patch = loc_client.patch(
        "/api/v1/admin/videos/BV1DEMO000001/visibility",
        json={"page": 1, "is_visible": 0},
    )
    assert patch.status_code == 200

    sr2 = loc_client.get("/api/v1/search", params={"q": "黑话", "up_name": "沐霂"}).json()
    assert sr2["pagination"]["total"] == 0
    loc_client.patch(
        "/api/v1/admin/videos/BV1DEMO000001/visibility",
        json={"page": 1, "is_visible": 1},
    )


def test_domain_normalization_and_fuzzy_search(tmp_path: Path) -> None:
    # 1. Tier 1 & Tier 2 纠错与保护校验
    assert apply_domain_corrections("欢迎思西丸子、沐沐、田豆、黎安、苏苏又、甜豆包、向心离、肥狸、佑神和王幼仪！") == (
        "欢迎四禧丸子、沐霂、恬豆、梨安、酥酥又、恬豆包、向心梨、肥梨、又神和王又一！"
    )
    # 排除 左右神经，替换 右神 -> 又神；保留 甜豆 / 李安 / 沐霖 / 小目标 / 向心力 等日常语境
    assert apply_domain_corrections("左右神经没问题，右神厉害，先定个小目标，吃甜豆，看李安电影，再看李安不迷路直播！") == (
        "左右神经没问题，又神厉害，先定个小目标，吃甜豆，看李安电影，再看梨安不迷路直播！"
    )
    # v1.3 规则与边界保护校验：友神/男友神仙、提度、甜豆宝/甜豆宝宝、苏苏有/酥酥有
    assert apply_domain_corrections("问友神和男友神仙，续费提度，甜豆宝与甜豆宝宝，苏苏有和酥酥有都来了！") == (
        "问又神和男友神仙，续费提督，恬豆包与甜豆宝宝，酥酥又和酥酥又都来了！"
    )

    # 2. 同音模糊查询表达式校验
    expr, expanded = build_fuzzy_fts_query("四禧丸子", fuzzy=True)
    assert '"四 禧 丸 子"' in expr and '"四 喜 丸 子"' in expr
    assert "四禧丸子" in expanded

    # 4. 存量批量修复 + 模糊搜索端到端校验
    db_file = tmp_path / "norm.db"
    db = CorpusDB(db_file)
    db.init_db()
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord

    db.save_video_and_subtitles(
        VideoRecord(bvid="BV1NORM00001", page=1, up_name="沐霂", pub_date="2026-01-01", subtitle_status="ok"),
        [
            SubtitleRow(up_name="沐霂", bvid="BV1NORM00001", page=1, pub_date="2026-01-01", start_sec=1.0, end_sec=3.0, content="沐沐和田豆欢迎苏苏又和小目标"),
            SubtitleRow(up_name="沐霂", bvid="BV1NORM00001", page=1, pub_date="2026-01-01", start_sec=4.0, end_sec=6.0, content="今天聊聊四喜丸子的向心力"),
        ],
    )
    # 模拟历史遗留未清洗入库后执行批量修复
    res = run_corpus_normalization(db, dry_run=False)
    assert res["updated"] == 1

    svc = SearchService(db)
    # 搜 小沐标（模糊模式）能同时搜到保留原文的 小目标！
    r_fuzzy = svc.search(SearchQuery(q="小沐标", fuzzy=True))
    assert r_fuzzy["pagination"]["total"] == 1
    assert "小目标" in r_fuzzy["items"][0]["content"]
    # 搜 四禧丸子（模糊模式）能同时搜到 四喜丸子！
    r_group = svc.search(SearchQuery(q="四禧丸子", fuzzy=True))
    assert r_group["pagination"]["total"] == 1
    # 精确模式不扩展
    r_exact = svc.search(SearchQuery(q="小沐标", fuzzy=False))
    assert r_exact["pagination"]["total"] == 0
    # 搜 恬豆 能搜到被修复后的 田豆 -> 恬豆
    r_td = svc.search(SearchQuery(q="恬豆", fuzzy=False))
    assert r_td["pagination"]["total"] == 1


def test_incremental_delta_sync_and_live_stats(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_db = CorpusDB(tmp_path / "local.db")
    cloud_db = CorpusDB(tmp_path / "cloud.db")
    local_db.init_db()
    cloud_db.init_db()

    # 初始共同数据：旧分 P（2026-11-20）
    v_old = VideoRecord(bvid="BV1SYNC00001", page=1, up_name="沐霂", pub_date="2026-11-20", subtitle_status="ok")
    s_old = [SubtitleRow(up_name="沐霂", bvid="BV1SYNC00001", page=1, pub_date="2026-11-20", start_sec=10.0, end_sec=12.0, content="旧直播小沐标测试")]
    local_db.save_video_and_subtitles(v_old, s_old)
    cloud_db.save_video_and_subtitles(v_old, s_old)

    # 本地新入库 1 场最新直播（2026-11-28），云端尚未同步
    v_new = VideoRecord(bvid="BV1SYNC00002", page=1, up_name="梨安", pub_date="2026-11-28", subtitle_status="ok")
    s_new = [
        SubtitleRow(up_name="梨安", bvid="BV1SYNC00002", page=1, pub_date="2026-11-28", start_sec=5.0, end_sec=8.0, content="向心梨增量同步成功啦"),
        SubtitleRow(up_name="梨安", bvid="BV1SYNC00002", page=1, pub_date="2026-11-28", start_sec=9.0, end_sec=12.0, content="首页时间跨度也会自动更新"),
    ]
    local_db.save_video_and_subtitles(v_new, s_new)

    # 1. 拉取云端清单并仅导出增量补丁
    remote_manifest = build_manifest(cloud_db)
    delta_file = tmp_path / "delta.json.gz"
    exp = export_delta(local_db, remote_manifest, delta_file)
    assert exp["parts_new"] == 1
    assert exp["parts_changed"] == 1
    assert exp["subtitles_exported"] == 2

    # 2. 在云端公网只读接口保持挂载的同时热应用补丁
    pub_app = create_app(db_path=cloud_db.db_path, enable_admin=False)
    client = TestClient(pub_app)
    before_stats = client.get("/api/v1/stats").json()
    assert before_stats["date_max"] == "2026-11-20"
    assert before_stats["subtitles_total"] == 1

    res = apply_delta(cloud_db, delta_file)
    assert res["parts_applied"] == 1
    assert res["subtitles_inserted"] == 2

    # 3. 不重启服务，公网 /api/v1/stats 与 /api/v1/search 立刻生效
    after_stats = client.get("/api/v1/stats").json()
    assert after_stats["date_max"] == "2026-11-28"
    assert after_stats["subtitles_total"] == 3
    assert after_stats["video_parts_ok"] == 2

    sr = client.get("/api/v1/search", params={"q": "增量同步成功"}).json()
    assert sr["pagination"]["total"] == 1
    assert sr["items"][0]["bvid"] == "BV1SYNC00002"

    # 4. 再次导出增量应为 0 变动
    exp2 = export_delta(local_db, build_manifest(cloud_db), delta_file)
    assert exp2["parts_changed"] == 0
    assert exp2["parts_total_changed"] == 0
    assert exp2["parts_remaining"] == 0

    # 5. 分批导出（max_parts=1）防低配云主机超大包 OOM：连续两批应完全收敛
    for idx, bvid in enumerate(("BV1CHUNK0001", "BV1CHUNK0002"), start=1):
        local_db.save_video_and_subtitles(
            VideoRecord(bvid=bvid, page=1, up_name="沐霂", pub_date="2026-11-29", subtitle_status="ok"),
            [
                SubtitleRow(
                    up_name="沐霂",
                    bvid=bvid,
                    page=1,
                    pub_date="2026-11-29",
                    start_sec=1.0,
                    end_sec=3.0,
                    content=f"分批同步测试第{idx}场",
                )
            ],
        )

    chunk1 = export_delta(local_db, build_manifest(cloud_db), delta_file, max_parts=1)
    assert chunk1["parts_changed"] == 1
    assert chunk1["parts_total_changed"] == 2
    assert chunk1["parts_remaining"] == 1
    assert apply_delta(cloud_db, delta_file)["parts_applied"] == 1

    chunk2 = export_delta(local_db, build_manifest(cloud_db), delta_file, max_parts=1)
    assert chunk2["parts_changed"] == 1
    assert chunk2["parts_total_changed"] == 1
    assert chunk2["parts_remaining"] == 0
    assert apply_delta(cloud_db, delta_file)["parts_applied"] == 1

    chunk3 = export_delta(local_db, build_manifest(cloud_db), delta_file, max_parts=1)
    assert chunk3["parts_changed"] == 0
    assert chunk3["parts_remaining"] == 0


def test_voiceprint_classification_host_only_search_migration_and_sync(tmp_path: Path) -> None:
    import sqlite3
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.sync_delta import apply_delta, build_manifest, export_delta
    from sixiwanzi_corpus.voiceprint import (
        DEFAULT_VOICEPRINTS_PATH,
        classify_utterance_scores,
        is_re_watch_title,
        load_voiceprints,
        parse_time_to_sec,
    )

    # 1. 校验内置 4 位成员声纹库与工具函数
    vp_cfg = load_voiceprints(DEFAULT_VOICEPRINTS_PATH)
    assert set(vp_cfg["members"].keys()) == {"又一", "沐霂", "梨安", "恬豆"}
    for member, info in vp_cfg["members"].items():
        assert len(info["embedding"]) == vp_cfg["dim"]
        assert info["clean_p50"] >= 0.65

    assert parse_time_to_sec("0:15:00") == 900.0
    assert parse_time_to_sec("04:30") == 270.0
    assert is_re_watch_title("【直播回放】Re:略略略略 2026年11月25日20点场") is True
    assert is_re_watch_title("【直播回放】一起看迪迦奥特曼！！") is True
    assert is_re_watch_title("【直播回放】做个雪花酥【做完了】") is False

    # 2. 校验四成员三段式分类规则（直判 host + 对应成员名 / 滑窗峰值 mixed / 邻接平滑 host / 边界 external 保持过滤）
    seq = [
        {"id": 1, "start_sec": 10.0, "end_sec": 14.0, "sim_mean": 0.16, "sim_peak": 0.19, "best_member": "又一"},
        {"id": 2, "start_sec": 14.4, "end_sec": 17.8, "sim_mean": 0.49, "sim_peak": 0.546, "best_member": "又一", "peak_member": "又一"},
        {"id": 3, "start_sec": 583.4, "end_sec": 584.5, "sim_mean": 0.58, "sim_peak": 0.58, "best_member": "又一"},
        {"id": 4, "start_sec": 584.5, "end_sec": 586.1, "sim_mean": 0.46, "sim_peak": 0.46, "best_member": "又一", "member_sims": {"又一": 0.46, "沐霂": 0.22}},
        {"id": 5, "start_sec": 586.1, "end_sec": 594.3, "sim_mean": 0.76, "sim_peak": 0.76, "best_member": "梨安"},
        {"id": 6, "start_sec": 739.2, "end_sec": 741.4, "sim_mean": 0.31, "sim_peak": 0.31, "best_member": "沐霂"},
        {"id": 7, "start_sec": 741.5, "end_sec": 744.1, "sim_mean": 0.491, "sim_peak": 0.491, "best_member": "又一"},
    ]
    classify_utterance_scores(seq)
    assert [x["speaker_label"] for x in seq] == [
        "external",
        "mixed",
        "host",
        "host",
        "host",
        "external",
        "external",
    ]
    assert [x["speaker_name"] for x in seq] == [
        "",
        "又一",
        "又一",
        "又一",
        "梨安",
        "",
        "",
    ]
    assert seq[3]["reason"] == "smooth"

    # 3. 校验旧库自动增量列迁移（模拟缺少 speaker_label / speaker_sim / voiceprint_status 的存量库）
    legacy_db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.executescript(
        """
        CREATE TABLE videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            bvid TEXT NOT NULL,
            page INTEGER NOT NULL DEFAULT 1,
            cid INTEGER,
            up_uid INTEGER,
            up_name TEXT NOT NULL,
            raw_up_name TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            part_title TEXT NOT NULL DEFAULT '',
            pub_date TEXT NOT NULL,
            pub_ts INTEGER NOT NULL DEFAULT 0,
            duration_sec INTEGER NOT NULL DEFAULT 0,
            subtitle_lan TEXT NOT NULL DEFAULT '',
            subtitle_status TEXT NOT NULL DEFAULT 'pending',
            line_count INTEGER NOT NULL DEFAULT 0,
            scene_type TEXT NOT NULL DEFAULT 'unknown',
            scene_confidence REAL NOT NULL DEFAULT 0.0,
            scene_reason TEXT NOT NULL DEFAULT '',
            scene_locked INTEGER NOT NULL DEFAULT 0,
            is_visible INTEGER NOT NULL DEFAULT 1,
            extra_meta TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE (bvid, page)
        );
        CREATE TABLE subtitles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            up_name TEXT NOT NULL,
            bvid TEXT NOT NULL,
            page INTEGER NOT NULL DEFAULT 1,
            pub_date TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            content TEXT NOT NULL,
            content_fts TEXT NOT NULL DEFAULT '',
            scene_type TEXT NOT NULL DEFAULT 'unknown',
            is_visible INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL DEFAULT 'bilibili_ai',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE (bvid, page, start_sec, end_sec, content)
        );
        """
    )
    conn.commit()
    conn.close()

    local_db = CorpusDB(legacy_db_path)
    local_db.init_db()  # 应自动补齐 3 个新列

    # 4. 写入 1 场已打分 Re 场次 + 1 场未打分普通场次，验证 host_only 检索与增量同步
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1RETEST0001",
            page=1,
            up_name="又一",
            title="【直播回放】Re:测试综艺",
            pub_date="2026-11-25",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(up_name="又一", bvid="BV1RETEST0001", page=1, pub_date="2026-11-25", start_sec=1.0, end_sec=3.0, content="又一测试台词本人发言"),
            SubtitleRow(up_name="又一", bvid="BV1RETEST0001", page=1, pub_date="2026-11-25", start_sec=4.0, end_sec=7.0, content="又一测试台词半句插嘴"),
            SubtitleRow(up_name="又一", bvid="BV1RETEST0001", page=1, pub_date="2026-11-25", start_sec=8.0, end_sec=11.0, content="又一测试台词综艺原声"),
        ],
    )
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SOLOTEST1",
            page=1,
            up_name="又一",
            title="【直播回放】普通杂谈",
            pub_date="2026-11-24",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(up_name="又一", bvid="BV1SOLOTEST1", page=1, pub_date="2026-11-24", start_sec=1.0, end_sec=3.0, content="又一测试台词未打分单播"),
        ],
    )

    svc = SearchService(local_db)
    win = svc.get_subtitle_window("BV1RETEST0001", 1)
    ids = [x["id"] for x in win["items"]]
    local_db.update_part_voiceprint_scores(
        "BV1RETEST0001",
        1,
        [(ids[0], "host", 0.742, "又一"), (ids[1], "mixed", 0.546, "梨安"), (ids[2], "external", 0.182, "")],
        status="done",
    )

    pub_app = create_app(db_path=legacy_db_path, enable_admin=False)
    client = TestClient(pub_app)

    all_hits = client.get("/api/v1/search", params={"q": "又一测试台词", "host_only": "false"}).json()
    assert all_hits["pagination"]["total"] == 4

    host_hits = client.get("/api/v1/search", params={"q": "又一测试台词", "host_only": "true"}).json()
    # host_only 过滤掉 external，同时保留 host / mixed / 未打分 unknown
    assert host_hits["pagination"]["total"] == 3
    labels = {x["speaker_label"] for x in host_hits["items"]}
    assert labels == {"host", "mixed", "unknown"}

    # speaker_source 精细筛选：host / host_verified / external
    src_verified = client.get(
        "/api/v1/search", params={"q": "又一测试台词", "speaker_source": "host_verified"}
    ).json()
    assert src_verified["pagination"]["total"] == 2
    assert {x["speaker_label"] for x in src_verified["items"]} == {"host", "mixed"}
    assert {x["speaker_name"] for x in src_verified["items"]} == {"又一", "梨安"}

    src_ext = client.get(
        "/api/v1/search", params={"q": "又一测试台词", "speaker_source": "external"}
    ).json()
    assert src_ext["pagination"]["total"] == 1
    assert src_ext["items"][0]["speaker_label"] == "external"

    # 5. 验证 sync_delta 同步 voiceprint_status 与 speaker_label / speaker_sim
    cloud_db = CorpusDB(tmp_path / "cloud_vp.db")
    cloud_db.init_db()
    delta_file = tmp_path / "vp_delta.json.gz"
    exp = export_delta(local_db, build_manifest(cloud_db), delta_file)
    assert exp["parts_new"] == 2
    apply_delta(cloud_db, delta_file)

    cloud_svc = SearchService(cloud_db)
    c_host = cloud_svc.search(SearchQuery(q="又一测试台词", host_only=True))
    assert c_host["pagination"]["total"] == 3
    c_all = cloud_svc.search(SearchQuery(q="又一测试台词", host_only=False))
    ext_items = [x for x in c_all["items"] if x["speaker_label"] == "external"]
    assert len(ext_items) == 1
    assert ext_items[0]["speaker_sim"] == pytest.approx(0.182, abs=1e-4)
    assert ext_items[0]["speaker_name"] == ""
    assert {x["speaker_name"] for x in c_all["items"] if x["speaker_label"] in ("host", "mixed")} == {
        "又一",
        "梨安",
    }
    assert cloud_db.get_video("BV1RETEST0001", 1)["voiceprint_status"] == "done"


def test_manual_correction_locks_batch_review_revert_sync_and_public_isolation(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.normalizer import append_literal_replace_rule, preview_literal_replace_rule
    from sixiwanzi_corpus.sync_delta import apply_delta, build_manifest, export_delta

    db_file = tmp_path / "manual_edit.db"
    db = CorpusDB(db_file)
    db.init_db()

    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1EDIT00001",
            page=1,
            up_name="恬豆",
            title="【直播回放】四人团播测试",
            pub_date="2026-11-26",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="恬豆",
                bvid="BV1EDIT00001",
                page=1,
                pub_date="2026-11-26",
                start_sec=10.0,
                end_sec=13.0,
                content="今天田豆包和大家一起玩游戏",
            ),
            SubtitleRow(
                up_name="恬豆",
                bvid="BV1EDIT00001",
                page=1,
                pub_date="2026-11-26",
                start_sec=14.0,
                end_sec=17.0,
                content="这句其实是梨安在说话",
            ),
            SubtitleRow(
                up_name="恬豆",
                bvid="BV1EDIT00001",
                page=1,
                pub_date="2026-11-26",
                start_sec=18.0,
                end_sec=21.0,
                content="这句也是电影原声台词",
            ),
        ],
    )

    svc = SearchService(db)
    win = svc.get_subtitle_window("BV1EDIT00001", 1)
    s0, s1, s2 = [x["id"] for x in win["items"]]
    db.update_part_voiceprint_scores(
        "BV1EDIT00001",
        1,
        [
            (s0, "host", 0.72, "恬豆"),
            (s1, "mixed", 0.51, "恬豆"),
            (s2, "host", 0.48, "恬豆"),
        ],
        status="done",
    )

    # 1. 公网只读模式：/admin 及所有人工纠错写接口必须严格返回 404
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert pub_client.get("/admin").status_code == 404
    assert pub_client.patch(f"/api/v1/admin/subtitles/{s0}", json={"content": "非法写入"}).status_code == 404
    assert pub_client.post(
        "/api/v1/admin/subtitles/batch-speaker",
        json={"subtitle_ids": [s1], "speaker_label": "external"},
    ).status_code == 404
    assert pub_client.get("/api/v1/admin/review/candidates").status_code == 404
    assert pub_client.get("/api/v1/admin/edits").status_code == 404

    # 2. 本地后台模式：/admin 可访问，单条修正字幕正文与声音来源
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    assert loc_client.get("/admin").status_code == 200

    # 边界校对队列应优先命中最接近 0.50 的 s1 (mixed, 0.51) 与 s2 (0.48)
    rv = loc_client.get("/api/v1/admin/review/candidates", params={"mode": "uncertain"}).json()
    assert rv["total"] == 2
    assert {x["id"] for x in rv["items"]} == {s1, s2}

    # 修改 s0 字幕正文（故意改成一个容易被规则命中的词，校验后续 normalize 不会覆盖人工锁定行）
    r_edit0 = loc_client.patch(
        f"/api/v1/admin/subtitles/{s0}",
        json={"content": "今天田豆包精校保留测试", "note": "人工精校正文"},
    )
    assert r_edit0.status_code == 200
    d_edit0 = r_edit0.json()
    assert d_edit0["changed"] is True
    assert d_edit0["subtitle"]["content_locked"] == 1
    assert d_edit0["subtitle"]["speaker_locked"] == 0

    # FTS5 触发器应已同步，立刻能搜到修订后的新词，且搜不到旧词
    assert loc_client.get("/api/v1/search", params={"q": "精校保留测试", "fuzzy": "false"}).json()["pagination"]["total"] == 1
    assert loc_client.get("/api/v1/search", params={"q": "一起玩游戏", "fuzzy": "false"}).json()["pagination"]["total"] == 0

    # 批量修改 s1 -> 梨安原声，s2 -> external
    r_edit1 = loc_client.patch(
        f"/api/v1/admin/subtitles/{s1}",
        json={"speaker_label": "host", "speaker_name": "梨安", "note": "团播实际是梨安"},
    )
    assert r_edit1.status_code == 200
    assert r_edit1.json()["subtitle"]["speaker_locked"] == 1
    assert r_edit1.json()["subtitle"]["speaker_name"] == "梨安"

    r_batch = loc_client.post(
        "/api/v1/admin/subtitles/batch-speaker",
        json={"subtitle_ids": [s2], "speaker_label": "external", "note": "电影台词"},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["updated"] == 1

    # 3. 自动化保护锁校验：
    # (a) 重跑声纹打分默认不得覆盖 s1 / s2 的人工锁定来源
    db.update_part_voiceprint_scores(
        "BV1EDIT00001",
        1,
        [
            (s0, "host", 0.75, "恬豆"),
            (s1, "external", 0.12, ""),
            (s2, "host", 0.88, "恬豆"),
        ],
        status="done",
    )
    win_after_vp = {x["id"]: x for x in svc.get_subtitle_window("BV1EDIT00001", 1)["items"]}
    assert win_after_vp[s1]["speaker_label"] == "host"
    assert win_after_vp[s1]["speaker_name"] == "梨安"
    assert win_after_vp[s2]["speaker_label"] == "external"

    # (b) 批量词表清洗不得覆盖 s0 的人工锁定正文（田豆包在默认规则里本来会被改成恬豆包）
    run_corpus_normalization(db, dry_run=False)
    win_after_norm = {x["id"]: x for x in svc.get_subtitle_window("BV1EDIT00001", 1)["items"]}
    assert win_after_norm[s0]["content"] == "今天田豆包精校保留测试"

    # 4. 增量同步保留人工锁定状态与修正结果
    cloud_db = CorpusDB(tmp_path / "cloud_edit.db")
    cloud_db.init_db()
    delta_file = tmp_path / "edit_delta.json.gz"
    exp = export_delta(local_db := db, build_manifest(cloud_db), delta_file)
    assert exp["parts_changed"] == 1
    apply_delta(cloud_db, delta_file)
    cloud_win = {x["id"]: x for x in SearchService(cloud_db).get_subtitle_window("BV1EDIT00001", 1)["items"]}
    by_start = {round(x["start_sec"], 1): x for x in cloud_win.values()}
    assert by_start[10.0]["content"] == "今天田豆包精校保留测试"
    assert by_start[10.0]["content_locked"] == 1
    assert by_start[14.0]["speaker_name"] == "梨安"
    assert by_start[14.0]["speaker_locked"] == 1
    assert by_start[18.0]["speaker_label"] == "external"

    # 5. 审计日志查询与一键回滚
    edits = loc_client.get("/api/v1/admin/edits", params={"bvid": "BV1EDIT00001"}).json()
    assert edits["total"] == 3
    edit1_id = r_edit1.json()["edit_id"]
    rev = loc_client.post(f"/api/v1/admin/edits/{edit1_id}/revert")
    assert rev.status_code == 200
    assert rev.json()["subtitle"]["speaker_label"] == "mixed"
    assert rev.json()["subtitle"]["speaker_locked"] == 0

    # 6. 全局规则预览与写入测试（使用临时 rules 文件避免污染仓库配置）
    tmp_rules = tmp_path / "rules.json"
    prev = preview_literal_replace_rule(db, "电影原声", "影视原声")
    assert prev["matched_count"] == 1
    add_res = append_literal_replace_rule("电影原声", "影视原声", rules_path=tmp_rules)
    assert add_res["status"] == "added"
    norm2 = run_corpus_normalization(db, dry_run=False, rules_path=tmp_rules)
    assert norm2["updated"] == 1
    assert SearchService(db).search(SearchQuery(q="影视原声", fuzzy=False))["pagination"]["total"] == 1


def test_numeral_fuzzy_search_v12_rules_ingest_quality_and_multiprototype_sv(tmp_path: Path) -> None:
    import numpy as np
    from sixiwanzi_corpus.normalizer import expand_numeral_variants, load_rules
    from sixiwanzi_corpus.voiceprint import (
        build_member_prototype_matrix,
        classify_utterance_scores,
        reduce_prototype_sims,
    )

    # 1. 校验 v1.2 扩充纠错规则（Tier 1 零歧义 + Tier 2 语境保护）
    load_rules.cache_clear()
    assert apply_domain_corrections("谢谢小木标和大理老师，猫猫臂拿下，给主播上剑和谢谢建长，抽徐环资格！") == (
        "谢谢小沐标和大梨老师，猫猫币拿下，给主播上舰和谢谢舰长，抽虚环资格！"
    )
    # 语境保护不得误伤日常词：称得上剑豪、健康、小目标、甜豆
    assert apply_domain_corrections("称得上剑豪的人先定个小目标吃甜豆") == "称得上剑豪的人先定个小目标吃甜豆"

    # 2. 校验中阿数字双向模糊扩展（且不误伤 四禧丸子 / 又一）
    assert "百分之三十九" in expand_numeral_variants("39%")
    assert "39%" in expand_numeral_variants("百分之三十九")
    assert "十二点" in expand_numeral_variants("12点")
    assert "12点" in expand_numeral_variants("十二点")
    assert "1500" in expand_numeral_variants("一千五百")
    assert "第1名" in expand_numeral_variants("第一名")
    assert expand_numeral_variants("四禧丸子") == ["四禧丸子"]
    assert expand_numeral_variants("又一") == ["又一"]

    # 端到端 FTS5 检索验证：库内存 Qwen3 中文数字，搜阿拉伯数字可直接命中
    db_file = tmp_path / "num_search.db"
    db = CorpusDB(db_file)
    db.init_db()
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord

    db.save_video_and_subtitles(
        VideoRecord(bvid="BV1NUM000001", page=1, up_name="恬豆", pub_date="2026-11-28", subtitle_status="ok"),
        [
            SubtitleRow(up_name="恬豆", bvid="BV1NUM000001", page=1, pub_date="2026-11-28", start_sec=1.0, end_sec=3.0, content="我已经进度百分之三十九了，周五晚上十二点上线"),
            SubtitleRow(up_name="恬豆", bvid="BV1NUM000001", page=1, pub_date="2026-11-28", start_sec=4.0, end_sec=6.0, content="我有一千五百的猫猫币，不是第一名啊"),
        ],
    )
    svc = SearchService(db)
    assert svc.search(SearchQuery(q="39%", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="12点", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="1500", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="第1名", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="39%", fuzzy=False))["pagination"]["total"] == 0

    # 3. 校验多原型声纹模板 max 归约与按成员独立阈值
    members_vp = {
        "沐霂": {
            "embedding": [1.0, 0.0, 0.0],
            "sub_embeddings": [{"tag": "excited", "embedding": [0.0, 1.0, 0.0]}],
        },
        "梨安": {
            "embedding": [0.0, 0.0, 1.0],
        },
    }
    names, mat, owners = build_member_prototype_matrix(members_vp)
    assert names == ["沐霂", "梨安"]
    assert mat.shape == (3, 3)
    assert owners == [0, 0, 1]
    # 测试一条靠近沐霂 excited 子原型的向量 [0, 1, 0]
    probe = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    reduced = reduce_prototype_sims(probe @ mat.T, owners, len(names))
    assert reduced.shape == (2, 2)
    assert reduced[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert reduced[1, 1] == pytest.approx(1.0, abs=1e-5)

    seq = [
        {"id": 1, "start_sec": 1.0, "end_sec": 3.0, "sim_mean": 0.48, "sim_peak": 0.48, "best_member": "沐霂"},
        {"id": 2, "start_sec": 4.0, "end_sec": 6.0, "sim_mean": 0.48, "sim_peak": 0.48, "best_member": "梨安"},
    ]
    classify_utterance_scores(
        seq,
        host_thr=0.50,
        per_member_thresholds={"沐霂": {"host_thr": 0.47}},
    )
    assert seq[0]["speaker_label"] == "host" and seq[0]["speaker_name"] == "沐霂"
    assert seq[1]["speaker_label"] == "external"


def test_qwen_segmenter_five_optimizations() -> None:
    from dataclasses import dataclass
    from sixiwanzi_corpus.qwen_segmenter import (
        align_sentences_to_timestamps,
        split_sentences_clean,
        weighted_text_len,
    )

    @dataclass
    class _Tok:
        text: str
        start_time: float
        end_time: float

    # 1. 中英混合加权宽度：28 字母英文短句不应被 24 汉字上限腰斩
    en_line = "best place you will ever be."
    assert weighted_text_len(en_line) < 15.0
    assert split_sentences_clean(en_line) == [en_line]

    # 2. 长句弱标点均衡切分 + 清理行尾孤立逗号（避免 23+3 残尾巴）
    long_zh = "今天下午我们玩完这局游戏，晚上还要去排练新舞蹈，记得准时来看直播。"
    parts = split_sentences_clean(long_zh, max_chars=24)
    assert len(parts) == 2
    assert all(not p.endswith("，") for p in parts)
    assert abs(len(parts[0]) - len(parts[1])) <= 8

    # 3. ForcedAligner 真实语音停顿（>= 0.80s）提前切句
    pause_text = "前半句刚说完，后半句马上来。"
    pause_toks = [
        _Tok("前", 0.0, 0.2), _Tok("半", 0.2, 0.4), _Tok("句", 0.4, 0.6), _Tok("刚", 0.6, 0.8),
        _Tok("说", 0.8, 1.0), _Tok("完", 1.0, 1.2),
        # 中间停顿 1.1s
        _Tok("后", 2.3, 2.5), _Tok("半", 2.5, 2.7), _Tok("句", 2.7, 2.9), _Tok("马", 2.9, 3.1),
        _Tok("上", 3.1, 3.3), _Tok("来", 3.3, 3.6),
    ]
    res_pause = align_sentences_to_timestamps(
        pause_text, pause_toks, 100.0, 105.0, up_name="沐霂", pub_date="2026-11-29", duration_sec=3600.0
    )
    assert len(res_pause) == 2
    assert res_pause[0][2] == "前半句刚说完" and res_pause[1][2] == "后半句马上来。"
    assert res_pause[0][1] == pytest.approx(101.2, abs=0.05)
    assert res_pause[1][0] == pytest.approx(102.3, abs=0.05)

    # 3.1 无标点短句中间偶发卡顿/停顿（如「我发出…了吗？」）不得拦腰切碎
    hesit_toks = [
        _Tok("我", 0.0, 0.2), _Tok("发", 0.2, 0.4), _Tok("出", 0.4, 0.6),
        _Tok("了", 1.8, 2.0), _Tok("吗", 2.0, 2.2),
    ]
    res_hesit = align_sentences_to_timestamps(
        "我发出了吗？", hesit_toks, 100.0, 103.0, up_name="梨安", pub_date="2026-11-29", duration_sec=3600.0
    )
    assert len(res_hesit) == 1 and res_hesit[0][2] == "我发出了吗？"

    # 4. 异常拉长时间戳去拉伸（模拟「我去！」被 ForcedAligner 首尾钉到 0.0s 与 10.2s）
    stretch_toks = [_Tok("我", 0.0, 9.4), _Tok("去", 9.6, 10.2)]
    res_stretch = align_sentences_to_timestamps(
        "我去！", stretch_toks, 500.0, 511.0, up_name="恬豆", pub_date="2026-11-29", duration_sec=3600.0
    )
    assert len(res_stretch) == 1
    assert res_stretch[0][2] == "我去！"
    assert (res_stretch[0][1] - res_stretch[0][0]) <= 2.0

    # 5. 相邻极短碎句合并（间隔 <= 0.35s 合并，间隔 >= 0.8s 不合并）
    tiny_text = "卧槽！吓死我了！"
    tiny_toks = [
        _Tok("卧", 1.0, 1.15), _Tok("槽", 1.15, 1.3),
        _Tok("吓", 1.45, 1.6), _Tok("死", 1.6, 1.75), _Tok("我", 1.75, 1.9), _Tok("了", 1.9, 2.05),
    ]
    res_tiny = align_sentences_to_timestamps(
        tiny_text, tiny_toks, 200.0, 203.0, up_name="又一", pub_date="2026-11-29", duration_sec=3600.0
    )
    assert len(res_tiny) == 1
    assert res_tiny[0][2] == "卧槽！吓死我了！"
    assert res_tiny[0][0] == pytest.approx(201.0, abs=0.05)
    assert res_tiny[0][1] == pytest.approx(202.05, abs=0.05)


def test_auto_discover_appended_parts_on_same_bvid(tmp_path: Path) -> None:
    """验证同 BV 后续在 B 站追加新分 P 时的自动发现与零开销跳过机制."""
    from sixiwanzi_corpus.bilibili_client import SpaceVideoBrief
    from sixiwanzi_corpus.ingest import ingest_from_up

    db_file = tmp_path / "append_parts.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)

    class DynamicFakeBiliClient:
        def __init__(self) -> None:
            self.pages: List[VideoPageInfo] = [
                VideoPageInfo(page=1, cid=1001, part_title="P1 上半场", duration_sec=1800),
            ]
            self.brief_duration_override: int | None = None
            self.view_calls: int = 0

        def list_series_videos(self, **kwargs: Any) -> List[SpaceVideoBrief]:
            tot = (
                self.brief_duration_override
                if self.brief_duration_override is not None
                else sum(p.duration_sec for p in self.pages)
            )
            return [
                SpaceVideoBrief(
                    bvid="BV1APPEND0001",
                    title="【直播回放】追加分P测试",
                    pub_ts=1764600000,
                    pub_date="2026-12-01",
                    duration_sec=tot,
                    author="沐霂是MUMU呀",
                    mid=1878154667,
                )
            ]

        def get_video_info(self, bvid: str) -> VideoInfo:
            self.view_calls += 1
            return VideoInfo(
                bvid=bvid,
                aid=88888,
                title="【直播回放】追加分P测试",
                desc="测试简介",
                up_uid=1878154667,
                raw_up_name="沐霂是MUMU呀",
                pub_ts=1764600000,
                pub_date="2026-12-01",
                duration_sec=sum(p.duration_sec for p in self.pages),
                pages=list(self.pages),
            )

    fake = DynamicFakeBiliClient()

    # 1. 首次抓取：仅 P1 存在，登记为 pending
    s1 = ingest_from_up(db, cfg, "沐霂", limit=5, client=fake)  # type: ignore[arg-type]
    assert s1.parts_registered == 1
    assert fake.view_calls == 1
    assert db.get_video("BV1APPEND0001", 1)["subtitle_status"] == "pending"

    # 模拟 P1 已完成 Qwen3 转录
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET subtitle_status = 'ok', subtitle_lan = 'asr-qwen3-1.7b', line_count = 120 "
            "WHERE bvid = 'BV1APPEND0001' AND page = 1"
        )

    # 2. 远端未追加分 P（总时长仍为 1800s）：秒跳过，不发 get_video_info 请求
    s2 = ingest_from_up(db, cfg, "沐霂", limit=5, client=fake)  # type: ignore[arg-type]
    assert s2.parts_registered == 0
    assert s2.parts_skipped == 1
    assert fake.view_calls == 1

    # 3. 远端追加 P2（总时长 1800s -> 3600s）：自动检测总时长增长，复检并只登记 P2，P1 保持 ok 不变
    fake.pages.append(VideoPageInfo(page=2, cid=1002, part_title="P2 下半场", duration_sec=1800))
    logs: List[str] = []
    s3 = ingest_from_up(db, cfg, "沐霂", limit=5, client=fake, progress_cb=logs.append)  # type: ignore[arg-type]
    assert s3.parts_registered == 1
    assert s3.parts_skipped == 1
    assert fake.view_calls == 2
    assert any("检测到远端总时长增加" in line for line in logs)
    assert db.get_video("BV1APPEND0001", 1)["subtitle_status"] == "ok"
    assert db.get_video("BV1APPEND0001", 1)["line_count"] == 120
    assert db.get_video("BV1APPEND0001", 2)["subtitle_status"] == "pending"
    assert db.get_video("BV1APPEND0001", 2)["duration_sec"] == 1800

    # 模拟 P2 转录完成
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET subtitle_status = 'ok', subtitle_lan = 'asr-qwen3-1.7b', line_count = 95 "
            "WHERE bvid = 'BV1APPEND0001' AND page = 2"
        )

    # 4. 补齐后再次拉取（总时长 3600s == 本地 3600s）：恢复零请求跳过
    s4 = ingest_from_up(db, cfg, "沐霂", limit=5, client=fake)  # type: ignore[arg-type]
    assert s4.parts_registered == 0
    assert s4.parts_skipped == 1
    assert fake.view_calls == 2

    # 5. 若远端总时长反而变短（例如删剪旧分 P），不得触发死循环重复拉取
    fake.brief_duration_override = 3000
    s5 = ingest_from_up(db, cfg, "沐霂", limit=5, client=fake)  # type: ignore[arg-type]
    assert s5.parts_registered == 0
    assert s5.parts_skipped == 1
    assert fake.view_calls == 2
    fake.brief_duration_override = None

    # 6. 直接通过 ingest_bvids(..., check_new_parts=True) 也能在无列表时长时发现追加的 P3
    fake.pages.append(VideoPageInfo(page=3, cid=1003, part_title="P3 加班场", duration_sec=900))
    s6 = ingest_bvids(db, cfg, ["BV1APPEND0001"], check_new_parts=True, client=fake)  # type: ignore[arg-type]
    assert s6.parts_registered == 1
    assert s6.parts_skipped == 2
    assert fake.view_calls == 3
    assert db.get_video("BV1APPEND0001", 1)["subtitle_status"] == "ok"
    assert db.get_video("BV1APPEND0001", 2)["subtitle_status"] == "ok"
    assert db.get_video("BV1APPEND0001", 3)["subtitle_status"] == "pending"


def test_manual_backfill_community_video_chronological_and_admin_isolation(tmp_path: Path) -> None:
    """验证主动补录民间录播入口：按投稿时间插入时间轴、全流程编排、不冲突现有增量与公网隔离."""
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.manual_backfill import (
        backfill_manual_video,
        extract_bvid,
    )
    from sixiwanzi_corpus.sync_delta import build_manifest, export_delta

    # 1. URL / 裸 BV 解析校验
    assert extract_bvid("BV1COMM000001") == "BV1COMM000001"
    assert extract_bvid("https://www.bilibili.com/video/BV1COMM000001/?p=2&vd_source=abc") == "BV1COMM000001"
    with pytest.raises(ValueError):
        extract_bvid("https://www.bilibili.com/video/not_a_bvid")

    db_file = tmp_path / "manual_backfill.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)
    db.init_db()

    # 先写入一早一晚两场官方录播（2026-11-20 与 2026-11-26）
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFF000001",
            page=1,
            up_uid=1878154667,
            up_name="沐霂",
            title="【直播回放】官方较早场",
            pub_date="2026-11-20",
            pub_ts=1763640000,
            duration_sec=3600,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OFF000001",
                page=1,
                pub_date="2026-11-20",
                start_sec=10.0,
                end_sec=13.0,
                content="补录时间轴检验早场",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFF000002",
            page=1,
            up_uid=1878154667,
            up_name="沐霂",
            title="【直播回放】官方较晚场",
            pub_date="2026-11-26",
            pub_ts=1764158400,
            duration_sec=3600,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OFF000002",
                page=1,
                pub_date="2026-11-26",
                start_sec=10.0,
                end_sec=13.0,
                content="补录时间轴检验晚场",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
        ],
    )

    # 模拟民间录播组上传的一场官方缺失录播（投稿时间 2026-11-23）
    class FakeCommunityBili:
        def get_video_info(self, bvid: str) -> VideoInfo:
            return VideoInfo(
                bvid=bvid,
                aid=77777,
                title="【民间录播】2026.11.23 沐霂未上传场补档",
                desc="粉丝录播补档",
                up_uid=99999999,
                raw_up_name="四禧民间录播组",
                pub_ts=1763899200,
                pub_date="2026-11-23",
                duration_sec=5400,
                pages=[
                    VideoPageInfo(page=1, cid=55501, part_title="全场录播", duration_sec=5400),
                ],
            )

    fake_bili = FakeCommunityBili()

    # 2. 民间投稿未指定归属成员时，应明确报错防止污染成员列表
    with pytest.raises(ValueError, match="归属成员"):
        backfill_manual_video(
            db,
            cfg,
            "https://www.bilibili.com/video/BV1COMM000001/",
            register_only=True,
            client=fake_bili,  # type: ignore[arg-type]
        )

    # 3. 指定成员别名（大沐博士 -> 沐霂）执行完整补录（模拟隔离暂存库 Qwen3 + 声纹回调）
    def fake_qwen(target_db: CorpusDB, bvid: str, pages: Any, force: bool) -> Dict[str, Any]:
        # 中间态仅写入隔离暂存库，主库此时不应存在该 BV
        assert target_db.db_path != db.db_path
        assert db.get_video(bvid, 1) is None
        rec = target_db.get_video(bvid, 1)
        assert rec is not None
        assert rec["up_name"] == "沐霂"
        assert rec["pub_date"] == "2026-11-23"
        target_db.save_video_and_subtitles(
            VideoRecord(
                bvid=bvid,
                page=1,
                cid=55501,
                up_uid=99999999,
                up_name=rec["up_name"],
                raw_up_name=rec["raw_up_name"],
                title=rec["title"],
                part_title=rec["part_title"],
                pub_date=rec["pub_date"],
                pub_ts=int(rec["pub_ts"]),
                duration_sec=5400,
                subtitle_lan="asr-qwen3-1.7b",
                subtitle_status="ok",
                voiceprint_status="none",
                extra_meta=rec["extra_meta"],
            ),
            [
                SubtitleRow(
                    up_name=rec["up_name"],
                    bvid=bvid,
                    page=1,
                    pub_date=rec["pub_date"],
                    start_sec=20.0,
                    end_sec=23.5,
                    content="补录时间轴检验民间中场沐沐来啦",
                    source="qwen3_asr",
                )
            ],
            replace_existing=True,
        )
        return {"ran": True, "returncode": 0}

    def fake_sv(target_db: CorpusDB, bvid: str, pages: Any, force: bool) -> Dict[str, Any]:
        win = SearchService(target_db).get_subtitle_window(bvid, 1)
        sid = win["items"][0]["id"]
        target_db.update_part_voiceprint_scores(bvid, 1, [(sid, "host", 0.78, "沐霂")], status="done")
        return {"ran": True, "parts_scored": 1, "parts_failed": 0}

    res = backfill_manual_video(
        db,
        cfg,
        "https://www.bilibili.com/video/BV1COMM000001/?vd_source=xyz",
        up_name="大沐博士",
        note="官方未上传，民间补档",
        client=fake_bili,  # type: ignore[arg-type]
        qwen_runner=fake_qwen,
        voiceprint_runner=fake_sv,
    )
    assert res["status"] == "ok"
    assert res["bvid"] == "BV1COMM000001"
    assert res["up_name"] == "沐霂"
    assert res["raw_up_name"] == "四禧民间录播组"
    assert res["community_upload"] is True
    assert res["pub_date"] == "2026-11-23"
    assert res["parts"][0]["subtitle_status"] == "ok"
    assert res["parts"][0]["voiceprint_status"] == "done"
    assert res["parts"][0]["ingest_origin"] == "manual_backfill"

    # 4. 校验按投稿时间准确插入时间轴（2026-11-26 -> 2026-11-23 -> 2026-11-20），且词表纠错已将 沐沐 -> 沐霂
    svc = SearchService(db)
    hits_desc = svc.search(SearchQuery(q="补录时间轴检验", up_names=["沐霂"], sort="date_desc"))
    assert [it["bvid"] for it in hits_desc["items"]] == ["BV1OFF000002", "BV1COMM000001", "BV1OFF000001"]
    assert [it["pub_date"] for it in hits_desc["items"]] == ["2026-11-26", "2026-11-23", "2026-11-20"]
    assert "沐霂来啦" in hits_desc["items"][1]["content"]

    # 5. 校验增量热同步可自动感知并打包该民间补录视频
    delta_file = tmp_path / "manual_delta.json.gz"
    cloud_db = CorpusDB(tmp_path / "cloud_manual.db")
    cloud_db.init_db()
    exp = export_delta(db, build_manifest(cloud_db), delta_file)
    assert exp["parts_new"] == 3

    # 6. register_only + 可选日期覆写校验
    res_reg = backfill_manual_video(
        db,
        cfg,
        "BV1COMM000002",
        up_name="沐霂",
        pub_date_override="2025-05-01",
        register_only=True,
        client=fake_bili,  # type: ignore[arg-type]
    )
    assert res_reg["register_only"] is True
    assert res_reg["qwen3"]["ran"] is False
    assert res_reg["pub_date"] == "2025-05-01"
    v2 = db.get_video("BV1COMM000002", 1)
    assert v2["subtitle_status"] == "pending"
    meta2 = json.loads(v2["extra_meta"])
    assert meta2["orig_pub_date"] == "2026-11-23"

    # 7. 公私路由隔离校验：公网只读模式严禁暴露 /api/v1/admin/videos/backfill
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert pub_client.post(
        "/api/v1/admin/videos/backfill", json={"video": "BV1COMM000001", "up_name": "沐霂"}
    ).status_code == 404
    assert pub_client.get("/api/v1/admin/videos/backfill/status").status_code == 404

    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    assert loc_client.get("/api/v1/admin/videos/backfill/status").status_code == 200
    assert loc_client.post(
        "/api/v1/admin/videos/backfill", json={"video": "not-valid-bvid", "up_name": "沐霂"}
    ).status_code == 400
    assert loc_client.post(
        "/api/v1/admin/videos/backfill", json={"video": "BV1COMM000001", "up_name": "不存在成员"}
    ).status_code == 400


def test_incremental_staging_cache_isolation_pause_merge_and_commit_gate(tmp_path: Path) -> None:
    """验证隔离缓存库增量机制：中间态绝不污染主库、严格门禁原子合入、暂停后下次同步自动合并续跑."""
    from sixiwanzi_corpus.bilibili_client import SpaceVideoBrief
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.incremental_staging import (
        commit_completed_from_cache,
        get_cache_queue_stats,
        stage_incremental_from_ups,
    )

    main_db = CorpusDB(tmp_path / "main.db")
    cache_db = CorpusDB(tmp_path / "cache.db")
    cfg = load_config(db_path=main_db.db_path)
    main_db.init_db()
    cache_db.init_db()

    # 主库已有 1 场旧回放（BV1OLD000001 P1 ok, 1800s）
    main_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OLD000001",
            page=1,
            cid=101,
            up_uid=1878154667,
            up_name="沐霂",
            title="【直播回放】旧场次",
            pub_date="2026-11-28",
            pub_ts=1764330000,
            duration_sec=1800,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OLD000001",
                page=1,
                pub_date="2026-11-28",
                start_sec=5.0,
                end_sec=8.0,
                content="主库原有稳定字幕",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
        ],
    )

    class FakeStageBili:
        def __init__(self) -> None:
            # BV1OLD000001 追加了 P2 (1200s)；BV1NEW000001 有 P1 (1500s) + P2 (10s 碎片) + P3 (1600s)
            self.videos: Dict[str, List[VideoPageInfo]] = {
                "BV1OLD000001": [
                    VideoPageInfo(page=1, cid=101, part_title="P1", duration_sec=1800),
                    VideoPageInfo(page=2, cid=102, part_title="P2 追加场", duration_sec=1200),
                ],
                "BV1NEW000001": [
                    VideoPageInfo(page=1, cid=201, part_title="P1 上半场", duration_sec=1500),
                    VideoPageInfo(page=2, cid=202, part_title="P2 短碎片", duration_sec=10),
                    VideoPageInfo(page=3, cid=203, part_title="P3 下半场", duration_sec=1600),
                ],
            }
            self.pub_dates: Dict[str, Tuple[str, int]] = {
                "BV1OLD000001": ("2026-11-28", 1764330000),
                "BV1NEW000001": ("2026-12-01", 1764589200),
            }

        def list_series_videos(self, **kwargs: Any) -> List[SpaceVideoBrief]:
            out: List[SpaceVideoBrief] = []
            for bvid, pages in self.videos.items():
                pd, pts = self.pub_dates[bvid]
                out.append(
                    SpaceVideoBrief(
                        bvid=bvid,
                        title=f"回放 {bvid}",
                        pub_ts=pts,
                        pub_date=pd,
                        duration_sec=sum(p.duration_sec for p in pages),
                        author="沐霂是MUMU呀",
                        mid=1878154667,
                    )
                )
            return out

        def get_video_info(self, bvid: str) -> VideoInfo:
            pages = self.videos[bvid]
            pd, pts = self.pub_dates[bvid]
            return VideoInfo(
                bvid=bvid,
                aid=12345,
                title=f"回放 {bvid}",
                desc="",
                up_uid=1878154667,
                raw_up_name="沐霂是MUMU呀",
                pub_ts=pts,
                pub_date=pd,
                duration_sec=sum(p.duration_sec for p in pages),
                pages=list(pages),
            )

    fake = FakeStageBili()

    # 1. 阶段 1 增量发现：只写入缓存库，主库严格零写入
    st1 = stage_incremental_from_ups(main_db, cache_db, cfg, targets=["沐霂"], limit=10, client=fake)  # type: ignore[arg-type]
    assert st1["parts_staged_pending"] == 3  # BV1OLD P2 + BV1NEW P1 + BV1NEW P3
    assert st1["parts_staged_short"] == 1    # BV1NEW P2 (<15s)
    assert main_db.get_stats()["video_parts_total"] == 1  # 主库纹丝不动！
    assert cache_db.get_stats()["video_parts_total"] == 4

    q1 = get_cache_queue_stats(cache_db)
    assert q1["pending_asr_parts"] == 3
    assert q1["ready_to_commit_terminal_parts"] == 1
    assert q1["has_gpu_work"] is True

    # 2. 模拟「中途暂停」后的中间态：
    #    - BV1OLD P2：已完成 Qwen3 + 声纹 done（彻底完工）
    #    - BV1NEW P1：仅完成 Qwen3，声纹还是 none（中间态，绝不能合入主库！）
    #    - BV1NEW P3：仍为 pending（中间态，绝不能合入主库！）
    cache_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OLD000001",
            page=2,
            cid=102,
            up_uid=1878154667,
            up_name="沐霂",
            title="回放 BV1OLD000001",
            pub_date="2026-11-28",
            pub_ts=1764330000,
            duration_sec=1200,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
            song_filter_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OLD000001",
                page=2,
                pub_date="2026-11-28",
                start_sec=12.0,
                end_sec=15.0,
                content="缓存库原子合入验证句子",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
                speaker_sim=0.77,
            )
        ],
        replace_existing=True,
    )
    cache_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1NEW000001",
            page=1,
            cid=201,
            up_uid=1878154667,
            up_name="沐霂",
            title="回放 BV1NEW000001",
            pub_date="2026-12-01",
            pub_ts=1764589200,
            duration_sec=1500,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="none",
            song_filter_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1NEW000001",
                page=1,
                pub_date="2026-12-01",
                start_sec=10.0,
                end_sec=13.0,
                content="未完成声纹中间态不得进入主库",
                source="qwen3_asr",
            )
        ],
        replace_existing=True,
    )

    # 3. 严格门禁合入：仅 BV1OLD P2 (ok+done) 与 BV1NEW P2 (<15s 终态) 合入主库；
    #    未完成声纹的 BV1NEW P1 与 pending 的 BV1NEW P3 严禁进入主库，继续留在缓存库
    c1 = commit_completed_from_cache(main_db, cache_db, optimize_main=True)
    assert c1["committed_ok_parts"] == 1
    assert c1["committed_terminal_parts"] == 1
    assert c1["committed_subtitles"] == 1
    assert main_db.get_video("BV1OLD000001", 2)["subtitle_status"] == "ok"
    assert main_db.get_video("BV1OLD000001", 2)["voiceprint_status"] == "done"
    assert main_db.get_video("BV1NEW000001", 2)["subtitle_status"] == "no_subtitle"
    assert main_db.get_video("BV1NEW000001", 1) is None
    assert main_db.get_video("BV1NEW000001", 3) is None

    # 主库 FTS5 可立刻搜到已合入的 BV1OLD P2，且绝不会搜到未完成声纹的 BV1NEW P1
    svc_main = SearchService(main_db)
    assert svc_main.search(SearchQuery(q="缓存库原子合入验证"))["pagination"]["total"] == 1
    assert svc_main.search(SearchQuery(q="未完成声纹中间态"))["pagination"]["total"] == 0

    # 4. 下次定时同步：远端又新增 BV1NEW000002；缓存库中 BV1NEW P1 的已转录成果应被保留（不重复转录），
    #    BV1NEW P3 与新发现的 BV1NEW000002 合并入队；另验证 song_filter_status='none' 也会被门禁拦住
    fake.videos["BV1NEW000002"] = [VideoPageInfo(page=1, cid=301, part_title="P1", duration_sec=2000)]
    fake.pub_dates["BV1NEW000002"] = ("2026-12-03", 1764762000)
    st2 = stage_incremental_from_ups(main_db, cache_db, cfg, targets=["沐霂"], limit=10, client=fake)  # type: ignore[arg-type]
    assert st2["parts_staged_pending"] == 1  # 仅新增 BV1NEW000002 P1
    assert cache_db.get_video("BV1NEW000001", 1)["subtitle_status"] == "ok"  # 保留上次已转录结果
    assert cache_db.get_video("BV1NEW000001", 3)["subtitle_status"] == "pending"
    q2 = get_cache_queue_stats(cache_db)
    assert q2["pending_asr_parts"] == 2  # BV1NEW000001 P3 + BV1NEW000002 P1
    assert q2["pending_sv_parts"] == 1   # BV1NEW000001 P1
    assert q2["pending_song_parts"] == 0

    # 4b. 验证 song_filter_status='none' 的异常漏洗分 P 绝不能通过合入门禁，且能被队列感知为 pending_song_parts
    cache_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1NOSONG001",
            page=1,
            up_uid=1878154667,
            up_name="沐霂",
            title="未跑歌曲过滤测试",
            pub_date="2026-12-03",
            pub_ts=1764762001,
            duration_sec=1200,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
            song_filter_status="none",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1NOSONG001",
                page=1,
                pub_date="2026-12-03",
                start_sec=1.0,
                end_sec=4.0,
                content="未完成歌曲过滤不得提前合入主库",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
        ],
        replace_existing=True,
    )
    q_song = get_cache_queue_stats(cache_db)
    assert q_song["pending_song_parts"] == 1
    assert q_song["ready_to_commit_ok_parts"] == 0
    c_block = commit_completed_from_cache(main_db, cache_db, optimize_main=False)
    assert c_block["committed_ok_parts"] == 0
    assert main_db.get_video("BV1NOSONG001", 1) is None
    # 模拟兜底歌词清洗把纯音乐分 P 洗成 0 行（line_count=0, song_filter_status='done'）-> 作为终态 asr_empty 合入清理
    cache_db.apply_part_song_filter(
        "BV1NOSONG001",
        1,
        [int(SearchService(cache_db).get_subtitle_window("BV1NOSONG001", 1)["items"][0]["id"])],
        status="done",
    )
    q_after_clean = get_cache_queue_stats(cache_db)
    assert q_after_clean["pending_song_parts"] == 0
    assert q_after_clean["ready_to_commit_terminal_parts"] == 1
    c_term = commit_completed_from_cache(main_db, cache_db, optimize_main=False)
    assert c_term["committed_terminal_parts"] == 1
    assert main_db.get_video("BV1NOSONG001", 1)["subtitle_status"] == "asr_empty"
    assert main_db.get_video("BV1NOSONG001", 1)["song_filter_status"] == "done"

    # 5. 模拟把剩余分 P 全部补齐（含硬保护校验：即便缓存库强行塞入主库已有 ok 分 P，也不得覆盖主库）
    with cache_db.session() as conn:
        conn.execute(
            "UPDATE videos SET voiceprint_status = 'done', song_filter_status = 'done' WHERE bvid = 'BV1NEW000001' AND page = 1"
        )
    for b, p in (("BV1NEW000001", 3), ("BV1NEW000002", 1)):
        cache_db.save_video_and_subtitles(
            VideoRecord(
                bvid=b,
                page=p,
                up_uid=1878154667,
                up_name="沐霂",
                title=f"回放 {b}",
                pub_date="2026-12-03",
                pub_ts=1764762000,
                duration_sec=1600,
                subtitle_lan="asr-qwen3-1.7b",
                subtitle_status="ok",
                voiceprint_status="done",
                song_filter_status="done",
            ),
            [
                SubtitleRow(
                    up_name="沐霂",
                    bvid=b,
                    page=p,
                    pub_date="2026-12-03",
                    start_sec=1.0,
                    end_sec=4.0,
                    content=f"合并续跑完成 {b} P{p}",
                    source="qwen3_asr",
                    speaker_label="host",
                    speaker_name="沐霂",
                )
            ],
            replace_existing=True,
        )
    # 故意向缓存库写入一个与主库已有 ok 冲突的分 P，验证硬保护不覆盖主库原文
    cache_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OLD000001",
            page=1,
            up_uid=1878154667,
            up_name="沐霂",
            title="恶意覆盖测试",
            pub_date="2026-11-28",
            duration_sec=1800,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
            song_filter_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OLD000001",
                page=1,
                pub_date="2026-11-28",
                start_sec=5.0,
                end_sec=8.0,
                content="绝不应该覆盖主库原有字幕",
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
        ],
        replace_existing=True,
    )

    c2 = commit_completed_from_cache(main_db, cache_db, optimize_main=True)
    assert c2["committed_ok_parts"] == 3
    assert c2["skipped_existing_ok"] == 1
    assert c2["cache_remaining"]["cache_total_parts"] == 0
    assert svc_main.search(SearchQuery(q="主库原有稳定字幕"))["pagination"]["total"] == 1
    assert svc_main.search(SearchQuery(q="绝不应该覆盖主库原有字幕"))["pagination"]["total"] == 0
    assert svc_main.search(SearchQuery(q="合并续跑完成"))["pagination"]["total"] == 2


def test_admin_correction_rules_crud_preview_and_hot_reload(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord

    db_file = tmp_path / "rules_admin.db"
    db = CorpusDB(db_file)
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1RULE000001",
            page=1,
            up_name="沐霂",
            pub_date="2026-12-01",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RULE000001",
                page=1,
                pub_date="2026-12-01",
                start_sec=1.0,
                end_sec=3.0,
                content="欢迎木宝和老木宝来直播间",
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RULE000001",
                page=1,
                pub_date="2026-12-01",
                start_sec=4.0,
                end_sec=6.0,
                content="木宝这条被人工锁定不改",
                content_locked=1,
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RULE000001",
                page=1,
                pub_date="2026-12-01",
                start_sec=7.0,
                end_sec=9.0,
                content="今天吃脆脆鲨真开心",
            ),
        ],
    )
    with db.session() as conn:
        conn.execute(
            "UPDATE subtitles SET content_locked = 1 WHERE bvid = 'BV1RULE000001' AND start_sec = 4.0"
        )

    rules_file = tmp_path / "correction_rules.json"
    rules_file.write_text(
        json.dumps(
            {
                "version": "1.3",
                "description": "测试错词表",
                "replace_rules": [
                    {
                        "id": "seed_mubao_t1",
                        "tier": 1,
                        "target": "沐宝",
                        "pattern": "木宝",
                        "fts_probes": ["木宝"],
                        "note": "初始测试规则",
                    }
                ],
                "fuzzy_groups": [["四禧丸子", "四喜丸子"]],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. 公网只读模式严格屏蔽全部错词表管理接口
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False, rules_path=rules_file))
    assert pub_client.get("/api/v1/admin/rules").status_code == 404
    assert pub_client.delete("/api/v1/admin/rules/replace/seed_mubao_t1").status_code == 404
    assert pub_client.post("/api/v1/admin/rules/fuzzy", json={"terms": ["甲", "乙"]}).status_code == 404

    # 2. 本地管理模式：查看现有规则
    client = TestClient(create_app(db_path=db_file, enable_admin=True, rules_path=rules_file))
    r_list = client.get("/api/v1/admin/rules")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["replace_rules_count"] == 1
    assert body["fuzzy_groups_count"] == 1
    assert body["replace_rules"][0]["id"] == "seed_mubao_t1"

    # 3. 拦截危险空匹配正则与非法正则
    bad_empty = client.post(
        "/api/v1/admin/rules/replace/preview",
        json={"target": "沐宝", "pattern": ".*", "fts_probes": ["木宝"]},
    )
    assert bad_empty.status_code == 400
    bad_syntax = client.post(
        "/api/v1/admin/rules/replace",
        json={"target": "沐宝", "pattern": "(未闭合", "fts_probes": ["木宝"]},
    )
    assert bad_syntax.status_code == 400

    # 4. 预览 Tier 2 边界保护正则（排除 老木宝，同时跳过人工锁定行）
    r_prev = client.post(
        "/api/v1/admin/rules/replace/preview",
        json={
            "tier": 2,
            "target": "沐宝",
            "pattern": "(?<!老)木宝",
            "fts_probes": ["木宝"],
        },
    )
    assert r_prev.status_code == 200
    prev_data = r_prev.json()
    assert prev_data["matched_count"] == 1
    assert prev_data["locked_skipped"] == 1
    assert prev_data["samples"][0]["new"] == "欢迎沐宝和老木宝来直播间"

    # 5. 编辑已有规则为 Tier 2 并仅对该规则立即洗库
    r_edit = client.put(
        "/api/v1/admin/rules/replace/seed_mubao_t1",
        json={
            "tier": 2,
            "target": "沐宝",
            "pattern": "(?<!老)木宝",
            "fts_probes": ["木宝"],
            "note": "保护 老木宝",
            "apply_corpus": True,
        },
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["status"] == "updated"
    assert r_edit.json()["normalization"]["updated"] == 1
    assert apply_domain_corrections("欢迎木宝和老木宝", rules_path=rules_file) == "欢迎沐宝和老木宝"

    # 6. 新建第二条规则 -> 删除初始规则 -> 校验落盘与热重载
    r_add = client.post(
        "/api/v1/admin/rules/replace",
        json={
            "id": "snack_shark_t1",
            "tier": 1,
            "target": "脆脆虾",
            "pattern": "脆脆鲨",
            "fts_probes": ["脆脆鲨"],
            "apply_corpus": True,
        },
    )
    assert r_add.status_code == 200
    assert r_add.json()["normalization"]["updated"] == 1

    r_del = client.delete("/api/v1/admin/rules/replace/seed_mubao_t1")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"
    assert apply_domain_corrections("欢迎木宝", rules_path=rules_file) == "欢迎木宝"
    assert apply_domain_corrections("脆脆鲨", rules_path=rules_file) == "脆脆虾"

    # 7. Tier 3 模糊搜索词组 新增 / 编辑 / 删除 + mtime 自动热重载
    r_fadd = client.post("/api/v1/admin/rules/fuzzy", json={"terms": ["沐宝", "木宝"]})
    assert r_fadd.status_code == 200
    idx = r_fadd.json()["index"]
    expr1, _ = build_fuzzy_fts_query("沐宝", fuzzy=True, rules_path=rules_file)
    assert '"木 宝"' in expr1

    r_fupd = client.put(f"/api/v1/admin/rules/fuzzy/{idx}", json={"terms": ["沐宝", "木宝", "慕宝"]})
    assert r_fupd.status_code == 200
    expr2, _ = build_fuzzy_fts_query("沐宝", fuzzy=True, rules_path=rules_file)
    assert '"慕 宝"' in expr2

    r_fdel = client.delete(f"/api/v1/admin/rules/fuzzy/{idx}")
    assert r_fdel.status_code == 200
    expr3, _ = build_fuzzy_fts_query("沐宝", fuzzy=True, rules_path=rules_file)
    assert '"木 宝"' not in expr3


def test_manual_edit_candidate_extraction_consensus_ignore_and_revert(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord

    db_file = tmp_path / "cand.db"
    db = CorpusDB(db_file)
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1CAND000001",
            page=1,
            up_name="沐霂",
            pub_date="2026-12-03",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(up_name="沐霂", bvid="BV1CAND000001", page=1, pub_date="2026-12-03", start_sec=1.0, end_sec=3.0, content="谢谢星宝的礼物"),
            SubtitleRow(up_name="沐霂", bvid="BV1CAND000001", page=1, pub_date="2026-12-03", start_sec=4.0, end_sec=6.0, content="欢迎星宝来直播间"),
            SubtitleRow(up_name="沐霂", bvid="BV1CAND000001", page=1, pub_date="2026-12-03", start_sec=7.0, end_sec=9.0, content="星宝今天也在吗"),
            SubtitleRow(up_name="沐霂", bvid="BV1CAND000001", page=1, pub_date="2026-12-03", start_sec=10.0, end_sec=12.0, content="大家都在玩脆脆鲨游戏"),
            SubtitleRow(up_name="沐霂", bvid="BV1CAND000001", page=1, pub_date="2026-12-03", start_sec=13.0, end_sec=15.0, content="这条会被回滚不进候选"),
        ],
    )
    rules_file = tmp_path / "cand_rules.json"
    rules_file.write_text(
        json.dumps({"version": "1.3", "replace_rules": [], "fuzzy_groups": []}, ensure_ascii=False),
        encoding="utf-8",
    )

    with db.session() as conn:
        ids = [int(r[0]) for r in conn.execute("SELECT id FROM subtitles ORDER BY start_sec ASC").fetchall()]

    # 两次改同一新词（仅差 星->欣，靠公共后缀 宝 自动共识扩成 星宝->欣宝）
    db.edit_subtitle(ids[0], content="谢谢欣宝的礼物", note="改新外号")
    db.edit_subtitle(ids[1], content="欢迎欣宝来直播间", note="改新外号")
    # 一次单字新词改动（鲨->虾，上下文有 脆脆鲨->脆脆虾 扩词建议）
    db.edit_subtitle(ids[3], content="大家都在玩脆脆虾游戏", note="听错")
    # 一次修改后立即回滚（不应进入候选）
    ev_rev = db.edit_subtitle(ids[4], content="这条会被回滚测试撤回")
    db.revert_subtitle_edit(int(ev_rev["edit_id"]))

    # 公网只读模式屏蔽候选接口
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False, rules_path=rules_file))
    assert pub_client.get("/api/v1/admin/rules/candidates").status_code == 404

    client = TestClient(create_app(db_path=db_file, enable_admin=True, rules_path=rules_file))

    # 默认隐藏单字改动：星宝->欣宝 自动扩为 2 字候选直接浮现，且统计全库还剩 1 条待修
    r1 = client.get("/api/v1/admin/rules/candidates")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["total_edits_scanned"] == 3
    assert d1["hidden_single_char_count"] == 1
    assert len(d1["items"]) == 1
    it0 = d1["items"][0]
    assert it0["wrong"] == "星宝" and it0["right"] == "欣宝"
    assert it0["edit_count"] == 2
    assert it0["corpus_hits"] == 1

    # 开启 include_single_char=true：单字 鲨->虾 出现并带 脆鲨->脆虾 / 脆脆鲨->脆脆虾 扩词建议
    r2 = client.get("/api/v1/admin/rules/candidates", params={"include_single_char": "true"})
    assert r2.status_code == 200
    single_items = [x for x in r2.json()["items"] if x["is_single_char"]]
    assert len(single_items) == 1
    assert single_items[0]["wrong"] == "鲨" and single_items[0]["right"] == "虾"
    exp_pairs = {(e["wrong"], e["right"]) for e in single_items[0]["suggested_expansions"]}
    assert ("脆鲨", "脆虾") in exp_pairs or ("脆脆鲨", "脆脆虾") in exp_pairs

    # 忽略 -> 消失；带 include_ignored 可见；恢复 -> 重现
    r_ign = client.post(
        "/api/v1/admin/rules/candidates/ignore",
        json={"wrong_term": "星宝", "right_term": "欣宝", "reason": "临时测试忽略"},
    )
    assert r_ign.status_code == 200
    assert client.get("/api/v1/admin/rules/candidates").json()["candidate_count"] == 0
    r_show_ign = client.get("/api/v1/admin/rules/candidates", params={"include_ignored": "true"})
    assert r_show_ign.json()["items"][0]["status"] == "ignored"

    r_unign = client.post(
        "/api/v1/admin/rules/candidates/unignore",
        json={"wrong_term": "星宝", "right_term": "欣宝"},
    )
    assert r_unign.status_code == 200
    assert client.get("/api/v1/admin/rules/candidates").json()["candidate_count"] == 1


def test_admin_resegment_merge_split_delete_revert_and_guards(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord

    db_file = tmp_path / "reseg.db"
    db = CorpusDB(db_file)
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1RESEG00001",
            page=1,
            up_name="沐霂",
            pub_date="2026-12-03",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RESEG00001",
                page=1,
                pub_date="2026-12-03",
                start_sec=10.0,
                end_sec=12.0,
                content="今天晚上咱们",
                speaker_label="host",
                speaker_name="沐霂",
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RESEG00001",
                page=1,
                pub_date="2026-12-03",
                start_sec=12.0,
                end_sec=14.5,
                content="一起去打麻将吧",
                speaker_label="host",
                speaker_name="沐霂",
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RESEG00001",
                page=1,
                pub_date="2026-12-03",
                start_sec=20.0,
                end_sec=26.0,
                content="视频台词他直接跑了 哈哈哈哈太好笑了",
                speaker_label="mixed",
                speaker_name="沐霂",
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RESEG00001",
                page=1,
                pub_date="2026-12-03",
                start_sec=30.0,
                end_sec=31.0,
                content="幻觉乱码废句测试",
                speaker_label="external",
                speaker_name="",
            ),
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1RESEG00002",
            page=1,
            up_name="沐霂",
            pub_date="2026-12-03",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1RESEG00002",
                page=1,
                pub_date="2026-12-03",
                start_sec=1.0,
                end_sec=2.0,
                content="另一场字幕",
            )
        ],
    )

    with db.session() as conn:
        ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM subtitles WHERE bvid = 'BV1RESEG00001' ORDER BY start_sec ASC"
            ).fetchall()
        ]
        other_id = int(
            conn.execute("SELECT id FROM subtitles WHERE bvid = 'BV1RESEG00002'").fetchone()[0]
        )

    # 1. 公网只读模式屏蔽重分句接口
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert (
        pub_client.post(
            "/api/v1/admin/subtitles/resegment",
            json={"subtitle_ids": [ids[0]], "segments": []},
        ).status_code
        == 404
    )

    client = TestClient(create_app(db_path=db_file, enable_admin=True))
    svc = SearchService(db)

    # 2. 安全校验：拒绝不连续选区、跨场次选区、非法时间戳
    r_non_contig = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={
            "subtitle_ids": [ids[0], ids[2]],
            "segments": [{"start_sec": 10.0, "end_sec": 26.0, "content": "跨段合并"}],
        },
    )
    assert r_non_contig.status_code == 400
    r_cross = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={
            "subtitle_ids": [ids[0], other_id],
            "segments": [{"start_sec": 1.0, "end_sec": 12.0, "content": "跨BV合并"}],
        },
    )
    assert r_cross.status_code == 400
    r_bad_ts = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={
            "subtitle_ids": [ids[0]],
            "segments": [{"start_sec": 15.0, "end_sec": 10.0, "content": "倒置时间"}],
        },
    )
    assert r_bad_ts.status_code == 400

    # 3. 合并相邻两句 -> 跨行词组立刻可搜 + line_count 减少 + 一键回滚恢复两句
    r_merge = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={
            "subtitle_ids": [ids[0], ids[1]],
            "segments": [
                {
                    "start_sec": 10.0,
                    "end_sec": 14.5,
                    "content": "今天晚上咱们一起去打麻将吧",
                    "speaker_label": "host",
                    "speaker_name": "沐霂",
                    "lock_speaker": True,
                }
            ],
            "note": "合并碎句",
        },
    )
    assert r_merge.status_code == 200
    mdata = r_merge.json()
    assert mdata["edit_type"] == "resegment"
    assert mdata["deleted_count"] == 2
    assert mdata["inserted_count"] == 1
    assert mdata["segments"][0]["content_locked"] == 1
    assert mdata["segments"][0]["speaker_locked"] == 1
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 3
    assert svc.search(SearchQuery(q="咱们一起去打麻将", fuzzy=False))["pagination"]["total"] == 1

    r_rev_merge = client.post(f"/api/v1/admin/edits/{mdata['edit_id']}/revert")
    assert r_rev_merge.status_code == 200
    assert r_rev_merge.json()["restored_count"] == 2
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 4
    assert svc.search(SearchQuery(q="咱们一起去打麻将", fuzzy=False))["pagination"]["total"] == 0

    # 4. 拆分一条混音长句为 external + host -> 分别按来源可搜 + 一键回滚恢复单句
    r_split = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={
            "subtitle_ids": [ids[2]],
            "segments": [
                {
                    "start_sec": 20.0,
                    "end_sec": 23.0,
                    "content": "视频台词他直接跑了",
                    "speaker_label": "external",
                    "speaker_name": "",
                    "lock_speaker": True,
                },
                {
                    "start_sec": 23.0,
                    "end_sec": 26.0,
                    "content": "哈哈哈哈太好笑了",
                    "speaker_label": "host",
                    "speaker_name": "沐霂",
                    "lock_speaker": True,
                },
            ],
            "note": "拆分混音句",
        },
    )
    assert r_split.status_code == 200
    sdata = r_split.json()
    assert sdata["inserted_count"] == 2
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 5
    assert svc.search(SearchQuery(q="太好笑了", speaker_source="host", fuzzy=False))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="直接跑了", speaker_source="external", fuzzy=False))["pagination"]["total"] == 1

    r_rev_split = client.post(f"/api/v1/admin/edits/{sdata['edit_id']}/revert")
    assert r_rev_split.status_code == 200
    assert r_rev_split.json()["restored_count"] == 1
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 4

    # 5. 删除幻觉废句 -> 检索消失 + 审计记录按 edit_type=delete 可查 + 一键回滚无损恢复
    r_del = client.post(
        "/api/v1/admin/subtitles/resegment",
        json={"subtitle_ids": [ids[3]], "segments": [], "note": "删除幻觉废句"},
    )
    assert r_del.status_code == 200
    ddata = r_del.json()
    assert ddata["edit_type"] == "delete"
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 3
    assert svc.search(SearchQuery(q="幻觉乱码废句测试", fuzzy=False))["pagination"]["total"] == 0
    assert client.get("/api/v1/admin/edits", params={"edit_type": "delete"}).json()["total"] == 1

    r_rev_del = client.post(f"/api/v1/admin/edits/{ddata['edit_id']}/revert")
    assert r_rev_del.status_code == 200
    assert r_rev_del.json()["restored_count"] == 1
    assert db.get_video("BV1RESEG00001", 1)["line_count"] == 4
    assert svc.search(SearchQuery(q="幻觉乱码废句测试", fuzzy=False))["pagination"]["total"] == 1


def test_ast_song_filter_intervals_edge_protection_vad_trim_and_db_clean(tmp_path: Path) -> None:
    import json
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.song_filter import (
        detect_music_song_intervals,
        filter_vad_chunks_by_song_intervals,
        is_hotword_leak_text,
        merge_song_intervals_into_extra_meta,
        should_filter_subtitle,
    )
    from sixiwanzi_corpus.sync_delta import apply_delta, build_manifest, export_delta

    # 1. 构造 2.5s 步长 AST 概率曲线：
    #    0~35s 带响 BGM 正常说话（mu=0.79, sp=0.72 -> 不得误判）
    #    35~85s 唱歌段（mu=0.90, sg=0.12, sp=0.02 -> 精准检测，且首尾各内缩 4.5s）
    #    85~120s 恢复说话（mu=0.45, sp=0.75 -> 不得误判）
    timeline = []
    t = 0.0
    while t <= 110.0:
        if 35.0 <= t <= 75.0:
            timeline.append({"t0": t, "t1": t + 10.0, "sp": 0.02, "sg": 0.12, "mu": 0.90})
        elif t < 35.0:
            timeline.append({"t0": t, "t1": t + 10.0, "sp": 0.72, "sg": 0.01, "mu": 0.79})
        else:
            timeline.append({"t0": t, "t1": t + 10.0, "sp": 0.75, "sg": 0.00, "mu": 0.45})
        t += 2.5

    intervals = detect_music_song_intervals(timeline)
    assert len(intervals) == 1
    iv = intervals[0]
    assert iv.kind == "song"
    # 35.0 + 4.5 = 39.5, 85.0 - 4.5 = 80.5
    assert iv.start_sec == 39.5
    assert iv.end_sec == 80.5

    # 2. 边缘保护与人工锁定保护校验
    # 下播拜拜（36.5~39.8s）仅 0.3s 擦边 -> 完整保留
    assert should_filter_subtitle(36.5, 39.8, intervals, speaker_label="external", speaker_sim=0.45) is False
    # 歌曲内部普通歌词（50.0~55.0s）-> 命中剔除
    assert should_filter_subtitle(50.0, 55.0, intervals, speaker_label="external", speaker_sim=0.35) is True
    # 歌曲内部但已人工锁定（content_locked=1）-> 严格跳过保护
    assert should_filter_subtitle(50.0, 55.0, intervals, speaker_label="external", speaker_sim=0.35, content_locked=1) is False
    # 边缘高置信主播句（78.0~81.5s，重叠 2.5/3.5 = 71% < 85%）-> 高置信 host 保护保留
    assert should_filter_subtitle(78.0, 81.5, intervals, speaker_label="host", speaker_sim=0.62) is False
    # 边缘普通 external 句（78.0~81.5s，重叠 71% >= 65%）-> 剔除
    assert should_filter_subtitle(78.0, 81.5, intervals, speaker_label="external", speaker_sim=0.30) is True

    # 3. 增量转录前 VAD chunk 过滤与边界裁剪校验
    sr = 16000
    chunks = [
        (10.0, 20.0, [0.0] * (10 * sr)),  # 纯说话 -> 原样保留
        (35.0, 45.0, [0.0] * (10 * sr)),  # 跨越起点 39.5 -> 裁剪保留 35.0~39.5
        (50.0, 70.0, [0.0] * (20 * sr)),  # 完全在歌曲内 -> 整块跳过
        (90.0, 100.0, [0.0] * (10 * sr)), # 歌后说话 -> 原样保留
    ]
    kept, skipped_sec = filter_vad_chunks_by_song_intervals(chunks, intervals, sr=sr)
    assert len(kept) == 3
    assert kept[1][0] == 35.0 and abs(kept[1][1] - 39.5) < 0.05
    assert skipped_sec >= 25

    # 4. 热词串联泄露检测
    assert is_hotword_leak_text("虚拟区 SC 电池 弹幕 虚环") is True
    assert is_hotword_leak_text("今天我们聊聊虚环测试和弹幕互动") is False

    # 5. 数据库单事务物理清理 + content_locked 强保护 + extra_meta.song_intervals 持久化 + FTS5 同步
    db_file = tmp_path / "song_clean.db"
    db = CorpusDB(db_file)
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SONG000001",
            page=1,
            up_name="沐霂",
            pub_date="2026-12-08",
            subtitle_status="ok",
            extra_meta={"aid": 987654, "desc_snippet": "原简介保留"},
        ),
        [
            SubtitleRow(up_name="沐霂", bvid="BV1SONG000001", page=1, pub_date="2026-12-08", start_sec=10.0, end_sec=15.0, content="正常杂谈聊天内容"),
            SubtitleRow(up_name="沐霂", bvid="BV1SONG000001", page=1, pub_date="2026-12-08", start_sec=50.0, end_sec=55.0, content="外语舞曲歌词刷屏"),
            SubtitleRow(up_name="沐霂", bvid="BV1SONG000001", page=1, pub_date="2026-12-08", start_sec=60.0, end_sec=65.0, content="人工锁定歌词保留"),
        ],
    )
    with db.session() as conn:
        rows = conn.execute("SELECT id, start_sec FROM subtitles ORDER BY start_sec").fetchall()
        conn.execute("UPDATE subtitles SET content_locked = 1 WHERE id = ?", (int(rows[2]["id"]),))

    res = db.apply_part_song_filter(
        "BV1SONG000001",
        1,
        [int(rows[1]["id"]), int(rows[2]["id"])],
        status="done",
        song_intervals=intervals,
    )
    assert res["deleted"] == 1
    assert res["remaining"] == 2
    vid = db.get_video("BV1SONG000001", 1)
    assert vid["song_filter_status"] == "done"
    assert vid["line_count"] == 2
    meta = json.loads(vid["extra_meta"])
    assert meta["aid"] == 987654
    assert meta["desc_snippet"] == "原简介保留"
    assert len(meta["song_intervals"]) == 1
    assert meta["song_intervals"][0]["start_sec"] == 39.5
    assert meta["song_intervals"][0]["end_sec"] == 80.5
    assert meta["song_intervals"][0]["kind"] == "song"

    # 5b. 无歌曲场次也应显式写入 "song_intervals": []，且经 sync_delta 完整透传到云端
    merged_empty = json.loads(merge_song_intervals_into_extra_meta('{"aid":111}', []))
    assert merged_empty == {"aid": 111, "song_intervals": []}

    cloud_db = CorpusDB(tmp_path / "song_cloud.db")
    cloud_db.init_db()
    delta_file = tmp_path / "song_delta.json.gz"
    export_delta(db, build_manifest(cloud_db), delta_file)
    apply_delta(cloud_db, delta_file)
    cloud_meta = json.loads(cloud_db.get_video("BV1SONG000001", 1)["extra_meta"])
    assert cloud_meta["song_intervals"] == meta["song_intervals"]

    svc = SearchService(db)
    assert svc.search(SearchQuery(q="外语舞曲歌词刷屏", fuzzy=False))["pagination"]["total"] == 0
    assert svc.search(SearchQuery(q="人工锁定歌词保留", fuzzy=False))["pagination"]["total"] == 1


def test_manual_backfill_two_layer_dedup_staging_and_resolve(tmp_path: Path) -> None:
    """验证单视频主动补录两层查重 + 独立暂存库隔离 + 拦截后放弃/免重跑转录强行入库与公私隔离."""
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.manual_backfill import (
        backfill_manual_video,
        check_staged_duplicate_against_main,
        extract_title_dates,
        precheck_manual_video,
        resolve_staged_backfill,
    )

    # 1. 标题日期提取校验（多格式 + 跨年补档保护）
    assert extract_title_dates("【直播回放】2026年11月23日 沐霂歌回") == ["2026-11-23"]
    assert extract_title_dates("【民间录播】2026.11.23 完整补档") == ["2026-11-23"]
    assert extract_title_dates("20261123 录屏备份") == ["2026-11-23"]
    assert extract_title_dates("261123 沐霂杂谈") == ["2026-11-23"]
    assert extract_title_dates("【补档】12月31日 跨年晚会", fallback_date="2027-01-02") == ["2026-12-31"]

    db_file = tmp_path / "dedup_main.db"
    staging_file = tmp_path / "dedup_staging.db"
    cfg = load_config(db_path=db_file)
    main_db = CorpusDB(db_file)
    staging_db = CorpusDB(staging_file)
    main_db.init_db()
    staging_db.init_db()

    # 在主库写入一场两分 P 官方回放（2026-11-23，总时长 3600s + 1800s = 5400s，含 12 句高区分度字幕）
    distinct_lines = [
        "今天下午我们去吃了特别辣的重庆老火锅差点没辣晕过去",
        "刚才快递小哥给我送了一个超级巨大的毛绒熊猫抱枕过来",
        "这把双人成行的木头桥关卡我怎么跳都跳不过去太难了",
        "昨天排练新单曲的副歌舞蹈动作把我的膝盖都磨红了一块",
        "大家有没有看过那部讲深海潜水员探索沉船遗迹的纪录片",
        "我们下周三准备和姐妹们一起连麦打一场恐怖逃生联机游戏",
        "我刚刚把电脑桌面所有文件夹按照彩虹颜色重新整理了一遍",
        "这首爵士钢琴曲的转调部分我练了整整三个星期才顺下来",
        "前几天在宠物店看到一只耳朵折起来的灰色小猫特别粘人",
        "今晚直播结束后我要把之前囤的草莓味布丁全部消灭干净",
        "刚刚那个弹幕说的太空电梯科幻小说结局反转真的太精彩了",
        "接下来让我们一起听完这首压轴原创抒情曲再和大家说晚安",
    ]
    main_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFDUP0001",
            page=1,
            cid=10001,
            up_uid=1878154667,
            up_name="沐霂",
            raw_up_name="沐霂是MUMU呀",
            title="【直播回放】双人成行与深夜杂谈 2026年11月23日20点场",
            pub_date="2026-11-23",
            pub_ts=1763900000,
            duration_sec=3600,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OFFDUP0001",
                page=1,
                pub_date="2026-11-23",
                start_sec=100.0 + i * 180.0,
                end_sec=106.0 + i * 180.0,
                content=line,
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
            for i, line in enumerate(distinct_lines[:8])
        ],
    )
    main_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFDUP0001",
            page=2,
            cid=10002,
            up_uid=1878154667,
            up_name="沐霂",
            raw_up_name="沐霂是MUMU呀",
            title="【直播回放】双人成行与深夜杂谈 2026年11月23日20点场",
            pub_date="2026-11-23",
            pub_ts=1763900000,
            duration_sec=1800,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            voiceprint_status="done",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1OFFDUP0001",
                page=2,
                pub_date="2026-11-23",
                start_sec=60.0 + i * 150.0,
                end_sec=66.0 + i * 150.0,
                content=line,
                source="qwen3_asr",
                speaker_label="host",
                speaker_name="沐霂",
            )
            for i, line in enumerate(distinct_lines[8:])
        ],
    )

    class FakeDedupBili:
        def get_video_info(self, bvid: str) -> VideoInfo:
            if bvid == "BV1COMMDUP001":
                # 民间录播次日上传同一场（单 P 合并 5250s vs 官方 2P 合计 5400s）
                return VideoInfo(
                    bvid=bvid,
                    aid=88801,
                    title="【民间录播】2026.11.23 沐霂双人成行与深夜杂谈 完整版",
                    desc="民间压制合集",
                    up_uid=99999901,
                    raw_up_name="热心录播侠",
                    pub_ts=1763986400,
                    pub_date="2026-11-24",
                    duration_sec=5250,
                    pages=[VideoPageInfo(page=1, cid=888011, part_title="合集", duration_sec=5250)],
                )
            # 完全不同日期的一场新录播
            return VideoInfo(
                bvid=bvid,
                aid=88802,
                title="【民间录播】2026.10.05 沐霂国庆户外游记闲聊",
                desc="全新场次",
                up_uid=99999902,
                raw_up_name="热心录播侠",
                pub_ts=1759665600,
                pub_date="2026-10-05",
                duration_sec=4200,
                pages=[VideoPageInfo(page=1, cid=888021, part_title="全场", duration_sec=4200)],
            )

    fake_bili = FakeDedupBili()

    # 2. 第一层零 GPU 预检：命中同日期 + 相近总时长官方回放（单 P vs 2P 聚合）
    pre_dup = precheck_manual_video(
        main_db, cfg, "BV1COMMDUP001", up_name="沐霂", client=fake_bili  # type: ignore[arg-type]
    )
    assert pre_dup["has_suspected_duplicate"] is True
    assert pre_dup["needs_confirmation"] is True
    assert pre_dup["suspected_duplicates"][0]["bvid"] == "BV1OFFDUP0001"
    assert pre_dup["suspected_duplicates"][0]["severity"] == "high"
    assert pre_dup["suspected_duplicates"][0]["page_count"] == 2

    # 非重复新日期场次预检应直接放行
    pre_clean = precheck_manual_video(
        main_db, cfg, "BV1COMMNEW002", up_name="沐霂", client=fake_bili  # type: ignore[arg-type]
    )
    assert pre_clean["has_suspected_duplicate"] is False
    assert pre_clean["needs_confirmation"] is False

    # 3. 第二层隔离暂存 + FTS5 文本重合拦截（模拟裁掉 900s 片头后的偏移时间轴）
    sv_calls = {"count": 0}
    qwen_calls = {"count": 0}
    stages_seen: List[str] = []

    def fake_qwen_dup(target_db: CorpusDB, bvid: str, pages: Any, force: bool) -> Dict[str, Any]:
        qwen_calls["count"] += 1
        rec = target_db.get_video(bvid, 1)
        assert rec is not None
        # 写入 10 句：其中 8 句与主库 BV1OFFDUP0001 P1 内容重合（但时间戳整体平移 -50s 且有轻微首尾断句变化）
        staged_rows = [
            SubtitleRow(
                up_name="沐霂",
                bvid=bvid,
                page=1,
                pub_date=rec["pub_date"],
                start_sec=50.0 + i * 180.0,
                end_sec=56.0 + i * 180.0,
                content=f"嗯{line}呀",
                source="qwen3_asr",
            )
            for i, line in enumerate(distinct_lines[:8])
        ] + [
            SubtitleRow(
                up_name="沐霂",
                bvid=bvid,
                page=1,
                pub_date=rec["pub_date"],
                start_sec=1600.0,
                end_sec=1605.0,
                content="谢谢老板送来的大航海舰长欢迎来到直播间晚上好",
                source="qwen3_asr",
            ),
            SubtitleRow(
                up_name="沐霂",
                bvid=bvid,
                page=1,
                pub_date=rec["pub_date"],
                start_sec=1700.0,
                end_sec=1705.0,
                content="这是一句全新独有开场白只有民间压制版才附带的片尾花絮",
                source="qwen3_asr",
            ),
        ]
        target_db.save_video_and_subtitles(
            VideoRecord(
                bvid=bvid,
                page=1,
                cid=888011,
                up_uid=99999901,
                up_name=rec["up_name"],
                raw_up_name=rec["raw_up_name"],
                title=rec["title"],
                part_title=rec["part_title"],
                pub_date=rec["pub_date"],
                pub_ts=int(rec["pub_ts"]),
                duration_sec=5250,
                subtitle_lan="asr-qwen3-1.7b",
                subtitle_status="ok",
                voiceprint_status="none",
                extra_meta=rec["extra_meta"],
            ),
            staged_rows,
            replace_existing=True,
        )
        return {"ran": True, "returncode": 0}

    def fake_sv_counter(target_db: CorpusDB, bvid: str, pages: Any, force: bool) -> Dict[str, Any]:
        sv_calls["count"] += 1
        win = SearchService(target_db).get_subtitle_window(bvid, 1)
        pairs = [(it["id"], "host", 0.77, "沐霂") for it in win["items"]]
        target_db.update_part_voiceprint_scores(bvid, 1, pairs, status="done")
        return {"ran": True, "parts_scored": 1, "parts_failed": 0}

    res_blocked = backfill_manual_video(
        main_db,
        cfg,
        "BV1COMMDUP001",
        up_name="沐霂",
        staging_db=staging_db,
        client=fake_bili,  # type: ignore[arg-type]
        qwen_runner=fake_qwen_dup,
        voiceprint_runner=fake_sv_counter,
        stage_cb=lambda st, pct, lbl: stages_seen.append(st),
    )
    assert res_blocked["status"] == "duplicate_blocked"
    assert "blocked_duplicate" in stages_seen
    assert sv_calls["count"] == 0  # 拦截发生在声纹打分之前，省去声纹耗时
    assert main_db.get_video("BV1COMMDUP001", 1) is None  # 主库零写入、零污染
    assert staging_db.get_video("BV1COMMDUP001", 1) is not None  # 暂存库保留转录结果供裁决
    rep = res_blocked["duplicate_report"]
    assert rep["is_duplicate"] is True
    assert rep["best_match"]["bvid"] == "BV1OFFDUP0001"
    assert rep["matched_samples"] >= 8
    assert len(rep["sample_pairs"]) >= 3

    # 4. 人工裁决一：放弃并清理暂存 -> 主库仍无该 BV，暂存库已清空
    res_discard = resolve_staged_backfill(
        main_db, cfg, "BV1COMMDUP001", action="discard", staging_db=staging_db
    )
    assert res_discard["status"] == "discarded"
    assert res_discard["removed_videos"] == 1
    assert staging_db.get_video("BV1COMMDUP001", 1) is None
    assert main_db.get_video("BV1COMMDUP001", 1) is None

    # 5. 人工裁决二：再次拦截后选择「仍强制入库」-> 免重跑 Qwen3，直接声纹+纠错+原子合入主库并清空暂存
    res_blocked2 = backfill_manual_video(
        main_db,
        cfg,
        "BV1COMMDUP001",
        up_name="沐霂",
        staging_db=staging_db,
        client=fake_bili,  # type: ignore[arg-type]
        qwen_runner=fake_qwen_dup,
        voiceprint_runner=fake_sv_counter,
    )
    assert res_blocked2["status"] == "duplicate_blocked"
    qwen_before_commit = qwen_calls["count"]

    res_commit = resolve_staged_backfill(
        main_db,
        cfg,
        "BV1COMMDUP001",
        action="commit",
        staging_db=staging_db,
        voiceprint_runner=fake_sv_counter,
    )
    assert res_commit["status"] == "ok"
    assert res_commit["forced_override"] is True
    assert qwen_calls["count"] == qwen_before_commit  # 免重跑 Qwen3
    assert sv_calls["count"] == 1
    assert staging_db.get_video("BV1COMMDUP001", 1) is None  # 暂存已清理
    committed_main = main_db.get_video("BV1COMMDUP001", 1)
    assert committed_main is not None
    assert committed_main["subtitle_status"] == "ok"
    assert committed_main["voiceprint_status"] == "done"

    # 6. 非重复内容 FTS5 查重不得误报
    staging_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1COMMNEW002",
            page=1,
            up_name="沐霂",
            pub_date="2026-10-05",
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1COMMNEW002",
                page=1,
                pub_date="2026-10-05",
                start_sec=10.0 + i * 20.0,
                end_sec=15.0 + i * 20.0,
                content=txt,
                source="qwen3_asr",
            )
            for i, txt in enumerate(
                [
                    "国庆假期第一天我早起去公园散步看到了满湖荷花盛开",
                    "中午在西湖边的小馆子点了一盘清炒虾仁和西湖醋鱼",
                    "下午坐游船逛了三潭印月微风吹过来感觉特别舒服惬意",
                    "晚上去逛夜市买了两串糖葫芦还有一盏手工兔子灯笼",
                    "回酒店之后我拍了好多夜景照片准备明天整理发给大家看",
                    "这次户外旅行 vlog 剪辑完成后一定会第一时间分享给各位",
                ]
            )
        ],
    )
    clean_rep = check_staged_duplicate_against_main(main_db, staging_db, "BV1COMMNEW002", "沐霂")
    assert clean_rep["is_duplicate"] is False

    # 7. 新私有路由公私隔离校验（precheck / resolve 在公网模式必须严格 404）
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert pub_client.post(
        "/api/v1/admin/videos/backfill/precheck", json={"video": "BV1COMMDUP001", "up_name": "沐霂"}
    ).status_code == 404
    assert pub_client.post(
        "/api/v1/admin/videos/backfill/resolve", json={"action": "discard"}
    ).status_code == 404

    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    st_resp = loc_client.get("/api/v1/admin/videos/backfill/status")
    assert st_resp.status_code == 200
    st_json = st_resp.json()
    assert st_json["stage"] == "idle"
    assert st_json["progress"] == 0
    assert "duplicate_report" in st_json
    assert loc_client.post(
        "/api/v1/admin/videos/backfill/precheck", json={"video": "bad-input", "up_name": "沐霂"}
    ).status_code == 400
    assert loc_client.post(
        "/api/v1/admin/videos/backfill/resolve", json={"action": "discard"}
    ).status_code == 400


def test_voiceprint_group_tagging_strict_parallel_search_and_admin_lock(tmp_path: Path) -> None:
    from sixiwanzi_corpus.db import SubtitleRow, VideoRecord
    from sixiwanzi_corpus.voiceprint import classify_part_stream_scene, recompute_group_scene_tags

    # 1. 单元测试分类器：真双播 / 单播低分混淆 / 单播看队友短切片 / 非频道主主导双播
    # (a) 真双播：沐霂 + 恬豆跨 6 个 5 分钟桶交替对话
    duo_rows = []
    for bkt in range(6):
        base = bkt * 300.0 + 10.0
        for j in range(6):
            duo_rows.append((base + j * 12.0, "host", "沐霂", 0.72))
            duo_rows.append((base + j * 12.0 + 6.0, "host", "恬豆", 0.71))
    res_duo = classify_part_stream_scene(duo_rows, up_name="沐霂", title="【直播回放】随便聊聊", duration_sec=3600)
    assert res_duo["scene_type"] == "group"
    assert res_duo["rule"] == "vp_strong"
    assert set(res_duo["participants"]) >= {"沐霂", "恬豆"}

    # (b) 单播 + 跨成员低分混淆（<0.65 不计入高置信）
    solo_noisy_rows = [(i * 15.0, "host", "沐霂", 0.72) for i in range(80)]
    solo_noisy_rows += [(i * 15.0 + 5.0, "host", "恬豆", 0.58) for i in range(40)]
    res_solo_noisy = classify_part_stream_scene(solo_noisy_rows, up_name="沐霂", title="【直播回放】日常杂谈", duration_sec=3600)
    assert res_solo_noisy["scene_type"] == "solo"

    # (c) 单播看队友短切片：虽然队友有 30 句 >=0.70 真原声，但全集中在同一个 5 分钟桶内
    watch_clip_rows = [(i * 20.0, "host", "梨安", 0.72) for i in range(120)]
    watch_clip_rows += [(600.0 + i * 4.0, "host", "沐霂", 0.74) for i in range(30)]
    res_watch = classify_part_stream_scene(watch_clip_rows, up_name="梨安", title="【直播回放】边吃边看", duration_sec=3600)
    assert res_watch["scene_type"] == "solo"

    # (d) 非频道主主导双播（梨安账号，恬豆麦更响）
    non_owner_rows = []
    for bkt in range(6):
        base = bkt * 300.0 + 10.0
        for j in range(10):
            non_owner_rows.append((base + j * 10.0, "host", "恬豆", 0.73))
        for j in range(3):
            non_owner_rows.append((base + j * 25.0 + 5.0, "host", "梨安", 0.68))
    res_non_owner = classify_part_stream_scene(non_owner_rows, up_name="梨安", title="【直播回放】生灵重塑", duration_sec=3600)
    assert res_non_owner["scene_type"] == "group"

    # 2. 端到端数据库批量打标 + scene_locked 保护 + 严格并列搜索 + admin 手动覆写与公网隔离
    db_file = tmp_path / "group_scene.db"
    db = CorpusDB(db_file)
    db.init_db()

    # 视频 1：沐霂单播
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SOLOMM001",
            page=1,
            up_name="沐霂",
            title="【直播回放】沐霂单播杂谈",
            pub_date="2026-12-01",
            duration_sec=3600,
            subtitle_status="ok",
            voiceprint_status="done",
            scene_type="unknown",
        ),
        [
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1SOLOMM001",
                page=1,
                pub_date="2026-12-01",
                start_sec=i * 20.0,
                end_sec=i * 20.0 + 3.0,
                content=f"团播标签测试句子沐霂单播{i}",
                speaker_label="host",
                speaker_name="沐霂",
                speaker_sim=0.73,
            )
            for i in range(40)
        ],
    )
    # 视频 2：沐霂账号上传的团播（原错标为 solo，应被覆盖为 group）
    group_subs = []
    for idx, (t, lbl, sp, sim) in enumerate(duo_rows):
        group_subs.append(
            SubtitleRow(
                up_name="沐霂",
                bvid="BV1GRPMM0001",
                page=1,
                pub_date="2026-12-02",
                start_sec=t,
                end_sec=t + 3.0,
                content=f"团播标签测试句子多人联动{idx}",
                speaker_label=lbl,
                speaker_name=sp,
                speaker_sim=sim,
            )
        )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1GRPMM0001",
            page=1,
            up_name="沐霂",
            title="【直播回放】四禧丸子一起玩",
            pub_date="2026-12-02",
            duration_sec=3600,
            subtitle_status="ok",
            voiceprint_status="done",
            scene_type="solo",
        ),
        group_subs,
    )
    # 视频 3：梨安单播
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SOLOLA001",
            page=1,
            up_name="梨安",
            title="【直播回放】梨安单播",
            pub_date="2026-12-03",
            duration_sec=3600,
            subtitle_status="ok",
            voiceprint_status="done",
            scene_type="unknown",
        ),
        [
            SubtitleRow(
                up_name="梨安",
                bvid="BV1SOLOLA001",
                page=1,
                pub_date="2026-12-03",
                start_sec=i * 20.0,
                end_sec=i * 20.0 + 3.0,
                content=f"团播标签测试句子梨安单播{i}",
                speaker_label="host",
                speaker_name="梨安",
                speaker_sim=0.74,
            )
            for i in range(30)
        ],
    )

    rep = recompute_group_scene_tags(db, dry_run=False)
    assert rep["group_parts"] == 1
    assert rep["solo_parts"] == 2
    assert db.get_video("BV1GRPMM0001", 1)["scene_type"] == "group"
    assert db.get_video("BV1SOLOMM001", 1)["scene_type"] == "solo"
    assert db.get_video("BV1SOLOLA001", 1)["scene_type"] == "solo"

    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))

    # 统计接口应返回 group_parts / group_lines 与按成员 solo_parts
    st = pub_client.get("/api/v1/stats").json()
    assert st["group_parts"] == 1
    assert st["group_lines"] == len(group_subs)
    mm_stat = next(x for x in st["by_up"] if x["up_name"] == "沐霂")
    assert mm_stat["solo_parts"] == 1
    assert mm_stat["solo_lines"] == 40

    # 严格并列搜索语义校验
    # (1) 仅选团播：只命中 BV1GRPMM0001
    r_grp = pub_client.get("/api/v1/search", params={"q": "团播标签测试句子", "scene_type": "group"}).json()
    assert r_grp["pagination"]["total"] == len(group_subs)
    assert all(it["scene_type"] == "group" for it in r_grp["items"])

    # (2) 仅选沐霂（单播）：只命中 BV1SOLOMM001，不含沐霂账号的团播
    r_mm_solo = pub_client.get(
        "/api/v1/search", params={"q": "团播标签测试句子", "up_name": "沐霂", "scene_type": "solo"}
    ).json()
    assert r_mm_solo["pagination"]["total"] == 40
    assert {it["bvid"] for it in r_mm_solo["items"]} == {"BV1SOLOMM001"}

    # (3) 严格并列多选：梨安 + 团播 = 梨安单播 (30) ∪ 全部团播 (72)
    r_union = pub_client.get(
        "/api/v1/search", params={"q": "团播标签测试句子", "up_name": "梨安,团播"}
    ).json()
    assert r_union["pagination"]["total"] == 30 + len(group_subs)

    # (4) 兼容旧调用：仅传 up_name=沐霂 不传 scene_type -> 返回沐霂账号全部分 P
    r_legacy = pub_client.get("/api/v1/search", params={"q": "团播标签测试句子", "up_name": "沐霂"}).json()
    assert r_legacy["pagination"]["total"] == 40 + len(group_subs)

    # 3. 人工覆写单播/团播标签并锁定，公网必须 404，重算不得覆盖锁定项
    assert pub_client.patch(
        "/api/v1/admin/videos/BV1SOLOLA001/scene", json={"page": 1, "scene_type": "group", "locked": True}
    ).status_code == 404
    r_patch = loc_client.patch(
        "/api/v1/admin/videos/BV1SOLOLA001/scene",
        json={"page": 1, "scene_type": "group", "locked": True, "note": "外部嘉宾连麦"},
    )
    assert r_patch.status_code == 200
    assert db.get_video("BV1SOLOLA001", 1)["scene_type"] == "group"
    assert db.get_video("BV1SOLOLA001", 1)["scene_locked"] == 1

    rep2 = recompute_group_scene_tags(db, dry_run=False)
    assert rep2["skipped_locked"] == 1
    assert db.get_video("BV1SOLOLA001", 1)["scene_type"] == "group"
