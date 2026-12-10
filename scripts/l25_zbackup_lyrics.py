r"""漏斗 L2.5：利用 Z 盘清洗前冷备主库中的原始被删歌词与声纹，对未定名候选补定名并区分“主播真唱 vs 播歌/看片”.

设计原则：
  - 纯只读访问 Z 盘冷备数据库（URI mode=ro），零写操作、零音频下载、零 GPU；
  - 将从 Z 盘提取的原始歌词与 CAM++ 声纹统计缓存到本地 SSD `data/tmp_asr/l25_zlyrics_cache.json`，后续重打包/合并毫秒级完成；
  - 针对 `pred_title == ""` 且 `llm_is_song != "0"` 的存量未定名候选生成极简紧凑分片（`data/tmp_asr/l25_shards/in_XX.txt`），
    由 `flash` 子 Agent 结合原始歌词 + 主播声纹占比 + 前后报幕完成歌名补全与演唱形态分类（`host_sing` / `playback` / `viewer_sing` / `non_song`）；
  - `merge` 将 L2.5 结果无损融合回写到原始 `data/tmp_asr/song_candidates.csv/.json` 与 `song_sessions_candidates.csv/.json`。

紧凑输入格式：
  ID|UP|SESS|DUR|H_RATIO|LINES|TITLE|BEFORE|LYRICS|AFTER
  - H_RATIO : 区间内原始字幕中 CAM++ 判为 host(或含主播名) 的占比（0~100%）
  - LYRICS  : 精选原始被删歌词节选（去噪去热词泄露、保留前/中/副歌核心句，最多 180 字）

子 Agent 输出格式（`out_XX.tsv`，7 列）：
  ID|MODE|TITLE|ARTIST|NOTE|CONF
  - MODE : S=主播真唱(host_sing) / P=播歌或看片BGM(playback) / V=水友或他人唱(viewer_sing) / N=非歌曲静音杂谈(non_song) / ?=不确定
  - TITLE: 规范歌名（不含《》，无可靠歌词/报幕线索严禁臆造必须留空）
  - ARTIST: 原唱（已知则填，不确定留空）
  - NOTE : 简短备注（清唱/半首/合唱/日语/英语/动漫OP等，无则留空）
  - CONF : H(高) / M(中) / U(无线索)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sixiwanzi_corpus.song_filter import is_hotword_leak_text

DEFAULT_Z_DB = Path(r"Z:\PC\项目\四禧丸子语料库\backup_pre_song_filter_20261209\sixiwanzi_subtitles.db")
DEFAULT_CANDIDATES = PROJECT_ROOT / "data" / "tmp_asr" / "song_candidates.json"
DEFAULT_SESSIONS_PREFIX = PROJECT_ROOT / "data" / "tmp_asr" / "song_sessions_candidates"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "tmp_asr" / "l25_zlyrics_cache.json"
DEFAULT_SHARD_DIR = PROJECT_ROOT / "data" / "tmp_asr" / "l25_shards"

_RE_PIPE_CLEAN = re.compile(r"[\r\n\t|]+")
_RE_TITLE_STRIP = re.compile(r"^[《「“\"']+|[》」”\"']+$")

MODE_CODE_TO_LABEL = {
    "S": "host_sing",
    "P": "playback",
    "V": "viewer_sing",
    "N": "non_song",
    "?": "unknown",
}


def _clean_cell(text: str, max_len: int) -> str:
    s = _RE_PIPE_CLEAN.sub(" ", (text or "")).strip()
    s = re.sub(r"\s+", " ", s)
    return s[:max_len] if len(s) > max_len else s


def _clean_tail(text: str, max_len: int) -> str:
    s = _RE_PIPE_CLEAN.sub(" ", (text or "")).strip()
    s = re.sub(r"\s+", " ", s)
    return s[-max_len:] if len(s) > max_len else s


def _shorten_video_title(title: str) -> str:
    s = (title or "").replace("【直播回放】", "").strip()
    s = re.sub(r"\s*20\d{2}年\d{1,2}月\d{1,2}日\d{1,2}点场\s*$", "", s)
    return _clean_cell(s, 22)


def select_representative_lyrics(lines: Sequence[str], max_chars: int = 185) -> str:
    """从一段原始歌词中去噪、去重并优先选取中段/副歌最具辨识度的句子拼成紧凑摘要."""
    cleaned: List[str] = []
    seen: set[str] = set()
    for raw in lines:
        s = _RE_PIPE_CLEAN.sub(" ", (raw or "")).strip()
        if not s or is_hotword_leak_text(s):
            continue
        # 跳过纯语气词/极短叠字噪声
        bare = re.sub(r"[\s，。！？?!,.~～嗯啊哦哈呃嘿呀啦]+", "", s)
        if len(bare) < 3:
            continue
        if s in seen:
            continue
        seen.add(s)
        cleaned.append(s)

    if not cleaned:
        return ""

    # 策略：取前 2 句 + 中段（约 30%~75% 副歌高概率区）句子，填满 max_chars
    n = len(cleaned)
    picked: List[str] = []
    if n <= 8:
        order = list(range(n))
    else:
        mid_start = max(2, int(n * 0.28))
        order = list(range(mid_start, n)) + [0, 1] + list(range(2, mid_start))

    cur_len = 0
    for i in order:
        seg = cleaned[i]
        add_len = len(seg) + (3 if picked else 0)
        if cur_len + add_len > max_chars:
            if not picked:
                picked.append(seg[:max_chars])
            break
        picked.append(seg)
        cur_len += add_len
    return " / ".join(picked)


def summarize_z_rows(rows: Sequence[Tuple[str, str, Optional[float]]]) -> Dict[str, Any]:
    """统计 Z 盘冷备某区间内被删原始字幕的歌词摘要与声纹分布."""
    texts: List[str] = []
    host_cnt = 0
    ext_cnt = 0
    scored_cnt = 0
    sims: List[float] = []

    for content, sp_label, sp_sim in rows:
        txt = str(content or "").strip()
        if not txt or is_hotword_leak_text(txt):
            continue
        texts.append(txt)
        lbl = str(sp_label or "unknown")
        if lbl in ("host", "mixed"):
            host_cnt += 1
            scored_cnt += 1
        elif lbl == "external":
            ext_cnt += 1
            scored_cnt += 1
        if sp_sim is not None:
            sims.append(float(sp_sim))

    host_ratio = round(host_cnt / scored_cnt, 3) if scored_cnt > 0 else -1.0
    avg_sim = round(sum(sims) / len(sims), 3) if sims else None
    snippet = select_representative_lyrics(texts, max_chars=185)
    return {
        "line_count": len(texts),
        "host_cnt": host_cnt,
        "ext_cnt": ext_cnt,
        "host_ratio": host_ratio,
        "avg_sim": avg_sim,
        "lyrics_snippet": snippet,
    }


def extract_from_z_backup(
    *,
    candidates_path: Path,
    z_db_path: Path,
    cache_path: Path,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]

    target_indices = [
        idx
        for idx, c in enumerate(candidates)
        if not c.get("pred_title") and str(c.get("llm_is_song") or "") != "0"
    ]

    cache: Dict[str, Dict[str, Any]] = {}
    if not force and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    todo = [idx for idx in target_indices if str(idx) not in cache]
    print(
        f"[L2.5] 目标未定名候选: {len(target_indices)} | 已缓存: {len(target_indices) - len(todo)} | 待查 Z 盘: {len(todo)}",
        flush=True,
    )
    if not todo:
        return cache

    if not z_db_path.exists():
        raise FileNotFoundError(f"未找到 Z 盘冷备数据库: {z_db_path}")

    # 按 (bvid, page) 分组查询，极大减少机械盘随机寻道
    by_part: Dict[Tuple[str, int], List[int]] = {}
    for idx in todo:
        c = candidates[idx]
        by_part.setdefault((str(c["bvid"]), int(c["page"])), []).append(idx)

    uri = f"file:{z_db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=60.0)
    t0 = time.perf_counter()
    hit_lyrics = 0
    try:
        for p_i, ((bvid, page), idx_list) in enumerate(by_part.items(), start=1):
            # 一次拉出该分 P 的全部字幕，在内存中按区间切片（比逐段查 SQL 快 3~5 倍）
            all_rows = conn.execute(
                """
                SELECT start_sec, end_sec, content, speaker_label, speaker_sim
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC
                """,
                (bvid, page),
            ).fetchall()

            for idx in idx_list:
                c = candidates[idx]
                st = float(c["start_sec"]) - 2.0
                ed = float(c["end_sec"]) + 2.0
                seg_rows = [
                    (r[2], r[3], r[4])
                    for r in all_rows
                    if float(r[0]) >= st and float(r[1]) <= ed
                ]
                info = summarize_z_rows(seg_rows)
                if info["lyrics_snippet"]:
                    hit_lyrics += 1
                cache[str(idx)] = info

            if p_i % 200 == 0 or p_i == len(by_part):
                elapsed = time.perf_counter() - t0
                print(
                    f"[L2.5] Z 盘进度 {p_i}/{len(by_part)} 分P | 有效歌词={hit_lyrics} | 用时 {elapsed:.1f}s",
                    flush=True,
                )
    finally:
        conn.close()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def prepare_l25_shards(
    *,
    candidates_path: Path,
    cache_path: Path,
    shard_dir: Path,
    chunk_size: int = 185,
) -> Dict[str, Any]:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]
    cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8"))

    todo_items: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    skipped_empty = 0
    for idx, c in enumerate(candidates):
        if c.get("pred_title") or str(c.get("llm_is_song") or "") == "0":
            continue
        info = cache.get(str(idx)) or {}
        if not info.get("lyrics_snippet"):
            skipped_empty += 1
            continue
        todo_items.append((idx, c, info))

    todo_items.sort(key=lambda x: (str(x[1]["pub_date"]), str(x[1]["bvid"]), int(x[1]["page"]), float(x[1]["start_sec"])))

    shard_dir.mkdir(parents=True, exist_ok=True)
    for old in shard_dir.glob("in_*.txt"):
        old.unlink(missing_ok=True)

    shards: List[List[Tuple[int, Dict[str, Any], Dict[str, Any]]]] = []
    cur: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    for i, item in enumerate(todo_items):
        cur.append(item)
        next_bvid = str(todo_items[i + 1][1]["bvid"]) if i + 1 < len(todo_items) else ""
        cur_bvid = str(item[1]["bvid"])
        if len(cur) >= chunk_size and (next_bvid != cur_bvid or len(cur) >= int(chunk_size * 1.25)):
            shards.append(cur)
            cur = []
    if cur:
        shards.append(cur)

    manifest_shards: List[Dict[str, Any]] = []
    for s_idx, group in enumerate(shards, start=1):
        in_file = shard_dir / f"in_{s_idx:02d}.txt"
        out_file = shard_dir / f"out_{s_idx:02d}.tsv"
        lines = ["ID|UP|SESS|DUR|H%|LINES|TITLE|BEFORE|LYRICS|AFTER"]
        for cand_id, c, info in group:
            hr = info.get("host_ratio", -1.0)
            hr_str = f"{int(round(hr * 100))}" if isinstance(hr, (int, float)) and hr >= 0 else "-"
            row = "|".join(
                [
                    str(cand_id),
                    str(c.get("up_name") or ""),
                    "1" if c.get("is_song_session") else "0",
                    str(int(round(float(c.get("duration_sec") or 0)))),
                    hr_str,
                    str(int(info.get("line_count") or 0)),
                    _shorten_video_title(str(c.get("video_title") or "")),
                    _clean_tail(str(c.get("before_text") or ""), 60),
                    _clean_cell(str(info.get("lyrics_snippet") or ""), 185),
                    _clean_cell(str(c.get("after_text") or ""), 50),
                ]
            )
            lines.append(row)
        in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest_shards.append(
            {
                "shard": s_idx,
                "in_file": str(in_file),
                "out_file": str(out_file),
                "count": len(group),
                "ids": [x[0] for x in group],
            }
        )

    manifest = {
        "todo_count": len(todo_items),
        "skipped_empty_lyrics": skipped_empty,
        "shard_count": len(manifest_shards),
        "shards": manifest_shards,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_l25_output_lines(text: str) -> Tuple[Dict[int, Dict[str, str]], List[str]]:
    parsed: Dict[int, Dict[str, str]] = {}
    bad_lines: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("```") or line.upper().startswith("ID|"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            bad_lines.append(line[:120])
            continue
        try:
            cand_id = int(parts[0])
        except ValueError:
            bad_lines.append(line[:120])
            continue
        while len(parts) < 6:
            parts.append("")
        mode_raw = parts[1].upper()[:1]
        if mode_raw not in MODE_CODE_TO_LABEL:
            mode_raw = "S" if parts[2].strip() else "?"
        title = _RE_TITLE_STRIP.sub("", parts[2].strip())
        if title in ("无", "未知", "待定", "待定名", "N/A", "NONE", "null", "-"):
            title = ""
        artist = parts[3].strip()
        if artist in ("无", "未知", "N/A", "NONE", "null", "-"):
            artist = ""
        note = parts[4].strip()
        if note in ("无", "N/A", "NONE", "null", "-"):
            note = ""
        conf = parts[5].upper().strip()[:1]
        if conf not in ("H", "M", "U"):
            conf = "M" if title else "U"
        if not title and conf in ("H", "M"):
            conf = "U"

        parsed[cand_id] = {
            "mode_code": mode_raw,
            "perform_type": MODE_CODE_TO_LABEL[mode_raw],
            "l25_title": title,
            "l25_artist": artist,
            "l25_note": note,
            "l25_conf": conf,
        }
    return parsed, bad_lines


def collect_l25_results(shard_dir: Path) -> Tuple[Dict[int, Dict[str, str]], Dict[str, Any]]:
    merged: Dict[int, Dict[str, str]] = {}
    total_bad = 0
    files = 0
    for fp in sorted(shard_dir.glob("out_*.tsv")):
        files += 1
        p, bad = parse_l25_output_lines(fp.read_text(encoding="utf-8", errors="ignore"))
        merged.update(p)
        total_bad += len(bad)
    return merged, {"files": files, "total_parsed": len(merged), "total_bad": total_bad}


def _write_csv(candidates: Sequence[Dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "tier",
        "score",
        "up_name",
        "pub_date",
        "bvid",
        "page",
        "start_hms",
        "end_hms",
        "duration_sec",
        "pred_title",
        "pred_artist",
        "pred_note",
        "pred_confidence",
        "pred_source",
        "perform_type",
        "llm_is_song",
        "z_host_ratio",
        "l1_title",
        "guessed_title",
        "video_title",
        "before_text",
        "z_lyrics_sample",
        "after_text",
        "comment_cue",
        "bilibili_url",
        "is_song_session",
        "ast_spans",
        "ast_deleted_subs",
        "signals",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for c in candidates:
            sigs = c.get("signals") or []
            hr = c.get("z_host_ratio")
            hr_str = "" if hr is None or hr == "" or (isinstance(hr, (int, float)) and hr < 0) else f"{round(float(hr) * 100, 1)}%"
            writer.writerow(
                {
                    "tier": c.get("tier", ""),
                    "score": c.get("score", ""),
                    "up_name": c.get("up_name", ""),
                    "pub_date": c.get("pub_date", ""),
                    "bvid": c.get("bvid", ""),
                    "page": c.get("page", ""),
                    "start_hms": c.get("start_hms", ""),
                    "end_hms": c.get("end_hms", ""),
                    "duration_sec": c.get("duration_sec", ""),
                    "pred_title": c.get("pred_title", ""),
                    "pred_artist": c.get("pred_artist", ""),
                    "pred_note": c.get("pred_note", ""),
                    "pred_confidence": c.get("pred_confidence", ""),
                    "pred_source": c.get("pred_source", ""),
                    "perform_type": c.get("perform_type", ""),
                    "llm_is_song": c.get("llm_is_song", ""),
                    "z_host_ratio": hr_str,
                    "l1_title": c.get("l1_title", ""),
                    "guessed_title": c.get("guessed_title", ""),
                    "video_title": c.get("video_title", ""),
                    "before_text": c.get("before_text", ""),
                    "z_lyrics_sample": c.get("z_lyrics_sample", ""),
                    "after_text": c.get("after_text", ""),
                    "comment_cue": c.get("comment_cue", ""),
                    "bilibili_url": c.get("bilibili_url", ""),
                    "is_song_session": "1" if c.get("is_song_session") else "0",
                    "ast_spans": "" if c.get("ast_spans") is None else c.get("ast_spans"),
                    "ast_deleted_subs": "" if c.get("ast_deleted_subs") is None else c.get("ast_deleted_subs"),
                    "signals": "; ".join(sigs) if isinstance(sigs, list) else str(sigs),
                }
            )


def merge_l25_into_candidates(
    *,
    candidates_path: Path,
    cache_path: Path,
    shard_dir: Path,
    sessions_prefix: Optional[Path] = DEFAULT_SESSIONS_PREFIX,
) -> Dict[str, Any]:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]
    z_cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    l25_map, l25_stats = collect_l25_results(shard_dir)

    newly_titled = 0
    newly_non_song = 0
    perf_counter: Counter[str] = Counter()
    src_counter: Counter[str] = Counter()

    for idx, c in enumerate(candidates):
        z_info = z_cache.get(str(idx)) or {}
        if z_info:
            c["z_host_ratio"] = z_info.get("host_ratio", -1.0)
            c["z_lyrics_sample"] = z_info.get("lyrics_snippet", "")
        else:
            c.setdefault("z_host_ratio", -1.0)
            c.setdefault("z_lyrics_sample", "")

        l25 = l25_map.get(idx)
        if l25:
            perf = l25["perform_type"]
            c["perform_type"] = perf
            if perf == "non_song":
                c["llm_is_song"] = "0"
                newly_non_song += 1
            elif perf in ("host_sing", "playback", "viewer_sing"):
                c["llm_is_song"] = "1"
                if not c.get("pred_title") and l25["l25_title"]:
                    c["pred_title"] = l25["l25_title"]
                    c["pred_artist"] = l25["l25_artist"]
                    c["pred_note"] = l25["l25_note"]
                    c["pred_confidence"] = l25["l25_conf"] or "M"
                    c["pred_source"] = "l25_zlyrics"
                    newly_titled += 1
                elif l25["l25_note"] and not c.get("pred_note"):
                    c["pred_note"] = l25["l25_note"]
        else:
            # 保留已有 perform_type 推理（对已有 L1/L2 条目做清晰默认分类）
            if not c.get("perform_type"):
                if str(c.get("llm_is_song") or "") == "0":
                    c["perform_type"] = "non_song"
                elif "播歌" in str(c.get("pred_note") or "") or "BGM" in str(c.get("pred_note") or "").upper():
                    c["perform_type"] = "playback"
                elif "水友" in str(c.get("pred_note") or ""):
                    c["perform_type"] = "viewer_sing"
                elif c.get("pred_title"):
                    c["perform_type"] = "host_sing"
                else:
                    c["perform_type"] = "unknown"

        perf_counter[c["perform_type"]] += 1
        src_counter[str(c.get("pred_source") or "none")] += 1

    summary = {
        "total_candidates": len(candidates),
        "pred_titled_total": sum(1 for c in candidates if c.get("pred_title")),
        "l25_newly_titled": newly_titled,
        "l25_newly_non_song": newly_non_song,
        "pred_by_source": dict(src_counter),
        "perform_type_dist": dict(perf_counter),
        "llm_is_song_dist": dict(Counter(str(c.get("llm_is_song") or "") for c in candidates)),
        "host_sing_total": perf_counter.get("host_sing", 0),
        "host_sing_titled": sum(1 for c in candidates if c.get("perform_type") == "host_sing" and c.get("pred_title")),
        "l25_file_stats": l25_stats,
    }
    payload.setdefault("summary", {})["l25_enrichment"] = summary
    candidates_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(candidates, candidates_path.with_suffix(".csv"))

    if sessions_prefix is not None:
        sess_cands = [c for c in candidates if c.get("is_song_session")]
        sess_payload = {
            "summary": {
                "total_candidates": len(sess_cands),
                "pred_titled_total": sum(1 for c in sess_cands if c.get("pred_title")),
                "pred_by_source": dict(Counter(str(c.get("pred_source") or "none") for c in sess_cands)),
                "perform_type_dist": dict(Counter(str(c.get("perform_type") or "unknown") for c in sess_cands)),
            },
            "candidates": sess_cands,
        }
        sessions_prefix.with_suffix(".json").write_text(
            json.dumps(sess_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_csv(sess_cands, sessions_prefix.with_suffix(".csv"))
        summary["song_sessions_total"] = len(sess_cands)
        summary["song_sessions_titled"] = sess_payload["summary"]["pred_titled_total"]

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="漏斗 L2.5：Z 盘冷备原始歌词提取、分片与合并回写")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("prepare", help="从 Z 盘只读提取歌词缓存并生成紧凑 L2.5 分片")
    p_ext.add_argument("--candidates", type=str, default=str(DEFAULT_CANDIDATES))
    p_ext.add_argument("--z-db", type=str, default=str(DEFAULT_Z_DB))
    p_ext.add_argument("--cache", type=str, default=str(DEFAULT_CACHE))
    p_ext.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))
    p_ext.add_argument("--chunk-size", type=int, default=185)
    p_ext.add_argument("--force-z", action="store_true")

    p_stat = sub.add_parser("status", help="检查 L2.5 分片完成度")
    p_stat.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))

    p_mrg = sub.add_parser("merge", help="合并 L2.5 结果回写原 CSV/JSON")
    p_mrg.add_argument("--candidates", type=str, default=str(DEFAULT_CANDIDATES))
    p_mrg.add_argument("--cache", type=str, default=str(DEFAULT_CACHE))
    p_mrg.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))
    p_mrg.add_argument("--sessions-prefix", type=str, default=str(DEFAULT_SESSIONS_PREFIX))

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        extract_from_z_backup(
            candidates_path=Path(args.candidates),
            z_db_path=Path(args.z_db),
            cache_path=Path(args.cache),
            force=args.force_z,
        )
        m = prepare_l25_shards(
            candidates_path=Path(args.candidates),
            cache_path=Path(args.cache),
            shard_dir=Path(args.shard_dir),
            chunk_size=args.chunk_size,
        )
        print(
            f"[L2.5 prepare] todo={m['todo_count']} | skipped_empty={m['skipped_empty_lyrics']} | shards={m['shard_count']}",
            flush=True,
        )
        return 0

    if args.cmd == "status":
        shard_dir = Path(args.shard_dir)
        manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
        l25_map, stats = collect_l25_results(shard_dir)
        expected = {i for s in manifest["shards"] for i in s["ids"]}
        missing = sorted(expected - set(l25_map.keys()))
        print(
            f"[L2.5 status] expected={len(expected)} | parsed={len(l25_map)} | "
            f"missing={len(missing)} | bad_lines={stats['total_bad']} | out_files={stats['files']}"
        )
        return 0

    if args.cmd == "merge":
        summary = merge_l25_into_candidates(
            candidates_path=Path(args.candidates),
            cache_path=Path(args.cache),
            shard_dir=Path(args.shard_dir),
            sessions_prefix=Path(args.sessions_prefix) if args.sessions_prefix else None,
        )
        print("=== L2.5 Z 盘歌词合并回写汇总 ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
