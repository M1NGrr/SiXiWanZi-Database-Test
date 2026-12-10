r"""漏斗 L2 极简分片打包与合并回写工具（专为子 Agent 省 Token 并行批处理设计）.

功能：
  1. `prepare`：读取 `song_candidates.json` 与 L1 结果 `l1_enriched.json`，过滤掉 L1 已高置信确认的条目，
     按场次顺序将剩余条目打包为超紧凑管道分隔分片（`data/tmp_asr/l2_shards/in_XX.txt`），
     大幅压缩 input/output token（比 JSON 节省约 65%~75%）；
  2. `status`：检查每个分片的完成进度、已解析 ID 数与遗漏/格式异常行；
  3. `merge`：将 L1 评论时间轴 + L2 子 Agent 输出 + 正则初猜按优先级融合，
     直接回写到原始的 `data/tmp_asr/song_candidates.csv/.json`，
     并同步刷新 `data/tmp_asr/song_sessions_candidates.csv/.json`。

输入分片行格式（无冗余字段名）：
  ID|UP|SESS|DUR|TITLE|BEFORE|AFTER|CUE

子 Agent 输出行格式（`out_XX.tsv`，仅 6 列，省 70% output tokens）：
  ID|IS_SONG|TITLE|ARTIST|NOTE|CONF
  - IS_SONG: 1=唱歌, 0=明显非歌曲(挂机/静音/游戏/纯聊), ?=不确定
  - TITLE  : 规范歌名（前后文与评论无可靠线索则留空，绝不瞎猜）
  - ARTIST : 原唱（已知则填，不确定留空）
  - NOTE   : 清唱/半首/合唱/片段/翻唱等（无则留空）
  - CONF   : H=高置信, M=中置信, U=无歌名线索
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CANDIDATES = PROJECT_ROOT / "data" / "tmp_asr" / "song_candidates.json"
DEFAULT_SESSIONS_PREFIX = PROJECT_ROOT / "data" / "tmp_asr" / "song_sessions_candidates"
DEFAULT_L1 = PROJECT_ROOT / "data" / "tmp_asr" / "l1_enriched.json"
DEFAULT_SHARD_DIR = PROJECT_ROOT / "data" / "tmp_asr" / "l2_shards"

_RE_PIPE_CLEAN = re.compile(r"[\r\n\t|]+")
_RE_TITLE_STRIP = re.compile(r"^[《「“\"']+|[》」”\"']+$")


def _clean_cell(text: str, max_len: int) -> str:
    s = _RE_PIPE_CLEAN.sub(" ", (text or "")).strip()
    s = re.sub(r"\s+", " ", s)
    if len(s) > max_len:
        return s[:max_len]
    return s


def _clean_tail(text: str, max_len: int) -> str:
    """保留紧贴歌曲开头（最靠近右端）的报幕上下文."""
    s = _RE_PIPE_CLEAN.sub(" ", (text or "")).strip()
    s = re.sub(r"\s+", " ", s)
    if len(s) > max_len:
        return s[-max_len:]
    return s


def _shorten_video_title(title: str) -> str:
    s = (title or "").replace("【直播回放】", "").strip()
    s = re.sub(r"\s*20\d{2}年\d{1,2}月\d{1,2}日\d{1,2}点场\s*$", "", s)
    return _clean_cell(s, 26)


def parse_l2_output_lines(text: str) -> Tuple[Dict[int, Dict[str, str]], List[str]]:
    """解析子 Agent 产出的紧凑管道格式输出，容错处理 Markdown 代码块与空行."""
    parsed: Dict[int, Dict[str, str]] = {}
    bad_lines: List[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        # 跳过表头行
        if line.upper().startswith("ID|"):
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

        # 允许模型省略末尾空列
        while len(parts) < 6:
            parts.append("")
        is_song = parts[1].upper()
        if is_song not in ("1", "0", "?"):
            is_song = "1" if is_song in ("TRUE", "YES", "Y", "SONG") else ("0" if is_song in ("FALSE", "NO", "N") else "?")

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
            "llm_is_song": is_song,
            "llm_title": title,
            "llm_artist": artist,
            "llm_note": note,
            "llm_conf": conf,
        }
    return parsed, bad_lines


def prepare_shards(
    *,
    candidates_path: Path,
    l1_path: Optional[Path],
    shard_dir: Path,
    chunk_size: int = 200,
    only_missing: bool = False,
) -> Dict[str, Any]:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]

    l1_matches: Dict[str, Dict[str, Any]] = {}
    if l1_path and l1_path.exists():
        l1_data = json.loads(l1_path.read_text(encoding="utf-8"))
        l1_matches = l1_data.get("matches") or {}

    existing_l2: Dict[int, Dict[str, str]] = {}
    if only_missing and shard_dir.exists():
        for fp in sorted(shard_dir.glob("out_*.tsv")):
            p, _ = parse_l2_output_lines(fp.read_text(encoding="utf-8", errors="ignore"))
            existing_l2.update(p)

    # 收集待 L2 处理条目（跳过 L1 已高置信确认的条目，保留同场次顺序）
    todo_items: List[Tuple[int, Dict[str, Any], str]] = []
    skipped_l1 = 0
    skipped_done = 0
    for idx, c in enumerate(candidates):
        m = l1_matches.get(str(idx))
        if m and m.get("l1_confirmed") and m.get("l1_title"):
            skipped_l1 += 1
            continue
        if only_missing and idx in existing_l2:
            skipped_done += 1
            continue
        cue = str((m or {}).get("comment_cue") or "")
        todo_items.append((idx, c, cue))

    # 按 (bvid, page, start_sec) 排序，确保同场歌回连在一起
    todo_items.sort(key=lambda x: (str(x[1]["pub_date"]), str(x[1]["bvid"]), int(x[1]["page"]), float(x[1]["start_sec"])))

    shard_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧的 in_*.txt（除非 only_missing 写 retry_*.txt）
    prefix = "retry" if only_missing else "in"
    if not only_missing:
        for old in shard_dir.glob("in_*.txt"):
            old.unlink(missing_ok=True)

    # 尽量在 bvid 边界切分分片，不拆散同一场直播
    shards: List[List[Tuple[int, Dict[str, Any], str]]] = []
    cur: List[Tuple[int, Dict[str, Any], str]] = []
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
        in_file = shard_dir / f"{prefix}_{s_idx:02d}.txt"
        out_file = shard_dir / f"out_{prefix}_{s_idx:02d}.tsv" if only_missing else shard_dir / f"out_{s_idx:02d}.tsv"
        lines = ["ID|UP|SESS|DUR|TITLE|BEFORE|AFTER|CUE"]
        for cand_id, c, cue in group:
            row = "|".join(
                [
                    str(cand_id),
                    str(c.get("up_name") or ""),
                    "1" if c.get("is_song_session") else "0",
                    str(int(round(float(c.get("duration_sec") or 0)))),
                    _shorten_video_title(str(c.get("video_title") or "")),
                    _clean_tail(str(c.get("before_text") or ""), 130),
                    _clean_cell(str(c.get("after_text") or ""), 95),
                    _clean_cell(cue, 50),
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
        "total_candidates": len(candidates),
        "skipped_l1_confirmed": skipped_l1,
        "skipped_already_done": skipped_done,
        "todo_count": len(todo_items),
        "shard_count": len(manifest_shards),
        "shards": manifest_shards,
    }
    manifest_name = "retry_manifest.json" if only_missing else "manifest.json"
    (shard_dir / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def collect_l2_results(shard_dir: Path) -> Tuple[Dict[int, Dict[str, str]], Dict[str, Any]]:
    merged: Dict[int, Dict[str, str]] = {}
    total_bad = 0
    file_stats: List[Dict[str, Any]] = []
    for fp in sorted(shard_dir.glob("out_*.tsv")):
        p, bad = parse_l2_output_lines(fp.read_text(encoding="utf-8", errors="ignore"))
        merged.update(p)
        total_bad += len(bad)
        file_stats.append({"file": fp.name, "parsed": len(p), "bad": len(bad)})
    return merged, {"files": len(file_stats), "total_parsed": len(merged), "total_bad": total_bad}


def _write_enriched_csv(candidates: Sequence[Dict[str, Any]], csv_path: Path) -> None:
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
        "llm_is_song",
        "l1_title",
        "guessed_title",
        "video_title",
        "before_text",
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
                    "llm_is_song": c.get("llm_is_song", ""),
                    "l1_title": c.get("l1_title", ""),
                    "guessed_title": c.get("guessed_title", ""),
                    "video_title": c.get("video_title", ""),
                    "before_text": c.get("before_text", ""),
                    "after_text": c.get("after_text", ""),
                    "comment_cue": c.get("comment_cue", ""),
                    "bilibili_url": c.get("bilibili_url", ""),
                    "is_song_session": "1" if c.get("is_song_session") else "0",
                    "ast_spans": "" if c.get("ast_spans") is None else c.get("ast_spans"),
                    "ast_deleted_subs": "" if c.get("ast_deleted_subs") is None else c.get("ast_deleted_subs"),
                    "signals": "; ".join(sigs) if isinstance(sigs, list) else str(sigs),
                }
            )


def merge_and_write_back(
    *,
    candidates_path: Path,
    l1_path: Optional[Path],
    shard_dir: Path,
    sessions_prefix: Optional[Path] = DEFAULT_SESSIONS_PREFIX,
) -> Dict[str, Any]:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]

    l1_matches: Dict[str, Dict[str, Any]] = {}
    if l1_path and l1_path.exists():
        l1_matches = (json.loads(l1_path.read_text(encoding="utf-8")).get("matches")) or {}

    l2_map, l2_stats = collect_l2_results(shard_dir)

    src_counter: Counter[str] = Counter()
    is_song_counter: Counter[str] = Counter()
    conf_counter: Counter[str] = Counter()
    missing_l2 = 0

    for idx, c in enumerate(candidates):
        m = l1_matches.get(str(idx)) or {}
        l1_confirmed = bool(m.get("l1_confirmed"))
        l1_title = str(m.get("l1_title") or "")
        comment_cue = str(m.get("comment_cue") or "")
        l2 = l2_map.get(idx)

        if not l1_confirmed and l2 is None:
            missing_l2 += 1

        llm_is_song = l2["llm_is_song"] if l2 else ("1" if l1_confirmed else "")
        llm_title = l2["llm_title"] if l2 else ""
        llm_artist = l2["llm_artist"] if l2 else ""
        llm_note = l2["llm_note"] if l2 else ""
        llm_conf = l2["llm_conf"] if l2 else ""
        regex_title = str(c.get("guessed_title") or "")

        # 融合优先级：L1高置信课代表 > L2(H/M且非非歌曲) > 正则初猜(仅当L2未判非歌曲且未覆盖)
        if l1_confirmed and l1_title:
            pred_title = l1_title
            pred_artist = llm_artist
            pred_note = llm_note
            pred_conf = "H"
            pred_source = "l1_comment"
        elif llm_title and llm_is_song != "0":
            pred_title = llm_title
            pred_artist = llm_artist
            pred_note = llm_note
            pred_conf = llm_conf or "M"
            pred_source = "l2_llm"
        elif regex_title and llm_is_song == "":
            # 仅当尚未跑 L2 时回退正则；若 L2 已审阅并判定无有效歌名或非歌曲，不把噪音正则放回去
            pred_title = regex_title
            pred_artist = ""
            pred_note = ""
            pred_conf = "L"
            pred_source = "regex"
        else:
            pred_title = ""
            pred_artist = ""
            pred_note = llm_note
            pred_conf = "U"
            pred_source = "none"

        c["l1_title"] = l1_title
        c["comment_cue"] = comment_cue
        c["llm_is_song"] = llm_is_song
        c["pred_title"] = pred_title
        c["pred_artist"] = pred_artist
        c["pred_note"] = pred_note
        c["pred_confidence"] = pred_conf
        c["pred_source"] = pred_source

        src_counter[pred_source] += 1
        is_song_counter[llm_is_song or "unlabeled"] += 1
        conf_counter[pred_conf] += 1

    enrich_summary = {
        "total_candidates": len(candidates),
        "pred_titled_total": sum(1 for c in candidates if c["pred_title"]),
        "pred_by_source": dict(src_counter),
        "pred_by_confidence": dict(conf_counter),
        "llm_is_song_dist": dict(is_song_counter),
        "missing_l2_count": missing_l2,
        "l2_file_stats": l2_stats,
    }
    payload["summary"]["enrichment"] = enrich_summary

    # 回写原 JSON 与原 CSV
    candidates_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_enriched_csv(candidates, candidates_path.with_suffix(".csv"))

    # 同步刷新 song_sessions_candidates.json & .csv
    if sessions_prefix is not None:
        sess_cands = [c for c in candidates if c.get("is_song_session")]
        sess_payload = {
            "summary": {
                "total_candidates": len(sess_cands),
                "pred_titled_total": sum(1 for c in sess_cands if c["pred_title"]),
                "pred_by_source": dict(Counter(c["pred_source"] for c in sess_cands)),
                "llm_is_song_dist": dict(Counter(c["llm_is_song"] or "unlabeled" for c in sess_cands)),
            },
            "candidates": sess_cands,
        }
        sessions_prefix.with_suffix(".json").write_text(
            json.dumps(sess_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_enriched_csv(sess_cands, sessions_prefix.with_suffix(".csv"))
        enrich_summary["song_sessions_total"] = len(sess_cands)
        enrich_summary["song_sessions_titled"] = sess_payload["summary"]["pred_titled_total"]

    return enrich_summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="L2 子 Agent 极简分片打包与合并回写工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="生成紧凑 L2 输入分片")
    p_prep.add_argument("--candidates", type=str, default=str(DEFAULT_CANDIDATES))
    p_prep.add_argument("--l1", type=str, default=str(DEFAULT_L1))
    p_prep.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))
    p_prep.add_argument("--chunk-size", type=int, default=200)
    p_prep.add_argument("--only-missing", action="store_true")

    p_stat = sub.add_parser("status", help="检查 L2 分片完成情况")
    p_stat.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))

    p_merge = sub.add_parser("merge", help="合并 L1+L2 结果并回写原表格")
    p_merge.add_argument("--candidates", type=str, default=str(DEFAULT_CANDIDATES))
    p_merge.add_argument("--l1", type=str, default=str(DEFAULT_L1))
    p_merge.add_argument("--shard-dir", type=str, default=str(DEFAULT_SHARD_DIR))
    p_merge.add_argument("--sessions-prefix", type=str, default=str(DEFAULT_SESSIONS_PREFIX))

    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        m = prepare_shards(
            candidates_path=Path(args.candidates),
            l1_path=Path(args.l1) if args.l1 else None,
            shard_dir=Path(args.shard_dir),
            chunk_size=args.chunk_size,
            only_missing=args.only_missing,
        )
        print(
            f"[L2 prepare] total={m['total_candidates']} | skipped_l1={m['skipped_l1_confirmed']} | "
            f"skipped_done={m['skipped_already_done']} | todo={m['todo_count']} | shards={m['shard_count']}"
        )
        return 0

    if args.cmd == "status":
        shard_dir = Path(args.shard_dir)
        manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
        l2_map, stats = collect_l2_results(shard_dir)
        expected_ids = {i for s in manifest["shards"] for i in s["ids"]}
        missing = sorted(expected_ids - set(l2_map.keys()))
        print(
            f"[L2 status] expected={len(expected_ids)} | parsed={len(l2_map)} | "
            f"missing={len(missing)} | bad_lines={stats['total_bad']} | out_files={stats['files']}"
        )
        return 0

    if args.cmd == "merge":
        summary = merge_and_write_back(
            candidates_path=Path(args.candidates),
            l1_path=Path(args.l1) if args.l1 else None,
            shard_dir=Path(args.shard_dir),
            sessions_prefix=Path(args.sessions_prefix) if args.sessions_prefix else None,
        )
        print("=== L1 + L2 合并回写汇总 ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
