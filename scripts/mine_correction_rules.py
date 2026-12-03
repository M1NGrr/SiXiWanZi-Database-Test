r"""全库只读同音错词挖掘 + 人工校对历史提炼（AI 错词巡检打包脚本，WAL 安全并发）.

用法：
  # 1. 常规同音探针扫描（仅内置探针表）
  .\.venv\Scripts\python.exe scripts\mine_correction_rules.py --min-hits 15

  # 2. AI 错词巡检一键打包（内置探针 + 人工改字 subtitle_edits 候选 + 每条抽样 15 句语境 + 拼音/热词摘要）
  .\.venv\Scripts\python.exe scripts\mine_correction_rules.py --ai-audit
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sixiwanzi_corpus.config import load_config
from sixiwanzi_corpus.db import CorpusDB
from sixiwanzi_corpus.normalizer import (
    DEFAULT_RULES_PATH,
    extract_manual_edit_candidates,
    get_correction_rules,
)
from sixiwanzi_corpus.tokenizer import build_fts_query

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    lazy_pinyin = None
    Style = None

DEFAULT_PROBES: Dict[str, List[str]] = {
    "四禧丸子": ["四喜丸子", "四西丸子", "思西丸子", "四喜玩子", "四禧玩子", "四喜湾子"],
    "沐霂": ["木木", "沐沐", "沐霖", "幕幕", "穆穆", "慕慕", "目目", "沐木", "慕木"],
    "小沐标": ["小目标", "小木标", "小目表", "小木表", "小沐表", "小慕标"],
    "大沐博士": ["大木博士", "大幕博士", "大目博士", "大慕博士"],
    "又神": ["佑神", "右神", "幼神", "柚神", "诱神", "游神", "优神", "友神"],
    "酥酥又": ["苏苏又", "酥酥油", "苏苏油", "素素又", "素素友", "酥酥友", "苏苏有", "酥酥有", "叔叔又"],
    "恬豆": ["甜豆", "田豆", "添豆", "恬逗", "甜逗", "天豆", "舔豆"],
    "恬豆包": ["甜豆包", "田豆包", "添豆包", "天豆包", "舔豆包", "甜豆宝", "天豆宝"],
    "梨安": ["李安", "黎安", "离安", "丽安", "利安", "莉安", "立安", "里安", "璃安"],
    "向心梨": ["向心力", "向心里", "向心理", "向心离", "相信里", "相心里", "像心理", "象心里", "想心里"],
    "肥梨": ["肥狸", "肥里", "肥离", "肥力"],
    "大梨老师": ["大理老师", "大力老师", "大李老师", "大黎老师"],
    "上舰": ["上剑", "上见", "上建", "上健"],
    "舰长": ["建长", "健长", "剑长", "见长"],
    "虚环": ["虚幻", "徐环", "续环"],
    "虚拟区": ["虚拟去", "去年去"],
    "猫猫币": ["猫猫臂", "猫猫壁"],
    "提督": ["提都", "提度"],
    "弹幕": ["弹目", "弹木"],
}


def _pinyin_hint(term: str) -> str:
    if lazy_pinyin is None or not term:
        return ""
    try:
        return " ".join(lazy_pinyin(term, style=Style.NORMAL))
    except Exception:
        return ""


def _sample_probe_contexts(conn: sqlite3.Connection, variant: str, fq: str, limit: int) -> List[Dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT s.up_name, s.bvid, s.page, s.pub_date, s.content
          FROM subtitles_fts f
          CROSS JOIN subtitles s ON s.id = f.rowid
         WHERE subtitles_fts MATCH ?
           AND s.is_visible = 1
         LIMIT ?
        """,
        (fq, max(limit * 4, 30)),
    ).fetchall()
    picked: List[Dict[str, Any]] = []
    seen_bvid = set()
    fallback: List[Dict[str, Any]] = []
    for up_name, bvid, page, pub_date, content in rows:
        txt = str(content)
        if variant not in txt:
            continue
        item = {
            "up_name": str(up_name),
            "bvid": str(bvid),
            "page": int(page),
            "pub_date": str(pub_date or ""),
            "content": txt,
        }
        if item["bvid"] not in seen_bvid and len(picked) < limit:
            seen_bvid.add(item["bvid"])
            picked.append(item)
        else:
            fallback.append(item)
    for it in fallback:
        if len(picked) >= limit:
            break
        picked.append(it)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="全库只读同音错词自动挖掘 + 人工改字巡检打包工具")
    parser.add_argument("--min-hits", type=int, default=15, help="内置同音探针的最小命中条数阈值（默认 15）")
    parser.add_argument("--include-edits", action="store_true", help="同时从 subtitle_edits 提炼未入表人工改字候选并抽样全库语境")
    parser.add_argument("--min-edits", type=int, default=1, help="人工改字候选的最少修改次数阈值（默认 1）")
    parser.add_argument("--include-single-char", action="store_true", help="人工改字候选中是否包含单字改动")
    parser.add_argument("--sample-size", type=int, default=0, help="每条候选抽样的全库语境条数（常规默认 3；--ai-audit 默认 15）")
    parser.add_argument("--no-probes", action="store_true", help="跳过内置探针表，仅提炼人工改字候选")
    parser.add_argument(
        "--ai-audit",
        action="store_true",
        help="AI 错词巡检一键模式（等价 --include-edits --sample-size 15，默认输出 data\\tmp_asr\\ai_rule_audit.json）",
    )
    parser.add_argument("--out", help="可选：导出 JSON 报告路径")
    args = parser.parse_args()

    include_edits = bool(args.include_edits or args.ai_audit)
    sample_size = int(args.sample_size) if args.sample_size > 0 else (15 if args.ai_audit else 3)
    out_path = args.out or (str(PROJECT_ROOT / "data" / "tmp_asr" / "ai_rule_audit.json") if args.ai_audit else None)

    cfg = load_config()
    rules_raw = json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8")) if DEFAULT_RULES_PATH.exists() else {}
    existing_probes = {
        p for r in rules_raw.get("replace_rules", []) for p in (r.get("fts_probes") or [])
    }
    existing_fuzzy = {w for grp in rules_raw.get("fuzzy_groups", []) for w in grp}

    probe_report: Dict[str, List[Dict[str, Any]]] = {}
    if not args.no_probes:
        conn = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
        try:
            for target, variants in DEFAULT_PROBES.items():
                items: List[Dict[str, Any]] = []
                for v in variants:
                    fq = build_fts_query(v)
                    if not fq:
                        continue
                    cnt = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM subtitles_fts WHERE subtitles_fts MATCH ?", (fq,)
                        ).fetchone()[0]
                    )
                    if cnt < args.min_hits:
                        continue
                    ctx_samples = _sample_probe_contexts(conn, v, fq, limit=sample_size)
                    status = (
                        "in_replace"
                        if v in existing_probes
                        else ("in_fuzzy" if v in existing_fuzzy else "NEW_CANDIDATE")
                    )
                    entry: Dict[str, Any] = {
                        "variant": v,
                        "hits": cnt,
                        "status": status,
                        "samples": [c["content"] for c in ctx_samples[:3]],
                    }
                    if args.ai_audit or sample_size > 3:
                        entry["context_samples"] = ctx_samples
                    items.append(entry)
                if items:
                    items.sort(key=lambda x: int(x["hits"]), reverse=True)
                    probe_report[target] = items
                    print(f"\n=== [探针: {target}] ===")
                    for it in items:
                        print(
                            f"  {it['variant']:<8s} {it['hits']:>6d}  [{it['status']:<13s}]  "
                            f"{' || '.join(it['samples'])[:96]}"
                        )
        finally:
            conn.close()

    edit_report: Dict[str, Any] = {}
    if include_edits:
        db = CorpusDB(cfg.db_path)
        edit_report = extract_manual_edit_candidates(
            db,
            rules_path=DEFAULT_RULES_PATH,
            min_edits=args.min_edits,
            include_single_char=args.include_single_char,
            include_existing=False,
            include_ignored=False,
            count_corpus_hits=True,
            corpus_sample_limit=sample_size,
            max_candidates=100,
        )
        for item in edit_report.get("items", []):
            item["wrong_pinyin"] = _pinyin_hint(item["wrong"])
            item["right_pinyin"] = _pinyin_hint(item["right"])
            item["same_pinyin"] = bool(
                item["wrong_pinyin"] and item["wrong_pinyin"] == item["right_pinyin"]
            )

        print(
            f"\n=== [人工改字候选池 (subtitle_edits)] "
            f"扫描 {edit_report.get('total_edits_scanned', 0)} 条有效改字 | "
            f"待审 {edit_report.get('candidate_count', 0)} 条 | "
            f"隐藏单字 {edit_report.get('hidden_single_char_count', 0)} 条 ==="
        )
        for item in edit_report.get("items", []):
            hits = item.get("corpus_hits")
            hit_str = f"{hits}{'+' if item.get('corpus_hits_capped') else ''}" if hits is not None else "-"
            py_tag = "同音" if item.get("same_pinyin") else "异音/词"
            sample_preview = ""
            if item.get("examples"):
                ex0 = item["examples"][0]
                sample_preview = f"{ex0['old']} -> {ex0['new']}"
            print(
                f"  {item['wrong']} -> {item['right']}  "
                f"[改{item['edit_count']}次 | 全库待修:{hit_str} | {py_tag}]  {sample_preview[:80]}"
            )

    if out_path:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if include_edits:
            rules_meta = get_correction_rules(DEFAULT_RULES_PATH)
            payload: Dict[str, Any] = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "db_path": str(cfg.db_path),
                "rules_version": rules_meta["version"],
                "replace_rules_count": rules_meta["replace_rules_count"],
                "fuzzy_groups_count": rules_meta["fuzzy_groups_count"],
                "sample_size": sample_size,
                "manual_edit_candidates": edit_report,
                "probe_candidates": probe_report,
            }
            out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            out_file.write_text(json.dumps(probe_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] 巡检报告已写入: {out_file}")


if __name__ == "__main__":
    main()
