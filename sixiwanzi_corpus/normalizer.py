"""四禧丸子专有名词纠错归一化引擎 + 搜索同音/别名/数词模糊扩展器."""

from __future__ import annotations

import difflib
import json
import os
import re
import sqlite3
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .config import PROJECT_ROOT
from .db import CorpusDB
from .tokenizer import build_fts_query, tokenize_for_fts, tokenize_list

DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "correction_rules.json"
ProgressCallback = Callable[[str], None]
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REVERT_ID_RE = re.compile(r"#(\d+)")
_PUNCT_STRIP_CHARS = " \t\r\n，。！？、；：,.!?;:\"'“”‘’（）()【】[]《》<>~～…—-"
_NON_WORD_BOUNDARY_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>~～…—-]+")
_CN_EDGE_STOPCHARS = frozenset(
    "的得地了呢啊呀吧吗哦嗯哈呵嘻嘿哇哎诶是在有和与跟把被给让对从到就也都还很太最这那哪我你他她它来去说看听做作想会能要可不没"
)


@dataclass(frozen=True)
class CompiledReplaceRule:
    rule_id: str
    tier: int
    target: str
    regex: re.Pattern[str]
    fts_probes: Tuple[str, ...]
    up_names: Optional[frozenset[str]]
    min_pub_date: Optional[str] = None
    max_pub_date: Optional[str] = None


@dataclass(frozen=True)
class RulesBundle:
    replace_rules: Tuple[CompiledReplaceRule, ...]
    fuzzy_groups: Tuple[Tuple[str, ...], ...]
    fuzzy_lookup: Dict[str, Tuple[str, ...]]


@lru_cache(maxsize=8)
def _load_rules_cached(path_str: str, mtime_ns: int, size: int) -> RulesBundle:
    del mtime_ns, size
    rules_path = Path(path_str)
    if not rules_path.exists():
        return RulesBundle(replace_rules=(), fuzzy_groups=(), fuzzy_lookup={})
    raw = json.loads(rules_path.read_text(encoding="utf-8"))

    compiled: List[CompiledReplaceRule] = []
    for item in raw.get("replace_rules", []):
        flags = re.IGNORECASE if item.get("ignore_case") else 0
        up_list = item.get("up_names")
        compiled.append(
            CompiledReplaceRule(
                rule_id=str(item["id"]),
                tier=int(item.get("tier", 1)),
                target=str(item["target"]),
                regex=re.compile(str(item["pattern"]), flags),
                fts_probes=tuple(str(p) for p in item.get("fts_probes", []) if p),
                up_names=frozenset(up_list) if up_list else None,
                min_pub_date=str(item["min_pub_date"]).strip() if item.get("min_pub_date") else None,
                max_pub_date=str(item["max_pub_date"]).strip() if item.get("max_pub_date") else None,
            )
        )

    groups: List[Tuple[str, ...]] = []
    lookup: Dict[str, Set[str]] = {}
    for grp in raw.get("fuzzy_groups", []):
        cleaned_grp = tuple(str(x).strip() for x in grp if str(x).strip())
        if len(cleaned_grp) < 2:
            continue
        groups.append(cleaned_grp)
        for member in cleaned_grp:
            key = member.lower()
            bucket = lookup.setdefault(key, set())
            bucket.update(cleaned_grp)

    final_lookup = {k: tuple(sorted(v)) for k, v in lookup.items()}
    return RulesBundle(
        replace_rules=tuple(compiled),
        fuzzy_groups=tuple(groups),
        fuzzy_lookup=final_lookup,
    )


def load_rules(rules_path: Path = DEFAULT_RULES_PATH) -> RulesBundle:
    """加载纠错规则并按文件 mtime/size 自动缓存热重载（修改 JSON 无需重启服务）."""
    p = Path(rules_path)
    if not p.exists():
        return RulesBundle(replace_rules=(), fuzzy_groups=(), fuzzy_lookup={})
    st = p.stat()
    return _load_rules_cached(str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))


load_rules.cache_clear = _load_rules_cached.cache_clear  # type: ignore[attr-defined]


def _apply_compiled_rules(
    text: str,
    rules: Sequence[CompiledReplaceRule],
    *,
    up_name: Optional[str] = None,
    pub_date: Optional[str] = None,
) -> str:
    out = text
    for rule in rules:
        if rule.up_names is not None:
            if not up_name or up_name not in rule.up_names:
                continue
        if rule.min_pub_date is not None:
            if not pub_date or pub_date < rule.min_pub_date:
                continue
        if rule.max_pub_date is not None:
            if not pub_date or pub_date > rule.max_pub_date:
                continue
        if rule.regex.search(out):
            out = rule.regex.sub(rule.target, out)
    return out


def apply_domain_corrections(
    text: str,
    *,
    up_name: Optional[str] = None,
    pub_date: Optional[str] = None,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> str:
    """对单条字幕正文执行四禧丸子专有名词 Tier 1 & Tier 2 纠错（支持按 UP 主与日期范围约束，幂等安全）."""
    if not text:
        return text
    bundle = load_rules(rules_path)
    return _apply_compiled_rules(text, bundle.replace_rules, up_name=up_name, pub_date=pub_date)


_CN_DIGITS = "零一二三四五六七八九"
_CN_DIGIT_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "俩": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT_MAP = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_ARABIC_PERCENT_RE = re.compile(r"(\d{1,3})%")
_CN_PERCENT_RE = re.compile(r"百分之([零〇一二两三四五六七八九十百]{1,6})")
_ARABIC_INT_RE = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
_CN_NUM_RE = re.compile(r"[零〇一二两三四五六七八九十百千万]{1,7}")


def _int_to_cn_spoken(n: int) -> str:
    """将 0~99999 整数转为常见中文口语写法（如 12->十二, 1500->一千五百, 39->三十九）."""
    if n < 0 or n > 99999:
        return ""
    if n == 0:
        return "零"
    if n < 10:
        return _CN_DIGITS[n]
    if 10 <= n < 20:
        return "十" + ("" if n == 10 else _CN_DIGITS[n % 10])

    parts: List[str] = []
    units = ((10000, "万"), (1000, "千"), (100, "百"), (10, "十"), (1, ""))
    rem = n
    need_zero = False
    for val, unit in units:
        d = rem // val
        rem %= val
        if d > 0:
            if need_zero and parts:
                parts.append("零")
            parts.append(_CN_DIGITS[d] + unit)
            need_zero = False
        elif parts:
            need_zero = True
    return "".join(parts)


def _int_to_cn_digits(s: str) -> str:
    """逐位转中文数字（适用于年份 2026->二零二六 或编号 1128->一一二八）."""
    return "".join(_CN_DIGITS[int(ch)] for ch in s if ch.isdigit())


def _cn_to_int(cn: str) -> Optional[int]:
    """解析常见中文数字串（如 十二->12、一千五百->1500、二零二六->2026），无效则返回 None."""
    if not cn:
        return None
    # 纯逐位数字（无十百千万），如 二零二六 / 一一二八
    if not any(u in cn for u in _CN_UNIT_MAP):
        if len(cn) > 5 or not all(ch in _CN_DIGIT_MAP for ch in cn):
            return None
        if len(cn) == 1:
            return _CN_DIGIT_MAP[cn]
        return int("".join(str(_CN_DIGIT_MAP[ch]) for ch in cn))

    total = 0
    section = 0
    num = 0
    has_val = False
    for ch in cn:
        if ch in _CN_DIGIT_MAP:
            num = _CN_DIGIT_MAP[ch]
            has_val = True
        elif ch in _CN_UNIT_MAP:
            unit = _CN_UNIT_MAP[ch]
            if unit == 10000:
                section = (section + (num if has_val else 1)) * unit
                total += section
                section = 0
            else:
                section += (num if has_val else 1) * unit
            num = 0
            has_val = False
        else:
            return None
    val = total + section + num
    return val if 0 <= val <= 99999 else None


def expand_numeral_variants(term: str) -> List[str]:
    """生成中阿数字等价扩展词（如 39% <-> 百分之三十九，12点 <-> 十二点，1500 <-> 一千五百）.

    仅在词条包含数字或中文数词时触发，上限 4 个变体以防止 FTS5 表达式膨胀。
    """
    raw = (term or "").strip()
    if not raw:
        return []
    out: List[str] = [raw]
    seen: Set[str] = {raw.lower()}

    def _push(v: str) -> None:
        v = v.strip()
        if v and v.lower() not in seen and len(out) < 4:
            seen.add(v.lower())
            out.append(v)

    # 1. 百分比双向转换：39% <-> 百分之三十九
    m_pct = _ARABIC_PERCENT_RE.search(raw)
    if m_pct:
        val = int(m_pct.group(1))
        cn = _int_to_cn_spoken(val)
        if cn:
            _push(_ARABIC_PERCENT_RE.sub(f"百分之{cn}", raw, count=1))
    m_cnpct = _CN_PERCENT_RE.search(raw)
    if m_cnpct:
        val_opt = _cn_to_int(m_cnpct.group(1))
        if val_opt is not None:
            _push(_CN_PERCENT_RE.sub(f"{val_opt}%", raw, count=1))

    # 2. 阿拉伯整数 -> 中文口语 / 逐位读法（如 12点 -> 十二点，2026年 -> 二零二六年）
    m_ar = _ARABIC_INT_RE.search(raw)
    if m_ar and not m_pct:
        num_str = m_ar.group(1)
        val = int(num_str)
        if 1900 <= val <= 2099 or (len(num_str) >= 3 and num_str.startswith("0")):
            _push(_ARABIC_INT_RE.sub(_int_to_cn_digits(num_str), raw, count=1))
        spoken = _int_to_cn_spoken(val)
        if spoken:
            _push(_ARABIC_INT_RE.sub(spoken, raw, count=1))
        if len(num_str) == 4 and not (1900 <= val <= 2099):
            _push(_ARABIC_INT_RE.sub(_int_to_cn_digits(num_str), raw, count=1))

    _cn_unit_follow = "点分秒天年月日号个次遍块元毛角斤米岁级名层楼集期场倍成折"

    # 3. 中文数词 -> 阿拉伯数字（如 十二点 -> 12点，第一名 -> 第1名，一千五百 -> 1500）
    # 单字中文数字仅在带量词/序数词语境下转换，避免误伤“四禧丸子 / 又一 / 一起”等专有名词与日常词
    if not m_cnpct and not m_ar:
        m_cn = _CN_NUM_RE.search(raw)
        if m_cn:
            cn_sub = m_cn.group(0)
            s_pos, e_pos = m_cn.span()
            prev_ch = raw[s_pos - 1] if s_pos > 0 else ""
            next_ch = raw[e_pos] if e_pos < len(raw) else ""
            is_multi = len(cn_sub) >= 2
            has_quant_ctx = (prev_ch == "第") or (bool(next_ch) and next_ch in _cn_unit_follow)
            if is_multi or has_quant_ctx:
                val_opt = _cn_to_int(cn_sub)
                if val_opt is not None:
                    _push(raw[:s_pos] + str(val_opt) + raw[e_pos:])

    return out


def build_fuzzy_fts_query(
    raw_query: str,
    *,
    fuzzy: bool = True,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Tuple[str, Dict[str, List[str]]]:
    """构造 FTS5 查询表达式；fuzzy=True 时自动对同音/别称/Tier 3 歧义词及中阿数字做 OR 扩展.

    示例：
      - raw_query='四禧丸子' -> '("四 禧 丸 子" OR "四 喜 丸 子" ...)'
      - raw_query='39%' -> '("39" OR "百 分 之 三 十 九")'
      - raw_query='12点' -> '("12 点" OR "十 二 点")'
    """
    if not raw_query or not raw_query.strip():
        return "", {}
    if not fuzzy:
        return build_fts_query(raw_query), {}

    bundle = load_rules(rules_path)
    clauses: List[str] = []
    expanded_map: Dict[str, List[str]] = {}

    for part in raw_query.strip().split():
        variants = bundle.fuzzy_lookup.get(part.lower())
        if not variants:
            # 也尝试匹配去标点/小写后的形式（如 MUMU / mumu）
            norm_key = "".join(tokenize_list(part))
            variants = bundle.fuzzy_lookup.get(norm_key)

        combined: List[str] = [part]
        seen_raw: Set[str] = {part.lower()}
        if variants:
            for v in variants:
                if v.lower() not in seen_raw:
                    seen_raw.add(v.lower())
                    combined.append(v)
        for nv in expand_numeral_variants(part):
            if nv.lower() not in seen_raw:
                seen_raw.add(nv.lower())
                combined.append(nv)

        if len(combined) > 1:
            sub_phrases: List[str] = []
            seen_phrases: Set[str] = set()
            for v in combined:
                toks = tokenize_list(v)
                if not toks:
                    continue
                ph = " ".join(toks).replace('"', '""')
                if ph not in seen_phrases:
                    seen_phrases.add(ph)
                    sub_phrases.append(f'"{ph}"')
            if len(sub_phrases) > 1:
                clauses.append("(" + " OR ".join(sub_phrases) + ")")
                expanded_map[part] = combined
                continue
            if len(sub_phrases) == 1:
                clauses.append(sub_phrases[0])
                continue

        tokens = tokenize_list(part)
        if not tokens:
            continue
        phrase = " ".join(tokens).replace('"', '""')
        clauses.append(f'"{phrase}"')

    return " AND ".join(clauses), expanded_map


def run_corpus_normalization(
    db: CorpusDB,
    *,
    dry_run: bool = False,
    batch_size: int = 500,
    rules_path: Path = DEFAULT_RULES_PATH,
    only_rule_ids: Optional[Sequence[str]] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """利用现有 FTS5 倒排索引快速定位并批量修复存量数据库中的专有名词错词.

    特点：
      - 不全表扫描，只通过 FTS5 精确拉取候选行 ID（570 万行库仅需数秒定位）；
      - 按小批次（默认 500 行/事务）温和提交并让出锁，可与正在运行的 GPU 补录安全并发；
      - 幂等：支持反复执行（如补录结束后再跑一次，仅处理新增未修正行）；
      - 支持传入 only_rule_ids 仅针对单条/指定几条规则做极速局部清洗。
    """
    bundle = load_rules(rules_path)
    if only_rule_ids is not None:
        id_set = {str(x).strip() for x in only_rule_ids if str(x).strip()}
        active_rules = tuple(r for r in bundle.replace_rules if r.rule_id in id_set)
    else:
        active_rules = bundle.replace_rules
    t0 = time.perf_counter()

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    # 1. 利用 FTS5 倒排索引收集所有可能命中的 rowid
    candidate_ids: Set[int] = set()
    probe_stats: Dict[str, int] = {}

    with db.session() as conn:
        for rule in active_rules:
            rule_hits: Set[int] = set()
            for probe in rule.fts_probes:
                fts_q = build_fts_query(probe)
                if not fts_q:
                    continue
                clauses = ["subtitles_fts MATCH ?"]
                qparams: List[Any] = [fts_q]
                if rule.up_names:
                    ups = list(rule.up_names)
                    ph = ",".join("?" for _ in ups)
                    clauses.append(f"s.up_name IN ({ph})")
                    qparams.extend(ups)
                if rule.min_pub_date:
                    clauses.append("s.pub_date >= ?")
                    qparams.append(rule.min_pub_date)
                if rule.max_pub_date:
                    clauses.append("s.pub_date <= ?")
                    qparams.append(rule.max_pub_date)

                if len(clauses) > 1:
                    rows = conn.execute(
                        f"""
                        SELECT s.id
                          FROM subtitles_fts f
                          CROSS JOIN subtitles s ON s.id = f.rowid
                         WHERE {' AND '.join(clauses)}
                        """,
                        qparams,
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT rowid FROM subtitles_fts WHERE subtitles_fts MATCH ?",
                        (fts_q,),
                    ).fetchall()
                for r in rows:
                    rule_hits.add(int(r[0]))
            if rule_hits:
                probe_stats[f"{rule.rule_id}->{rule.target}"] = len(rule_hits)
                candidate_ids.update(rule_hits)

    sorted_ids = sorted(candidate_ids)
    emit(f"FTS5 快速初筛完成：共定位 {len(sorted_ids)} 条候选字幕（耗时 {time.perf_counter()-t0:.1f}s）")

    # 2. 逐批校验并执行（或 dry-run 预览）
    updated_count = 0
    dedup_deleted = 0
    unchanged_count = 0
    samples: List[Dict[str, str]] = []

    for offset in range(0, len(sorted_ids), batch_size):
        chunk = sorted_ids[offset : offset + batch_size]
        ph = ",".join("?" for _ in chunk)

        with db.session() as conn:
            rows = conn.execute(
                f"SELECT id, up_name, bvid, page, pub_date, content, content_locked FROM subtitles WHERE id IN ({ph})",
                chunk,
            ).fetchall()

            to_update: List[Tuple[str, str, int, str, int]] = []
            for r in rows:
                sid = int(r["id"])
                if int(r["content_locked"] or 0) == 1:
                    unchanged_count += 1
                    continue
                up_name = str(r["up_name"])
                pub_date = str(r["pub_date"] or "")
                old_text = str(r["content"])
                new_text = _apply_compiled_rules(
                    old_text, active_rules, up_name=up_name, pub_date=pub_date
                )
                if new_text == old_text:
                    unchanged_count += 1
                    continue
                if len(samples) < 15:
                    samples.append({"up": up_name, "old": old_text, "new": new_text})
                to_update.append((new_text, tokenize_for_fts(new_text), sid, str(r["bvid"]), int(r["page"])))

            if not dry_run and to_update:
                touched_parts = set()
                for new_text, new_fts, sid, bvid, page in to_update:
                    touched_parts.add((bvid, page))
                    try:
                        conn.execute(
                            "UPDATE subtitles SET content = ?, content_fts = ? WHERE id = ?",
                            (new_text, new_fts, sid),
                        )
                        updated_count += 1
                    except sqlite3.IntegrityError:
                        # 修正后若与同分 P 同时间点已存在的标准字幕完全重复，则安全去重删除
                        conn.execute("DELETE FROM subtitles WHERE id = ?", (sid,))
                        dedup_deleted += 1
                # 同步刷新受影响分 P 的 updated_at 与 line_count，确保增量同步能自动感知词表纠错改动
                for bvid, page in touched_parts:
                    conn.execute(
                        """
                        UPDATE videos
                           SET line_count = (SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?),
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ? AND page = ?
                        """,
                        (bvid, page, bvid, page),
                    )
            else:
                updated_count += len(to_update)

        # 温和让出写锁，不干扰后台并行的 GPU 补录进程
        if not dry_run and (offset + batch_size) < len(sorted_ids):
            time.sleep(0.01)

    elapsed = round(time.perf_counter() - t0, 2)
    emit(
        f"批量清洗{'预览' if dry_run else '落库'}完成："
        f"修正 {updated_count} 条，去重删除 {dedup_deleted} 条，保护未改 {unchanged_count} 条（总耗时 {elapsed}s）"
    )
    return {
        "dry_run": dry_run,
        "candidates": len(sorted_ids),
        "updated": updated_count,
        "dedup_deleted": dedup_deleted,
        "unchanged_protected": unchanged_count,
        "rule_candidate_counts": probe_stats,
        "samples": samples,
        "elapsed_sec": elapsed,
    }


def preview_literal_replace_rule(
    db: CorpusDB,
    wrong_term: str,
    right_term: str,
    *,
    sample_limit: int = 12,
) -> Dict[str, Any]:
    """预览一条「错词 -> 正确词」全局字面替换规则在当前数据库中的命中情况（跳过人工锁定行）."""
    wrong = (wrong_term or "").strip()
    right = (right_term or "").strip()
    if not wrong or not right:
        raise ValueError("错词与目标正确词均不能为空")
    if wrong == right:
        raise ValueError("错词与目标正确词不能相同")

    fts_q = build_fts_query(wrong)
    if not fts_q:
        raise ValueError("错词不包含可索引的有效字符")

    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.up_name, s.bvid, s.page, s.pub_date, s.content, s.content_locked
              FROM subtitles_fts f
              CROSS JOIN subtitles s ON s.id = f.rowid
             WHERE subtitles_fts MATCH ?
            """,
            (fts_q,),
        ).fetchall()

    matched_unlocked = 0
    locked_skipped = 0
    samples: List[Dict[str, str]] = []
    for r in rows:
        old_text = str(r["content"])
        if wrong not in old_text:
            continue
        if int(r["content_locked"] or 0) == 1:
            locked_skipped += 1
            continue
        matched_unlocked += 1
        if len(samples) < sample_limit:
            samples.append(
                {
                    "up": str(r["up_name"]),
                    "bvid": str(r["bvid"]),
                    "old": old_text,
                    "new": old_text.replace(wrong, right),
                }
            )

    return {
        "wrong_term": wrong,
        "right_term": right,
        "matched_count": matched_unlocked,
        "locked_skipped": locked_skipped,
        "samples": samples,
    }


def append_literal_replace_rule(
    wrong_term: str,
    right_term: str,
    *,
    note: str = "",
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """将高频错词安全追加到 config/correction_rules.json（若同 target 已存在自定义规则则合并）."""
    wrong = (wrong_term or "").strip()
    right = (right_term or "").strip()
    if not wrong or not right:
        raise ValueError("错词与目标正确词均不能为空")
    if wrong == right:
        raise ValueError("错词与目标正确词不能相同")

    if rules_path.exists():
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
    else:
        raw = {"version": "1.1", "description": "人工纠错规则表", "replace_rules": [], "fuzzy_groups": []}

    rules = raw.setdefault("replace_rules", [])
    escaped_wrong = re.escape(wrong)

    # 检查是否已存在完全一致的规则探针
    for r in rules:
        if str(r.get("target")) == right and wrong in (r.get("fts_probes") or []):
            return {"status": "exists", "rule_id": r.get("id"), "wrong_term": wrong, "right_term": right}

    # 查找是否已有同 target 的 manual 规则可以合并
    manual_id = f"manual_{abs(hash(right)) % 1000000}"
    merged = False
    for r in rules:
        if str(r.get("id", "")).startswith("manual_") and str(r.get("target")) == right:
            probes = list(r.get("fts_probes") or [])
            if wrong not in probes:
                probes.append(wrong)
            r["fts_probes"] = probes
            existing_pat = str(r.get("pattern") or "")
            parts = [p for p in existing_pat.split("|") if p]
            if escaped_wrong not in parts:
                parts.append(escaped_wrong)
            r["pattern"] = "|".join(parts)
            if note:
                r["note"] = note
            manual_id = str(r["id"])
            merged = True
            break

    if not merged:
        existing_ids = {str(r.get("id")) for r in rules}
        idx = 1
        while manual_id in existing_ids:
            manual_id = f"manual_{abs(hash(right)) % 1000000}_{idx}"
            idx += 1
        rules.append(
            {
                "id": manual_id,
                "tier": 1,
                "target": right,
                "pattern": escaped_wrong,
                "fts_probes": [wrong],
                "note": note or f"人工校对沉淀：{wrong} -> {right}",
            }
        )

    _save_raw_rules(raw, rules_path)
    return {"status": "added" if not merged else "merged", "rule_id": manual_id, "wrong_term": wrong, "right_term": right}


def _load_raw_rules(rules_path: Path = DEFAULT_RULES_PATH) -> Dict[str, Any]:
    p = Path(rules_path)
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw.setdefault("version", "1.3")
            raw.setdefault("description", "")
            raw.setdefault("replace_rules", [])
            raw.setdefault("fuzzy_groups", [])
            return raw
    return {
        "version": "1.3",
        "description": "四禧丸子专有名词与直播高频词纠错规则",
        "replace_rules": [],
        "fuzzy_groups": [],
    }


def _save_raw_rules(raw: Dict[str, Any], rules_path: Path = DEFAULT_RULES_PATH) -> None:
    p = Path(rules_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(raw, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".rules_", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(content)
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    load_rules.cache_clear()


def _normalize_replace_rule_dict(
    *,
    rule_id: str,
    target: str,
    pattern: str,
    fts_probes: Sequence[str],
    tier: int = 1,
    up_names: Optional[Sequence[str]] = None,
    min_pub_date: Optional[str] = None,
    max_pub_date: Optional[str] = None,
    ignore_case: bool = False,
    note: str = "",
) -> Tuple[Dict[str, Any], CompiledReplaceRule]:
    clean_id = (rule_id or "").strip()
    if not clean_id or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", clean_id):
        raise ValueError("规则 ID 仅支持 1~64 位字母、数字、下划线、点或连字符")

    clean_target = (target or "").strip()
    if not clean_target:
        raise ValueError("规范目标词（target）不能为空")

    clean_pattern = (pattern or "").strip()
    if not clean_pattern:
        raise ValueError("匹配正则（pattern）不能为空")

    tier_int = int(tier)
    if tier_int not in (1, 2):
        raise ValueError("规则层级（tier）仅支持 1 或 2")

    flags = re.IGNORECASE if ignore_case else 0
    try:
        compiled_re = re.compile(clean_pattern, flags)
    except re.error as exc:
        raise ValueError(f"正则表达式语法错误: {exc}") from exc

    if compiled_re.search("") is not None:
        raise ValueError("匹配正则不能匹配空字符串（防止全库误替换）")

    clean_probes: List[str] = []
    seen_probes: Set[str] = set()
    for p in fts_probes or []:
        ps = str(p).strip()
        if not ps or ps in seen_probes:
            continue
        if not build_fts_query(ps):
            raise ValueError(f"探针词 {ps!r} 不包含可索引的有效字符")
        seen_probes.add(ps)
        clean_probes.append(ps)
    if not clean_probes:
        raise ValueError("至少需要 1 个有效的 FTS5 探针词（fts_probes）")

    clean_ups: List[str] = []
    if up_names:
        seen_ups: Set[str] = set()
        for u in up_names:
            us = str(u).strip()
            if us and us not in seen_ups:
                seen_ups.add(us)
                clean_ups.append(us)

    min_d = (min_pub_date or "").strip() or None
    max_d = (max_pub_date or "").strip() or None
    if min_d and not _ISO_DATE_RE.match(min_d):
        raise ValueError("起始日期格式必须为 YYYY-MM-DD")
    if max_d and not _ISO_DATE_RE.match(max_d):
        raise ValueError("截止日期格式必须为 YYYY-MM-DD")
    if min_d and max_d and min_d > max_d:
        raise ValueError("起始日期不能晚于截止日期")

    rule_obj: Dict[str, Any] = {
        "id": clean_id,
        "tier": tier_int,
        "target": clean_target,
        "pattern": clean_pattern,
        "fts_probes": clean_probes,
    }
    if clean_ups:
        rule_obj["up_names"] = clean_ups
    if min_d:
        rule_obj["min_pub_date"] = min_d
    if max_d:
        rule_obj["max_pub_date"] = max_d
    if ignore_case:
        rule_obj["ignore_case"] = True
    clean_note = (note or "").strip()
    if clean_note:
        rule_obj["note"] = clean_note

    compiled = CompiledReplaceRule(
        rule_id=clean_id,
        tier=tier_int,
        target=clean_target,
        regex=compiled_re,
        fts_probes=tuple(clean_probes),
        up_names=frozenset(clean_ups) if clean_ups else None,
        min_pub_date=min_d,
        max_pub_date=max_d,
    )
    return rule_obj, compiled


def get_correction_rules(rules_path: Path = DEFAULT_RULES_PATH) -> Dict[str, Any]:
    """返回完整错词表结构（replace_rules + fuzzy_groups），供后台管理面板展示与编辑."""
    raw = _load_raw_rules(rules_path)
    replace_rules: List[Dict[str, Any]] = []
    for item in raw.get("replace_rules", []):
        if not isinstance(item, dict):
            continue
        replace_rules.append(
            {
                "id": str(item.get("id", "")),
                "tier": int(item.get("tier", 1)),
                "target": str(item.get("target", "")),
                "pattern": str(item.get("pattern", "")),
                "fts_probes": [str(x) for x in (item.get("fts_probes") or []) if str(x).strip()],
                "up_names": [str(x) for x in (item.get("up_names") or []) if str(x).strip()],
                "min_pub_date": str(item.get("min_pub_date") or ""),
                "max_pub_date": str(item.get("max_pub_date") or ""),
                "ignore_case": bool(item.get("ignore_case", False)),
                "note": str(item.get("note") or ""),
            }
        )

    fuzzy_groups: List[Dict[str, Any]] = []
    for idx, grp in enumerate(raw.get("fuzzy_groups", [])):
        if not isinstance(grp, list):
            continue
        terms = [str(x).strip() for x in grp if str(x).strip()]
        if terms:
            fuzzy_groups.append({"index": idx, "terms": terms})

    return {
        "version": str(raw.get("version") or "1.3"),
        "description": str(raw.get("description") or ""),
        "replace_rules_count": len(replace_rules),
        "fuzzy_groups_count": len(fuzzy_groups),
        "replace_rules": replace_rules,
        "fuzzy_groups": fuzzy_groups,
    }


def preview_replace_rule(
    db: CorpusDB,
    *,
    target: str,
    pattern: str,
    fts_probes: Sequence[str],
    tier: int = 1,
    up_names: Optional[Sequence[str]] = None,
    min_pub_date: Optional[str] = None,
    max_pub_date: Optional[str] = None,
    ignore_case: bool = False,
    sample_limit: int = 15,
) -> Dict[str, Any]:
    """按完整规则定义（支持正则/边界/成员/日期约束）预览在当前语料库中的命中与替换样例."""
    rule_obj, compiled = _normalize_replace_rule_dict(
        rule_id="preview_tmp",
        target=target,
        pattern=pattern,
        fts_probes=fts_probes,
        tier=tier,
        up_names=up_names,
        min_pub_date=min_pub_date,
        max_pub_date=max_pub_date,
        ignore_case=ignore_case,
    )

    candidate_ids: Set[int] = set()
    with db.session() as conn:
        for probe in compiled.fts_probes:
            fts_q = build_fts_query(probe)
            if not fts_q:
                continue
            clauses = ["subtitles_fts MATCH ?"]
            qparams: List[Any] = [fts_q]
            if compiled.up_names:
                ups = list(compiled.up_names)
                ph = ",".join("?" for _ in ups)
                clauses.append(f"s.up_name IN ({ph})")
                qparams.extend(ups)
            if compiled.min_pub_date:
                clauses.append("s.pub_date >= ?")
                qparams.append(compiled.min_pub_date)
            if compiled.max_pub_date:
                clauses.append("s.pub_date <= ?")
                qparams.append(compiled.max_pub_date)
            if len(clauses) > 1:
                rows = conn.execute(
                    f"""
                    SELECT s.id
                      FROM subtitles_fts f
                      CROSS JOIN subtitles s ON s.id = f.rowid
                     WHERE {' AND '.join(clauses)}
                    """,
                    qparams,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT rowid FROM subtitles_fts WHERE subtitles_fts MATCH ?",
                    (fts_q,),
                ).fetchall()
            for r in rows:
                candidate_ids.add(int(r[0]))

    sorted_ids = sorted(candidate_ids)
    matched_unlocked = 0
    locked_skipped = 0
    unchanged_protected = 0
    samples: List[Dict[str, Any]] = []

    for offset in range(0, len(sorted_ids), 500):
        chunk = sorted_ids[offset : offset + 500]
        ph = ",".join("?" for _ in chunk)
        with db.session() as conn:
            rows = conn.execute(
                f"SELECT id, up_name, bvid, page, pub_date, content, content_locked FROM subtitles WHERE id IN ({ph})",
                chunk,
            ).fetchall()
        for r in rows:
            old_text = str(r["content"])
            new_text = _apply_compiled_rules(
                old_text,
                (compiled,),
                up_name=str(r["up_name"]),
                pub_date=str(r["pub_date"] or ""),
            )
            if new_text == old_text:
                unchanged_protected += 1
                continue
            if int(r["content_locked"] or 0) == 1:
                locked_skipped += 1
                continue
            matched_unlocked += 1
            if len(samples) < sample_limit:
                samples.append(
                    {
                        "id": int(r["id"]),
                        "up": str(r["up_name"]),
                        "bvid": str(r["bvid"]),
                        "page": int(r["page"]),
                        "pub_date": str(r["pub_date"] or ""),
                        "old": old_text,
                        "new": new_text,
                    }
                )

    return {
        "rule": rule_obj,
        "candidate_count": len(sorted_ids),
        "matched_count": matched_unlocked,
        "locked_skipped": locked_skipped,
        "unchanged_protected": unchanged_protected,
        "samples": samples,
    }


def upsert_replace_rule(
    *,
    target: str,
    pattern: str,
    fts_probes: Sequence[str],
    rule_id: Optional[str] = None,
    existing_rule_id: Optional[str] = None,
    tier: int = 1,
    up_names: Optional[Sequence[str]] = None,
    min_pub_date: Optional[str] = None,
    max_pub_date: Optional[str] = None,
    ignore_case: bool = False,
    note: str = "",
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """新建或原地编辑一条自动替换规则并持久化到 config/correction_rules.json."""
    raw = _load_raw_rules(rules_path)
    rules: List[Dict[str, Any]] = list(raw.get("replace_rules") or [])
    existing_ids = {str(r.get("id")) for r in rules if isinstance(r, dict)}

    if existing_rule_id is not None:
        target_idx = next(
            (i for i, r in enumerate(rules) if isinstance(r, dict) and str(r.get("id")) == existing_rule_id),
            None,
        )
        if target_idx is None:
            raise KeyError(f"未找到规则: id={existing_rule_id}")
        final_id = (rule_id or existing_rule_id).strip()
        if final_id != existing_rule_id and final_id in existing_ids:
            raise ValueError(f"规则 ID 已存在: {final_id}")
        rule_obj, _ = _normalize_replace_rule_dict(
            rule_id=final_id,
            target=target,
            pattern=pattern,
            fts_probes=fts_probes,
            tier=tier,
            up_names=up_names,
            min_pub_date=min_pub_date,
            max_pub_date=max_pub_date,
            ignore_case=ignore_case,
            note=note,
        )
        rules[target_idx] = rule_obj
        raw["replace_rules"] = rules
        _save_raw_rules(raw, rules_path)
        return {"status": "updated", "rule": rule_obj}

    if rule_id and rule_id.strip():
        final_id = rule_id.strip()
        if final_id in existing_ids:
            raise ValueError(f"规则 ID 已存在: {final_id}")
    else:
        base_id = f"manual_{abs(hash((target or '').strip())) % 1000000}"
        final_id = base_id
        idx = 1
        while final_id in existing_ids:
            final_id = f"{base_id}_{idx}"
            idx += 1

    rule_obj, _ = _normalize_replace_rule_dict(
        rule_id=final_id,
        target=target,
        pattern=pattern,
        fts_probes=fts_probes,
        tier=tier,
        up_names=up_names,
        min_pub_date=min_pub_date,
        max_pub_date=max_pub_date,
        ignore_case=ignore_case,
        note=note,
    )
    rules.append(rule_obj)
    raw["replace_rules"] = rules
    _save_raw_rules(raw, rules_path)
    return {"status": "added", "rule": rule_obj}


def delete_replace_rule(
    rule_id: str,
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """按 ID 删除一条自动替换规则（仅影响后续清洗，不自动回滚历史已替换字幕）."""
    raw = _load_raw_rules(rules_path)
    rules: List[Dict[str, Any]] = list(raw.get("replace_rules") or [])
    target_idx = next(
        (i for i, r in enumerate(rules) if isinstance(r, dict) and str(r.get("id")) == rule_id),
        None,
    )
    if target_idx is None:
        raise KeyError(f"未找到规则: id={rule_id}")
    removed = rules.pop(target_idx)
    raw["replace_rules"] = rules
    _save_raw_rules(raw, rules_path)
    return {"status": "deleted", "rule_id": rule_id, "removed": removed}


def _clean_fuzzy_terms(terms: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    seen: Set[str] = set()
    for t in terms or []:
        s = str(t).strip()
        if not s:
            continue
        if s in seen:
            continue
        seen.add(s)
        cleaned.append(s)
    if len(cleaned) < 2:
        raise ValueError("每组同音/别称模糊搜索词组至少需要 2 个不同的词条")
    return cleaned


def add_fuzzy_group(
    terms: Sequence[str],
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    cleaned = _clean_fuzzy_terms(terms)
    raw = _load_raw_rules(rules_path)
    groups: List[List[str]] = list(raw.get("fuzzy_groups") or [])
    groups.append(cleaned)
    raw["fuzzy_groups"] = groups
    _save_raw_rules(raw, rules_path)
    return {"status": "added", "index": len(groups) - 1, "terms": cleaned}


def update_fuzzy_group(
    group_index: int,
    terms: Sequence[str],
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    cleaned = _clean_fuzzy_terms(terms)
    raw = _load_raw_rules(rules_path)
    groups: List[List[str]] = list(raw.get("fuzzy_groups") or [])
    if group_index < 0 or group_index >= len(groups):
        raise KeyError(f"未找到模糊词组: index={group_index}")
    groups[group_index] = cleaned
    raw["fuzzy_groups"] = groups
    _save_raw_rules(raw, rules_path)
    return {"status": "updated", "index": group_index, "terms": cleaned}


def delete_fuzzy_group(
    group_index: int,
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    raw = _load_raw_rules(rules_path)
    groups: List[List[str]] = list(raw.get("fuzzy_groups") or [])
    if group_index < 0 or group_index >= len(groups):
        raise KeyError(f"未找到模糊词组: index={group_index}")
    removed = groups.pop(group_index)
    raw["fuzzy_groups"] = groups
    _save_raw_rules(raw, rules_path)
    return {"status": "deleted", "index": group_index, "removed": removed}


def _clean_ignored_candidates_list(raw: Dict[str, Any]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for it in raw.get("ignored_candidates") or []:
        if not isinstance(it, dict):
            continue
        w = str(it.get("wrong") or "").strip()
        r = str(it.get("right") or "").strip()
        if not w or not r or (w, r) in seen:
            continue
        seen.add((w, r))
        entry: Dict[str, str] = {"wrong": w, "right": r}
        reason = str(it.get("reason") or "").strip()
        if reason:
            entry["reason"] = reason
        items.append(entry)
    return items


def ignore_edit_candidate(
    wrong_term: str,
    right_term: str,
    *,
    reason: str = "",
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """将一对人工改字候选加入忽略名单（避免在错词候选池重复提醒）."""
    w = (wrong_term or "").strip()
    r = (right_term or "").strip()
    if not w or not r:
        raise ValueError("原错词与目标词均不能为空")
    raw = _load_raw_rules(rules_path)
    items = _clean_ignored_candidates_list(raw)
    for it in items:
        if it["wrong"] == w and it["right"] == r:
            return {"status": "exists", "wrong": w, "right": r}
    entry: Dict[str, str] = {"wrong": w, "right": r}
    if reason and reason.strip():
        entry["reason"] = reason.strip()[:200]
    items.append(entry)
    raw["ignored_candidates"] = items
    _save_raw_rules(raw, rules_path)
    return {"status": "ignored", "wrong": w, "right": r}


def unignore_edit_candidate(
    wrong_term: str,
    right_term: str,
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """从忽略名单恢复一对人工改字候选."""
    w = (wrong_term or "").strip()
    r = (right_term or "").strip()
    if not w or not r:
        raise ValueError("原错词与目标词均不能为空")
    raw = _load_raw_rules(rules_path)
    items = _clean_ignored_candidates_list(raw)
    next_items = [it for it in items if not (it["wrong"] == w and it["right"] == r)]
    if len(next_items) == len(items):
        return {"status": "not_found", "wrong": w, "right": r}
    if next_items:
        raw["ignored_candidates"] = next_items
    else:
        raw.pop("ignored_candidates", None)
    _save_raw_rules(raw, rules_path)
    return {"status": "restored", "wrong": w, "right": r}


def _strip_pair_edge_punct(wrong: str, right: str) -> Tuple[str, str]:
    w = wrong.strip(_PUNCT_STRIP_CHARS)
    r = right.strip(_PUNCT_STRIP_CHARS)
    return w, r


def _clean_context_side(text: str, *, from_left: bool, max_len: int = 6) -> str:
    if not text:
        return ""
    if from_left:
        parts = _NON_WORD_BOUNDARY_RE.split(text)
        seg = parts[-1] if parts else ""
        return seg[-max_len:]
    parts = _NON_WORD_BOUNDARY_RE.split(text)
    seg = parts[0] if parts else ""
    return seg[:max_len]


def _common_suffix(strings: Sequence[str], max_len: int = 3) -> str:
    if len(strings) < 2:
        return ""
    rev = [s[::-1] for s in strings]
    pref = os.path.commonprefix(rev)
    out: List[str] = []
    for ch in pref[:max_len]:
        if ch in _CN_EDGE_STOPCHARS:
            break
        out.append(ch)
    return "".join(out)[::-1]


def _common_prefix(strings: Sequence[str], max_len: int = 3) -> str:
    if len(strings) < 2:
        return ""
    pref = os.path.commonprefix(list(strings))
    out: List[str] = []
    for ch in pref[:max_len]:
        if ch in _CN_EDGE_STOPCHARS:
            break
        out.append(ch)
    return "".join(out)


def _snap_to_known_domain_term(
    old_text: str,
    new_text: str,
    i1: int,
    i2: int,
    j1: int,
    j2: int,
    known_terms: Sequence[str],
) -> Optional[Tuple[str, str]]:
    """若某次局部改字落在已知专有名词内部（如 大理老师->大梨老师 仅差 理->梨），自动对齐到完整词条."""
    best: Optional[Tuple[int, str, str]] = None
    for term in known_terms:
        tlen = len(term)
        if tlen < 2 or tlen > 10:
            continue
        search_start = max(0, j1 - tlen + 1)
        search_end = min(len(new_text), j2 + tlen - 1)
        pos = new_text.find(term, search_start, search_end)
        if pos < 0:
            continue
        term_end = pos + tlen
        if pos <= j1 and term_end >= j2:
            left_ext = j1 - pos
            right_ext = term_end - j2
            old_start = i1 - left_ext
            old_end = i2 + right_ext
            if old_start < 0 or old_end > len(old_text):
                continue
            # 验证前后扩展出来的上下文在 old_text 与 new_text 中确实一致
            if old_text[old_start:i1] != new_text[pos:j1]:
                continue
            if old_text[i2:old_end] != new_text[j2:term_end]:
                continue
            cand_w = old_text[old_start:old_end]
            cand_r = term
            if cand_w != cand_r and build_fts_query(cand_w):
                if best is None or tlen > best[0]:
                    best = (tlen, cand_w, cand_r)
    if best is not None:
        return best[1], best[2]
    return None


def _build_suggested_expansions(
    wrong: str,
    right: str,
    left_ctx: str,
    right_ctx: str,
    *,
    limit: int = 4,
) -> List[Dict[str, str]]:
    """为单字改动生成基于原句邻近字符的一键扩词建议（过滤明显虚词边界）."""
    if len(wrong) > 2 or len(right) > 2:
        return []
    out: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = {(wrong, right)}

    def _try_add(l_take: int, r_take: int) -> None:
        if len(out) >= limit:
            return
        if l_take > len(left_ctx) or r_take > len(right_ctx):
            return
        lp = left_ctx[-l_take:] if l_take > 0 else ""
        rp = right_ctx[:r_take] if r_take > 0 else ""
        if lp and lp[0] in _CN_EDGE_STOPCHARS:
            return
        if rp and rp[-1] in _CN_EDGE_STOPCHARS:
            return
        w2 = f"{lp}{wrong}{rp}"
        r2 = f"{lp}{right}{rp}"
        if len(w2) < 2 or len(w2) > 6 or (w2, r2) in seen:
            return
        if not build_fts_query(w2):
            return
        seen.add((w2, r2))
        out.append({"wrong": w2, "right": r2})

    # 优先 2~3 字最常见的中文词长：右扩1、左扩1、右扩2、左右各1、左扩2
    for l_take, r_take in ((0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (1, 2)):
        _try_add(l_take, r_take)
    return out


def extract_edit_diff_pairs(
    old_text: str,
    new_text: str,
    *,
    known_terms: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """从一条人工改字前后文本中提取干净的局部替换词对（自动过滤纯标点/整句重写）."""
    old_s = (old_text or "").strip()
    new_s = (new_text or "").strip()
    if not old_s or not new_s or old_s == new_s:
        return []

    sm = difflib.SequenceMatcher(None, old_s, new_s, autojunk=False)
    # 若相似度过低（接近整句重写），跳过避免提取噪声
    if len(old_s) >= 8 and sm.ratio() < 0.45:
        return []

    results: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        raw_w = old_s[i1:i2]
        raw_r = new_s[j1:j2]
        # 若整段替换过长或长度差悬殊，通常属于重听整句而非专有名词错词
        if len(raw_w) > 10 or len(raw_r) > 10 or abs(len(raw_w) - len(raw_r)) > 4:
            continue

        left_ctx = _clean_context_side(old_s[:i1], from_left=True)
        right_ctx = _clean_context_side(old_s[i2:], from_left=False)

        snapped = _snap_to_known_domain_term(old_s, new_s, i1, i2, j1, j2, known_terms)
        if snapped is not None:
            w_clean, r_clean = snapped
            snapped_flag = True
        else:
            w_clean, r_clean = _strip_pair_edge_punct(raw_w, raw_r)
            snapped_flag = False

        if not w_clean or not r_clean or w_clean == r_clean:
            continue
        if not build_fts_query(w_clean):
            continue

        results.append(
            {
                "wrong": w_clean,
                "right": r_clean,
                "left_ctx": left_ctx,
                "right_ctx": right_ctx,
                "snapped": snapped_flag,
            }
        )
    return results


def _count_fts_hits_capped(
    conn: sqlite3.Connection,
    term: str,
    *,
    cap: int = 1000,
) -> Tuple[int, bool]:
    fts_q = build_fts_query(term)
    if not fts_q:
        return 0, False
    cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM (SELECT rowid FROM subtitles_fts WHERE subtitles_fts MATCH ? LIMIT ?)",
            (fts_q, cap + 1),
        ).fetchone()[0]
    )
    if cnt > cap:
        return cap, True
    return cnt, False


def _sample_corpus_contexts(
    conn: sqlite3.Connection,
    term: str,
    *,
    limit: int = 15,
) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []
    fts_q = build_fts_query(term)
    if not fts_q:
        return []
    # 多取一些候选再过滤字面子串并尽量分散到不同 BV 场次
    rows = conn.execute(
        """
        SELECT s.id, s.up_name, s.bvid, s.page, s.pub_date, s.start_sec, s.content, s.content_locked
          FROM subtitles_fts f
          CROSS JOIN subtitles s ON s.id = f.rowid
         WHERE subtitles_fts MATCH ?
           AND s.is_visible = 1
         LIMIT ?
        """,
        (fts_q, max(limit * 4, 40)),
    ).fetchall()
    picked: List[Dict[str, Any]] = []
    seen_bvid: Set[str] = set()
    fallback: List[Dict[str, Any]] = []
    for r in rows:
        txt = str(r["content"])
        if term not in txt:
            continue
        item = {
            "id": int(r["id"]),
            "up_name": str(r["up_name"]),
            "bvid": str(r["bvid"]),
            "page": int(r["page"]),
            "pub_date": str(r["pub_date"] or ""),
            "start_sec": float(r["start_sec"]),
            "content": txt,
            "content_locked": int(r["content_locked"] or 0),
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


def extract_manual_edit_candidates(
    db: CorpusDB,
    *,
    rules_path: Path = DEFAULT_RULES_PATH,
    min_edits: int = 1,
    include_single_char: bool = False,
    include_existing: bool = False,
    include_ignored: bool = False,
    count_corpus_hits: bool = True,
    corpus_sample_limit: int = 0,
    max_candidates: int = 100,
    edit_sample_limit: int = 3,
) -> Dict[str, Any]:
    """从 subtitle_edits 审计历史自动 diff 提炼高频错词候选，支持多改次上下文共识扩词与全库待修统计."""
    raw_rules = _load_raw_rules(rules_path)
    bundle = load_rules(rules_path)
    ignored_set = {(it["wrong"], it["right"]) for it in _clean_ignored_candidates_list(raw_rules)}

    known_terms_set: Set[str] = set()
    existing_probe_targets: Set[Tuple[str, str]] = set()
    for r in raw_rules.get("replace_rules") or []:
        if not isinstance(r, dict):
            continue
        tgt = str(r.get("target") or "").strip()
        if tgt:
            known_terms_set.add(tgt)
        for p in r.get("fts_probes") or []:
            ps = str(p).strip()
            if ps and tgt:
                existing_probe_targets.add((ps, tgt))
    for grp in raw_rules.get("fuzzy_groups") or []:
        if isinstance(grp, list):
            for term in grp:
                ts = str(term).strip()
                if ts:
                    known_terms_set.add(ts)
    known_terms = sorted(known_terms_set, key=len, reverse=True)

    with db.session() as conn:
        # 1. 排除已被回滚的编辑记录
        revert_rows = conn.execute(
            "SELECT note FROM subtitle_edits WHERE edit_type = 'revert'"
        ).fetchall()
        reverted_ids: Set[int] = set()
        for rr in revert_rows:
            m = _REVERT_ID_RE.search(str(rr["note"] or ""))
            if m:
                reverted_ids.add(int(m.group(1)))

        edit_rows = conn.execute(
            """
            SELECT e.id, e.subtitle_id, e.bvid, e.page, e.start_sec, e.edit_type,
                   e.old_content, e.new_content, e.note, e.created_at,
                   COALESCE(v.up_name, '') AS up_name
              FROM subtitle_edits e
              LEFT JOIN videos v ON v.bvid = e.bvid AND v.page = e.page
             WHERE e.edit_type IN ('text', 'both')
               AND e.old_content != e.new_content
             ORDER BY e.id DESC
            """
        ).fetchall()

        active_edits = [r for r in edit_rows if int(r["id"]) not in reverted_ids]

        # 2. 收集每条 diff 出现记录
        raw_occurrences: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for er in active_edits:
            pairs = extract_edit_diff_pairs(
                str(er["old_content"]),
                str(er["new_content"]),
                known_terms=known_terms,
            )
            for p in pairs:
                raw_occurrences[(p["wrong"], p["right"])].append(
                    {
                        "edit_id": int(er["id"]),
                        "subtitle_id": int(er["subtitle_id"]),
                        "bvid": str(er["bvid"]),
                        "page": int(er["page"]),
                        "start_sec": float(er["start_sec"]),
                        "up_name": str(er["up_name"] or ""),
                        "old": str(er["old_content"]),
                        "new": str(er["new_content"]),
                        "note": str(er["note"] or ""),
                        "created_at": str(er["created_at"] or ""),
                        "left_ctx": p["left_ctx"],
                        "right_ctx": p["right_ctx"],
                        "snapped": bool(p["snapped"]),
                    }
                )

        # 3. 对同组多次出现的单字/短 diff，用跨编辑上下文最长公共前后缀自动扩成完整词条（如 木->沐 + 共同后缀 宝 => 木宝->沐宝）
        merged_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for (w, r), occs in raw_occurrences.items():
            eff_w, eff_r = w, r
            if len(w) == 1 and len(r) == 1 and len(occs) >= 2:
                csuf = _common_suffix([o["left_ctx"] for o in occs])
                cpre = _common_prefix([o["right_ctx"] for o in occs])
                if csuf or cpre:
                    cand_w = f"{csuf}{w}{cpre}"
                    cand_r = f"{csuf}{r}{cpre}"
                    if 2 <= len(cand_w) <= 8 and build_fts_query(cand_w):
                        eff_w, eff_r = cand_w, cand_r
            merged_groups[(eff_w, eff_r)].extend(occs)

        # 4. 判定状态、过滤、统计全库待修条数
        eff_min_edits = max(1, int(min_edits))
        hidden_single_char_count = 0
        ignored_total_count = 0
        existing_total_count = 0
        items: List[Dict[str, Any]] = []

        for (w, r), occs in merged_groups.items():
            edit_count = len(occs)
            if edit_count < eff_min_edits:
                continue

            is_single = (len(w) == 1 and len(r) == 1)

            # 规则覆盖状态判定
            if (w, r) in existing_probe_targets or _apply_compiled_rules(w, bundle.replace_rules) == r:
                status = "in_replace"
                existing_total_count += 1
                if not include_existing:
                    continue
            elif r.lower() in bundle.fuzzy_lookup and w in bundle.fuzzy_lookup[r.lower()]:
                status = "in_fuzzy"
                existing_total_count += 1
                if not include_existing:
                    continue
            elif (w, r) in ignored_set:
                status = "ignored"
                ignored_total_count += 1
                if not include_ignored:
                    continue
            else:
                status = "candidate"

            if is_single and not include_single_char:
                hidden_single_char_count += 1
                continue

            corpus_hits: Optional[int] = None
            corpus_hits_capped = False
            corpus_samples: List[Dict[str, Any]] = []
            if count_corpus_hits:
                if is_single:
                    # 单字在百万级库中 FTS 命中极高，仅做轻量 cap=100 探查避免误导与开销
                    corpus_hits, corpus_hits_capped = _count_fts_hits_capped(conn, w, cap=100)
                else:
                    corpus_hits, corpus_hits_capped = _count_fts_hits_capped(conn, w, cap=1000)
            if corpus_sample_limit > 0 and not is_single:
                corpus_samples = _sample_corpus_contexts(conn, w, limit=corpus_sample_limit)

            # 收集不重复示例与一键扩词建议
            examples: List[Dict[str, Any]] = []
            seen_sub_ids: Set[int] = set()
            up_names: List[str] = []
            seen_ups: Set[str] = set()
            expansions: List[Dict[str, str]] = []
            seen_exp: Set[Tuple[str, str]] = {(w, r)}
            for o in occs:
                if o["up_name"] and o["up_name"] not in seen_ups:
                    seen_ups.add(o["up_name"])
                    up_names.append(o["up_name"])
                if len(examples) < edit_sample_limit and o["subtitle_id"] not in seen_sub_ids:
                    seen_sub_ids.add(o["subtitle_id"])
                    examples.append(
                        {
                            "edit_id": o["edit_id"],
                            "subtitle_id": o["subtitle_id"],
                            "bvid": o["bvid"],
                            "page": o["page"],
                            "start_sec": o["start_sec"],
                            "up_name": o["up_name"],
                            "old": o["old"],
                            "new": o["new"],
                            "note": o["note"],
                            "created_at": o["created_at"],
                        }
                    )
                if is_single and len(expansions) < 4:
                    for ex in _build_suggested_expansions(w, r, o["left_ctx"], o["right_ctx"], limit=4):
                        key = (ex["wrong"], ex["right"])
                        if key not in seen_exp and len(expansions) < 4:
                            seen_exp.add(key)
                            expansions.append(ex)

            score = edit_count * (min(corpus_hits or 0, 500) + 1)
            items.append(
                {
                    "wrong": w,
                    "right": r,
                    "edit_count": edit_count,
                    "is_single_char": is_single,
                    "status": status,
                    "corpus_hits": corpus_hits,
                    "corpus_hits_capped": corpus_hits_capped,
                    "score": score,
                    "up_names": up_names,
                    "last_edited_at": occs[0]["created_at"],
                    "examples": examples,
                    "suggested_expansions": expansions,
                    "corpus_samples": corpus_samples,
                }
            )

    items.sort(
        key=lambda x: (
            0 if x["status"] == "candidate" else 1,
            1 if x["is_single_char"] else 0,
            -int(x["edit_count"]),
            -int(x["corpus_hits"] or 0),
            x["wrong"],
        )
    )
    return {
        "total_edits_scanned": len(active_edits),
        "candidate_count": len(items),
        "hidden_single_char_count": hidden_single_char_count,
        "ignored_count": len(ignored_set),
        "existing_covered_count": existing_total_count,
        "items": items[: max(1, int(max_candidates))],
    }
