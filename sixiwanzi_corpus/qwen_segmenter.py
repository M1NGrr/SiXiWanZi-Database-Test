"""Qwen3-ASR 文本分句、逐字时间戳回贴、停顿切句、防拉伸与极短碎句合并（纯 Python 零 ML 依赖）."""

from __future__ import annotations

import math
import re
from typing import Any, List, Optional, Sequence, Tuple

import zhconv

from .cleaner import clean_subtitle_text, is_noise_line, normalize_timestamp

_SPACED_UPPER_RE = re.compile(r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b")
_CLAUSE_HINT_RE = re.compile(r"(但是|不过|然后|所以|因为|而且|或者|就是|其实|结果|后来|如果|要是|虽然|可是)")
_NON_WORD_RE = re.compile(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_TRAILING_CLAUSE_PUNCT_RE = re.compile(r"[，,、；;：:]+$")
_LEADING_CLAUSE_PUNCT_RE = re.compile(r"^[，,、；;：:]+")
_TERMINAL_PUNCT_CHARS = set("。！？!?…")
_ANY_PUNCT_RE = re.compile(r"[。！？!?，,、；;：:…]")


def normalize_qwen_text(text: str) -> str:
    s = zhconv.convert(str(text or "").strip(), "zh-cn")
    s = _SPACED_UPPER_RE.sub(lambda m: m.group(0).replace(" ", ""), s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def weighted_text_len(text: str) -> float:
    """按视觉/语速加权计长：中日韩及全角字符计 1.0，ASCII 字母/数字/空格计 0.45，避免英文短句被按 24 字母误切."""
    w = 0.0
    for ch in text:
        if ord(ch) < 128:
            w += 0.45
        else:
            w += 1.0
    return w


def strip_edge_clause_punct(text: str) -> str:
    """剥离切句后残留在行首/行尾的孤立弱标点（，、；：），保留句末完整标点（。！？…）."""
    s = text.strip()
    s = _LEADING_CLAUSE_PUNCT_RE.sub("", s).strip()
    s = _TRAILING_CLAUSE_PUNCT_RE.sub("", s).strip()
    return s


def _partition_clauses_balanced(clauses: List[str], max_weight: float) -> List[str]:
    """将按弱标点拆开的短子句均衡合并，避免贪心切出「23字 + 3字」的残尾巴."""
    if not clauses:
        return []
    weights = [weighted_text_len(c) for c in clauses]
    total_w = sum(weights)
    if total_w <= max_weight:
        return ["".join(clauses)]

    # 计算均衡目标块数与每块理想权重
    k = max(2, int(math.ceil(total_w / max_weight)))
    out: List[str] = []
    idx = 0
    n = len(clauses)
    rem_w = total_w
    rem_k = k

    while idx < n:
        if rem_k <= 1 or rem_w <= max_weight:
            out.append("".join(clauses[idx:]))
            break

        target = rem_w / rem_k
        acc = ""
        acc_w = 0.0
        best_end = idx + 1
        best_diff = float("inf")
        j = idx
        while j < n:
            next_w = acc_w + weights[j]
            # 第一块必收至少 1 个子句；后续超过 max_weight 则停止扩张
            if j > idx and next_w > max_weight:
                break
            acc += clauses[j]
            acc_w = next_w
            diff = abs(acc_w - target)
            if diff <= best_diff:
                best_diff = diff
                best_end = j + 1
            # 已经达到或超过均衡目标且后面还有子句，直接落刀
            if acc_w >= target and (j + 1) < n:
                break
            j += 1

        seg_text = "".join(clauses[idx:best_end])
        out.append(seg_text)
        rem_w -= sum(weights[idx:best_end])
        rem_k = max(1, rem_k - 1)
        idx = best_end

    return out


def split_sentences_clean(text: str, max_chars: float = 24.0) -> List[str]:
    """三级文本分句：强标点切分 -> 弱标点均衡切分 -> 无标点连词/空格兜底 + 清理孤立行尾弱标点."""
    s = text.strip()
    if not s:
        return []

    max_w = float(max_chars)
    stage1 = [p.strip() for p in re.split(r"(?<=[。！？!?])", s) if p.strip()]
    stage2: List[str] = []
    for piece in stage1:
        if weighted_text_len(piece) <= max_w:
            stage2.append(piece)
        else:
            sub = [p.strip() for p in re.split(r"(?<=[，,、；;：:…])", piece) if p.strip()]
            if len(sub) > 1:
                stage2.extend(_partition_clauses_balanced(sub, max_w))
            else:
                stage2.append(piece)

    final: List[str] = []
    for piece in stage2:
        rem = strip_edge_clause_punct(piece)
        while weighted_text_len(rem) > max_w + 4.0:
            # 找权重最接近 max_w * 0.65~1.0 的口语连词切分位
            cut = -1
            target_half = weighted_text_len(rem) / max(2, int(math.ceil(weighted_text_len(rem) / max_w)))
            best_diff = float("inf")
            for m in _CLAUSE_HINT_RE.finditer(rem):
                pos = m.start()
                head_w = weighted_text_len(rem[:pos])
                if 6.0 <= head_w <= max_w:
                    diff = abs(head_w - target_half)
                    if diff < best_diff:
                        best_diff = diff
                        cut = pos
                elif head_w > max_w:
                    break
            if cut < 0:
                # 退回英文空格切分（找最接近均衡中点且 <= max_w 的空格）
                best_sp = -1
                best_sp_diff = float("inf")
                for idx_sp, ch in enumerate(rem):
                    if ch == " ":
                        hw = weighted_text_len(rem[:idx_sp])
                        if 6.0 <= hw <= max_w:
                            d = abs(hw - target_half)
                            if d < best_sp_diff:
                                best_sp_diff = d
                                best_sp = idx_sp
                if best_sp > 0:
                    cut = best_sp
            if cut < 0:
                # 实在无连词/空格时，按权重推进到均衡切点并避开截断英文单词
                acc_w = 0.0
                cut = len(rem)
                lim_w = min(max_w, max(10.0, target_half + 2.0))
                for idx_c, ch in enumerate(rem):
                    acc_w += 0.45 if ord(ch) < 128 else 1.0
                    if acc_w >= lim_w:
                        cut = idx_c + 1
                        break
                while (
                    cut < len(rem)
                    and cut < len(rem)
                    and (weighted_text_len(rem[:cut]) < max_w + 5.0)
                    and rem[cut - 1].isascii()
                    and rem[cut - 1].isalnum()
                    and rem[cut].isascii()
                    and rem[cut].isalnum()
                ):
                    cut += 1
            head = strip_edge_clause_punct(rem[:cut])
            if head:
                final.append(head)
            rem = strip_edge_clause_punct(rem[cut:])
        if rem:
            final.append(rem)
    return final


def _extract_char_spans(ts_obj: Any) -> List[Tuple[str, float, float]]:
    ts_items = getattr(ts_obj, "items", ts_obj) if ts_obj else []
    char_spans: List[Tuple[str, float, float]] = []
    for it in ts_items or []:
        t_str = _NON_WORD_RE.sub("", zhconv.convert(str(getattr(it, "text", "") or ""), "zh-cn")).lower()
        if not t_str:
            continue
        st = float(getattr(it, "start_time", 0.0))
        ed = float(getattr(it, "end_time", st))
        if ed < st:
            ed = st
        if len(t_str) == 1:
            char_spans.append((t_str, st, ed))
        else:
            step = (ed - st) / len(t_str)
            for idx, ch in enumerate(t_str):
                char_spans.append((ch, st + idx * step, st + (idx + 1) * step))
    return char_spans


def _split_text_on_acoustic_pauses(
    norm_text: str,
    char_spans: Sequence[Tuple[str, float, float]],
    *,
    pause_gap_sec: float = 0.85,
    unpunct_gap_sec: float = 1.50,
) -> List[str]:
    """根据 ForcedAligner 逐字时间戳里的真实语音停顿提前切句，同时防止切碎 1~2 字语气词或拦腰截断无标点短句."""
    if not char_spans or not norm_text:
        return [norm_text] if norm_text else []

    # 把 char_spans 顺序映射到 norm_text 的字符索引
    mapped: List[Tuple[int, float, float]] = []  # (text_pos, start_time, end_time)
    cursor = 0
    n_spans = len(char_spans)
    for pos, ch in enumerate(norm_text):
        key = _NON_WORD_RE.sub("", ch).lower()
        if not key:
            continue
        found = -1
        lim = min(n_spans, cursor + 8)
        for j in range(cursor, lim):
            if char_spans[j][0] == key:
                found = j
                break
        if found >= 0:
            mapped.append((pos, char_spans[found][1], char_spans[found][2]))
            cursor = found + 1

    if len(mapped) < 2:
        return [norm_text]

    cut_positions: List[int] = []
    last_cut_word_idx = 0
    n_mapped = len(mapped)

    for idx in range(1, n_mapped):
        prev_pos, _, prev_e = mapped[idx - 1]
        cur_pos, cur_s, _ = mapped[idx]
        gap = cur_s - prev_e
        if gap < pause_gap_sec:
            continue
        between = norm_text[prev_pos + 1 : cur_pos]
        has_punct = bool(_ANY_PUNCT_RE.search(between))
        left_words = idx - last_cut_word_idx
        right_words = n_mapped - idx
        # 有标点处：停顿 >= 0.85s 且两侧各 >= 3 字（避免切出「嗯」「是」等 1~2 字孤立碎片）
        # 无标点处：仅在真正长静音 >= 1.50s 且两侧各 >= 4 字时才切（绝不拦腰截断「我发出|了吗？」）
        if (has_punct and left_words >= 3 and right_words >= 3) or (
            not has_punct and gap >= unpunct_gap_sec and left_words >= 4 and right_words >= 4
        ):
            cut_positions.append(cur_pos)
            last_cut_word_idx = idx

    if not cut_positions:
        return [norm_text]

    pieces: List[str] = []
    start_p = 0
    for cp in cut_positions:
        seg = norm_text[start_p:cp].strip()
        if seg:
            pieces.append(seg)
        start_p = cp
    tail = norm_text[start_p:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _destretch_char_hits(
    hits: List[Tuple[float, float]],
    *,
    max_single_char_sec: float = 1.2,
    cluster_gap_sec: float = 0.80,
) -> Tuple[float, float]:
    """修剪 ForcedAligner 在大片背景音/静音下把短句首尾字拉伸到 8~10 秒的异常时间戳."""
    cleaned: List[Tuple[float, float]] = []
    k = len(hits)
    for i, (s, e) in enumerate(hits):
        if e < s:
            e = s
        if (e - s) > max_single_char_sec:
            if k == 1:
                # 单字拖尾过长：保留靠后（发声核心常贴近后沿或中段）的紧凑窗口
                mid = 0.5 * (s + e)
                s, e = max(s, mid - 0.6), min(e, mid + 0.6)
            elif i == 0:
                # 首字被拉到音频块最左端噪音：向紧邻右侧收紧
                s = max(s, e - 0.55)
            elif i == k - 1:
                # 末字被拉到音频块最右端噪音：向紧邻左侧收紧
                e = min(e, s + 0.55)
            else:
                mid = 0.5 * (s + e)
                s, e = max(s, mid - 0.45), min(e, mid + 0.45)
        cleaned.append((s, e))

    raw_s = cleaned[0][0]
    raw_e = cleaned[-1][1]
    max_reasonable_dur = max(2.8, k * 0.70)
    if (raw_e - raw_s) <= max_reasonable_dur:
        return raw_s, raw_e

    # 若仍严重超长（说明有孤立首/尾字被拉到远处噪音），按 <= 0.8s 聚类取字数最多、最紧凑的主簇
    clusters: List[List[Tuple[float, float]]] = [[cleaned[0]]]
    for item in cleaned[1:]:
        if (item[0] - clusters[-1][-1][1]) <= cluster_gap_sec:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    if len(clusters) > 1:
        best_cluster = max(
            clusters,
            key=lambda cl: (len(cl), -(cl[-1][1] - cl[0][0])),
        )
        raw_s = best_cluster[0][0]
        raw_e = best_cluster[-1][1]

    # 极端兜底：即使单簇仍超过极值（如连续几个字各自异常拉长），在合理时长内居中收紧
    hard_cap = max(3.5, k * 0.95)
    if (raw_e - raw_s) > hard_cap:
        mid = 0.5 * (raw_s + raw_e)
        raw_s = max(raw_s, mid - 0.5 * hard_cap)
        raw_e = min(raw_e, mid + 0.5 * hard_cap)
    return raw_s, max(raw_e, raw_s + 0.25)


def _join_merged_texts(t1: str, t2: str) -> str:
    a = t1.strip()
    b = t2.strip()
    if not a:
        return b
    if not b:
        return a
    if a[-1] in _TERMINAL_PUNCT_CHARS or a[-1] in "，,、；;：:":
        return f"{a}{b}"
    if a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return f"{a} {b}"
    return f"{a}，{b}"


def merge_tiny_adjacent_lines(
    lines: List[Tuple[float, float, str]],
    *,
    max_gap_sec: float = 0.35,
    tiny_weight: float = 4.5,
    tiny_dur_sec: float = 0.70,
    max_merged_weight: float = 18.0,
    max_merged_dur_sec: float = 4.0,
) -> List[Tuple[float, float, str]]:
    """合并同一音频块内紧邻的极短碎片句，提升阅读连贯性与 CAM++ 声纹识别稳定度."""
    if len(lines) <= 1:
        return list(lines)

    merged: List[Tuple[float, float, str]] = [lines[0]]
    for s2, e2, t2 in lines[1:]:
        s1, e1, t1 = merged[-1]
        gap = s2 - e1
        w1 = weighted_text_len(t1)
        w2 = weighted_text_len(t2)
        d1 = e1 - s1
        d2 = e2 - s2
        is_tiny = (w1 <= tiny_weight or w2 <= tiny_weight or d1 < tiny_dur_sec or d2 < tiny_dur_sec)
        if gap <= max_gap_sec and is_tiny:
            cand_text = _join_merged_texts(t1, t2)
            if weighted_text_len(cand_text) <= max_merged_weight and (e2 - s1) <= max_merged_dur_sec:
                merged[-1] = (s1, max(e1, e2), cand_text)
                continue
        merged.append((s2, e2, t2))
    return merged


def align_sentences_to_timestamps(
    raw_text: str,
    ts_obj: Any,
    chunk_start: float,
    chunk_end: float,
    *,
    up_name: str,
    pub_date: str,
    duration_sec: float,
    max_chars: float = 24.0,
    pause_gap_sec: float = 0.85,
) -> List[Tuple[float, float, str]]:
    """停顿预切句 -> 三级均衡分句 -> 逐字时间戳回贴与去拉伸 -> 清洗纠错 -> 极短碎句合并."""
    norm_text = normalize_qwen_text(raw_text)
    if not norm_text:
        return []

    char_spans = _extract_char_spans(ts_obj)

    # 1) 先基于 ForcedAligner 真实语音停顿（>= 0.80s）做预切分
    pause_pieces = _split_text_on_acoustic_pauses(norm_text, char_spans, pause_gap_sec=pause_gap_sec)

    # 2) 对每段再做三级均衡标点分句（按中英加权宽度，自动剥离行尾孤立逗号）
    sentences: List[str] = []
    for piece in pause_pieces:
        sentences.extend(split_sentences_clean(piece, max_chars=max_chars))
    if not sentences:
        return []

    out: List[Tuple[float, float, str]] = []
    total_chars = sum(len(_NON_WORD_RE.sub("", s)) for s in sentences) or 1
    chunk_dur = max(0.2, chunk_end - chunk_start)
    cursor = 0
    n_spans = len(char_spans)
    prop_acc = 0

    for sent in sentences:
        cleaned = strip_edge_clause_punct(
            clean_subtitle_text(sent, to_simplified=True, apply_corrections=True, up_name=up_name, pub_date=pub_date)
        )
        key_chars = _NON_WORD_RE.sub("", sent).lower()
        k_len = len(key_chars)

        if is_noise_line(cleaned, drop_music_tags=True):
            # 即使过滤噪声行也要推进游标，防止后续句子错位匹配到噪声字的时间戳
            if k_len > 0 and cursor < n_spans:
                temp_cur = cursor
                for ch in key_chars:
                    limit_idx = min(n_spans, temp_cur + 8)
                    for j in range(temp_cur, limit_idx):
                        if char_spans[j][0] == ch:
                            temp_cur = j + 1
                            break
                cursor = temp_cur
            prop_acc += max(1, k_len)
            continue

        matched_s: Optional[float] = None
        matched_e: Optional[float] = None

        if k_len > 0 and cursor < n_spans:
            temp_cur = cursor
            hits: List[Tuple[float, float]] = []
            for ch in key_chars:
                found_idx = -1
                limit_idx = min(n_spans, temp_cur + 8)
                for j in range(temp_cur, limit_idx):
                    if char_spans[j][0] == ch:
                        found_idx = j
                        break
                if found_idx >= 0:
                    hits.append((char_spans[found_idx][1], char_spans[found_idx][2]))
                    temp_cur = found_idx + 1
            if hits:
                rel_s, rel_e = _destretch_char_hits(hits)
                matched_s = chunk_start + rel_s
                matched_e = chunk_start + rel_e
                cursor = temp_cur

        if matched_s is None or matched_e is None:
            r0 = prop_acc / total_chars
            r1 = (prop_acc + max(1, k_len)) / total_chars
            matched_s = chunk_start + r0 * chunk_dur
            matched_e = chunk_start + r1 * chunk_dur
        prop_acc += max(1, k_len)

        s_sec, e_sec = normalize_timestamp(matched_s, max(matched_e, matched_s + 0.25))
        if duration_sec > 0:
            s_sec = min(s_sec, duration_sec)
            e_sec = min(max(e_sec, s_sec), duration_sec)
        out.append((s_sec, e_sec, cleaned))

    # 3) 合并同一块内紧邻（<= 0.35s）的极短碎片句
    return merge_tiny_adjacent_lines(out)
