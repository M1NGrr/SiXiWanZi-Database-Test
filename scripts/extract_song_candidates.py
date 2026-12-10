r"""基于现役主库字幕空洞与 AST 清洗日志的潜在歌曲区间只读挖掘脚本.

设计原则：
  - 纯只读访问 SQLite 主库（URI mode=ro），可与后台抓取/Web 服务安全并发，零写入副作用；
  - 结合 `data/tmp_asr/song_clean.log` 的分 P 级 AST 清洗统计，剔除无歌曲分 P 的纯静音/挂机空洞；
  - 为每条候选区间自动提取前后报幕字幕、启发式歌名线索（如《...》或报幕句式）、置信度分级与 B 站空降链接；
  - 导出 UTF-8 BOM CSV（Excel 直接打开不乱码）与结构化 JSON（供后续 LLM 批量定名或审核导入）。

用法：
  # 全库默认挖掘（自动剔除 AST 日志显示 0 首歌的分 P，输出到 data\tmp_asr\song_candidates.*）
  .\.venv\Scripts\python.exe scripts\extract_song_candidates.py

  # 仅挖掘标题含歌回/唱/KTV 的场次，并输出独立文件
  .\.venv\Scripts\python.exe scripts\extract_song_candidates.py --song-session-only --out-prefix data\tmp_asr\song_sessions_candidates

  # 指定单个成员 / 年份 / BV 号调试
  .\.venv\Scripts\python.exe scripts\extract_song_candidates.py --up 梨安 --year 2026 --min-gap 60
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sixiwanzi_corpus.config import load_config

DEFAULT_SONG_LOG = PROJECT_ROOT / "data" / "tmp_asr" / "song_clean.log"
DEFAULT_OUT_PREFIX = PROJECT_ROOT / "data" / "tmp_asr" / "song_candidates"

# 视频标题/分P标题判定“歌回/音乐类直播”的关键词
SESSION_SONG_KEYWORDS = (
    "歌回",
    "唱歌",
    "小唱",
    "歌会",
    "ktv",
    "歌单",
    "弹唱",
    "点歌",
    "练歌",
    "翻唱",
    "演唱会",
    "音乐会",
    "歌舞",
    "live",
    "生日",
    "周年",
)

# 字幕报幕判定“即将唱歌/刚唱完歌”的语义线索
CUE_KEYWORDS = (
    "一首",
    "这首",
    "下一首",
    "点歌",
    "唱歌",
    "唱一",
    "唱个",
    "伴奏",
    "原唱",
    "副歌",
    "前奏",
    "降调",
    "升调",
    "清唱",
    "弹唱",
    "送给大家",
    "送给你们",
    "带来",
    "切歌",
    "走音",
    "跑调",
    "高音",
    "歌名",
    "歌词",
    "《",
)

# 从报幕字幕中提取候选歌名的正则（按优先级从高到低）
_RE_BOOK_TITLE = re.compile(r"《([^《》]{1,28})》")
_RE_CUE_TITLE = re.compile(
    r"(?:带来|送给大家|送给你们|唱一首|唱这首|来一首|来首|点一首|下一首(?:是|唱)?|一首|这首)"
    r"[\s：:，,]*[《「“\"]?([\u4e00-\u9fffA-Za-z0-9·\-' ]{2,24})[》」”\"]?"
)
_TITLE_STOPWORDS = frozenset(
    {
        "歌",
        "歌曲",
        "歌吧",
        "歌啊",
        "这首歌",
        "那首歌",
        "一首歌",
        "首歌",
        "什么",
        "什么歌",
        "这个",
        "那个",
        "好不好",
        "可以吗",
        "大家",
        "你们",
        "我们",
        "一下",
        "一点",
        "一段",
        "老歌",
        "新歌",
        "中文歌",
        "日文歌",
        "英文歌",
        "粤语歌",
        "甜歌",
        "情歌",
        "快歌",
        "慢歌",
        "吧",
    }
)
_RE_TRAIL_PUNCT = re.compile(r"[，。！？?!,.;；:：~\s]+$")
_RE_TRAIL_PARTICLE = re.compile(r"(?:吧|啊|呀|哦|呢|哈|啦|咯|好不好|可以吗|行不行|送给大家|送给你们)+$")

# 解析 data/tmp_asr/song_clean.log 的行格式：
# [02:51:36][SONG] [20/3814] [OK] 梨安 BV168kyzUELh P1: 删 204 / 1529 -> 剩 1325 (歌曲 8 段, 锁保护 0, 热词泄露 0 | ...)
_RE_SONG_LOG_LINE = re.compile(
    r"\[OK\]\s+(?P<up>\S+)\s+(?P<bvid>BV[0-9A-Za-z]+)\s+P(?P<page>\d+):\s+"
    r"删\s+(?P<deleted>\d+)\s+/\s+(?P<orig>\d+)\s+->\s+剩\s+(?P<rem>\d+)\s+"
    r"\(歌曲\s+(?P<spans>\d+)\s+段"
)


@dataclass(frozen=True)
class AstLogEntry:
    bvid: str
    page: int
    deleted_subs: int
    orig_subs: int
    remaining_subs: int
    ast_spans: int


@dataclass
class SongCandidate:
    tier: str  # high | medium | low
    score: int
    up_name: str
    pub_date: str
    bvid: str
    page: int
    video_title: str
    part_title: str
    start_sec: float
    end_sec: float
    duration_sec: float
    start_hms: str
    end_hms: str
    edge_kind: str  # middle | opening | ending
    guessed_title: str
    before_text: str
    after_text: str
    before_lines: List[str]
    after_lines: List[str]
    bilibili_url: str
    is_song_session: bool
    ast_spans: Optional[int]
    ast_deleted_subs: Optional[int]
    signals: List[str]
    detect_source: str = "subtitle_gap"  # ast_extra_meta | subtitle_gap
    ast_kind: str = ""  # song | instrumental | ""
    sv_host_ratio: Optional[float] = None
    sv_avg_sim: Optional[float] = None
    sv_max_sim: Optional[float] = None
    sv_singers: List[str] = field(default_factory=list)


def format_hms(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_bilibili_jump_url(bvid: str, page: int, start_sec: float, lead_sec: int = 5) -> str:
    t = max(0, int(round(float(start_sec))) - max(0, int(lead_sec)))
    return f"https://www.bilibili.com/video/{bvid}?p={int(page)}&t={t}"


def is_song_session_title(title: str, part_title: str = "") -> bool:
    merged = f"{title or ''} {part_title or ''}".lower()
    return any(kw in merged for kw in SESSION_SONG_KEYWORDS)


def parse_song_clean_log(log_path: Optional[Path]) -> Dict[Tuple[str, int], AstLogEntry]:
    """解析 song_clean.log，获取各分 P 的 AST 检出歌曲段数与删除字幕数（后出现的记录覆盖先出现的）."""
    if not log_path or not log_path.exists():
        return {}
    result: Dict[Tuple[str, int], AstLogEntry] = {}
    with log_path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            m = _RE_SONG_LOG_LINE.search(line)
            if not m:
                continue
            key = (m.group("bvid"), int(m.group("page")))
            result[key] = AstLogEntry(
                bvid=m.group("bvid"),
                page=int(m.group("page")),
                deleted_subs=int(m.group("deleted")),
                orig_subs=int(m.group("orig")),
                remaining_subs=int(m.group("rem")),
                ast_spans=int(m.group("spans")),
            )
    return result


def _clean_guessed_title(raw: str, *, from_book_marks: bool = False) -> str:
    s = (raw or "").strip()
    s = _RE_TRAIL_PUNCT.sub("", s)
    if not from_book_marks:
        s = _RE_TRAIL_PARTICLE.sub("", s).strip()
        s = _RE_TRAIL_PUNCT.sub("", s).strip()
    if len(s) < 2 or len(s) > 24:
        return ""
    if s in _TITLE_STOPWORDS:
        return ""
    if not from_book_marks and (
        s.startswith(("一个", "一下", "这个", "那个", "什么", "歌的", "歌，", "歌 ", "歌还", "歌我", "歌就"))
        or "这首歌" in s
        or "那首歌" in s
    ):
        return ""
    return s


def guess_song_title(before_lines: Sequence[str], after_lines: Sequence[str]) -> str:
    """从前后报幕字幕中启发式提取疑似歌名（优先紧邻前文，其次后文；优先《书名号》）."""
    # 按离歌曲越近优先级越高排序：前文倒序 + 后文正序
    ordered = list(reversed(before_lines)) + list(after_lines)
    for line in ordered:
        for m in _RE_BOOK_TITLE.finditer(line or ""):
            cleaned = _clean_guessed_title(m.group(1), from_book_marks=True)
            if cleaned:
                return cleaned
    for line in ordered:
        for m in _RE_CUE_TITLE.finditer(line or ""):
            cleaned = _clean_guessed_title(m.group(1), from_book_marks=False)
            if cleaned:
                return cleaned
    return ""


def has_song_cue(lines: Sequence[str]) -> bool:
    joined = " ".join(lines)
    return any(kw in joined for kw in CUE_KEYWORDS)


def score_candidate(
    *,
    duration_sec: float,
    is_song_session: bool,
    ast_entry: Optional[AstLogEntry],
    before_lines: Sequence[str],
    after_lines: Sequence[str],
    guessed_title: str,
    edge_kind: str,
) -> Tuple[str, int, List[str]]:
    """根据多维弱信号计算候选置信度分级（high / medium / low）与可解释标签."""
    score = 0
    signals: List[str] = []

    if is_song_session:
        score += 3
        signals.append("歌回标题")

    if ast_entry is not None:
        if ast_entry.ast_spans >= 4:
            score += 3
            signals.append(f"AST多歌({ast_entry.ast_spans}段)")
        elif ast_entry.ast_spans >= 1:
            score += 2
            signals.append(f"AST检出({ast_entry.ast_spans}段)")
        if ast_entry.deleted_subs >= 30:
            score += 1
            signals.append(f"AST删词({ast_entry.deleted_subs}句)")

    if 120.0 <= duration_sec <= 360.0:
        score += 2
        signals.append("标准曲长(2-6m)")
    elif 75.0 <= duration_sec < 120.0 or 360.0 < duration_sec <= 450.0:
        score += 1
        signals.append("常见曲长")

    if guessed_title:
        score += 3
        signals.append("报幕提取歌名")
    elif has_song_cue(list(before_lines) + list(after_lines)):
        score += 2
        signals.append("前后含报幕词")

    if edge_kind != "middle":
        score -= 2
        signals.append(f"边界空洞({edge_kind})")

    if score >= 7:
        tier = "high"
    elif score >= 4:
        tier = "medium"
    else:
        tier = "low"
    return tier, score, signals


def extract_gaps_for_part(
    sub_rows: Sequence[Tuple[float, float, str]],
    *,
    video_meta: Dict[str, Any],
    ast_entry: Optional[AstLogEntry] = None,
    min_gap_sec: float = 60.0,
    max_gap_sec: float = 480.0,
    before_window_sec: float = 65.0,
    after_window_sec: float = 35.0,
    max_context_lines: int = 5,
    include_edges: bool = False,
) -> List[SongCandidate]:
    """从单个分 P 的按时间升序字幕列表中提取空白区间候选."""
    if not sub_rows:
        return []

    bvid = str(video_meta["bvid"])
    page = int(video_meta["page"])
    up_name = str(video_meta.get("up_name") or "")
    pub_date = str(video_meta.get("pub_date") or "")
    title = str(video_meta.get("title") or "")
    part_title = str(video_meta.get("part_title") or "")
    part_duration = float(video_meta.get("duration_sec") or 0.0)
    song_session = is_song_session_title(title, part_title)

    raw_gaps: List[Tuple[float, float, int, int, str]] = []
    # (gap_start, gap_end, left_idx, right_idx, edge_kind)
    # left_idx: 左侧最近一条字幕下标（-1 表示开场前）；right_idx: 右侧最近一条字幕下标（len 表示散场后）

    if include_edges:
        first_st = float(sub_rows[0][0])
        if min_gap_sec <= first_st <= max_gap_sec:
            raw_gaps.append((0.0, first_st, -1, 0, "opening"))

    running_end = float(sub_rows[0][1])
    running_end_idx = 0
    for idx in range(1, len(sub_rows)):
        st = float(sub_rows[idx][0])
        ed = float(sub_rows[idx][1])
        gap_dur = st - running_end
        if min_gap_sec <= gap_dur <= max_gap_sec:
            raw_gaps.append((running_end, st, running_end_idx, idx, "middle"))
        if ed >= running_end:
            running_end = ed
            running_end_idx = idx

    if include_edges and part_duration > 0:
        tail_dur = part_duration - running_end
        if min_gap_sec <= tail_dur <= max_gap_sec:
            raw_gaps.append((running_end, part_duration, running_end_idx, len(sub_rows), "ending"))

    candidates: List[SongCandidate] = []
    n = len(sub_rows)
    for g_st, g_ed, l_idx, r_idx, edge_kind in raw_gaps:
        dur = round(g_ed - g_st, 1)

        before_lines: List[str] = []
        if l_idx >= 0:
            i = l_idx
            while i >= 0 and len(before_lines) < max_context_lines:
                st_i, ed_i, txt_i = sub_rows[i]
                if (g_st - float(ed_i)) > before_window_sec and before_lines:
                    break
                if (g_st - float(ed_i)) <= before_window_sec:
                    before_lines.append(str(txt_i).strip())
                i -= 1
            before_lines.reverse()

        after_lines: List[str] = []
        if r_idx < n:
            j = r_idx
            while j < n and len(after_lines) < max_context_lines:
                st_j, ed_j, txt_j = sub_rows[j]
                if (float(st_j) - g_ed) > after_window_sec and after_lines:
                    break
                if (float(st_j) - g_ed) <= after_window_sec:
                    after_lines.append(str(txt_j).strip())
                j += 1

        guessed = guess_song_title(before_lines, after_lines)
        tier, score, signals = score_candidate(
            duration_sec=dur,
            is_song_session=song_session,
            ast_entry=ast_entry,
            before_lines=before_lines,
            after_lines=after_lines,
            guessed_title=guessed,
            edge_kind=edge_kind,
        )

        candidates.append(
            SongCandidate(
                tier=tier,
                score=score,
                up_name=up_name,
                pub_date=pub_date,
                bvid=bvid,
                page=page,
                video_title=title,
                part_title=part_title,
                start_sec=round(g_st, 1),
                end_sec=round(g_ed, 1),
                duration_sec=dur,
                start_hms=format_hms(g_st),
                end_hms=format_hms(g_ed),
                edge_kind=edge_kind,
                guessed_title=guessed,
                before_text=" | ".join(before_lines),
                after_text=" | ".join(after_lines),
                before_lines=before_lines,
                after_lines=after_lines,
                bilibili_url=build_bilibili_jump_url(bvid, page, g_st, lead_sec=5),
                is_song_session=song_session,
                ast_spans=ast_entry.ast_spans if ast_entry is not None else None,
                ast_deleted_subs=ast_entry.deleted_subs if ast_entry is not None else None,
                signals=signals,
            )
        )

    return candidates


def parse_extra_meta_song_intervals(extra_meta_raw: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """解析 videos.extra_meta 中的 song_intervals 契约字段.

    返回值语义：
      - None : 历史存量记录（不含 song_intervals 键），应回退字幕空洞 + song_clean.log 轨道；
      - []   : 新增量经 AST 确认 0 首歌曲，直接跳过零误报；
      - list : 新增量持久化精确区间列表。
    """
    if not extra_meta_raw:
        return None
    try:
        meta = json.loads(extra_meta_raw)
    except Exception:
        return None
    if not isinstance(meta, dict) or "song_intervals" not in meta:
        return None
    val = meta.get("song_intervals")
    if not isinstance(val, list):
        return None
    return [x for x in val if isinstance(x, dict) and "start_sec" in x and "end_sec" in x]


def extract_from_ast_intervals(
    ast_intervals: Sequence[Dict[str, Any]],
    sub_rows: Sequence[Tuple[float, float, str]],
    *,
    video_meta: Dict[str, Any],
    min_gap_sec: float = 60.0,
    max_gap_sec: float = 480.0,
    before_window_sec: float = 65.0,
    after_window_sec: float = 35.0,
    max_context_lines: int = 5,
    include_instrumental: bool = False,
) -> List[SongCandidate]:
    """基于 videos.extra_meta.song_intervals 精确 AST 区间提取候选（新增量主轨道）."""
    if not ast_intervals:
        return []

    bvid = str(video_meta["bvid"])
    page = int(video_meta["page"])
    up_name = str(video_meta.get("up_name") or "")
    pub_date = str(video_meta.get("pub_date") or "")
    title = str(video_meta.get("title") or "")
    part_title = str(video_meta.get("part_title") or "")
    song_session = is_song_session_title(title, part_title)

    song_only_cnt = sum(1 for iv in ast_intervals if str(iv.get("kind") or "song") == "song")
    synthetic_ast = AstLogEntry(
        bvid=bvid,
        page=page,
        deleted_subs=0,
        orig_subs=len(sub_rows),
        remaining_subs=len(sub_rows),
        ast_spans=len(ast_intervals),
    )

    candidates: List[SongCandidate] = []
    for iv in ast_intervals:
        kind = str(iv.get("kind") or "song")
        if kind == "instrumental" and not include_instrumental:
            continue
        g_st = float(iv["start_sec"])
        g_ed = float(iv["end_sec"])
        dur = round(g_ed - g_st, 1)
        if dur < min_gap_sec or dur > max_gap_sec:
            continue

        # 提取区间前 before_window_sec 与后 after_window_sec 内的报幕/反馈字幕
        before_lines = [
            str(txt).strip()
            for (st_i, ed_i, txt) in sub_rows
            if (g_st - before_window_sec) <= float(ed_i) <= (g_st + 5.0)
        ][-max_context_lines:]
        after_lines = [
            str(txt).strip()
            for (st_j, ed_j, txt) in sub_rows
            if (g_ed - 5.0) <= float(st_j) <= (g_ed + after_window_sec)
        ][:max_context_lines]

        guessed = guess_song_title(before_lines, after_lines)
        tier, score, signals = score_candidate(
            duration_sec=dur,
            is_song_session=song_session,
            ast_entry=synthetic_ast,
            before_lines=before_lines,
            after_lines=after_lines,
            guessed_title=guessed,
            edge_kind="middle",
        )
        # AST 持久化精确区间额外标记与置信加成
        score += 1
        signals = [f"AST精确({kind})"] + signals

        sv_host_ratio = float(iv["sv_host_ratio"]) if iv.get("sv_host_ratio") is not None else None
        sv_avg_sim = float(iv["sv_avg_sim"]) if iv.get("sv_avg_sim") is not None else None
        sv_max_sim = float(iv["sv_max_sim"]) if iv.get("sv_max_sim") is not None else None
        raw_singers = iv.get("sv_singers")
        sv_singers = [str(s) for s in raw_singers if str(s).strip()] if isinstance(raw_singers, list) else []

        if sv_host_ratio is not None:
            if sv_host_ratio >= 0.30 or (sv_avg_sim is not None and sv_avg_sim >= 0.45):
                score += 2
                s_tag = ",".join(sv_singers) if sv_singers else "主播"
                signals.append(f"声纹真唱({s_tag},H{int(round(sv_host_ratio * 100))}%)")
            elif sv_host_ratio == 0.0 and sv_max_sim is not None and sv_max_sim < 0.35:
                score -= 2
                signals.append(f"声纹偏低(H0%,max={sv_max_sim:.2f})")
            else:
                signals.append(f"声纹(H{int(round(sv_host_ratio * 100))}%)")

        if score >= 7:
            tier = "high"
        elif score >= 4:
            tier = "medium"
        else:
            tier = "low"

        candidates.append(
            SongCandidate(
                tier=tier,
                score=score,
                up_name=up_name,
                pub_date=pub_date,
                bvid=bvid,
                page=page,
                video_title=title,
                part_title=part_title,
                start_sec=round(g_st, 1),
                end_sec=round(g_ed, 1),
                duration_sec=dur,
                start_hms=format_hms(g_st),
                end_hms=format_hms(g_ed),
                edge_kind="middle",
                guessed_title=guessed,
                before_text=" | ".join(before_lines),
                after_text=" | ".join(after_lines),
                before_lines=before_lines,
                after_lines=after_lines,
                # AST 区间首尾已内缩 4.5s，空降提前 8s 刚好衔接前奏/报幕
                bilibili_url=build_bilibili_jump_url(bvid, page, g_st, lead_sec=8),
                is_song_session=song_session,
                ast_spans=song_only_cnt or len(ast_intervals),
                ast_deleted_subs=None,
                signals=signals,
                detect_source="ast_extra_meta",
                ast_kind=kind,
                sv_host_ratio=sv_host_ratio,
                sv_avg_sim=sv_avg_sim,
                sv_max_sim=sv_max_sim,
                sv_singers=sv_singers,
            )
        )
    return candidates


def open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def run_extraction(
    *,
    db_path: Path,
    song_log_path: Optional[Path] = DEFAULT_SONG_LOG,
    up_name: Optional[str] = None,
    year: Optional[str] = None,
    bvid: Optional[str] = None,
    song_session_only: bool = False,
    include_zero_ast: bool = False,
    include_edges: bool = False,
    include_instrumental: bool = False,
    min_gap_sec: float = 60.0,
    max_gap_sec: float = 480.0,
    min_tier: str = "low",
) -> Tuple[List[SongCandidate], Dict[str, Any]]:
    t0 = time.perf_counter()
    ast_map = parse_song_clean_log(song_log_path)

    conn = open_readonly_sqlite(db_path)
    try:
        clauses = ["(subtitle_status = 'ok' OR extra_meta LIKE '%song_intervals%')", "is_visible = 1"]
        params: List[Any] = []
        if up_name:
            clauses.append("up_name = ?")
            params.append(up_name.strip())
        if year:
            clauses.append("pub_date LIKE ?")
            params.append(f"{year.strip()}%")
        if bvid:
            clauses.append("bvid = ?")
            params.append(bvid.strip())

        video_rows = conn.execute(
            f"""
            SELECT bvid, page, up_name, pub_date, pub_ts, title, part_title,
                   duration_sec, line_count, song_filter_status, extra_meta
              FROM videos
             WHERE {' AND '.join(clauses)}
             ORDER BY pub_ts DESC, bvid DESC, page ASC
            """,
            params,
        ).fetchall()

        target_videos: List[Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]] = []
        skipped_zero_ast = 0
        skipped_non_song_title = 0
        ast_meta_parts = 0
        ast_meta_empty_skipped = 0

        for vr in video_rows:
            vd = dict(vr)
            key = (str(vd["bvid"]), int(vd["page"]))
            ast_entry = ast_map.get(key)
            if song_session_only and not is_song_session_title(vd["title"], vd["part_title"]):
                skipped_non_song_title += 1
                continue

            meta_intervals = parse_extra_meta_song_intervals(vd.get("extra_meta"))
            if meta_intervals is not None:
                # 新增量轨道：明确持久化了 song_intervals
                if len(meta_intervals) == 0:
                    ast_meta_empty_skipped += 1
                    skipped_zero_ast += 1
                    continue
                ast_meta_parts += 1
                target_videos.append((vd, meta_intervals))
                continue

            # 历史存量轨道：需要非空字幕 + song_clean.log 交叉过滤
            if int(vd.get("line_count") or 0) <= 0:
                continue
            if not include_zero_ast and ast_entry is not None and ast_entry.ast_spans == 0:
                skipped_zero_ast += 1
                continue
            target_videos.append((vd, None))

        tier_rank = {"low": 0, "medium": 1, "high": 2}
        min_rank = tier_rank.get(min_tier, 0)

        all_candidates: List[SongCandidate] = []
        parts_with_candidates = 0

        for vd, meta_intervals in target_videos:
            b = str(vd["bvid"])
            p = int(vd["page"])
            sub_rows = conn.execute(
                """
                SELECT start_sec, end_sec, content
                  FROM subtitles
                 WHERE bvid = ? AND page = ? AND is_visible = 1
                 ORDER BY start_sec ASC, id ASC
                """,
                (b, p),
            ).fetchall()
            tuples = [(float(r[0]), float(r[1]), str(r[2])) for r in sub_rows]
            if meta_intervals is not None:
                part_cands = extract_from_ast_intervals(
                    meta_intervals,
                    tuples,
                    video_meta=vd,
                    min_gap_sec=min_gap_sec,
                    max_gap_sec=max_gap_sec,
                    include_instrumental=include_instrumental,
                )
            else:
                part_cands = extract_gaps_for_part(
                    tuples,
                    video_meta=vd,
                    ast_entry=ast_map.get((b, p)),
                    min_gap_sec=min_gap_sec,
                    max_gap_sec=max_gap_sec,
                    include_edges=include_edges,
                )
            filtered = [c for c in part_cands if tier_rank[c.tier] >= min_rank]
            if filtered:
                parts_with_candidates += 1
                all_candidates.extend(filtered)
    finally:
        conn.close()

    elapsed_sec = round(time.perf_counter() - t0, 2)
    by_tier = Counter(c.tier for c in all_candidates)
    by_up = Counter(c.up_name for c in all_candidates)
    by_year = Counter(c.pub_date[:4] for c in all_candidates if c.pub_date)
    by_detect_source = Counter(c.detect_source for c in all_candidates)
    guessed_cnt = sum(1 for c in all_candidates if c.guessed_title)
    song_sess_cnt = sum(1 for c in all_candidates if c.is_song_session)

    summary: Dict[str, Any] = {
        "db_path": str(db_path),
        "song_log_loaded": len(ast_map),
        "scanned_parts": len(target_videos),
        "ast_meta_parts": ast_meta_parts,
        "ast_meta_empty_skipped_parts": ast_meta_empty_skipped,
        "skipped_zero_ast_parts": skipped_zero_ast,
        "skipped_non_song_title_parts": skipped_non_song_title,
        "parts_with_candidates": parts_with_candidates,
        "total_candidates": len(all_candidates),
        "by_detect_source": dict(by_detect_source),
        "guessed_title_count": guessed_cnt,
        "from_song_session_count": song_sess_cnt,
        "by_tier": dict(by_tier),
        "by_up": dict(by_up),
        "by_year": dict(sorted(by_year.items())),
        "params": {
            "min_gap_sec": min_gap_sec,
            "max_gap_sec": max_gap_sec,
            "song_session_only": song_session_only,
            "include_zero_ast": include_zero_ast,
            "include_edges": include_edges,
            "include_instrumental": include_instrumental,
            "min_tier": min_tier,
            "up_name": up_name,
            "year": year,
            "bvid": bvid,
        },
        "elapsed_sec": elapsed_sec,
    }
    return all_candidates, summary


def write_outputs(
    candidates: Sequence[SongCandidate],
    summary: Dict[str, Any],
    out_prefix: Path,
) -> Tuple[Path, Path]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")

    payload = {
        "summary": summary,
        "candidates": [asdict(c) for c in candidates],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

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
        "guessed_title",
        "video_title",
        "before_text",
        "after_text",
        "bilibili_url",
        "is_song_session",
        "ast_spans",
        "ast_deleted_subs",
        "detect_source",
        "ast_kind",
        "sv_host_ratio",
        "sv_avg_sim",
        "sv_singers",
        "signals",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for c in candidates:
            writer.writerow(
                {
                    "tier": c.tier,
                    "score": c.score,
                    "up_name": c.up_name,
                    "pub_date": c.pub_date,
                    "bvid": c.bvid,
                    "page": c.page,
                    "start_hms": c.start_hms,
                    "end_hms": c.end_hms,
                    "duration_sec": c.duration_sec,
                    "guessed_title": c.guessed_title,
                    "video_title": c.video_title,
                    "before_text": c.before_text,
                    "after_text": c.after_text,
                    "bilibili_url": c.bilibili_url,
                    "is_song_session": "1" if c.is_song_session else "0",
                    "ast_spans": "" if c.ast_spans is None else c.ast_spans,
                    "ast_deleted_subs": "" if c.ast_deleted_subs is None else c.ast_deleted_subs,
                    "detect_source": c.detect_source,
                    "ast_kind": c.ast_kind,
                    "sv_host_ratio": "" if c.sv_host_ratio is None else f"{round(c.sv_host_ratio * 100, 1)}%",
                    "sv_avg_sim": "" if c.sv_avg_sim is None else round(c.sv_avg_sim, 4),
                    "sv_singers": ",".join(c.sv_singers),
                    "signals": "; ".join(c.signals),
                }
            )
    return json_path, csv_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="基于现役字幕空洞与 AST 清洗日志，只读挖掘潜在歌曲时间段与报幕上下文"
    )
    parser.add_argument("--db", type=str, default=None, help="SQLite 主库路径（默认读取配置）")
    parser.add_argument(
        "--song-log",
        type=str,
        default=str(DEFAULT_SONG_LOG),
        help="clean_corpus_songs.py 输出日志路径（默认 data/tmp_asr/song_clean.log）",
    )
    parser.add_argument("--up", type=str, default=None, help="仅筛选指定成员（沐霂/又一/恬豆/梨安）")
    parser.add_argument("--year", type=str, default=None, help="仅筛选指定年份，如 2026")
    parser.add_argument("--bvid", type=str, default=None, help="仅筛选单个 BV 号")
    parser.add_argument(
        "--song-session-only",
        action="store_true",
        help="仅扫描标题含歌回/唱/KTV/生日/周年等关键词的场次",
    )
    parser.add_argument(
        "--include-zero-ast",
        action="store_true",
        help="包含 song_clean.log 显示 AST 检出 0 段歌曲的分 P（默认剔除）",
    )
    parser.add_argument(
        "--include-edges",
        action="store_true",
        help="包含开场前与散场后的边界空白区间（默认仅保留两句字幕之间的区间）",
    )
    parser.add_argument(
        "--include-instrumental",
        action="store_true",
        help="新增量 extra_meta.song_intervals 轨道中保留 kind=instrumental 纯音乐段（默认仅保留 song）",
    )
    parser.add_argument("--min-gap", type=float, default=60.0, help="最小空洞时长秒数（默认 60）")
    parser.add_argument("--max-gap", type=float, default=480.0, help="最大空洞时长秒数（默认 480）")
    parser.add_argument(
        "--min-tier",
        choices=("low", "medium", "high"),
        default="low",
        help="最低输出置信度分级（默认 low 输出全部）",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default=str(DEFAULT_OUT_PREFIX),
        help="导出文件前缀（将生成 .json 与 .csv，默认 data/tmp_asr/song_candidates）",
    )
    parser.add_argument("--preview", type=int, default=12, help="终端打印前 N 条高置信样本（默认 12）")
    args = parser.parse_args(argv)

    cfg = load_config(db_path=args.db)
    log_path = Path(args.song_log) if args.song_log else None
    candidates, summary = run_extraction(
        db_path=cfg.db_path,
        song_log_path=log_path,
        up_name=args.up,
        year=args.year,
        bvid=args.bvid,
        song_session_only=args.song_session_only,
        include_zero_ast=args.include_zero_ast,
        include_edges=args.include_edges,
        include_instrumental=args.include_instrumental,
        min_gap_sec=args.min_gap,
        max_gap_sec=args.max_gap,
        min_tier=args.min_tier,
    )

    json_path, csv_path = write_outputs(candidates, summary, Path(args.out_prefix))

    print("=== 潜在歌曲区间只读挖掘汇总 ===")
    print(
        f"耗时: {summary['elapsed_sec']}s | 扫描分P: {summary['scanned_parts']} "
        f"(剔除 AST=0 段分P: {summary['skipped_zero_ast_parts']}) | "
        f"命中分P: {summary['parts_with_candidates']}"
    )
    print(
        f"候选总数: {summary['total_candidates']} | "
        f"分级: high={summary['by_tier'].get('high', 0)}, "
        f"medium={summary['by_tier'].get('medium', 0)}, "
        f"low={summary['by_tier'].get('low', 0)}"
    )
    print(
        f"来自歌回标题场次: {summary['from_song_session_count']} | "
        f"报幕初猜出歌名: {summary['guessed_title_count']}"
    )
    print(f"成员分布: {summary['by_up']}")
    print(f"年份分布: {summary['by_year']}")
    print(f"已导出 JSON: {json_path}")
    print(f"已导出 CSV : {csv_path}")

    if args.preview > 0 and candidates:
        ranked = sorted(
            candidates,
            key=lambda c: (c.score, 1 if c.guessed_title else 0, c.pub_date),
            reverse=True,
        )
        print(f"\n=== 高置信样本预览（Top {min(args.preview, len(ranked))}）===")
        for idx, c in enumerate(ranked[: args.preview], start=1):
            guess_tag = f"《{c.guessed_title}》" if c.guessed_title else "（待定名）"
            print(
                f"{idx:2d}. [{c.tier.upper()}:{c.score}] {c.up_name} {c.pub_date} "
                f"{c.bvid} P{c.page} {c.start_hms}-{c.end_hms} ({int(round(c.duration_sec))}s) "
                f"{guess_tag}"
            )
            if c.before_text:
                print(f"    前文: {c.before_text[-90:]}")
            if c.after_text:
                print(f"    后文: {c.after_text[:90]}")
            print(f"    链接: {c.bilibili_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
