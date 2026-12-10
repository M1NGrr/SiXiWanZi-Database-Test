r"""漏斗 L1：抓取 B 站视频置顶/热门评论中的野生课代表时间轴，并与潜在歌曲候选区间自动对齐.

设计原则：
  - 纯只读访问 SQLite 主库（仅查询 videos.extra_meta 中的 aid），零主库写入；
  - 抓取结果按 bvid 持久化缓存到 `data/tmp_asr/l1_comments_cache.json`，支持随时中断与断点续抓；
  - 兼容多种野生时间轴写法：`HH:MM:SS`、`MM:SS`（含 >60 分钟如 `112:25`）、全角冒号、分 P 切换行（如 `2` / `P2` / `p2`）；
  - 区分“高置信歌单评论”（明确含歌曲/歌单/《》或同条评论命中 >= 3 个歌曲候选区间）与“普通时间轴线索”（仅作为 comment_cue 供 L2 判定，避免把“美女出现”等杂谈打卡误当歌名）。

用法：
  .\.venv\Scripts\python.exe scripts\enrich_songs_l1_comments.py --candidates data\tmp_asr\song_candidates.json
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sixiwanzi_corpus.bilibili_client import BilibiliClient
from sixiwanzi_corpus.config import load_config
from sixiwanzi_corpus.wbi import sign_wbi_params

DEFAULT_CANDIDATES = PROJECT_ROOT / "data" / "tmp_asr" / "song_candidates.json"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "tmp_asr" / "l1_comments_cache.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "tmp_asr" / "l1_enriched.json"

# 匹配整行分 P 切换标识，如 "2"、"P2"、"p2"、"分P2"、"2P"、"【P2】"
_RE_PAGE_HEADER = re.compile(
    r"^\s*(?:[【\[\(]?\s*(?:[Pp]|分[Pp]?)\s*(\d{1,2})\s*[】\]\)]?[:：]?|(\d{1,2})\s*[Pp]\s*[:：]?|([1-9]))\s*$"
)
# 匹配行首可选分 P + 时间戳 + 文本
_RE_TIMELINE_ITEM = re.compile(
    r"(?:(?<![0-9A-Za-z])[Pp](\d{1,2})\s+)?"
    r"(?<!\d)(\d{1,3})[:：](\d{2})(?:[:：](\d{2}))?(?!\d)"
    r"\s*[-—–·:：~\s]*(.*)"
)
_RE_BILI_EMOJI = re.compile(r"\[[^\[\]\n]{1,24}\]")
_RE_BOOK_MARK = re.compile(r"《([^《》]{1,36})》")
_RE_SONG_PREFIX = re.compile(
    r"^(?:歌曲演唱|歌曲|演唱|翻唱|弹唱|清唱|合唱|点歌|歌回|音乐|BGM|bgm)\s*[:：\-—]?\s*"
)

# 明显是直播杂谈/整活打卡而非歌名的关键词（降级为普通线索，不直接当 L1 确认歌名）
_NON_SONG_COMMENT_WORDS = (
    "开始直播",
    "开播",
    "下播",
    "美女出现",
    "打卡",
    "晚安",
    "吃饭",
    "外卖",
    "厕所",
    "美食屋",
    "收藏集",
    "抽奖",
    "舰长",
    "提督",
    "上舰",
    "游戏",
    "连麦",
    "切片",
    "时间轴",
    "杂谈",
    "聊天",
    "感谢",
    "公告",
    "省电",
    "划水",
    "笑死",
    "黑化",
    "假牙",
    "御姐音",
    "看视频",
    "看pv",
    "看PV",
)

_SONG_COMMENT_HINTS = (
    "歌单",
    "歌曲",
    "演唱",
    "翻唱",
    "弹唱",
    "清唱",
    "返场",
    "歌回",
    "《",
)


@dataclass(frozen=True)
class TimelineEntry:
    page: int
    sec: int
    raw_text: str
    clean_title: str
    has_song_marker: bool
    is_non_song: bool
    comment_idx: int


def parse_timestamp_sec(g1: str, g2: str, g3: Optional[str]) -> int:
    if g3 is not None:
        return int(g1) * 3600 + int(g2) * 60 + int(g3)
    return int(g1) * 60 + int(g2)


def clean_comment_label(raw_text: str) -> Tuple[str, bool, bool]:
    """清洗时间轴行文本，返回 (clean_title, has_song_marker, is_non_song)."""
    txt = _RE_BILI_EMOJI.sub("", raw_text or "").strip()
    txt = re.sub(r"\s+", " ", txt).strip(" -—–:：/|·~")
    if not txt:
        return "", False, True

    has_marker = any(k in txt for k in _SONG_COMMENT_HINTS)
    is_non_song = any(w in txt for w in _NON_SONG_COMMENT_WORDS)

    m_book = _RE_BOOK_MARK.search(txt)
    if m_book:
        title = m_book.group(1).strip()
        if title:
            return title, True, False

    cleaned = _RE_SONG_PREFIX.sub("", txt).strip()
    cleaned = cleaned.strip("《》「」“”\"'()（）")
    if len(cleaned) > 36:
        # 过长通常是弹幕吐槽/剧情描述，不太可能是纯歌名
        is_non_song = True
    return cleaned, has_marker, is_non_song


def parse_comment_timelines(messages: Sequence[str]) -> List[TimelineEntry]:
    """从单个视频的一组评论文本中解析出带分 P 与秒数的时间轴条目."""
    entries: List[TimelineEntry] = []
    for c_idx, msg in enumerate(messages):
        if not msg:
            continue
        cur_page = 1
        msg_has_song_hint = any(k in msg for k in ("歌单", "歌曲", "演唱", "歌回", "《"))
        parsed_in_msg: List[TimelineEntry] = []

        for raw_line in msg.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m_page = _RE_PAGE_HEADER.match(line)
            if m_page:
                p_str = m_page.group(1) or m_page.group(2) or m_page.group(3)
                if p_str:
                    cur_page = int(p_str)
                continue

            m_ts = _RE_TIMELINE_ITEM.match(line)
            if not m_ts:
                continue
            p_inline = m_ts.group(1)
            page_no = int(p_inline) if p_inline else cur_page
            if p_inline:
                cur_page = page_no
            sec = parse_timestamp_sec(m_ts.group(2), m_ts.group(3), m_ts.group(4))
            rest = (m_ts.group(5) or "").strip()
            clean_title, has_marker, is_non_song = clean_comment_label(rest)
            if not clean_title:
                continue
            parsed_in_msg.append(
                TimelineEntry(
                    page=page_no,
                    sec=sec,
                    raw_text=rest[:80],
                    clean_title=clean_title,
                    has_song_marker=has_marker or msg_has_song_hint,
                    is_non_song=is_non_song,
                    comment_idx=c_idx,
                )
            )

        # 单条评论至少有 2 条时间轴才认为是课代表时间轴，减少误抓
        if len(parsed_in_msg) >= 2:
            entries.extend(parsed_in_msg)
    return entries


def match_entries_to_candidates(
    candidates: Sequence[Dict[str, Any]],
    entries_by_bvid: Dict[str, List[TimelineEntry]],
    *,
    lead_tol_sec: float = 55.0,
    tail_tol_sec: float = 20.0,
) -> Dict[int, Dict[str, Any]]:
    """将解析出的评论时间轴与候选歌曲区间对齐，返回 {cand_idx: match_info}."""
    # 先按 bvid 分组
    idx_by_bvid: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, c in enumerate(candidates):
        idx_by_bvid.setdefault(str(c["bvid"]), []).append((idx, c))

    matches: Dict[int, Dict[str, Any]] = {}

    for bvid, items in idx_by_bvid.items():
        entries = entries_by_bvid.get(bvid) or []
        if not entries:
            continue

        # 统计每条评论（comment_idx）命中了多少个非杂谈候选区间，用于判断该评论是否是歌单
        raw_hits: Dict[int, List[Tuple[float, TimelineEntry]]] = {}
        comment_song_hits: Dict[int, int] = {}

        for cand_idx, c in items:
            c_page = int(c["page"])
            c_st = float(c["start_sec"])
            c_ed = float(c["end_sec"])
            for ent in entries:
                if ent.page != c_page:
                    continue
                # 课代表通常打在歌曲开头（允许提前 lead_tol_sec，或落在歌曲前半段/区间内）
                if (c_st - lead_tol_sec) <= ent.sec <= min(c_st + 90.0, c_ed + tail_tol_sec):
                    dist = abs(ent.sec - c_st)
                    raw_hits.setdefault(cand_idx, []).append((dist, ent))
                    if not ent.is_non_song:
                        comment_song_hits[ent.comment_idx] = comment_song_hits.get(ent.comment_idx, 0) + 1

        for cand_idx, hit_list in raw_hits.items():
            # 优先选：非杂谈 + 有歌曲标记 + 所属评论命中多首 + 距离起点最近
            hit_list.sort(
                key=lambda x: (
                    1 if x[1].is_non_song else 0,
                    0 if x[1].has_song_marker else 1,
                    -comment_song_hits.get(x[1].comment_idx, 0),
                    x[0],
                )
            )
            best_dist, best_ent = hit_list[0]
            c_hits = comment_song_hits.get(best_ent.comment_idx, 0)
            is_song_session = bool(candidates[cand_idx].get("is_song_session"))

            # 判定是否可直接作为 L1 确认歌名，还是仅作为 comment_cue 交给 L2 复核
            confirmed = (
                not best_ent.is_non_song
                and len(best_ent.clean_title) <= 28
                and (
                    best_ent.has_song_marker
                    or c_hits >= 3
                    or (is_song_session and c_hits >= 2)
                )
            )
            matches[cand_idx] = {
                "l1_confirmed": confirmed,
                "l1_title": best_ent.clean_title if confirmed else "",
                "comment_cue": f"{best_ent.sec}s {best_ent.raw_text}",
                "comment_dist_sec": round(best_dist, 1),
                "comment_song_hits": c_hits,
            }
    return matches


def load_aid_map(db_path: Path) -> Dict[str, int]:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    aid_map: Dict[str, int] = {}
    try:
        for bvid, extra_meta in conn.execute("SELECT DISTINCT bvid, extra_meta FROM videos"):
            if not extra_meta:
                continue
            try:
                m = json.loads(extra_meta)
                aid = int(m.get("aid") or 0)
                if aid > 0:
                    aid_map[str(bvid)] = aid
            except Exception:
                continue
    finally:
        conn.close()
    return aid_map


def fetch_comments_for_bvs(
    bvids: Sequence[str],
    *,
    aid_map: Dict[str, int],
    cache_path: Path,
    cookie: str = "",
    delay: float = 0.18,
    jitter: float = 0.07,
    save_every: int = 50,
) -> Dict[str, List[str]]:
    cache: Dict[str, List[str]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    todo = [b for b in bvids if b not in cache]
    print(f"[L1] 目标 BV: {len(bvids)} | 已缓存: {len(bvids) - len(todo)} | 待抓取: {len(todo)}", flush=True)
    if not todo:
        return cache

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bili = BilibiliClient(cookie=cookie, delay=delay, jitter=jitter, max_retries=2, timeout=12.0)
    t0 = time.perf_counter()
    fetched = 0
    errors = 0
    hits_with_ts = 0
    ts_quick = re.compile(r"\d{1,3}[:：]\d{2}")

    try:
        img_k, sub_k = bili.get_wbi_keys()
        for idx, bvid in enumerate(todo, start=1):
            aid = aid_map.get(bvid)
            msgs: List[str] = []
            try:
                if not aid:
                    vi = bili.get_video_info(bvid)
                    aid = vi.aid
                if aid:
                    params = sign_wbi_params(
                        {
                            "oid": aid,
                            "type": 1,
                            "mode": 3,
                            "pagination_str": '{"offset":""}',
                            "plat": 1,
                            "web_location": 1315875,
                        },
                        img_k,
                        sub_k,
                    )
                    resp = bili._request_json(
                        "https://api.bilibili.com/x/v2/reply/wbi/main",
                        params=params,
                        referer=f"https://www.bilibili.com/video/{bvid}",
                    )
                    data = resp.get("data") or {}
                    reps: List[Dict[str, Any]] = []
                    upper_top = (data.get("top") or {}).get("upper")
                    if upper_top:
                        reps.append(upper_top)
                    reps.extend(data.get("top_replies") or [])
                    reps.extend(data.get("replies") or [])
                    for r in reps:
                        m = ((r.get("content") or {}).get("message") or "").strip()
                        if m and len(ts_quick.findall(m)) >= 2:
                            msgs.append(m)
                        for sub in (r.get("replies") or []):
                            sm = ((sub.get("content") or {}).get("message") or "").strip()
                            if sm and len(ts_quick.findall(sm)) >= 2:
                                msgs.append(sm)
                cache[bvid] = msgs
                fetched += 1
                if msgs:
                    hits_with_ts += 1
            except Exception as exc:
                errors += 1
                # 风控或短暂异常不写入缓存，下次可重试；若是 404/视频失效(-404/-400/12002)写入空列表避免死循环
                err_s = str(exc)
                if any(code in err_s for code in ("[-404]", "[12002]", "[12061]", "[-400]")):
                    cache[bvid] = []
                if errors <= 10 or errors % 20 == 0:
                    print(f"[L1][WARN] {bvid}: {err_s[:100]}", flush=True)

            if idx % save_every == 0 or idx == len(todo):
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 0.1)
                eta = (len(todo) - idx) / max(rate, 0.01)
                print(
                    f"[L1] 进度 {idx}/{len(todo)} | 含时间轴评论BV={hits_with_ts} | "
                    f"错误={errors} | 已用 {elapsed:.0f}s | 预计剩余 {eta:.0f}s",
                    flush=True,
                )
    finally:
        bili.close()
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="漏斗 L1：抓取 B 站评论时间轴并对齐歌曲候选区间")
    parser.add_argument("--candidates", type=str, default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--delay", type=float, default=0.18, help="请求基础间隔秒数（默认 0.18）")
    parser.add_argument("--no-fetch", action="store_true", help="仅使用本地缓存做对齐，不发网络请求")
    args = parser.parse_args(argv)

    cfg = load_config()
    cand_path = Path(args.candidates)
    payload = json.loads(cand_path.read_text(encoding="utf-8"))
    candidates: List[Dict[str, Any]] = payload["candidates"]

    # 优先顺序：歌回 BV 在前，其次按候选数降序
    bv_counts: Dict[str, int] = {}
    bv_is_song: Dict[str, bool] = {}
    for c in candidates:
        b = str(c["bvid"])
        bv_counts[b] = bv_counts.get(b, 0) + 1
        if c.get("is_song_session"):
            bv_is_song[b] = True
    ordered_bvs = sorted(
        bv_counts.keys(),
        key=lambda b: (1 if bv_is_song.get(b) else 0, bv_counts[b]),
        reverse=True,
    )

    cache_path = Path(args.cache)
    if args.no_fetch:
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    else:
        aid_map = load_aid_map(cfg.db_path)
        cache = fetch_comments_for_bvs(
            ordered_bvs,
            aid_map=aid_map,
            cache_path=cache_path,
            cookie=cfg.bilibili_cookie,
            delay=args.delay,
        )

    entries_by_bvid: Dict[str, List[TimelineEntry]] = {}
    bvs_with_entries = 0
    total_entries = 0
    for bvid in ordered_bvs:
        msgs = cache.get(bvid) or []
        if not msgs:
            continue
        parsed = parse_comment_timelines(msgs)
        if parsed:
            entries_by_bvid[bvid] = parsed
            bvs_with_entries += 1
            total_entries += len(parsed)

    matches = match_entries_to_candidates(candidates, entries_by_bvid)
    confirmed_n = sum(1 for m in matches.values() if m["l1_confirmed"])
    cue_only_n = len(matches) - confirmed_n

    out_payload = {
        "summary": {
            "total_candidates": len(candidates),
            "unique_bvs": len(ordered_bvs),
            "bvs_with_timelines": bvs_with_entries,
            "parsed_timeline_entries": total_entries,
            "matched_candidates": len(matches),
            "l1_confirmed_songs": confirmed_n,
            "l1_cue_only": cue_only_n,
        },
        "matches": {str(k): v for k, v in matches.items()},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== L1 评论区时间轴对齐汇总 ===")
    print(json.dumps(out_payload["summary"], ensure_ascii=False, indent=2))
    print(f"已输出: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
