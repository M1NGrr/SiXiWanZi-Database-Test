r"""存量语料库纯音乐幻觉与歌曲歌词批量清洗引擎（基于 AudioSet AST，支持断点续跑与 PAUSE_SONG 优雅暂停）.

说明：
  - 运行于 .venv-qwen-asr 环境（复用 PyTorch CUDA 12.8 + transformers，零新依赖）；
  - 严格跳过人工校对锁定行（content_locked = 1），并顺带清理漏网热词串联泄露句；
  - 已清洗分 P 标记 videos.song_filter_status = 'done'，中断或暂停后重跑自动续接；
  - 优雅暂停：创建 data\tmp_asr\PAUSE_SONG，当前分 P 原子落库后即退出并自动清理哨兵。

用法：
  $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.6,max_split_size_mb:64"
  .\.venv-qwen-asr\Scripts\python.exe scripts\clean_corpus_songs.py --bvid BV14R1KzfEmT --dry-run
  .\.venv-qwen-asr\Scripts\python.exe scripts\clean_corpus_songs.py --limit 0
"""

from __future__ import annotations

import argparse
import gc
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from sixiwanzi_corpus.bilibili_client import BilibiliClient
from sixiwanzi_corpus.config import AppConfig, load_config
from sixiwanzi_corpus.db import CorpusDB
from sixiwanzi_corpus.song_filter import (
    AstSongDetector,
    DEFAULT_AST_MODEL_DIR,
    DEFAULT_EDGE_TRIM_SEC,
    DEFAULT_MAX_GAP_SEC,
    DEFAULT_MIN_DUR_SEC,
    DEFAULT_STRIDE_SEC,
    is_hotword_leak_text,
    should_filter_subtitle,
)

WAV_TMP_DIR = PROJECT_ROOT / "data" / "tmp_asr" / "song_clean_wav"
PAUSE_SENTINEL = PROJECT_ROOT / "data" / "tmp_asr" / "PAUSE_SONG"


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _download_and_convert_wav(bili: BilibiliClient, bvid: str, cid: int, out_wav: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，请确认已加入系统 PATH")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_m4a = out_wav.with_suffix(".m4a")
    try:
        urls = bili.get_audio_stream_urls(bvid, cid)
        if not urls:
            raise RuntimeError(f"未获取到音频流 URL: {bvid} (cid={cid})")
        bili.download_stream_file(urls, tmp_m4a, bvid=bvid)
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(tmp_m4a),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size < 3200:
            raise RuntimeError(f"FFmpeg 转码失败: {proc.stderr.strip()}")
        return out_wav
    finally:
        tmp_m4a.unlink(missing_ok=True)


def _load_wav_16k(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, sr


def list_clean_targets(
    db: CorpusDB,
    *,
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    year: Optional[str] = None,
    limit: int = 0,
    force: bool = False,
) -> List[Dict[str, Any]]:
    clauses = ["subtitle_status = 'ok'", "line_count > 0"]
    params: List[Any] = []
    if not force:
        clauses.append("(song_filter_status IS NULL OR song_filter_status = '' OR song_filter_status = 'none')")
    if bvid:
        clauses.append("bvid = ?")
        params.append(bvid.strip())
    if page is not None:
        clauses.append("page = ?")
        params.append(int(page))
    if up_name:
        clauses.append("up_name = ?")
        params.append(up_name.strip())
    if year:
        clauses.append("pub_date LIKE ?")
        params.append(f"{year.strip()}%")

    sql = f"""
        SELECT bvid, page, cid, up_name, pub_date, duration_sec, line_count, title
          FROM videos
         WHERE {' AND '.join(clauses)}
         ORDER BY pub_ts DESC, bvid DESC, page ASC
    """
    if limit and limit > 0:
        sql += f" LIMIT {int(limit)}"

    with db.session() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def run_song_cleaning(
    *,
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    year: Optional[str] = None,
    limit: int = 0,
    batch_size: int = 48,
    stride_sec: float = DEFAULT_STRIDE_SEC,
    edge_trim_sec: float = DEFAULT_EDGE_TRIM_SEC,
    min_dur_sec: float = DEFAULT_MIN_DUR_SEC,
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
    prefetch: int = 3,
    force: bool = False,
    dry_run: bool = False,
    log_file: Optional[str] = None,
) -> int:
    log_fp = None
    if log_file:
        lp = Path(log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = lp.open("a", encoding="utf-8", buffering=1)

    def emit(msg: str) -> None:
        line = f"[{_ts()}][SONG] {msg}"
        print(line, flush=True)
        if log_fp is not None:
            log_fp.write(line + "\n")

    cfg: AppConfig = load_config()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass

    db = CorpusDB(cfg.db_path)
    db.init_db()

    PAUSE_SENTINEL.unlink(missing_ok=True)

    targets = list_clean_targets(
        db,
        bvid=bvid,
        page=page,
        up_name=up_name,
        year=year,
        limit=limit,
        force=force,
    )
    total_hours = sum(int(t.get("duration_sec") or 0) for t in targets) / 3600.0
    emit(
        f"待清洗分 P: {len(targets)} 个（总时长 {total_hours:.2f} 小时）| "
        f"stride={stride_sec}s, edge_trim={edge_trim_sec}s, min_dur={min_dur_sec}s, "
        f"batch={batch_size}, prefetch={prefetch}, dry_run={dry_run}"
    )
    if not targets:
        emit("全部目标分 P 均已完成纯音乐/歌曲清洗。")
        if log_fp is not None:
            log_fp.close()
        return 0

    WAV_TMP_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    detector = AstSongDetector(
        model_dir=DEFAULT_AST_MODEL_DIR,
        device="cuda:0",
        batch_size=batch_size,
        stride_sec=stride_sec,
    ).load()
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    emit(f"AST 音频模型就绪 (加载 {time.perf_counter()-t_load:.2f}s, 显存 {vram_gb:.2f} GB)")

    n_prefetch = max(1, min(int(prefetch), len(targets), 4))
    work_q: "queue.Queue[Optional[Tuple[int, Dict[str, Any]]]]" = queue.Queue()
    for idx, item in enumerate(targets, start=1):
        work_q.put((idx, item))
    for _ in range(n_prefetch):
        work_q.put(None)

    ready_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=max(2, n_prefetch + 1))
    stop_event = threading.Event()
    active_workers = [n_prefetch]
    workers_lock = threading.Lock()

    def _prefetch_worker(wid: int) -> None:
        bili = BilibiliClient(
            cookie=cfg.bilibili_cookie,
            delay=min(cfg.request_delay, 0.25),
            jitter=min(cfg.request_jitter, 0.1),
            max_retries=cfg.max_retries,
        )
        try:
            while not stop_event.is_set() and not PAUSE_SENTINEL.exists():
                try:
                    pkt = work_q.get_nowait()
                except queue.Empty:
                    break
                if pkt is None:
                    break
                idx, item = pkt
                b = str(item["bvid"])
                p = int(item["page"])
                cid = item.get("cid")
                wav_path = WAV_TMP_DIR / f"{b}_p{p}_w{wid}.wav"
                t0 = time.perf_counter()
                try:
                    if not cid:
                        vinfo = bili.get_video_info(b)
                        pinfo = next((x for x in vinfo.pages if x.page == p), None)
                        if not pinfo:
                            raise RuntimeError(f"B 站未找到分 P {p}")
                        cid = pinfo.cid
                    _download_and_convert_wav(bili, b, int(cid), wav_path)
                    arr, sr = _load_wav_16k(wav_path)
                    payload = {
                        "kind": "ready",
                        "idx": idx,
                        "item": item,
                        "arr": arr,
                        "sr": sr,
                        "prep_sec": round(time.perf_counter() - t0, 1),
                    }
                    while not stop_event.is_set():
                        try:
                            ready_q.put(payload, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                except Exception as exc:
                    if not stop_event.is_set():
                        ready_q.put({"kind": "error", "idx": idx, "item": item, "error": str(exc)})
                finally:
                    wav_path.unlink(missing_ok=True)
        finally:
            bili.close()
            with workers_lock:
                active_workers[0] -= 1
                if active_workers[0] == 0:
                    ready_q.put({"kind": "done"})

    threads = [
        threading.Thread(target=_prefetch_worker, args=(w,), name=f"song-pf-{w}", daemon=True)
        for w in range(n_prefetch)
    ]
    for th in threads:
        th.start()

    done_parts = 0
    failed_parts = 0
    total_deleted = 0
    total_locked_protected = 0
    total_leak_deleted = 0
    total_spans = 0
    t_all = time.perf_counter()

    try:
        while True:
            if PAUSE_SENTINEL.exists():
                stop_event.set()
                PAUSE_SENTINEL.unlink(missing_ok=True)
                emit(f"[PAUSED] 检测到 PAUSE_SONG，已完成 {done_parts}/{len(targets)} 个分 P，已安全退出并清理哨兵。")
                break

            msg = ready_q.get()
            kind = msg["kind"]
            if kind == "done":
                break
            idx = msg["idx"]
            item = msg["item"]
            b = str(item["bvid"])
            p = int(item["page"])
            up = str(item["up_name"])
            orig_lines = int(item.get("line_count") or 0)

            if kind == "error":
                failed_parts += 1
                emit(f"[{idx}/{len(targets)}] [FAIL] {up} {b} P{p}: {msg['error']}")
                continue

            t_inf = time.perf_counter()
            try:
                intervals, _ = detector.detect_intervals(
                    msg["arr"],
                    sr=msg["sr"],
                    edge_trim_sec=edge_trim_sec,
                    min_dur_sec=min_dur_sec,
                    max_gap_sec=max_gap_sec,
                )
            except Exception as exc:
                failed_parts += 1
                emit(f"[{idx}/{len(targets)}] [ERR_AST] {up} {b} P{p}: {exc}")
                continue
            finally:
                msg["arr"] = None
                if done_parts % 20 == 19:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            ast_sec = round(time.perf_counter() - t_inf, 2)

            with db.session() as conn:
                sub_rows = conn.execute(
                    """
                    SELECT id, start_sec, end_sec, speaker_label, speaker_sim, content, content_locked
                      FROM subtitles
                     WHERE bvid = ? AND page = ?
                     ORDER BY start_sec ASC, id ASC
                    """,
                    (b, p),
                ).fetchall()

            delete_ids: List[int] = []
            locked_skip = 0
            leak_cnt = 0
            for r in sub_rows:
                locked = int(r["content_locked"] or 0)
                if is_hotword_leak_text(str(r["content"])):
                    if locked == 1:
                        locked_skip += 1
                    else:
                        delete_ids.append(int(r["id"]))
                        leak_cnt += 1
                    continue
                if intervals:
                    in_song = should_filter_subtitle(
                        float(r["start_sec"]),
                        float(r["end_sec"]),
                        intervals,
                        speaker_label=str(r["speaker_label"] or "unknown"),
                        speaker_sim=r["speaker_sim"],
                        content_locked=0,
                    )
                    if in_song:
                        if locked == 1:
                            locked_skip += 1
                        else:
                            delete_ids.append(int(r["id"]))

            if dry_run:
                deleted_n = len(delete_ids)
                rem_n = len(sub_rows) - deleted_n
            else:
                res = db.apply_part_song_filter(b, p, delete_ids, status="done", song_intervals=intervals)
                deleted_n = int(res["deleted"])
                rem_n = int(res["remaining"])

            done_parts += 1
            total_deleted += deleted_n
            total_locked_protected += locked_skip
            total_leak_deleted += leak_cnt
            total_spans += len(intervals)

            tag_str = "DRY" if dry_run else "OK"
            emit(
                f"[{idx}/{len(targets)}] [{tag_str}] {up} {b} P{p}: "
                f"删 {deleted_n} / {len(sub_rows)} -> 剩 {rem_n} "
                f"(歌曲 {len(intervals)} 段, 锁保护 {locked_skip}, 热词泄露 {leak_cnt} | "
                f"prep={msg['prep_sec']}s, ast={ast_sec}s)"
            )

            if PAUSE_SENTINEL.exists():
                stop_event.set()
                PAUSE_SENTINEL.unlink(missing_ok=True)
                emit(f"[PAUSED] 检测到 PAUSE_SONG，已完成 {done_parts}/{len(targets)} 个分 P，已安全落库退出并清理哨兵。")
                break
    except KeyboardInterrupt:
        stop_event.set()
        emit(f"[INTERRUPTED] 收到 Ctrl+C，已完成 {done_parts}/{len(targets)} 个分 P（均已安全落库），重跑自动续接。")
    finally:
        stop_event.set()
        for th in threads:
            th.join(timeout=3.0)

    elapsed_min = round((time.perf_counter() - t_all) / 60.0, 2)
    emit(
        f"清洗汇总: done={done_parts}, failed={failed_parts}, "
        f"deleted_subs={total_deleted} (含热词泄露 {total_leak_deleted}), "
        f"locked_protected={total_locked_protected}, spans={total_spans}, 耗时 {elapsed_min} min"
    )
    if log_fp is not None:
        log_fp.close()
    return 0 if failed_parts == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="存量语料库 AST 纯音乐/歌曲歌词批量物理清洗脚本")
    parser.add_argument("--bvid", help="仅处理指定 BV 号")
    parser.add_argument("--page", type=int, help="配合 --bvid 仅处理指定分 P")
    parser.add_argument("--up", help="仅处理指定成员（沐霂/又一/恬豆/梨安）")
    parser.add_argument("--year", help="仅处理指定年份（如 2026）")
    parser.add_argument("--limit", type=int, default=0, help="限制本次处理分 P 数，0 表示全部未清洗分 P")
    parser.add_argument("--batch-size", type=int, default=48, help="AST GPU 批大小（默认 48）")
    parser.add_argument("--stride", type=float, default=DEFAULT_STRIDE_SEC, help="滑窗步长秒数（默认 2.5）")
    parser.add_argument("--edge-trim", type=float, default=DEFAULT_EDGE_TRIM_SEC, help="首尾边缘内缩秒数（默认 4.5）")
    parser.add_argument("--min-dur", type=float, default=DEFAULT_MIN_DUR_SEC, help="最小歌曲/纯音乐连续秒数（默认 20.0）")
    parser.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP_SEC, help="间奏桥接最大间隙秒数（默认 10.0）")
    parser.add_argument("--prefetch", type=int, default=3, help="后台并发下载+转码线程数（默认 3）")
    parser.add_argument("--force", action="store_true", help="强制重扫已完成 song_filter_status='done' 的分 P")
    parser.add_argument("--dry-run", action="store_true", help="仅干跑统计，不写库不删除")
    parser.add_argument("--log-file", help="可选：同步追加 UTF-8 日志到指定文件路径")
    args = parser.parse_args()
    raise SystemExit(
        run_song_cleaning(
            bvid=args.bvid,
            page=args.page,
            up_name=args.up,
            year=args.year,
            limit=args.limit,
            batch_size=args.batch_size,
            stride_sec=args.stride,
            edge_trim_sec=args.edge_trim,
            min_dur_sec=args.min_dur,
            max_gap_sec=args.max_gap,
            prefetch=args.prefetch,
            force=args.force,
            dry_run=args.dry_run,
            log_file=args.log_file,
        )
    )


if __name__ == "__main__":
    main()
