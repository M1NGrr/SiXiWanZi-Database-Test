"""基于 AudioSet AST（MIT/ast-finetuned-audioset-10-10-0.4593）的纯音乐与歌曲区间识别模块.

设计原则：
  - 模块顶层零 torch / transformers 导入，主环境 .venv 与云端只读服务可无痛导入纯 Python 区间判定函数；
  - GPU 音频分类器 AstSongDetector 按需导入 torch / transformers，运行于 .venv-qwen-asr；
  - 经 16 场跨成员/跨年代/高危反例（电台、动作电影、动作游戏、3D 团播吵架、2022 早期麦）校准后的默认参数：
      win_sec=10.0, stride_sec=2.5, edge_trim_sec=4.5, min_dur_sec=20.0, max_gap_sec=10.0,
      speech_thr=0.22, music_thr=0.55, singing_thr=0.18 (singing_music=0.45, singing_speech=0.30)；
  - 默认严格保护人工校对锁定行（content_locked=1），边缘高置信主播句需 >=85% 重叠才判为歌曲。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import PROJECT_ROOT

DEFAULT_AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_AST_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "ast-finetuned-audioset"

DEFAULT_WIN_SEC = 10.0
DEFAULT_STRIDE_SEC = 2.5
DEFAULT_EDGE_TRIM_SEC = 4.5
DEFAULT_MIN_DUR_SEC = 20.0
DEFAULT_MAX_GAP_SEC = 10.0

DEFAULT_SPEECH_THR = 0.22
DEFAULT_MUSIC_THR = 0.55
DEFAULT_SINGING_THR = 0.18
DEFAULT_SINGING_MUSIC_THR = 0.45
DEFAULT_SINGING_SPEECH_THR = 0.30
DEFAULT_GAP_MUSIC_THR = 0.45
DEFAULT_GAP_SPEECH_THR = 0.48

SPEECH_LABELS = frozenset(
    {
        "Speech",
        "Female speech, woman speaking",
        "Male speech, man speaking",
        "Conversation",
        "Narration, monologue",
        "Chatter",
    }
)
SINGING_LABELS = frozenset(
    {
        "Singing",
        "Female singing",
        "Male singing",
        "Choir",
        "Vocal music",
        "Chant",
        "Rapping",
        "Humming",
        "A capella",
        "Child singing",
    }
)
MUSIC_LABELS = frozenset(
    {
        "Music",
        "Pop music",
        "Electronic music",
        "Rock music",
        "Dance music",
        "Hip hop music",
        "Soundtrack music",
        "Musical instrument",
        "Music of Asia",
        "Jingle (music)",
        "Theme music",
        "Background music",
    }
)

# 与 qwen3_backfill.py 共享的常见热词串泄露特征（补齐不含“四禧丸子”时的漏网串，如“虚拟区 SC 电池 弹幕 虚环”）
_BASE_HOTWORD_TOKENS = ("四禧丸子", "上舰", "舰长", "提督", "虚拟区", "SC", "电池", "弹幕", "虚环")
_MEMBER_HOTWORD_TOKENS = (
    "沐霂",
    "小沐标",
    "大沐博士",
    "沐霖",
    "又一",
    "酥酥又",
    "又神",
    "王又一",
    "又爸",
    "恬豆",
    "恬豆包",
    "陈恬豆",
    "唐豆人",
    "猫猫币",
    "梨安",
    "向心梨",
    "肥梨",
    "大梨老师",
)


@dataclass(frozen=True)
class SongInterval:
    start_sec: float
    end_sec: float
    kind: str  # "song" | "instrumental"
    avg_speech: float
    avg_singing: float
    avg_music: float


def is_hotword_leak_text(text: str) -> bool:
    """检测纯提示词串联泄露（如 '虚拟区 SC 电池 弹幕 虚环' 等 Qwen3 热词串吐出）."""
    s = (text or "").strip()
    if not s:
        return False
    base_hits = sum(1 for tok in _BASE_HOTWORD_TOKENS if tok in s)
    if base_hits >= 4:
        return True
    all_hits = base_hits + sum(1 for tok in _MEMBER_HOTWORD_TOKENS if tok in s)
    if all_hits >= 5 and ("虚拟区" in s or "虚环" in s or "四禧丸子" in s):
        return True
    return False


def detect_music_song_intervals(
    timeline: Sequence[Dict[str, Any]],
    *,
    speech_thr: float = DEFAULT_SPEECH_THR,
    music_thr: float = DEFAULT_MUSIC_THR,
    singing_thr: float = DEFAULT_SINGING_THR,
    singing_music_thr: float = DEFAULT_SINGING_MUSIC_THR,
    singing_speech_thr: float = DEFAULT_SINGING_SPEECH_THR,
    edge_trim_sec: float = DEFAULT_EDGE_TRIM_SEC,
    min_dur_sec: float = DEFAULT_MIN_DUR_SEC,
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
) -> List[SongInterval]:
    """根据滑窗 AST 概率序列，提取高精度纯音乐/歌曲时间区间（含边界内缩与间奏桥接）."""
    if not timeline:
        return []

    flags: List[Tuple[float, float, bool, float, float, float]] = []
    for w in timeline:
        t0 = float(w["t0"])
        t1 = float(w["t1"])
        sp = float(w.get("sp", w.get("speech", 0.0)))
        sg = float(w.get("sg", w.get("singing", 0.0)))
        mu = float(w.get("mu", w.get("music", 0.0)))
        is_mus = (mu >= music_thr and sp <= speech_thr) or (
            sg >= singing_thr and mu >= singing_music_thr and sp <= singing_speech_thr
        )
        flags.append((t0, t1, is_mus, sp, sg, mu))

    raw_spans: List[List[Any]] = []
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i][2]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1][2]:
            j += 1
        # 片头（i==0）与片尾（j==n-1）不内缩，中间段按 10s 窗中心对齐内缩 edge_trim_sec
        st = flags[i][0] + (edge_trim_sec if i > 0 else 0.0)
        ed = flags[j][1] - (edge_trim_sec if j < n - 1 else 0.0)
        if ed > st:
            raw_spans.append([st, ed, i, j])
        i = j + 1

    merged: List[List[Any]] = []
    for sp_item in raw_spans:
        if merged and (sp_item[0] - merged[-1][1]) <= max_gap_sec:
            gap_wins = flags[merged[-1][3] + 1 : sp_item[2]]
            if gap_wins and all(
                g[5] >= DEFAULT_GAP_MUSIC_THR and g[3] <= DEFAULT_GAP_SPEECH_THR for g in gap_wins
            ):
                merged[-1][1] = sp_item[1]
                merged[-1][3] = sp_item[3]
                continue
        merged.append(sp_item)

    intervals: List[SongInterval] = []
    for st, ed, i0, i1 in merged:
        if (ed - st) < min_dur_sec:
            continue
        sub = flags[i0 : i1 + 1]
        avg_sp = sum(x[3] for x in sub) / len(sub)
        avg_sg = sum(x[4] for x in sub) / len(sub)
        avg_mu = sum(x[5] for x in sub) / len(sub)
        kind = "song" if avg_sg >= 0.025 else "instrumental"
        intervals.append(
            SongInterval(
                start_sec=round(float(st), 2),
                end_sec=round(float(ed), 2),
                kind=kind,
                avg_speech=round(avg_sp, 4),
                avg_singing=round(avg_sg, 4),
                avg_music=round(avg_mu, 4),
            )
        )
    return intervals


def serialize_song_intervals(intervals: Sequence[Any]) -> List[Dict[str, Any]]:
    """将 AST 检出的纯音乐/歌曲区间序列化为紧凑 JSON 列表（供持久化入 videos.extra_meta）."""
    out: List[Dict[str, Any]] = []
    for iv in intervals or ():
        if isinstance(iv, SongInterval):
            out.append(
                {
                    "start_sec": round(float(iv.start_sec), 2),
                    "end_sec": round(float(iv.end_sec), 2),
                    "kind": str(iv.kind or "instrumental"),
                    "avg_singing": round(float(iv.avg_singing), 4),
                    "avg_music": round(float(iv.avg_music), 4),
                    "avg_speech": round(float(iv.avg_speech), 4),
                }
            )
        elif isinstance(iv, dict):
            item: Dict[str, Any] = {
                "start_sec": round(float(iv.get("start_sec", 0.0)), 2),
                "end_sec": round(float(iv.get("end_sec", 0.0)), 2),
                "kind": str(iv.get("kind") or "instrumental"),
                "avg_singing": round(float(iv.get("avg_singing", 0.0)), 4),
                "avg_music": round(float(iv.get("avg_music", 0.0)), 4),
                "avg_speech": round(float(iv.get("avg_speech", 0.0)), 4),
            }
            for sv_k in ("sv_windows", "sv_host_ratio", "sv_avg_sim", "sv_max_sim", "sv_singers"):
                if sv_k in iv and iv[sv_k] is not None:
                    item[sv_k] = iv[sv_k]
            out.append(item)
        elif isinstance(iv, (tuple, list)) and len(iv) >= 2:
            out.append(
                {
                    "start_sec": round(float(iv[0]), 2),
                    "end_sec": round(float(iv[1]), 2),
                    "kind": str(iv[2]) if len(iv) > 2 and iv[2] else "instrumental",
                }
            )
    return out


def merge_song_intervals_into_extra_meta(
    raw_extra_meta: Any,
    intervals: Sequence[Any],
) -> str:
    """将 AST 检出区间无损合并写入 videos.extra_meta JSON（保留原有 aid / desc_snippet / ingest_origin 等字段）.

    注：即便是 0 首歌曲也会写入 `"song_intervals": []`，用于与旧存量（无该键）明确区分。
    """
    meta: Dict[str, Any]
    if isinstance(raw_extra_meta, dict):
        meta = dict(raw_extra_meta)
    elif isinstance(raw_extra_meta, str) and raw_extra_meta.strip():
        try:
            parsed = json.loads(raw_extra_meta)
            meta = parsed if isinstance(parsed, dict) else {}
        except Exception:
            meta = {}
    else:
        meta = {}
    meta["song_intervals"] = serialize_song_intervals(intervals)
    return json.dumps(meta, ensure_ascii=False, separators=(",", ":"))


def subtitle_overlap_ratio(
    start_sec: float,
    end_sec: float,
    intervals: Sequence[SongInterval],
) -> float:
    """计算某条字幕落入歌曲/纯音乐区间集合内的总重叠时长占比 [0.0, 1.0]."""
    if not intervals:
        return 0.0
    st = float(start_sec)
    ed = float(end_sec)
    if ed <= st:
        return 1.0 if any(iv.start_sec <= st <= iv.end_sec for iv in intervals) else 0.0
    dur = ed - st
    ov = 0.0
    for iv in intervals:
        if iv.end_sec <= st:
            continue
        if iv.start_sec >= ed:
            break
        ov += max(0.0, min(ed, iv.end_sec) - max(st, iv.start_sec))
    return min(1.0, ov / dur)


def should_filter_subtitle(
    start_sec: float,
    end_sec: float,
    intervals: Sequence[SongInterval],
    *,
    speaker_label: str = "unknown",
    speaker_sim: Optional[float] = None,
    content_locked: int = 0,
    normal_overlap_thr: float = 0.65,
    host_overlap_thr: float = 0.85,
    host_sim_thr: float = 0.55,
) -> bool:
    """判断单条字幕是否应作为纯音乐/歌曲歌词被剔除（默认严格保护人工锁定行）."""
    if int(content_locked or 0) == 1:
        return False
    if not intervals:
        return False
    ratio = subtitle_overlap_ratio(start_sec, end_sec, intervals)
    if speaker_label == "host" and (speaker_sim is not None and float(speaker_sim) >= host_sim_thr):
        return ratio >= host_overlap_thr
    return ratio >= normal_overlap_thr


def filter_vad_chunks_by_song_intervals(
    chunks: Sequence[Tuple[float, float, Any]],
    intervals: Sequence[SongInterval],
    *,
    sr: int = 16000,
    min_keep_sec: float = 0.6,
) -> Tuple[List[Tuple[float, float, Any]], int]:
    """在 Qwen3-ASR 转录前，将落入纯音乐/歌曲区间的 VAD 音频块剔除或按边界裁剪.

    返回：(保留的 chunks 列表, 被完全跳过或裁剪掉的音频总秒数取整)
    """
    if not chunks or not intervals:
        return list(chunks), 0

    kept: List[Tuple[float, float, Any]] = []
    skipped_sec = 0.0

    for c_start, c_end, arr in chunks:
        c_st = float(c_start)
        c_ed = float(c_end)
        if c_ed <= c_st:
            continue
        # 计算 [c_st, c_ed] 减去所有重叠 song interval 后的剩余说话子段
        remain: List[Tuple[float, float]] = [(c_st, c_ed)]
        for iv in intervals:
            if iv.end_sec <= c_st:
                continue
            if iv.start_sec >= c_ed:
                break
            next_remain: List[Tuple[float, float]] = []
            for r_st, r_ed in remain:
                if iv.end_sec <= r_st or iv.start_sec >= r_ed:
                    next_remain.append((r_st, r_ed))
                else:
                    if iv.start_sec > r_st:
                        next_remain.append((r_st, iv.start_sec))
                    if iv.end_sec < r_ed:
                        next_remain.append((iv.end_sec, r_ed))
            remain = next_remain
            if not remain:
                break

        if not remain:
            skipped_sec += c_ed - c_st
            continue

        if len(remain) == 1 and abs(remain[0][0] - c_st) < 0.05 and abs(remain[0][1] - c_ed) < 0.05:
            kept.append((c_start, c_end, arr))
            continue

        kept_dur = 0.0
        n_samples = len(arr)
        for r_st, r_ed in remain:
            if (r_ed - r_st) < min_keep_sec:
                continue
            i0 = max(0, int(round((r_st - c_st) * sr)))
            i1 = min(n_samples, int(round((r_ed - c_st) * sr)))
            if i1 - i0 < int(min_keep_sec * sr):
                continue
            kept.append((round(r_st, 3), round(r_ed, 3), arr[i0:i1]))
            kept_dur += r_ed - r_st
        skipped_sec += max(0.0, (c_ed - c_st) - kept_dur)

    return kept, int(round(skipped_sec))


class AstSongDetector:
    """运行在 .venv-qwen-asr 下的本地 GPU AST 音频分类器封装（懒加载 torch/transformers）."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_AST_MODEL_DIR,
        *,
        device: str = "cuda:0",
        batch_size: int = 48,
        win_sec: float = DEFAULT_WIN_SEC,
        stride_sec: float = DEFAULT_STRIDE_SEC,
    ):
        self.model_dir = Path(model_dir)
        self.device = device
        self.batch_size = int(batch_size)
        self.win_sec = float(win_sec)
        self.stride_sec = float(stride_sec)
        self._fe: Any = None
        self._model: Any = None
        self._idx_groups: Dict[str, List[int]] = {}
        self._dtype: Any = None

    def load(self) -> "AstSongDetector":
        if self._model is not None:
            return self
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        src = str(self.model_dir) if (self.model_dir / "config.json").exists() else DEFAULT_AST_MODEL_ID
        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        eff_device = self.device if use_cuda else "cpu"
        eff_dtype = torch.bfloat16 if use_cuda else torch.float32

        self._fe = ASTFeatureExtractor.from_pretrained(src)
        self._model = ASTForAudioClassification.from_pretrained(src, dtype=eff_dtype).to(eff_device)
        self._model.eval()
        self._dtype = eff_dtype

        id2label = {int(k): v for k, v in self._model.config.id2label.items()}
        self._idx_groups = {
            "speech": [k for k, v in id2label.items() if v in SPEECH_LABELS],
            "singing": [k for k, v in id2label.items() if v in SINGING_LABELS],
            "music": [k for k, v in id2label.items() if v in MUSIC_LABELS],
        }
        return self

    def score_waveform(self, arr: Any, sr: int = 16000) -> List[Dict[str, Any]]:
        import numpy as np
        import torch

        if self._model is None:
            self.load()

        total_n = len(arr)
        if total_n < int(2.0 * sr):
            return []

        win_n = int(self.win_sec * sr)
        stride_n = max(1, int(self.stride_sec * sr))
        starts = list(range(0, max(1, total_n - int(1.5 * sr)), stride_n))

        windows: List[Tuple[float, float, Any]] = []
        for s in starts:
            e = min(total_n, s + win_n)
            seg = arr[s:e]
            if len(seg) < win_n:
                seg = np.pad(seg, (0, win_n - len(seg)))
            windows.append((round(s / sr, 2), round(e / sr, 2), seg))

        device = next(self._model.parameters()).device
        sp_idx = self._idx_groups["speech"]
        sg_idx = self._idx_groups["singing"]
        mu_idx = self._idx_groups["music"]

        timeline: List[Dict[str, Any]] = []
        with torch.inference_mode():
            for i in range(0, len(windows), self.batch_size):
                batch = windows[i : i + self.batch_size]
                inputs = self._fe([w[2] for w in batch], sampling_rate=sr, return_tensors="pt")
                inputs = {k: v.to(device=device, dtype=self._dtype) for k, v in inputs.items()}
                probs = torch.sigmoid(self._model(**inputs).logits.float()).cpu().numpy()
                for (ts, te, _), p in zip(batch, probs):
                    timeline.append(
                        {
                            "t0": ts,
                            "t1": te,
                            "sp": round(float(np.max(p[sp_idx])), 4),
                            "sg": round(float(np.max(p[sg_idx])), 4),
                            "mu": round(float(np.max(p[mu_idx])), 4),
                        }
                    )
        return timeline

    def detect_intervals(
        self,
        arr: Any,
        sr: int = 16000,
        **detect_kwargs: Any,
    ) -> Tuple[List[SongInterval], List[Dict[str, Any]]]:
        timeline = self.score_waveform(arr, sr=sr)
        intervals = detect_music_song_intervals(timeline, **detect_kwargs)
        return intervals, timeline
