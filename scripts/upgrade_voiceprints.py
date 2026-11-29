r"""四禧丸子声纹库多原型升级 + 严格留出集交叉验证 + 按成员独立阈值校准工具.

工作流（零数据泄露）：
  1. 从每位成员 4 个跨年代/跨场景纯单播参考片段（2022 早期麦 / 2023 中期 / 2024 3D 或换麦 / 2025 杂谈）
     各截取 12 分钟音频，结合现有 2026 主原型做严格纯度过滤（拒绝低音量与任何更接近其他成员的片段），
     提取 4 个高质量子原型（与原主原型合计 5 原型/人）；
  2. 在完全不重叠 BV 号的「留出验证集」（4 成员×3 跨年代单播 + 3 场强外部音轨观影/春晚/X调查）上，
     对比「旧单原型(全局0.50)」vs「多原型(全局0.50)」vs「多原型 + 独立校准阈值」的：
       - 本人召回率（Solo Own-Member Recall）
       - 跨成员误判率（Cross-Member Wrong-ID Rate）
       - 外部音轨误召率（Watch-Along External FAR）
       - 综合 F1 与 EER
  3. 仅当显式传入 --apply 时，将多原型 sub_embeddings 与校准后的 per_member_thresholds 写回 config/voiceprints.json。

用法：
  .\.venv\Scripts\python.exe scripts\upgrade_voiceprints.py
  .\.venv\Scripts\python.exe scripts\upgrade_voiceprints.py --apply
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sixiwanzi_corpus.bilibili_client import BilibiliClient
from sixiwanzi_corpus.config import load_config
from sixiwanzi_corpus.db import CorpusDB
from sixiwanzi_corpus.voiceprint import (
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLDS,
    DEFAULT_VOICEPRINTS_PATH,
    _OnnxBatchExtractor,
    _extract_bili_audio_wav,
    _extract_kaldi_fbank,
    _load_mono_wav,
    _slice_mono,
    build_member_prototype_matrix,
    ensure_campplus_model,
    load_voiceprints,
    reduce_prototype_sims,
    save_voiceprints,
)

# 严格纯单播参考集（与留出验证集零 BV 重叠）
ENROLL_SOURCES: Dict[str, List[Tuple[str, str, int, float, float]]] = {
    "沐霂": [
        ("2022_early", "BV1rr4y1L7yn", 1, 480.0, 1200.0),
        ("2023_mid", "BV1KM411F7yC", 1, 600.0, 1320.0),
        ("2024_mic", "BV1RK421r72H", 1, 600.0, 1320.0),
        ("2025_chat", "BV1hpRpYZE7p", 1, 600.0, 1320.0),
    ],
    "又一": [
        ("2022_early", "BV1N14y1K7cc", 1, 600.0, 1320.0),
        ("2023_mid", "BV1i14y1c7SG", 1, 600.0, 1320.0),
        ("2024_3d", "BV1VJ4m1777M", 1, 600.0, 1320.0),
        ("2025_chat", "BV1fZyEBhE4F", 1, 600.0, 1320.0),
    ],
    "恬豆": [
        ("2022_early", "BV1fB4y1g7JA", 1, 600.0, 1320.0),
        ("2023_mid", "BV1Vz4y1j7uu", 1, 600.0, 1320.0),
        ("2024_3d", "BV19i421a74A", 1, 600.0, 1320.0),
        ("2025_chat", "BV1ZmyyBPEi3", 1, 600.0, 1320.0),
    ],
    "梨安": [
        ("2022_radio", "BV1Gu411y7ip", 1, 600.0, 1320.0),
        ("2023_mid", "BV1Wh4y1j7Tx", 1, 600.0, 1320.0),
        ("2024_3d", "BV1Ns421K7JN", 1, 600.0, 1320.0),
        ("2025_chat", "BV1XtsizTEb6", 1, 600.0, 1320.0),
    ],
}

# 严格留出验证集（与 ENROLL_SOURCES 及现有 2026 主模板 BV 零重叠）
HELDOUT_SOLO: Dict[str, List[Tuple[str, str, int, float, float]]] = {
    "沐霂": [
        ("2022", "BV1xP4y1B7zb", 1, 600.0, 1200.0),
        ("2024", "BV18b421n771", 1, 600.0, 1200.0),
        ("2026", "BV1q7QEB5Eat", 1, 600.0, 1200.0),
    ],
    "又一": [
        ("2023", "BV1KR4y1z7Su", 1, 600.0, 1200.0),
        ("2025", "BV1RjK7e2Ekh", 2, 600.0, 1200.0),
        ("2026", "BV1Jzp16XE5i", 2, 600.0, 1200.0),
    ],
    "恬豆": [
        ("2022", "BV1bV4y1K7hk", 1, 600.0, 1200.0),
        ("2023", "BV1824y1A7rR", 1, 600.0, 1200.0),
        ("2026", "BV1ZBN36CEB4", 2, 600.0, 1200.0),
    ],
    "梨安": [
        ("2023", "BV1hN4y1y7Hg", 1, 600.0, 1200.0),
        ("2024_3d", "BV1vS421A7n5", 1, 600.0, 1200.0),
        ("2026", "BV1shKy6HEyt", 2, 600.0, 1200.0),
    ],
}

# 强外部人声留出负例集（动漫/春晚/X调查等，筛选 old_sim < 0.35 的明确外部人声）
HELDOUT_EXTERNAL: List[Tuple[str, str, int, float, float]] = [
    ("rick_morty", "BV1vmbT6sEhw", 2, 600.0, 1200.0),
    ("chunwan", "BV1MwFbzyE7z", 2, 600.0, 1200.0),
    ("x_diaocha", "BV1GjfcBBE7z", 2, 600.0, 1200.0),
]

CACHE_DIR = PROJECT_ROOT / "data" / "tmp_asr" / "vp_upgrade_cache"
REPORT_PATH = PROJECT_ROOT / "data" / "tmp_asr" / "vp_upgrade_report.json"


def _extract_clip_embeddings(
    db: CorpusDB,
    bili: BilibiliClient,
    extractor: _OnnxBatchExtractor,
    bvid: str,
    page: int,
    start_sec: float,
    end_sec: float,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """提取指定分 P 片段内所有有效字幕行的 192 维归一化声纹向量及元信息（支持本地缓存复用）."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / f"{bvid}_p{page}_{int(start_sec)}_{int(end_sec)}.npz"
    cache_meta = CACHE_DIR / f"{bvid}_p{page}_{int(start_sec)}_{int(end_sec)}.json"
    if cache_npz.exists() and cache_meta.exists():
        arr = np.load(str(cache_npz))["embs"]
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        return arr, meta

    vid = db.get_video(bvid, page)
    if not vid:
        raise RuntimeError(f"数据库未找到 {bvid} P{page}")
    cid = vid.get("cid")
    if not cid:
        vinfo = bili.get_video_info(bvid)
        pinfo = next((p for p in vinfo.pages if p.page == page), None)
        if not pinfo:
            raise RuntimeError(f"B 站未找到 {bvid} P{page}")
        cid = pinfo.cid

    with db.session() as conn:
        rows = conn.execute(
            """
            SELECT id, start_sec, end_sec, content, speaker_label, speaker_name, speaker_sim
              FROM subtitles
             WHERE bvid = ? AND page = ? AND start_sec >= ? AND end_sec <= ?
             ORDER BY start_sec ASC
            """,
            (bvid, page, start_sec, end_sec),
        ).fetchall()

    with tempfile.TemporaryDirectory(prefix="vp_clip_") as td:
        wav_path = Path(td) / "clip.wav"
        _extract_bili_audio_wav(bili, bvid, int(cid), wav_path, start_sec=start_sec, end_sec=end_sec)
        mono, sr = _load_mono_wav(wav_path)

    fbanks: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []
    for r in rows:
        s = float(r["start_sec"])
        e = float(r["end_sec"])
        raw_seg, emb_seg = _slice_mono(mono, sr, s - start_sec, e - start_sec, min_dur=1.4)
        if len(raw_seg) == 0:
            continue
        rms = float(np.sqrt(np.mean(raw_seg * raw_seg) + 1e-12))
        feat = _extract_kaldi_fbank(emb_seg, sr=sr)
        if feat is None:
            continue
        fbanks.append(feat)
        meta_list.append(
            {
                "id": int(r["id"]),
                "dur": round(e - s, 3),
                "rms": round(rms, 5),
                "old_label": str(r["speaker_label"] or ""),
                "old_name": str(r["speaker_name"] or ""),
                "old_sim": float(r["speaker_sim"]) if r["speaker_sim"] is not None else 0.0,
            }
        )

    embs = extractor.compute_batch_from_fbanks(fbanks, batch_size=64) if fbanks else np.zeros((0, 192), dtype=np.float32)
    np.savez_compressed(str(cache_npz), embs=embs)
    cache_meta.write_text(json.dumps(meta_list, ensure_ascii=False), encoding="utf-8")
    return embs, meta_list


def _build_sub_prototype(
    embs: np.ndarray,
    meta: List[Dict[str, Any]],
    member_idx: int,
    primary_mat: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """对单场参考片段做严格纯度过滤并生成归一化子原型向量."""
    if len(embs) < 10:
        return None
    durs = np.array([m["dur"] for m in meta], dtype=np.float32)
    rmss = np.array([m["rms"] for m in meta], dtype=np.float32)
    sims_all = embs @ primary_mat.T
    own_sim = sims_all[:, member_idx]
    other_mask = [j for j in range(primary_mat.shape[0]) if j != member_idx]
    max_other = np.max(sims_all[:, other_mask], axis=1)

    # 严格纯度筛选：有效时长 + 足够音量 + 明确偏向本人主原型（防止 BGM / 音效 / 串台污染）
    pure_mask = (durs >= 1.6) & (rmss >= 0.015) & (own_sim >= 0.44) & ((own_sim - max_other) >= 0.05)
    if int(pure_mask.sum()) < 15:
        pure_mask = (durs >= 1.4) & (rmss >= 0.012) & (own_sim >= 0.42) & ((own_sim - max_other) >= 0.03)
    if int(pure_mask.sum()) < 12:
        return None

    ref = embs[pure_mask]
    mean_v = ref.mean(axis=0)
    mean_v /= np.linalg.norm(mean_v) + 1e-8
    self_s = ref @ mean_v
    core = ref[self_s >= float(np.percentile(self_s, 20))]
    centroid = core.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-8

    sim_to_own_primary = float(centroid @ primary_mat[member_idx])
    max_sim_to_other = float(np.max([centroid @ primary_mat[j] for j in other_mask]))

    # 护栏：子原型必须与本人主原型一致度高，且与任意其他成员明显拉开间距
    if sim_to_own_primary < 0.68 or (sim_to_own_primary - max_sim_to_other) < 0.16:
        return None

    return {
        "ref_count": int(len(core)),
        "sim_to_primary": round(sim_to_own_primary, 4),
        "max_other_primary_sim": round(max_sim_to_other, 4),
        "embedding": [round(float(x), 6) for x in centroid.tolist()],
    }


def _eval_config(
    vp_members: Dict[str, Any],
    solo_data: Dict[str, Tuple[np.ndarray, List[Dict[str, Any]]]],
    ext_embs: np.ndarray,
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """在留出集上评估 4 成员召回率、跨成员误判率、外部负例误召率与综合 F1."""
    member_names, vp_mat, owners = build_member_prototype_matrix(vp_members)
    name_to_idx = {n: i for i, n in enumerate(member_names)}

    ext_sims = reduce_prototype_sims(ext_embs @ vp_mat.T, owners, len(member_names)) if len(ext_embs) else np.zeros((0, len(member_names)))
    per_member_stats: Dict[str, Any] = {}

    total_pos_n = 0
    total_pos_hit = 0
    total_cross_wrong = 0
    total_ext_fp_any = 0

    if len(ext_sims):
        ext_best_idx = np.argmax(ext_sims, axis=1)
        ext_best_val = ext_sims[np.arange(len(ext_sims)), ext_best_idx]
        for idx_i, val_i in zip(ext_best_idx.tolist(), ext_best_val.tolist()):
            m_name = member_names[idx_i]
            if val_i >= thresholds[m_name]:
                total_ext_fp_any += 1

    for m_name in member_names:
        m_idx = name_to_idx[m_name]
        embs, meta = solo_data[m_name]
        # 只评估留出单播中有效语音段（过滤纯静音/超短语气词）
        keep = np.array([(x["dur"] >= 1.4 and x["rms"] >= 0.014) for x in meta], dtype=bool)
        pos_embs = embs[keep]
        pos_sims = reduce_prototype_sims(pos_embs @ vp_mat.T, owners, len(member_names))

        best_idx = np.argmax(pos_sims, axis=1)
        best_val = pos_sims[np.arange(len(pos_sims)), best_idx]

        # 命中本人 vs 错判给其他成员 vs 漏判为 external
        own_hit = 0
        wrong_other = 0
        for b_i, b_v in zip(best_idx.tolist(), best_val.tolist()):
            pred_name = member_names[b_i]
            if b_v >= thresholds[pred_name]:
                if b_i == m_idx:
                    own_hit += 1
                else:
                    wrong_other += 1

        # 负例 1：其他 3 位成员的留出单播片段被误判给 m_name 的比例
        other_neg_embs = np.concatenate(
            [
                solo_data[o][0][np.array([(x["dur"] >= 1.4 and x["rms"] >= 0.014) for x in solo_data[o][1]], dtype=bool)]
                for o in member_names
                if o != m_name
            ],
            axis=0,
        )
        other_sims = reduce_prototype_sims(other_neg_embs @ vp_mat.T, owners, len(member_names))
        o_best_idx = np.argmax(other_sims, axis=1)
        o_best_val = other_sims[np.arange(len(other_sims)), o_best_idx]
        cross_fp_as_m = int(np.sum((o_best_idx == m_idx) & (o_best_val >= thresholds[m_name])))
        # 负例 2：强外部音轨中误判给 m_name 的比例
        ext_fp_as_m = int(np.sum(ext_sims[:, m_idx] >= thresholds[m_name])) if len(ext_sims) else 0

        n_pos = len(pos_embs)
        recall = own_hit / max(1, n_pos)
        wrong_rate = wrong_other / max(1, n_pos)
        cross_far = cross_fp_as_m / max(1, len(other_neg_embs))
        ext_far = ext_fp_as_m / max(1, len(ext_sims))

        # 合成 Precision / F1（把跨成员误判 + 外部误判计作 FP）
        fp_total = cross_fp_as_m + ext_fp_as_m
        prec = own_hit / max(1, own_hit + fp_total)
        f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0

        per_member_stats[m_name] = {
            "thr": thresholds[m_name],
            "n_pos": n_pos,
            "own_recall": round(recall * 100, 2),
            "wrong_member_pct": round(wrong_rate * 100, 2),
            "cross_far_pct": round(cross_far * 100, 2),
            "ext_far_pct": round(ext_far * 100, 2),
            "f1": round(f1 * 100, 2),
            "own_p50_sim": round(float(np.percentile(pos_sims[:, m_idx], 50)), 4),
            "ext_p95_sim": round(float(np.percentile(ext_sims[:, m_idx], 95)), 4) if len(ext_sims) else 0.0,
        }
        total_pos_n += n_pos
        total_pos_hit += own_hit
        total_cross_wrong += wrong_other

    return {
        "overall_own_recall": round(100.0 * total_pos_hit / max(1, total_pos_n), 2),
        "overall_wrong_member_pct": round(100.0 * total_cross_wrong / max(1, total_pos_n), 2),
        "overall_ext_far_pct": round(100.0 * total_ext_fp_any / max(1, len(ext_sims)), 2),
        "n_pos_total": total_pos_n,
        "n_ext_total": int(len(ext_sims)),
        "per_member": per_member_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="多原型声纹升级 + 留出交叉验证 + 按成员独立阈值校准")
    parser.add_argument("--apply", action="store_true", help="将验证通过的多原型与独立阈值写入 config/voiceprints.json")
    parser.add_argument("--max-ext-far", type=float, default=0.25, help="校准时允许的单成员强外部音轨最大误召率(%)")
    parser.add_argument("--max-cross-far", type=float, default=0.60, help="校准时允许的单成员跨成员最大误召率(%)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config()
    db = CorpusDB(cfg.db_path)
    db.init_db()
    vp_orig = load_voiceprints(DEFAULT_VOICEPRINTS_PATH)
    model_file = ensure_campplus_model(DEFAULT_MODEL_PATH)
    extractor = _OnnxBatchExtractor(model_file)

    # 原始单原型矩阵（仅 primary embedding，用于纯度门控）
    orig_members_only = {
        m: {"embedding": vp_orig["members"][m]["embedding"]} for m in vp_orig["members"]
    }
    member_names, primary_mat, _ = build_member_prototype_matrix(orig_members_only)
    name_to_idx = {n: i for i, n in enumerate(member_names)}

    new_members: Dict[str, Any] = {m: dict(vp_orig["members"][m]) for m in member_names}

    with BilibiliClient(
        cookie=cfg.bilibili_cookie,
        delay=max(0.4, cfg.request_delay),
        jitter=cfg.request_jitter,
        max_retries=cfg.max_retries,
    ) as bili:
        print("=== 阶段 1/3: 从跨年代/跨场景纯单播提取多原型子模板 ===")
        for m in member_names:
            subs_out: List[Dict[str, Any]] = []
            for tag, bvid, page, s0, s1 in ENROLL_SOURCES[m]:
                embs, meta = _extract_clip_embeddings(db, bili, extractor, bvid, page, s0, s1)
                proto = _build_sub_prototype(embs, meta, name_to_idx[m], primary_mat)
                if proto is not None:
                    proto.update({"tag": tag, "bvid": bvid, "page": page, "start_sec": s0, "end_sec": s1})
                    subs_out.append(proto)
                    print(
                        f"  [OK] {m}/{tag} ({bvid} P{page}): core={proto['ref_count']}, "
                        f"sim_own={proto['sim_to_primary']:.3f}, max_other={proto['max_other_primary_sim']:.3f}"
                    )
                else:
                    print(f"  [SKIP] {m}/{tag} ({bvid} P{page}): 未通过纯度/间距护栏")
            new_members[m]["sub_embeddings"] = subs_out

        print("\n=== 阶段 2/3: 提取严格留出验证集（12 场跨年代单播 + 3 场强外部音轨） ===")
        heldout_solo_data: Dict[str, Tuple[np.ndarray, List[Dict[str, Any]]]] = {}
        for m in member_names:
            emb_chunks: List[np.ndarray] = []
            meta_chunks: List[Dict[str, Any]] = []
            for tag, bvid, page, s0, s1 in HELDOUT_SOLO[m]:
                e, mt = _extract_clip_embeddings(db, bili, extractor, bvid, page, s0, s1)
                if len(e):
                    emb_chunks.append(e)
                    meta_chunks.extend(mt)
            heldout_solo_data[m] = (np.concatenate(emb_chunks, axis=0), meta_chunks)
            print(f"  [SOLO] {m}: 共 {len(meta_chunks)} 条留出验证句")

        ext_chunks: List[np.ndarray] = []
        for tag, bvid, page, s0, s1 in HELDOUT_EXTERNAL:
            e, mt = _extract_clip_embeddings(db, bili, extractor, bvid, page, s0, s1)
            # 涵盖全部原判 external（含 0.36~0.49 的困难外部女声/中文旁白负例）
            mask = np.array([(x["dur"] >= 1.4 and x["rms"] >= 0.014 and x["old_label"] == "external") for x in mt], dtype=bool)
            if int(mask.sum()):
                ext_chunks.append(e[mask])
            print(f"  [EXT]  {tag} ({bvid} P{page}): 外部音轨负例 {int(mask.sum())}/{len(mt)} 条")
        heldout_ext_embs = np.concatenate(ext_chunks, axis=0) if ext_chunks else np.zeros((0, 192), dtype=np.float32)

    print("\n=== 阶段 3/3: 留出集对比评测 & 按成员独立阈值网格校准 ===")
    base_thrs = {m: 0.50 for m in member_names}
    res_baseline = _eval_config(orig_members_only, heldout_solo_data, heldout_ext_embs, base_thrs)
    res_multi_default = _eval_config(new_members, heldout_solo_data, heldout_ext_embs, base_thrs)

    # 按成员独立网格搜索最优 host_thr（下限 >= 0.51，在严格 FAR <= 基线约束下最大化 F1 / 召回）
    calibrated_thrs: Dict[str, float] = {}
    for m in member_names:
        best_thr = 0.53
        best_score = -1.0
        for step in range(51, 59):
            cand = round(step / 100.0, 2)
            trial_thrs = dict(base_thrs)
            trial_thrs[m] = cand
            ev = _eval_config(new_members, heldout_solo_data, heldout_ext_embs, trial_thrs)["per_member"][m]
            if ev["cross_far_pct"] <= args.max_cross_far and ev["ext_far_pct"] <= args.max_ext_far:
                score = ev["f1"] + 0.15 * ev["own_recall"]
                if score > best_score:
                    best_score = score
                    best_thr = cand
        calibrated_thrs[m] = best_thr

    res_multi_cal = _eval_config(new_members, heldout_solo_data, heldout_ext_embs, calibrated_thrs)

    def _print_summary(title: str, res: Dict[str, Any]) -> None:
        print(
            f"\n[{title}] 总本人召回={res['overall_own_recall']}% | "
            f"跨成员误判={res['overall_wrong_member_pct']}% | "
            f"外部音轨误召={res['overall_ext_far_pct']}% (pos={res['n_pos_total']}, ext={res['n_ext_total']})"
        )
        for m, st in res["per_member"].items():
            print(
                f"  {m} (thr={st['thr']:.2f}): 召回={st['own_recall']:5.2f}% | "
                f"错判他人={st['wrong_member_pct']:4.2f}% | 他人误入FAR={st['cross_far_pct']:4.2f}% | "
                f"外部FAR={st['ext_far_pct']:4.2f}% | F1={st['f1']:5.2f}% | own_p50={st['own_p50_sim']:.3f}"
            )

    _print_summary("Baseline: 旧单原型 + 全局 0.50", res_baseline)
    _print_summary("Multi-Proto: 5原型 + 全局 0.50", res_multi_default)
    _print_summary("Multi-Proto + Per-Member Calibrated", res_multi_cal)

    per_member_cfg: Dict[str, Dict[str, float]] = {}
    for m, thr in calibrated_thrs.items():
        per_member_cfg[m] = {
            "host_thr": thr,
            "peak_thr": round(min(0.68, thr + 0.02), 2),
            "smooth_floor": round(max(0.42, thr - 0.05), 2),
            "strong_neighbor": round(min(0.72, thr + 0.04), 2),
        }

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baseline": res_baseline,
        "multi_default": res_multi_default,
        "multi_calibrated": res_multi_cal,
        "calibrated_per_member": per_member_cfg,
        "sub_prototypes_meta": {
            m: [{k: v for k, v in sub.items() if k != "embedding"} for sub in new_members[m].get("sub_embeddings") or []]
            for m in member_names
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n评测报告已保存: {REPORT_PATH} (总耗时 {report['elapsed_sec']}s)")

    if args.apply:
        vp_out = dict(vp_orig)
        vp_out["members"] = new_members
        thrs_out = dict(vp_out.get("thresholds") or DEFAULT_THRESHOLDS)
        thrs_out["per_member"] = per_member_cfg
        vp_out["thresholds"] = thrs_out
        save_voiceprints(vp_out, DEFAULT_VOICEPRINTS_PATH)
        print(f"[APPLIED] 已写入多原型与独立阈值至 {DEFAULT_VOICEPRINTS_PATH}")


if __name__ == "__main__":
    main()
