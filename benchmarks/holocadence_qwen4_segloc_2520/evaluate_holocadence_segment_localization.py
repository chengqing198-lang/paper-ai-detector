"""Comprehensive Offline CPU Evaluation of HoloCadence-1D Segment AIGC Localization
on Multi-Discipline, Multi-Genre Pre-LLM Manuscripts Rewritten at Paragraph Granularity by Official Qwen4.

Evaluates 12 controlled (Rewrite-Length x Document-Ratio x Topology) regimes across N = 210 base
pre-2020 manuscripts (180 JATS 6-Discipline x 5-Genre + 30 arXiv pre-2020; 50/50 standard vs stealth):
  1. Out-of-the-Box `paper-ai-detector v2.1.0` Document & Segment Localization (HoloCadence-1D content-lexicon-blind engine)
  2. Multi-Window Preset Resolution Ablation (`floor` 6/2, `fine` 10/3, `min_reliable` 16/4, `section` 24/6)
  3. Native `HoloCadenceV30Net` Stride-1 Center-Gaussian `p_nonhuman = 1 - P(Human)` & Paragraph-Aligned Horizon Posterior
  4. Single-Switch (`argmax`) & Multi-Switch (`Top-K` NMS, delta_k >= 4) Haar Wavelet Changepoint Boundary Localization
  5. Multi-Discipline (6 domains), Multi-Genre (5 genres), Source-Corpus, & Standard-vs-Stealth Lexicon-Blind breakdowns.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

BENCH_DIR = Path(__file__).resolve().parent

def preflight():
    ap = argparse.ArgumentParser()
    default_w = min(16, max(4, (os.cpu_count() or 8) - 4))
    ap.add_argument("--workers", type=int, default=default_w)
    ap.add_argument("--min-papers", type=int, default=30)
    ap.add_argument("--out-subdir", type=str, default="tables")
    ap.add_argument("--data-dir", type=Path, default=BENCH_DIR / "data",
                    help="Historical SegLoc directory (default ./data beside this script)")
    ap.add_argument("--check-manifest", action="store_true", help="Verify all four files and exit")
    args = ap.parse_args()
    report = dict(data_dir=str(args.data_dir), missing=[], mismatched=[], verified=[])
    try:
        lines = (BENCH_DIR / "SOURCE_DATA_SHA256.txt").read_text(encoding="utf8").splitlines()
        hashes = {}
        for line in lines:
            digest, name = line.split("  ", 1)
            if len(digest)!=64 or name!="data/"+Path(name).name:
                raise ValueError("Invalid historical manifest")
            hashes[Path(name).name] = digest
        if len(hashes)!=4 or len(lines)!=4:
            raise ValueError("Expected four historical checksums")
        for name, digest in hashes.items():
            path = args.data_dir / name
            if not path.is_file():
                report["missing"].append(name)
            elif hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                report["mismatched"].append(name)
            else:
                report["verified"].append(name)
    except (OSError, ValueError) as exc:
        report["error"] = str(exc)
    if len(report["verified"])!=4:
        report.update(status="ERROR", action="The lightweight checkout omits third-party full text. Supply --data-dir <path> pointing to the authorized v2.3.0 / Zenodo historical SegLoc data directory and retry --check-manifest against SOURCE_DATA_SHA256.txt.")
        print(json.dumps(report), file=sys.stderr)
        raise SystemExit(2)
    if args.check_manifest:
        print(json.dumps(dict(report, status="PASS")))
        raise SystemExit(0)
    return args


if __name__ == "__main__":
    cli_args = preflight()

import numpy as np
import torch
import torch.nn.functional as F

TABLES_DIR = BENCH_DIR / "results"


def _resolve_runtime_root() -> Path:
    env_p = os.environ.get("PAPER_AI_DETECTOR_ROOT")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    staged = BENCH_DIR / "runtime_v200"
    if staged.exists():
        return staged
    sibling = BENCH_DIR.parents[1]
    if sibling.exists():
        return sibling
    raise FileNotFoundError("Could not locate paper_ai_detector v2.1.0 runtime directory")


RUNTIME_ROOT = _resolve_runtime_root()

sys.path.insert(0, str(RUNTIME_ROOT))
from paper_ai_detector.engine import HUMAN, HIGH, default_detector  # noqa: E402
from paper_ai_detector.holocadence_v30 import (  # noqa: E402
    _haar_flux_curve,
    encode_sentence_horizon,
    encode_sentence_sequence,
)
from paper_ai_detector.ingest import Manuscript, Section  # noqa: E402

REGIMES = [
    ("R00_PureHuman_0pct", 0.000, "control_0pct", "none", ()),
    ("R12_SinglePara_12pct", 0.125, "1_para_12.5pct", "contiguous_1", (4,)),
    ("R25_TwoPara_Contig_25pct", 0.250, "2_para_25pct", "contiguous_2", (4, 5)),
    ("R25_TwoPara_Dispersed_25pct", 0.250, "2_para_25pct", "dispersed_2", (2, 6)),
    ("R37_ThreePara_Contig_37pct", 0.375, "3_para_37.5pct", "contiguous_3", (3, 4, 5)),
    ("R50_FourPara_Prefix_50pct", 0.500, "4_para_50pct", "single_switch_prefix", (1, 2, 3, 4)),
    ("R50_FourPara_Suffix_50pct", 0.500, "4_para_50pct", "single_switch_suffix", (5, 6, 7, 8)),
    ("R50_FourPara_Interior_50pct", 0.500, "4_para_50pct", "dual_switch_interior", (3, 4, 5, 6)),
    ("R50_FourPara_Alternating_50pct", 0.500, "4_para_50pct", "dispersed_alternating", (2, 4, 6, 8)),
    ("R62_FivePara_Contig_62pct", 0.625, "5_para_62.5pct", "contiguous_5", (3, 4, 5, 6, 7)),
    ("R75_SixPara_Contig_75pct", 0.750, "6_para_75pct", "contiguous_6", (2, 3, 4, 5, 6, 7)),
    ("R100_FullRewrite_100pct", 1.000, "8_para_100pct", "full_rewrite", (1, 2, 3, 4, 5, 6, 7, 8)),
]

WINDOW_PRESETS = ("floor", "fine", "min_reliable", "section")


def roc_auc_score(y_true, y_score) -> float:
    """Binary Mann-Whitney AUROC, with the higher label as positive."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_score)
    if scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Expected equally sized vectors")
    classes = np.unique(labels)
    if classes.size != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected two classes and finite scores")

    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    # A tie block [start, end) has mean one-based rank (start + 1 + end) / 2.
    edges = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, scores.size]
    ranks = np.repeat((edges[:-1] + 1.0 + edges[1:]) / 2, np.diff(edges))
    positive = labels[order] == classes[1]
    n_pos = int(positive.sum())
    u = ranks[positive].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * (scores.size - n_pos)))


def safe_auroc(y_true: list[int], y_score: list[float]) -> float | None:
    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def binary_prf_iou(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else (1.0 if len(y_true) > 0 else 0.0)
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}


def extract_nms_peaks(curve: np.ndarray, k_peaks: int, min_dist: int = 4) -> list[int]:
    """Extract 1-based boundary indices (after_sentence in 1..N-1) via greedy NMS with min_dist >= 4."""
    m = len(curve)
    if m == 0 or k_peaks <= 0:
        return []
    order = np.argsort(-curve, kind="stable").tolist()
    chosen: list[int] = []
    for idx0 in order:
        cand_k = idx0 + 1  # 1-based boundary index
        if cand_k <= 1 or cand_k >= m:
            continue
        if all(abs(cand_k - prev_k) >= min_dist for prev_k in chosen):
            chosen.append(cand_k)
            if len(chosen) >= k_peaks:
                break
    if not chosen and order:
        chosen.append(int(order[0]) + 1)
    return sorted(chosen)


@torch.no_grad()
def native_v30_fine_posteriors(det, sent_rows: list[dict], w_stride1: int = 8) -> dict:
    """Compute Native HoloCadenceV30Net posteriors:
      1. Stride-1 center-Gaussian weighted `p_nonhuman = 1 - P(Human)` vs `p_pure_llm = P(PureLLM)`
      2. Natural-paragraph boundary horizon posterior (`encode_sentence_horizon(para_sents, upsample_short=True)`)
      3. Full-sequence TCN Haar flux curve + posterior first-difference |Delta s_k| curve for Top-K NMS switches.
    """
    net = det.v30.net
    sents = [r["text"] for r in sent_rows]
    n = len(sents)
    w = min(w_stride1, n)
    starts = list(range(0, max(1, n - w + 1), 1))

    win_batch = [encode_sentence_horizon(sents[st : st + w], upsample_short=True) for st in starts]
    sym_w = torch.from_numpy(np.stack([b[0] for b in win_batch], axis=0))
    scal_w = torch.from_numpy(np.stack([b[1] for b in win_batch], axis=0))
    msk_w = torch.from_numpy(np.stack([b[2] for b in win_batch], axis=0))
    logits_w, _, _ = net(sym_w, scal_w, msk_w)
    probs_w = F.softmax(logits_w, dim=-1).numpy()  # (W_cnt, 3): [Human, Hybrid, PureLLM]

    # Center-Gaussian weights over window positions 0..w-1
    center = 0.5 * (w - 1)
    sigma = max(1.0, 0.30 * w)
    g_kernel = np.exp(-0.5 * ((np.arange(w, dtype=np.float64) - center) / sigma) ** 2)

    num_nonhum = np.zeros(n, dtype=np.float64)
    num_pure = np.zeros(n, dtype=np.float64)
    den_w = np.zeros(n, dtype=np.float64)
    for wi, st in enumerate(starts):
        p_nh = float(1.0 - probs_w[wi, 0])
        p_pl = float(probs_w[wi, 2])
        num_nonhum[st : st + w] += g_kernel * p_nh
        num_pure[st : st + w] += g_kernel * p_pl
        den_w[st : st + w] += g_kernel
    s_nonhum = (num_nonhum / np.maximum(den_w, 1e-8)).tolist()
    s_pure = (num_pure / np.maximum(den_w, 1e-8)).tolist()

    # Natural paragraph-boundary horizon scoring (p = 1..8)
    para_groups = defaultdict(list)
    for idx_s, sr in enumerate(sent_rows):
        para_groups[int(sr["paragraph_idx"])].append((idx_s, sr["text"]))

    p_Batch_keys = sorted(para_groups.keys())
    p_enc = [encode_sentence_horizon([t for _, t in para_groups[pk]], upsample_short=True) for pk in p_Batch_keys]
    lg_p, _, _ = net(
        torch.from_numpy(np.stack([b[0] for b in p_enc], axis=0)),
        torch.from_numpy(np.stack([b[1] for b in p_enc], axis=0)),
        torch.from_numpy(np.stack([b[2] for b in p_enc], axis=0)),
    )
    pr_p = F.softmax(lg_p, dim=-1).numpy()
    para_nonhum = {pk: float(1.0 - pr_p[i, 0]) for i, pk in enumerate(p_Batch_keys)}
    para_pure = {pk: float(pr_p[i, 2]) for i, pk in enumerate(p_Batch_keys)}

    # Broadcast paragraph-aligned non-human posterior + fuse with stride-1 Gaussian sentence score
    s_para_fused = [0.55 * para_nonhum[int(sent_rows[i]["paragraph_idx"])] + 0.45 * s_nonhum[i] for i in range(n)]

    # Full-sequence TCN states for multi-peak Haar + posterior gradient NMS changepoint localization
    sym_f, scal_f, msk_f = encode_sentence_sequence(sents)
    op, mp, tp = net.extract_clause_phases(torch.from_numpy(sym_f[None]))
    _, _, _, u_full, _, _ = net.forward_from_phases(op, mp, tp, torch.from_numpy(scal_f[None]), torch.from_numpy(msk_f[None]))
    states_nd = u_full[0, :, :n].T.numpy()
    haar_curve = _haar_flux_curve(states_nd)
    diff_curve = np.abs(np.diff(np.array(s_para_fused, dtype=np.float64)))
    h_norm = haar_curve / max(float(haar_curve.max()), 1e-6) if len(haar_curve) else haar_curve
    d_norm = diff_curve / max(float(diff_curve.max()), 1e-6) if len(diff_curve) else diff_curve
    joint_multi_curve = 0.50 * h_norm + 0.50 * d_norm

    return {
        "s_stride1_nonhum": s_nonhum,
        "s_stride1_pure": s_pure,
        "s_para_fused": s_para_fused,
        "para_nonhum": para_nonhum,
        "para_pure": para_pure,
        "haar_curve": haar_curve,
        "joint_multi_curve": joint_multi_curve,
    }


def eval_paper_all_regimes(paper_bundle: dict) -> dict:
    """Worker evaluating all 12 regimes (+ 4 window presets + native v3.0 multi-peak/nonhuman posteriors)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    det = default_detector()

    doc_id = paper_bundle["doc_id"]
    disc = paper_bundle["discipline"]
    genre = paper_bundle["declared_genre"]
    pstyle = paper_bundle["rewrite_prompt_style"]
    scorpus = paper_bundle["source_corpus"]
    year = paper_bundle["year"]
    paras = paper_bundle["paragraphs"]

    doc_records = []
    window_ablation_records = []
    switch_records = []
    native_post_records = []

    for reg_key, nom_ratio, len_group, topo, ai_pidxs in REGIMES:
        ai_set = set(ai_pidxs)
        assembled_paras = [p["rewritten_text"] if int(p["para_idx"]) in ai_set else p["human_text"] for p in paras]
        ms = Manuscript(f"{doc_id}__{reg_key}", [Section("Main Text", assembled_paras)])

        res = det.scan(ms, discipline=disc, window_mode="min_reliable", engine_mode="v30", genre=genre, lexical_addon=True)
        dl = res["document_level"]
        gs = dl["generation_scores"]
        sl = res["segment_localization"]
        sent_rows = sl["sentences"]
        n_sents = len(sent_rows)

        y_true_sent = np.array([1 if int(sr["paragraph_idx"]) in ai_set else 0 for sr in sent_rows], dtype=np.int32)
        y_pred_5pct = np.array([1 if sr["risk_tier"] != HUMAN else 0 for sr in sent_rows], dtype=np.int32)
        y_pred_1pct = np.array([1 if sr["risk_tier"] == HIGH else 0 for sr in sent_rows], dtype=np.int32)
        sent_mean_probs = [float(sr["mean_ai_prob"] or 0.0) for sr in sent_rows]
        sent_peak_probs = [float(sr["peak_ai_prob"] or 0.0) for sr in sent_rows]

        true_sent_share = float(y_true_sent.mean()) if n_sents > 0 else 0.0
        pred_sent_share_5pct = float(y_pred_5pct.mean()) if n_sents > 0 else 0.0
        within_sent_auc_mean = safe_auroc(y_true_sent.tolist(), sent_mean_probs)
        within_sent_auc_peak = safe_auroc(y_true_sent.tolist(), sent_peak_probs)
        m_sent_5 = binary_prf_iou(y_true_sent, y_pred_5pct)
        m_sent_1 = binary_prf_iou(y_true_sent, y_pred_1pct)

        y_true_para = np.array([1 if pidx in ai_set else 0 for pidx in range(1, 9)], dtype=np.int32)
        para_sent_flags = defaultdict(list)
        para_sent_probs = defaultdict(list)
        for sr in sent_rows:
            p_i = int(sr["paragraph_idx"])
            para_sent_flags[p_i].append(1 if sr["risk_tier"] != HUMAN else 0)
            para_sent_probs[p_i].append(float(sr["mean_ai_prob"] or 0.0))
        y_pred_para = np.array(
            [1 if (para_sent_flags[p_i] and np.mean(para_sent_flags[p_i]) >= 0.50) else 0 for p_i in range(1, 9)],
            dtype=np.int32,
        )
        para_prob_vec = [float(np.mean(para_sent_probs[p_i])) if para_sent_probs[p_i] else 0.0 for p_i in range(1, 9)]
        m_para_5 = binary_prf_iou(y_true_para, y_pred_para)
        within_para_auc = safe_auroc(y_true_para.tolist(), para_prob_vec)

        # Native HoloCadenceV30Net fine posteriors (stride-1 Gaussian p_nonhuman + paragraph-horizon + NMS multi-peak)
        nat = native_v30_fine_posteriors(det, sent_rows, w_stride1=8)
        nat_s_nh_auc = safe_auroc(y_true_sent.tolist(), nat["s_stride1_nonhum"])
        nat_s_pf_auc = safe_auroc(y_true_sent.tolist(), nat["s_para_fused"])
        nat_p_nh_vec = [nat["para_nonhum"].get(p_i, 0.0) for p_i in range(1, 9)]
        nat_p_pl_vec = [nat["para_pure"].get(p_i, 0.0) for p_i in range(1, 9)]
        nat_p_nh_auc = safe_auroc(y_true_para.tolist(), nat_p_nh_vec)
        nat_p_pl_auc = safe_auroc(y_true_para.tolist(), nat_p_pl_vec)

        native_post_records.append({
            "doc_id": doc_id,
            "regime": reg_key,
            "nominal_ratio": nom_ratio,
            "y_true_sent": y_true_sent.tolist(),
            "s_stride1_nonhum": nat["s_stride1_nonhum"],
            "s_stride1_pure": nat["s_stride1_pure"],
            "s_para_fused": nat["s_para_fused"],
            "y_true_para": y_true_para.tolist(),
            "para_nonhum_vec": nat_p_nh_vec,
            "para_pure_vec": nat_p_pl_vec,
            "within_sent_auc_nonhum": nat_s_nh_auc,
            "within_sent_auc_parafused": nat_s_pf_auc,
            "within_para_auc_nonhum": nat_p_nh_auc,
            "within_para_auc_pure": nat_p_pl_auc,
        })

        res_v23 = det.scan(ms, discipline=disc, window_mode="min_reliable", engine_mode="v23", genre=genre)
        res_v22 = det.scan(ms, discipline=disc, window_mode="min_reliable", engine_mode="v22", genre=genre)
        sl_v22 = res_v22["segment_localization"]
        v22_sent_rows = sl_v22["sentences"]
        y_true_v22 = np.array([1 if int(sr["paragraph_idx"]) in ai_set else 0 for sr in v22_sent_rows], dtype=np.int32)
        y_pred_v22 = np.array([1 if sr["risk_tier"] != HUMAN else 0 for sr in v22_sent_rows], dtype=np.int32)
        m_sent_v22 = binary_prf_iou(y_true_v22, y_pred_v22)
        v22_within_auc = safe_auroc(y_true_v22.tolist(), [float(sr["mean_ai_prob"] or 0.0) for sr in v22_sent_rows])

        lex_quad = (dl.get("lexical_addon") or {}).get("diagnostic_quadrant", "UNMOUNTED")
        tier1_hits = int((dl.get("lexical_addon") or {}).get("tier1_rlhf_total_hits", 0))

        doc_records.append({
            "doc_id": doc_id,
            "discipline": disc,
            "declared_genre": genre,
            "source_corpus": scorpus,
            "year": year,
            "rewrite_prompt_style": pstyle,
            "regime": reg_key,
            "nominal_ratio": nom_ratio,
            "length_group": len_group,
            "topology": topo,
            "n_rewritten_paras": len(ai_set),
            "n_sentences": n_sents,
            "true_ai_sent_share": round(true_sent_share, 5),
            "pred_ai_sent_share_5pct": round(pred_sent_share_5pct, 5),
            "abs_share_err_5pct": round(abs(pred_sent_share_5pct - true_sent_share), 5),
            "v30_doc_prob": float(gs["v30_holocadence_prob"]),
            "v30_hybrid_prob": float(gs["v30_hybrid_splice_prob"]),
            "v30_haar_flux": float(gs["v30_haar_flux"]),
            "v30_flag_5pct": int(dl["risk_tier"] != HUMAN),
            "v30_flag_1pct": int(dl["risk_tier"] == HIGH),
            "v30_hybrid_alert": int(bool(dl["hybrid_splice_alert"])),
            "v23_doc_prob": float(gs["v23_calibrated_prob"]),
            "v23_flag_5pct": int(res_v23["document_level"]["risk_tier"] != HUMAN),
            "v23_flag_1pct": int(res_v23["document_level"]["risk_tier"] == HIGH),
            "v22_doc_prob": float(gs["v22_routed_prob"]),
            "v22_flag_5pct": int(res_v22["document_level"]["risk_tier"] != HUMAN),
            "v22_flag_1pct": int(res_v22["document_level"]["risk_tier"] == HIGH),
            "v30_within_sent_auroc_mean": within_sent_auc_mean,
            "v30_within_sent_auroc_peak": within_sent_auc_peak,
            "v30_within_para_auroc": within_para_auc,
            "v30_native_parafused_sent_auroc": nat_s_pf_auc,
            "v30_native_nonhum_para_auroc": nat_p_nh_auc,
            "v30_sent_prec_5pct": m_sent_5["precision"],
            "v30_sent_rec_5pct": m_sent_5["recall"],
            "v30_sent_f1_5pct": m_sent_5["f1"],
            "v30_sent_iou_5pct": m_sent_5["iou"],
            "v30_sent_f1_1pct": m_sent_1["f1"],
            "v30_para_prec_5pct": m_para_5["precision"],
            "v30_para_rec_5pct": m_para_5["recall"],
            "v30_para_f1_5pct": m_para_5["f1"],
            "v30_para_iou_5pct": m_para_5["iou"],
            "v22_within_sent_auroc": v22_within_auc,
            "v22_sent_f1_5pct": m_sent_v22["f1"],
            "v22_sent_iou_5pct": m_sent_v22["iou"],
            "lexical_quadrant": lex_quad,
            "tier1_rlhf_hits": tier1_hits,
        })

        if 0.0 < nom_ratio < 1.0:
            for wmode in WINDOW_PRESETS:
                if wmode == "min_reliable":
                    s_rows_w = sent_rows
                else:
                    res_w = det.scan(ms, discipline=disc, window_mode=wmode, engine_mode="v30", genre=genre)
                    s_rows_w = res_w["segment_localization"]["sentences"]
                yt_w = np.array([1 if int(sr["paragraph_idx"]) in ai_set else 0 for sr in s_rows_w], dtype=np.int32)
                yp_w = np.array([1 if sr["risk_tier"] != HUMAN else 0 for sr in s_rows_w], dtype=np.int32)
                mw = binary_prf_iou(yt_w, yp_w)
                auc_w = safe_auroc(yt_w.tolist(), [float(sr["mean_ai_prob"] or 0.0) for sr in s_rows_w])
                window_ablation_records.append({
                    "doc_id": doc_id,
                    "regime": reg_key,
                    "nominal_ratio": nom_ratio,
                    "window_mode": wmode,
                    "within_sent_auroc": auc_w,
                    "sent_precision": mw["precision"],
                    "sent_recall": mw["recall"],
                    "sent_f1": mw["f1"],
                    "sent_iou": mw["iou"],
                })

            # Evaluate BOTH Top-1 switches (for single-switch topologies) AND Top-K NMS switches (for multi-switch topologies!)
            true_switches = [k for k in range(1, n_sents) if y_true_sent[k - 1] != y_true_sent[k]]
            sw = sl.get("switch_points") or {}
            sw_v22 = sl_v22.get("switch_points") or {}
            if true_switches and sw:
                k_true = len(true_switches)
                nms_haar_peaks = extract_nms_peaks(nat["haar_curve"], k_peaks=k_true, min_dist=4)
                nms_joint_peaks = extract_nms_peaks(nat["joint_multi_curve"], k_peaks=k_true, min_dist=4)

                # Symmetric Chamfer boundary MAE across all true boundaries for Top-1 and Top-K NMS localizers
                method_preds: list[tuple[str, list[int]]] = []
                for mname, sp_dict in (
                    ("v30_haar_top1", sw.get("haar")),
                    ("v30_hybrid_top1", sw.get("hybrid")),
                    ("v30_cusum_top1", sw.get("cusum")),
                    ("v30_block_top1", sw.get("block")),
                    ("v22_legacy_cusum_top1", sw_v22.get("cusum") if isinstance(sw_v22, dict) else None),
                ):
                    if sp_dict and "after_sentence" in sp_dict:
                        method_preds.append((mname, [int(sp_dict["after_sentence"])]))
                method_preds.append(("v30_haar_nms_topk", nms_haar_peaks))
                method_preds.append(("v30_joint_haar_grad_nms_topk", nms_joint_peaks))

                for mname, p_list in method_preds:
                    if not p_list:
                        continue
                    # Recall-side distance: for each true switch boundary, distance to nearest predicted peak
                    d_true_to_pred = [min(abs(tk - pk) for pk in p_list) for tk in true_switches]
                    mae_sents = float(np.mean(d_true_to_pred))
                    hit2 = float(np.mean([d <= 2 for d in d_true_to_pred]))
                    hit4 = float(np.mean([d <= 4 for d in d_true_to_pred]))
                    hit6 = float(np.mean([d <= 6 for d in d_true_to_pred]))
                    switch_records.append({
                        "doc_id": doc_id,
                        "discipline": disc,
                        "declared_genre": genre,
                        "rewrite_prompt_style": pstyle,
                        "regime": reg_key,
                        "n_true_switches": k_true,
                        "method": mname,
                        "n_sentences": n_sents,
                        "abs_sent_error": mae_sents,
                        "abs_norm_error": round(mae_sents / max(1.0, float(n_sents)), 5),
                        "hit_within_2sents": hit2,
                        "hit_within_4sents": hit4,
                        "hit_within_6sents": hit6,
                    })

    return {
        "doc_records": doc_records,
        "window_records": window_ablation_records,
        "switch_records": switch_records,
        "native_records": native_post_records,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def finalize_complete_prose(txt: str) -> str:
    """Trim any token-cap trailing incomplete clause fragment when >=3 complete sentences already exist."""
    s = txt.strip()
    if not s or s[-1] in ".?!\"')]}":
        return s
    # Find last sentence-final period/question/exclamation followed by whitespace
    for idx in range(len(s) - 1, 40, -1):
        if s[idx] in ".?!" and idx + 1 < len(s) and s[idx + 1].isspace():
            prefix = s[: idx + 1].strip()
            if prefix.count(". ") >= 2 and len(prefix.split()) >= 75:
                return prefix
            break
    return s + "."


def main(args):
    out_tables_dir = BENCH_DIR / args.out_subdir
    t0 = time.perf_counter()
    base_doc = json.loads((args.data_dir / "pre_llm_210_base_manuscripts.json").read_text(encoding="utf-8"))
    rew_map = {}
    with (args.data_dir / "qwen4_rewritten_paragraphs_1680.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rew_map[(obj["doc_id"], int(obj["para_idx"]))] = finalize_complete_prose(obj["rewritten_text"])

    bundles = []
    for m in base_doc["manuscripts"]:
        did = m["doc_id"]
        if not all((did, pidx) in rew_map for pidx in range(1, 9)):
            continue
        m_copy = dict(m)
        new_paras = []
        for p in m["paragraphs"]:
            p_copy = dict(p)
            p_copy["rewritten_text"] = rew_map[(did, int(p["para_idx"]))]
            new_paras.append(p_copy)
        m_copy["paragraphs"] = new_paras
        bundles.append(m_copy)

    print(
        f"Assembled {len(bundles)} complete 8-paragraph paired (Pre-LLM Human, Official Qwen4) manuscripts "
        f"-> {len(bundles)*12} full-text test documents (workers={args.workers})!",
        flush=True,
    )
    assert len(bundles) >= args.min_papers, f"Too few completed manuscripts: {len(bundles)} < {args.min_papers}"

    all_docs, all_wins, all_switches, all_native = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(eval_paper_all_regimes, bundles, chunksize=max(1, len(bundles) // (args.workers * 2))):
            all_docs.extend(res["doc_records"])
            all_wins.extend(res["window_records"])
            all_switches.extend(res["switch_records"])
            all_native.extend(res["native_records"])

    out_tables_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_tables_dir / "per_document_localization_scores.csv", all_docs)

    out_tables_dir_ref = out_tables_dir
    r0_rows = [r for r in all_docs if r["regime"] == "R00_PureHuman_0pct"]
    r0_v30 = [r["v30_doc_prob"] for r in r0_rows]
    r0_v23 = [r["v23_doc_prob"] for r in r0_rows]
    r0_v22 = [r["v22_doc_prob"] for r in r0_rows]

    t1_rows = []
    for reg_key, nom_ratio, len_group, topo, ai_pidxs in REGIMES:
        sub = [r for r in all_docs if r["regime"] == reg_key]
        is_pos = nom_ratio > 0.0
        is_hyb = 0.0 < nom_ratio < 1.0
        auc_v30 = safe_auroc([0] * len(r0_v30) + [1] * len(sub), r0_v30 + [r["v30_doc_prob"] for r in sub]) if is_pos else None
        auc_v23 = safe_auroc([0] * len(r0_v23) + [1] * len(sub), r0_v23 + [r["v23_doc_prob"] for r in sub]) if is_pos else None
        auc_v22 = safe_auroc([0] * len(r0_v22) + [1] * len(sub), r0_v22 + [r["v22_doc_prob"] for r in sub]) if is_pos else None

        w_aucs = [r["v30_within_sent_auroc_mean"] for r in sub if r["v30_within_sent_auroc_mean"] is not None]
        p_aucs = [r["v30_within_para_auroc"] for r in sub if r["v30_within_para_auroc"] is not None]
        nat_s_aucs = [r["v30_native_parafused_sent_auroc"] for r in sub if r["v30_native_parafused_sent_auroc"] is not None]
        nat_p_aucs = [r["v30_native_nonhum_para_auroc"] for r in sub if r["v30_native_nonhum_para_auroc"] is not None]
        v22_w_aucs = [r["v22_within_sent_auroc"] for r in sub if r["v22_within_sent_auroc"] is not None]

        t1_rows.append({
            "regime": reg_key,
            "n_manuscripts": len(sub),
            "rewritten_paras": f"{len(ai_pidxs)}/8",
            "nominal_ai_ratio": round(nom_ratio, 3),
            "emp_true_ai_sent_share": round(float(np.mean([r["true_ai_sent_share"] for r in sub])), 4),
            "topology": topo,
            "v30_doc_auroc_vs_prellm": round(auc_v30, 4) if auc_v30 is not None else "",
            "v23_doc_auroc_vs_prellm": round(auc_v23, 4) if auc_v23 is not None else "",
            "v22_doc_auroc_vs_prellm": round(auc_v22, 4) if auc_v22 is not None else "",
            "v30_doc_rate_5pct_cutoff": round(float(np.mean([r["v30_flag_5pct"] for r in sub])), 4),
            "v30_doc_rate_1pct_cutoff": round(float(np.mean([r["v30_flag_1pct"] for r in sub])), 4),
            "v23_doc_rate_5pct_cutoff": round(float(np.mean([r["v23_flag_5pct"] for r in sub])), 4),
            "v22_doc_rate_5pct_cutoff": round(float(np.mean([r["v22_flag_5pct"] for r in sub])), 4),
            "v30_hybrid_splice_alert_rate": round(float(np.mean([r["v30_hybrid_alert"] for r in sub])), 4),
            "v30_default_within_sent_auroc": round(float(np.mean(w_aucs)), 4) if is_hyb and w_aucs else "",
            "v30_native_parafused_sent_auroc": round(float(np.mean(nat_s_aucs)), 4) if is_hyb and nat_s_aucs else "",
            "v22_within_doc_sent_auroc": round(float(np.mean(v22_w_aucs)), 4) if is_hyb and v22_w_aucs else "",
            "v30_default_within_para_auroc": round(float(np.mean(p_aucs)), 4) if is_hyb and p_aucs else "",
            "v30_native_nonhum_para_auroc": round(float(np.mean(nat_p_aucs)), 4) if is_hyb and nat_p_aucs else "",
            "v30_sent_precision_5pct": round(float(np.mean([r["v30_sent_prec_5pct"] for r in sub])), 4) if is_pos else "",
            "v30_sent_recall_5pct": round(float(np.mean([r["v30_sent_rec_5pct"] for r in sub])), 4) if is_pos else "",
            "v30_sent_f1_5pct": round(float(np.mean([r["v30_sent_f1_5pct"] for r in sub])), 4) if is_pos else "",
            "v30_sent_iou_5pct": round(float(np.mean([r["v30_sent_iou_5pct"] for r in sub])), 4) if is_pos else "",
            "v22_sent_f1_5pct": round(float(np.mean([r["v22_sent_f1_5pct"] for r in sub])), 4) if is_pos else "",
            "v30_para_f1_5pct": round(float(np.mean([r["v30_para_f1_5pct"] for r in sub])), 4) if is_pos else "",
            "v30_para_iou_5pct": round(float(np.mean([r["v30_para_iou_5pct"] for r in sub])), 4) if is_pos else "",
            "pred_ai_sent_share_5pct": round(float(np.mean([r["pred_ai_sent_share_5pct"] for r in sub])), 4),
            "abs_ai_share_calibration_err": round(float(np.mean([r["abs_share_err_5pct"] for r in sub])), 4),
        })
    write_csv(out_tables_dir / "table1_12regime_length_ratio_localization_summary.csv", t1_rows)

    # Table 2: Sliding-Window Preset Resolution Ablation (`floor` 6/2 vs `fine` 10/3 vs `min_reliable` 16/4 vs `section` 24/6)
    t2_rows = []
    for reg_key, nom_ratio, _, _, _ in REGIMES:
        if not (0.0 < nom_ratio < 1.0):
            continue
        for wmode in WINDOW_PRESETS:
            sub = [r for r in all_wins if r["regime"] == reg_key and r["window_mode"] == wmode]
            if not sub:
                continue
            aucs = [r["within_sent_auroc"] for r in sub if r["within_sent_auroc"] is not None]
            t2_rows.append({
                "regime": reg_key,
                "nominal_ai_ratio": round(nom_ratio, 3),
                "window_mode": wmode,
                "n_manuscripts": len(sub),
                "within_doc_sent_auroc": round(float(np.mean(aucs)), 4) if aucs else "",
                "sent_precision_5pct": round(float(np.mean([r["sent_precision"] for r in sub])), 4),
                "sent_recall_5pct": round(float(np.mean([r["sent_recall"] for r in sub])), 4),
                "sent_f1_5pct": round(float(np.mean([r["sent_f1"] for r in sub])), 4),
                "sent_iou_5pct": round(float(np.mean([r["sent_iou"] for r in sub])), 4),
            })
    write_csv(out_tables_dir / "table2_window_preset_resolution_ablation.csv", t2_rows)

    # Table 3: Single-Switch (`Top-1`) & Multi-Switch (`Top-K` NMS) Haar Wavelet Boundary Localization Accuracy
    t3_rows = []
    for reg_key, nom_ratio, _, _, _ in REGIMES:
        if not (0.0 < nom_ratio < 1.0):
            continue
        for mname in (
            "v30_haar_top1",
            "v30_hybrid_top1",
            "v30_cusum_top1",
            "v30_block_top1",
            "v22_legacy_cusum_top1",
            "v30_haar_nms_topk",
            "v30_joint_haar_grad_nms_topk",
        ):
            sub = [r for r in all_switches if r["regime"] == reg_key and r["method"] == mname]
            if not sub:
                continue
            errs = [r["abs_sent_error"] for r in sub]
            t3_rows.append({
                "regime": reg_key,
                "n_true_switches": sub[0]["n_true_switches"],
                "switch_localizer": mname,
                "n_manuscripts": len(sub),
                "boundary_mae_sents": round(float(np.mean(errs)), 3),
                "boundary_median_err_sents": round(float(np.median(errs)), 3),
                "boundary_norm_mae": round(float(np.mean([r["abs_norm_error"] for r in sub])), 4),
                "hit_within_2sents_rate": round(float(np.mean([r["hit_within_2sents"] for r in sub])), 4),
                "hit_within_4sents_rate": round(float(np.mean([r["hit_within_4sents"] for r in sub])), 4),
                "hit_within_6sents_rate": round(float(np.mean([r["hit_within_6sents"] for r in sub])), 4),
            })
    write_csv(out_tables_dir / "table3_haar_wavelet_switch_boundary_accuracy.csv", t3_rows)

    # Table 4: Multi-Discipline, Multi-Genre, Source-Corpus, and Standard-vs-Stealth Breakdown
    t4_rows = []
    hyb_core = {"R25_TwoPara_Contig_25pct", "R37_ThreePara_Contig_37pct", "R50_FourPara_Prefix_50pct", "R50_FourPara_Suffix_50pct", "R50_FourPara_Interior_50pct"}
    for axis_name, field in (
        ("Discipline", "discipline"),
        ("Genre", "declared_genre"),
        ("SourceCorpus", "source_corpus"),
        ("PromptStyle", "rewrite_prompt_style"),
    ):
        vals = sorted({r[field] for r in all_docs})
        for val in vals:
            ctrl = [r for r in all_docs if r[field] == val and r["regime"] == "R00_PureHuman_0pct"]
            hybs = [r for r in all_docs if r[field] == val and r["regime"] in hyb_core]
            fulls = [r for r in all_docs if r[field] == val and r["regime"] == "R100_FullRewrite_100pct"]
            w_aucs = [r["v30_within_sent_auroc_mean"] for r in hybs if r["v30_within_sent_auroc_mean"] is not None]
            np_aucs = [r["v30_native_parafused_sent_auroc"] for r in hybs if r["v30_native_parafused_sent_auroc"] is not None]
            hyb_doc_auc = safe_auroc(
                [0] * len(ctrl) + [1] * len(hybs),
                [r["v30_doc_prob"] for r in ctrl] + [r["v30_doc_prob"] for r in hybs],
            )
            t4_rows.append({
                "stratum_axis": axis_name,
                "stratum_value": val,
                "n_base_papers": len(ctrl),
                "prellm_0pct_fpr_5pct": round(float(np.mean([r["v30_flag_5pct"] for r in ctrl])), 4) if ctrl else "",
                "prellm_0pct_fpr_1pct": round(float(np.mean([r["v30_flag_1pct"] for r in ctrl])), 4) if ctrl else "",
                "hybrid_25_50pct_doc_auroc": round(hyb_doc_auc, 4) if hyb_doc_auc is not None else "",
                "hybrid_25_50pct_doc_recall_5pct": round(float(np.mean([r["v30_flag_5pct"] for r in hybs])), 4) if hybs else "",
                "hybrid_25_50pct_default_sent_auroc": round(float(np.mean(w_aucs)), 4) if w_aucs else "",
                "hybrid_25_50pct_native_parafused_sent_auroc": round(float(np.mean(np_aucs)), 4) if np_aucs else "",
                "hybrid_25_50pct_sent_f1": round(float(np.mean([r["v30_sent_f1_5pct"] for r in hybs])), 4) if hybs else "",
                "hybrid_25_50pct_para_f1": round(float(np.mean([r["v30_para_f1_5pct"] for r in hybs])), 4) if hybs else "",
                "full_100pct_doc_recall_5pct": round(float(np.mean([r["v30_flag_5pct"] for r in fulls])), 4) if fulls else "",
                "full_100pct_mean_tier1_buzz_hits": round(float(np.mean([r["tier1_rlhf_hits"] for r in fulls])), 2) if fulls else "",
            })
    write_csv(out_tables_dir / "table4_discipline_genre_stealth_stratified_localization.csv", t4_rows)

    # Table 5: Native HoloCadenceV30Net Conformal-5%-FPR Calibrated `p_nonhuman` vs Default `P(PureLLM)` Comparison
    r0_nat = [r for r in all_native if r["regime"] == "R00_PureHuman_0pct"]
    s_nh_pool = [v for r in r0_nat for v in r["s_stride1_nonhum"]]
    s_pf_pool = [v for r in r0_nat for v in r["s_para_fused"]]
    p_nh_pool = [v for r in r0_nat for v in r["para_nonhum_vec"]]
    p_pl_pool = [v for r in r0_nat for v in r["para_pure_vec"]]
    thr_s_nh = float(np.percentile(s_nh_pool, 95.0))
    thr_s_pf = float(np.percentile(s_pf_pool, 95.0))
    thr_p_nh = float(np.percentile(p_nh_pool, 95.0))
    thr_p_pl = float(np.percentile(p_pl_pool, 95.0))

    t5_rows = []
    for reg_key, nom_ratio, _, topo, _ in REGIMES:
        if nom_ratio <= 0.0:
            continue
        sub_nat = [r for r in all_native if r["regime"] == reg_key]
        sub_def = [r for r in all_docs if r["regime"] == reg_key]
        m_s_nh = [binary_prf_iou(np.array(r["y_true_sent"]), (np.array(r["s_stride1_nonhum"]) > thr_s_nh).astype(int)) for r in sub_nat]
        m_s_pf = [binary_prf_iou(np.array(r["y_true_sent"]), (np.array(r["s_para_fused"]) > thr_s_pf).astype(int)) for r in sub_nat]
        m_p_nh = [binary_prf_iou(np.array(r["y_true_para"]), (np.array(r["para_nonhum_vec"]) > thr_p_nh).astype(int)) for r in sub_nat]
        m_p_pl = [binary_prf_iou(np.array(r["y_true_para"]), (np.array(r["para_pure_vec"]) > thr_p_pl).astype(int)) for r in sub_nat]

        t5_rows.append({
            "regime": reg_key,
            "nominal_ai_ratio": round(nom_ratio, 3),
            "topology": topo,
            "default_v30_sent_f1": round(float(np.mean([r["v30_sent_f1_5pct"] for r in sub_def])), 4),
            "stride1_gauss_nonhum_sent_f1": round(float(np.mean([x["f1"] for x in m_s_nh])), 4),
            "parafused_nonhum_sent_f1": round(float(np.mean([x["f1"] for x in m_s_pf])), 4),
            "parafused_nonhum_sent_iou": round(float(np.mean([x["iou"] for x in m_s_pf])), 4),
            "default_v30_para_f1": round(float(np.mean([r["v30_para_f1_5pct"] for r in sub_def])), 4),
            "para_horizon_purellm_f1": round(float(np.mean([x["f1"] for x in m_p_pl])), 4),
            "para_horizon_nonhum_f1": round(float(np.mean([x["f1"] for x in m_p_nh])), 4),
            "para_horizon_nonhum_iou": round(float(np.mean([x["iou"] for x in m_p_nh])), 4),
        })
    write_csv(out_tables_dir / "table5_native_v30_nonhuman_para_and_multipeak_ablation.csv", t5_rows)

    receipt = {
        "status": "COMPLETE",
        "n_base_manuscripts": len(bundles),
        "n_regimes": len(REGIMES),
        "n_evaluated_full_manuscripts": len(all_docs),
        "calibrated_5pct_thresholds": {
            "stride1_gauss_nonhum_sent": round(thr_s_nh, 5),
            "parafused_nonhum_sent": round(thr_s_pf, 5),
            "para_horizon_nonhum": round(thr_p_nh, 5),
            "para_horizon_purellm": round(thr_p_pl, 5),
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "tables": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out_tables_dir.glob("*.csv"))
        },
    }
    (out_tables_dir / "HOLOCADENCE_SEGMENT_BENCH_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(cli_args)
