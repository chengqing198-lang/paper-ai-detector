"""Multi-generation offline CPU inference (HoloCadence-1D v3.0 flagship + ProseShield v2.3 + legacy v2.2)
with optional mountable Lexical Bag-of-Words Add-on (off by default). All reported spans are inclusive, one-based.
"""
from __future__ import annotations

from functools import lru_cache
import csv
import hashlib
from itertools import groupby
import json
import math
import re

import numpy as np
import torch

from . import ARTIFACTS, __version__, homoglyph_guard
from .cjk_tokenizer import detect_manuscript_language, effective_word_count, extract_cjk_content_terms, has_cjk
from .holocadence_v30 import HoloCadenceV30Runtime, v30_window_thresholds
from .ingest import Manuscript, Section, from_text, read_document
from .lexical_addon import evaluate_lexical_addon
from .v23_calibrator import GENRE_CHOICES, V23Calibrator, sanitize_manuscript_c1_c3
from artifacts import v22_router_and_cusum as router
from artifacts.human_cadence.corridors import distance
from artifacts.prose_shield import rhythm_features as rf
from artifacts.prose_shield.documents import role
from artifacts.prose_shield.dual_scale import scalar_logits, sequence_inputs
from artifacts.prose_shield.model_runtime import ADVICE, _dual_scores, _restore, _sequence_model
from artifacts.prose_shield.network import ProseShieldHardenedNet

PRESETS = {"paragraph_adaptive": (6, 2), "floor": (6, 2), "fine": (10, 3), "min_reliable": (16, 4), "section": (24, 6)}
DOMAINS = ("EcoEnv", "BioMed", "PhysEng", "CompAI", "EarthHydro", "EconSoc")
ENGINE_MODES = ("v30", "v30_fusion", "v23", "v22")
GENRES = GENRE_CHOICES
HIGH, ELEVATED, HUMAN, SHORT = "HIGH_RISK_1PCT", "ELEVATED_RISK_5PCT", "HUMAN_CONSISTENT", "INSUFFICIENT_LENGTH"

MODEL_LABELS = {
    "v30": "HoloCadence-1D v3.0",
    "v30_fusion": "HoloCadence-1D v3.0",
    "v23": "ProseShield v2.3",
    "v22": "ProseShield v2.2",
}


def length_bin(n):
    if n < 4:
        return None
    return "4-15" if n < 16 else "16-31" if n < 32 else "32-63" if n < 64 else "64-9999"


def tier(p, high, elevated):
    return HIGH if p > high else ELEVATED if p > elevated else HUMAN


def verify_artifacts():
    manifest = json.loads((ARTIFACTS / "ARTIFACTS_SHA256.json").read_text("utf8"))
    required = {
        "prose_shield_production_artifact.pt",
        "prose_shield_v21_tcn_block_attn.pt",
        "prose_shield_v22_router.json",
        "domain_6_calibration.json",
        "proshield_v23_100k_calibrator.json",
        "holocadence_v30_pivotgo.pt",
    }
    if len(manifest) < 17 or not required.issubset(manifest):
        raise ValueError("Incomplete artifact manifest (expected all 17 verified v2.0.0 artifacts)")
    for name, digest in manifest.items():
        if hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artifact checksum mismatch for {name}")


def page_features(rows, domain):
    section = Section("Introduction", [r.text for r in rows])
    return rf.extract(Manuscript("Window", [section]).schema(domain))


def tensor_inputs(seq, mask):
    return torch.from_numpy(seq[None]), torch.from_numpy(mask[None])


def full_inputs(values):
    seq = np.zeros((12, max(160, len(values))), dtype=np.float32)
    seq[:, :len(values)] = values.T
    return tensor_inputs(seq, np.arange(seq.shape[1]) < len(values))


def check_options(mode, width, stride, engine_mode="v30", genre="auto"):
    if mode not in PRESETS:
        raise ValueError("Unknown window preset")
    if engine_mode not in ENGINE_MODES:
        raise ValueError(f"Unknown engine_mode: choose from {', '.join(ENGINE_MODES)}")
    if genre not in GENRES:
        raise ValueError(f"Unknown genre: choose from {', '.join(GENRES)}")
    w, s = PRESETS[mode]
    w = w if width is None else width
    s = min(s, w) if stride is None else stride
    if type(w) is not int or w < 4:
        raise ValueError("Window size must be an integer of at least 4")
    if type(s) is not int or not 1 <= s <= w:
        raise ValueError("Stride must be an integer from 1 through the window size")
    return w, s


class Detector:
    def __init__(self):
        verify_artifacts()
        torch.set_num_threads(1)
        self.params = router.load_parameters(ARTIFACTS / "prose_shield_v22_router.json")
        self.audited_auc = {}
        with (ARTIFACTS / "table_v22_nyquist_upsampling_ablation.csv").open(encoding="utf8", newline="") as curve:
            for row in csv.DictReader(curve):
                if (
                    row["metric"] == "v22_auc"
                    and row["fold"] == "pooled"
                    and row["subset"] == "all_capped"
                    and row["cap"].isdigit()
                    and row["source"] in ("7B", "Wild")
                ):
                    cohort = "paired_auc" if row["source"] == "7B" else "wild_auc"
                    self.audited_auc.setdefault(int(row["cap"]), {})[cohort] = float(row["value"])
        self.calibration = json.loads((ARTIFACTS / "domain_6_calibration.json").read_text("utf8"))
        self.bundle = torch.load(ARTIFACTS / "prose_shield_v21_tcn_block_attn.pt", weights_only=True, map_location="cpu")
        states = torch.load(ARTIFACTS / "prose_shield_production_artifact.pt", weights_only=True, map_location="cpu")
        self.endpoint = _restore(ProseShieldHardenedNet(False), states["endpoint"])
        self.wild_component = self.bundle["wild_seq_es"]
        self.wild = _sequence_model(self.wild_component)
        self.uniform = _sequence_model(self.bundle["uniform_deconf_seq"])
        self.stack = self.bundle["stack_3comp"]
        self.matched = _restore(ProseShieldHardenedNet(True), self.stack["matched_state_dict"])
        self.v23 = V23Calibrator(ARTIFACTS / "proshield_v23_100k_calibrator.json")
        self.v30 = HoloCadenceV30Runtime(ARTIFACTS / "holocadence_v30_pivotgo.pt")

    def thresholds(self, n):
        return router.cutoff(n, self.params, 1), router.cutoff(n, self.params, 5)

    def routed(self, n, seq, wild_logit, stack_prob):
        scalar = 0.0
        if n < 72:
            features = router.prefix_scalar_features(seq, n)
            scalar = scalar_logits(self.stack["scalar_forest"], [features]).item()
        stack_logit = math.log(stack_prob) - math.log1p(-stack_prob) if 24 < n < 72 else 0.0
        return router.route_probability(n, wild_logit, scalar, stack_logit, stack_prob, self.params)

    @torch.no_grad()
    def score(self, features):
        n = features.metrics["n_narrative_sentences"]
        x, mask = tensor_inputs(features.seq, features.mask)
        inputs = sequence_inputs(x, mask, self.wild_component)
        wild, _, stack = _dual_scores(features, inputs, self.bundle, self.wild, self.uniform, self.matched)
        p = self.routed(n, features.seq, self.wild(*inputs).item(), stack)
        high, elevated = self.thresholds(n)
        return dict(
            status="OK",
            n_sents=n,
            routed_ai_prob=p,
            risk_tier=tier(p, high, elevated),
            threshold_1pct_fpr=high,
            threshold_5pct_fpr=elevated,
            length_bin=length_bin(n),
            route_regime="short_model [4-24]" if n <= 24 else "linear_blend [25-71]" if n < 72 else "full_stack [>=72]",
            dual_scale_wild_prob=wild,
            dual_scale_stack_prob=stack,
            estimated_llm_mixture_eta=self.endpoint(x, mask).sigmoid().item(),
        )

    @torch.no_grad()
    def window_score(self, rows, descriptions, domain):
        n = len(rows)
        if n > 24:
            return self.score(page_features(rows, domain))["routed_ai_prob"]
        values = rf.channels(descriptions, np.linspace(0, 1, n))
        x, mask = full_inputs(values)
        wild_logit = self.wild(*sequence_inputs(x, mask, self.wild_component)).item()
        return self.routed(n, x[0].numpy(), wild_logit, 0.0)

    def localize(self, rows, descriptions, domain, mode, width, stride, engine_mode="v30"):
        n = len(rows)
        w = min(width, n)
        use_pure_v30 = engine_mode in ("v30", "v30_fusion")
        results = [
            dict(
                r._asdict(),
                peak_ai_prob=None,
                mean_ai_prob=None,
                v30_peak_prob=None,
                para_fused_nonhuman_prob=None,
                risk_tier=SHORT,
                structural_driver=None,
                covering_windows=0,
            )
            for r in rows
        ]
        out = dict(
            window_mode=mode,
            requested_window_sents=width,
            window_sents=w,
            stride=stride,
            length_bin=length_bin(w),
            audited_prefix_auc=self.audited_auc.get(w),
            sentences=results,
            windows=[],
            paragraphs=[],
            segments=[],
            threshold_1pct_fpr=None,
            threshold_5pct_fpr=None,
            ai_flagged_sentence_rate_1pct=None,
            ai_flagged_sentence_rate_5pct=None,
        )
        if w < 4:
            return out

        high, elevated = v30_window_thresholds(w) if use_pure_v30 else self.thresholds(w)
        out.update(threshold_1pct_fpr=high, threshold_5pct_fpr=elevated)
        starts = list(range(0, n - w + 1, stride))
        if starts[-1] != n - w:
            starts.append(n - w)

        row_texts = [r.text for r in rows]
        win_pad = "reflect" if mode == "paragraph_adaptive" else "linspace"
        v30_win_probs = (
            self.v30.score_windows(row_texts, starts, w, pad_mode=win_pad)
            if use_pure_v30
            else [None] * len(starts)
        )

        if use_pure_v30:
            para_spans: list[list[int]] = []
            para_blocks: list[list[str]] = []
            for _, g_iter in groupby(range(n), lambda ix_p: (rows[ix_p].section, rows[ix_p].paragraph_idx)):
                ix_list = list(g_iter)
                para_spans.append(ix_list)
                if len(ix_list) >= 2:
                    para_blocks.append([row_texts[j] for j in ix_list])
                else:
                    c_lo = max(0, ix_list[0] - 2)
                    c_hi = min(n, ix_list[0] + 3)
                    para_blocks.append(row_texts[c_lo:c_hi])
            para_scores = self.v30.score_nonhuman_blocks(para_blocks, pad_mode="reflect")

            w_p = min(6, n)
            s1_blocks = [row_texts[st_i : st_i + w_p] for st_i in range(0, n - w_p + 1)]
            s1_scores = self.v30.score_nonhuman_blocks(s1_blocks, pad_mode="reflect")
            g_ker = np.exp(-0.5 * ((np.arange(w_p) - (w_p - 1) / 2.0) / max(1.0, w_p / 3.0)) ** 2)
            loc_sum = np.zeros(n, dtype=np.float64)
            loc_wt = np.zeros(n, dtype=np.float64)
            for st_i, sc_d in enumerate(s1_scores):
                loc_sum[st_i : st_i + w_p] += g_ker * sc_d["nonhuman_prob"]
                loc_wt[st_i : st_i + w_p] += g_ker
            loc_nonhum = loc_sum / np.maximum(loc_wt, 1e-8)

            para_sent = np.zeros(n, dtype=np.float64)
            for ix_list, p_sc in zip(para_spans, para_scores):
                for j in ix_list:
                    para_sent[j] = p_sc["nonhuman_prob"]
            para_fused = 0.55 * loc_nonhum + 0.45 * para_sent
            for j in range(n):
                results[j]["para_fused_nonhuman_prob"] = round(float(para_fused[j]), 6)

            p_hi, p_el = v30_window_thresholds(6)
            for p_ord, (ix_list, p_sc) in enumerate(zip(para_spans, para_scores), start=1):
                f_idx, l_idx = ix_list[0], ix_list[-1]
                mean_fused = float(np.mean(para_fused[ix_list]))
                out["paragraphs"].append(
                    dict(
                        paragraph_order=p_ord,
                        paragraph_idx=rows[f_idx].paragraph_idx,
                        section=rows[f_idx].section,
                        sent_start=f_idx + 1,
                        sent_end=l_idx + 1,
                        n_sentences=len(ix_list),
                        nonhuman_prob=round(p_sc["nonhuman_prob"], 6),
                        pure_llm_prob=round(p_sc["pure_llm_prob"], 6),
                        hybrid_prob=round(p_sc["hybrid_prob"], 6),
                        fused_nonhuman_prob=round(mean_fused, 6),
                        risk_tier=tier(p_sc["pure_llm_prob"], p_hi, p_el),
                    )
                )

        sums = np.zeros(n)
        for idx_w, i in enumerate(starts):
            block = descriptions[i : i + w]
            lengths = [d.words for d in block]
            med20_cnt = sum(20 <= v <= 32 for v in lengths)
            if use_pure_v30:
                p_v30 = v30_win_probs[idx_w]
                p = p_v30
                driver = (
                    f"Median {np.median(lengths):g} words/sentence; {med20_cnt}/{w} sentences in 20–32w band; "
                    f"HoloCadence-1D window score {p_v30:.1%}."
                )
            else:
                p_v30 = None
                p = self.window_score(rows[i : i + w], block, domain)
                driver = f"Median {np.median(lengths):g} words per sentence; {med20_cnt}/{w} sentences have 20–32 words."
            flag = tier(p, high, elevated)
            out["windows"].append(
                dict(
                    sent_start=i + 1,
                    sent_end=i + w,
                    routed_ai_prob=p,
                    v30_window_prob=p_v30,
                    risk_tier=flag,
                    length_bin=out["length_bin"],
                    threshold_1pct_fpr=high,
                    threshold_5pct_fpr=elevated,
                    structural_driver=driver,
                )
            )
            sums[i : i + w] += p
            for r in results[i : i + w]:
                r["covering_windows"] += 1
                if p_v30 is not None and (r["v30_peak_prob"] is None or p_v30 > r["v30_peak_prob"]):
                    r["v30_peak_prob"] = p_v30
                if r["peak_ai_prob"] is None or p > r["peak_ai_prob"]:
                    r.update(peak_ai_prob=p, structural_driver=driver, risk_tier=flag)
        for r, total in zip(results, sums):
            r["mean_ai_prob"] = float(total / r["covering_windows"])
        out["ai_flagged_sentence_rate_1pct"] = sum(r["risk_tier"] == HIGH for r in results) / n
        out["ai_flagged_sentence_rate_5pct"] = sum(r["risk_tier"] != HUMAN for r in results) / n
        for flagged, run in groupby(range(n), lambda j: results[j]["risk_tier"] != HUMAN):
            if not flagged:
                continue
            ix = list(run)
            first, last = ix[0], ix[-1]
            part = rows[first : last + 1]
            probs = [results[j]["peak_ai_prob"] for j in ix]
            v30_peaks = [results[j]["v30_peak_prob"] for j in ix if results[j]["v30_peak_prob"] is not None]
            best = ix[int(np.argmax(probs))]
            out["segments"].append(
                dict(
                    segment_id=len(out["segments"]) + 1,
                    sent_start=first + 1,
                    sent_end=last + 1,
                    n_sentences=len(ix),
                    n_words=sum(d.words for d in descriptions[first : last + 1]),
                    sections=list(dict.fromkeys(r.section for r in part)),
                    paragraph_range=[part[0].paragraph_idx, part[-1].paragraph_idx],
                    peak_ai_prob=max(probs),
                    mean_ai_prob=float(np.mean(probs)),
                    v30_peak_window_prob=max(v30_peaks) if v30_peaks else None,
                    margin_over_1pct=max(probs) - high,
                    risk_tier=tier(max(probs), high, elevated),
                    structural_drivers=[results[best]["structural_driver"]],
                    excerpt=" ".join(r.text for r in part),
                )
            )
        return out

    def diagnostics_v22(self, rows, descriptions, groups):
        """Legacy v2.2 12-channel IG and CUSUM/block switch localizer (used ONLY when engine_mode == 'v22')."""
        if len(rows) < 4:
            return None, []
        positions = np.concatenate([np.linspace(0, 1, len(g)) for _, g in groups if g])
        x, mask, weights = sequence_inputs(*full_inputs(rf.channels(descriptions, positions)), self.wild_component)
        with torch.no_grad():
            states = self.wild.sentence_states(x, mask)
            blocks = self.wild.block_representations(states, weights)[0]
            deltas = blocks.diff(dim=0).abs().sum(-1).tolist()
            splits = router.localize(states[0, :, :len(rows)].T.tolist(), deltas)
        switches = {}
        for method, fraction in splits.items():
            left = max(1, min(len(rows) - 1, round(fraction * len(rows))))
            switches[method] = dict(
                normalized_location=fraction,
                after_sentence=left,
                before_text=rows[left - 1].text,
                after_text=rows[left].text,
            )
        switches["delta_l1"] = deltas
        total = torch.zeros_like(x[0])
        batch = max(1, min(32, 12000 // x.shape[-1]))
        for i in range(0, 32, batch):
            alpha = (torch.arange(i, min(32, i + batch))[:, None, None] + 0.5) / 32
            scaled = (alpha * x).requires_grad_()
            grad, = torch.autograd.grad(
                self.wild(scaled, mask.expand(len(alpha), -1), weights.expand(len(alpha), -1, -1)).sum(),
                scaled,
            )
            total += grad.sum(0).detach()
        ig = (total * x[0] / 32).T[:len(rows)].numpy()
        magnitudes = np.abs(ig).sum(axis=1)
        top = []
        for j in np.argsort(-magnitudes, kind="stable")[:5]:
            channel = int(np.abs(ig[j]).argmax())
            top.append(
                dict(
                    rows[j]._asdict(),
                    magnitude=float(magnitudes[j]),
                    attribution=ig[j].tolist(),
                    dominant_channel=rf.CHANNELS[channel],
                    explanation=ADVICE[channel],
                )
            )
        return switches, top

    def scan(
        self,
        paper,
        discipline="CompAI",
        window_mode="min_reliable",
        window_sents=None,
        stride=None,
        engine_mode="v30",
        genre="auto",
        lexical_addon=False,
        custom_lexicon_path="",
    ):
        w, s = check_options(window_mode, window_sents, stride, engine_mode=engine_mode, genre=genre)
        if discipline not in DOMAINS:
            raise ValueError("Unknown discipline")

        # 1. Legacy v2.2 score on raw narrative (preserving bit-exact backward parity when engine_mode="v22")
        full_raw_text = "\n".join(p for sec in paper.sections for p in sec.paragraphs)
        doc_lang = detect_manuscript_language(full_raw_text)
        is_cjk_doc = doc_lang != "en"

        raw_groups = paper.groups()
        raw_rows = [r for _, g in raw_groups for r in g]
        raw_descs = [_describe_row(r.text) for r in raw_rows]
        n_v22 = sum(len(g) for sec, g in raw_groups if role(sec.name) in rf.NARRATIVE)
        audit = homoglyph_guard.audit(full_raw_text)

        rhythm_v22 = dict.fromkeys((
            "sent_len_iqr",
            "medium_20_32_share",
            "monotone_run3_rate",
            "paragraph_dag_sink_grounding",
            "hollow_ending_rate",
            "mahalanobis_distance_from_flagship",
        ))
        if (not is_cjk_doc) and n_v22 >= 4:
            f_v22 = rf.extract(paper.schema(discipline))
            doc_v22 = self.score(f_v22)
            rhythm_v22.update(
                sent_len_iqr=float(f_v22.metrics["sent_len_iqr"]),
                medium_20_32_share=float(f_v22.metrics["mid_bloat_20_32_share"]),
                mahalanobis_distance_from_flagship=distance(f_v22.metrics, self.calibration["domains"][discipline]),
            )
        else:
            doc_v22 = dict.fromkeys((
                "routed_ai_prob",
                "threshold_1pct_fpr",
                "threshold_5pct_fpr",
                "length_bin",
                "route_regime",
                "dual_scale_wild_prob",
                "dual_scale_stack_prob",
                "estimated_llm_mixture_eta",
            ))
            doc_v22.update(status=SHORT, risk_tier=SHORT, n_sents=n_v22)
            if is_cjk_doc and len(raw_descs) >= 4:
                w_raw = np.array([d.words for d in raw_descs], dtype=float)
                rhythm_v22.update(
                    sent_len_iqr=float(np.subtract(*np.percentile(w_raw, [75, 25]))),
                    medium_20_32_share=float(np.mean((w_raw >= 20) & (w_raw <= 32))),
                )
        rhythm_v22.update(paragraph_metrics(raw_rows, raw_descs))

        # 2. C1-C3 sanitized manuscript for v2.3 & flagship HoloCadence-1D v3.0
        cleaned_ms, hygiene_meta = sanitize_manuscript_c1_c3(paper, requested_genre=genre)
        clean_groups = cleaned_ms.groups()
        clean_rows = [r for _, g in clean_groups for r in g]
        clean_descs = [_describe_row(r.text) for r in clean_rows]
        clean_sents = [r.text for r in clean_rows]

        v23_res = (
            self.v23.score_cleaned(cleaned_ms, discipline, hygiene_meta["harmonized_genre"], self, paragraph_metrics)
            if len(clean_rows) >= 4
            else None
        )

        if engine_mode == "v22":
            active_groups, active_rows, active_descs = raw_groups, raw_rows, raw_descs
        else:
            active_groups, active_rows, active_descs = clean_groups, clean_rows, clean_descs

        localization = self.localize(
            active_rows,
            active_descs,
            discipline,
            window_mode,
            w,
            s,
            engine_mode=engine_mode,
        )

        win_v30_for_doc = (
            [win["v30_window_prob"] for win in localization["windows"] if win["v30_window_prob"] is not None]
            if engine_mode in ("v30", "v30_fusion")
            and w == 16
            and s == 4
            and window_mode != "paragraph_adaptive"
            and localization["windows"]
            else None
        )
        v30_res = (
            self.v30.score_document(
                clean_sents,
                harmonized_genre=hygiene_meta["harmonized_genre"],
                window_v30_probs=win_v30_for_doc,
            )
            if len(clean_sents) >= 4
            else None
        )

        generation_scores = {
            "v22_routed_prob": doc_v22.get("routed_ai_prob"),
            "v23_calibrated_prob": v23_res["v23_calibrated_prob"] if v23_res is not None else None,
            "v30_holocadence_prob": v30_res["v30_ai_prob"] if v30_res is not None else None,
            "v30_hybrid_splice_prob": v30_res["v30_hybrid_prob"] if v30_res is not None else None,
            "v30_haar_flux": v30_res["v30_haar_changepoint_flux"] if v30_res is not None else None,
            "harmonized_genre": hygiene_meta["harmonized_genre"],
            "boilerplate_sections_stripped": hygiene_meta["boilerplate_sections_stripped"],
            "nyquist_fingerprint_eligible": bool(v30_res["nyquist_eligible"]) if v30_res is not None else False,
        }

        if engine_mode == "v22":
            doc = dict(doc_v22)
            doc.update(
                engine_mode="v22",
                rhythm_profile=rhythm_v22,
                homoglyph_audit=audit,
                hybrid_splice_alert=bool(v30_res["hybrid_splice_alert"]) if v30_res is not None else False,
                generation_scores=generation_scores,
                syntactic_fingerprint_z_author=v30_res["syntactic_fingerprint_z_author"] if v30_res is not None else None,
            )
        elif len(clean_rows) < 4 or (engine_mode == "v23" and v23_res is None) or (engine_mode in ("v30", "v30_fusion") and v30_res is None):
            doc = dict.fromkeys((
                "routed_ai_prob",
                "threshold_1pct_fpr",
                "threshold_5pct_fpr",
                "length_bin",
                "route_regime",
                "dual_scale_wild_prob",
                "dual_scale_stack_prob",
                "estimated_llm_mixture_eta",
            ))
            doc.update(
                status=SHORT,
                risk_tier=SHORT,
                n_sents=len(clean_rows),
                engine_mode=engine_mode,
                rhythm_profile=dict(rhythm_v22),
                homoglyph_audit=audit,
                hybrid_splice_alert=False,
                generation_scores=generation_scores,
                syntactic_fingerprint_z_author=None,
            )
        elif engine_mode == "v23":
            b_doc = v23_res["doc23_backbone"]
            f23 = v23_res["features_23"]
            rhythm_23 = dict(v23_res["rhythm_23"])
            rhythm_23["mahalanobis_distance_from_flagship"] = distance(f23.metrics, self.calibration["domains"][discipline])
            p23 = v23_res["v23_calibrated_prob"]
            h23, e23 = v23_res["threshold_1pct_fpr"], v23_res["threshold_5pct_fpr"]
            doc = dict(
                status="OK",
                engine_mode="v23",
                n_sents=b_doc["n_sents"],
                routed_ai_prob=p23,
                risk_tier=tier(p23, h23, e23),
                threshold_1pct_fpr=h23,
                threshold_5pct_fpr=e23,
                length_bin=b_doc["length_bin"],
                route_regime=f"v23_genre_residual [{hygiene_meta['harmonized_genre']}]",
                dual_scale_wild_prob=b_doc["dual_scale_wild_prob"],
                dual_scale_stack_prob=b_doc["dual_scale_stack_prob"],
                estimated_llm_mixture_eta=b_doc["estimated_llm_mixture_eta"],
                rhythm_profile=rhythm_23,
                homoglyph_audit=audit,
                hybrid_splice_alert=bool(v30_res["hybrid_splice_alert"]) if v30_res is not None else False,
                generation_scores=generation_scores,
                syntactic_fingerprint_z_author=v30_res["syntactic_fingerprint_z_author"] if v30_res is not None else None,
            )
        else:
            # Undisputed flagship HoloCadence-1D v3.0 (100% content-lexicon blind, zero v2.3 dilution)
            n_clean = len(clean_sents)
            if v23_res is not None:
                b_doc = v23_res["doc23_backbone"]
                f23 = v23_res["features_23"]
                rhythm_30 = dict(v23_res["rhythm_23"])
                rhythm_30["mahalanobis_distance_from_flagship"] = distance(f23.metrics, self.calibration["domains"][discipline])
                wild_p = b_doc["dual_scale_wild_prob"]
                stack_p = b_doc["dual_scale_stack_prob"]
                eta_p = b_doc["estimated_llm_mixture_eta"]
            else:
                rhythm_30 = dict(rhythm_v22)
                if is_cjk_doc and len(clean_descs) >= 4:
                    w_cln = np.array([d.words for d in clean_descs], dtype=float)
                    rhythm_30.update(
                        sent_len_iqr=float(np.subtract(*np.percentile(w_cln, [75, 25]))),
                        medium_20_32_share=float(np.mean((w_cln >= 20) & (w_cln <= 32))),
                    )
                    rhythm_30.update(paragraph_metrics(clean_rows, clean_descs))
                wild_p = doc_v22.get("dual_scale_wild_prob")
                stack_p = doc_v22.get("dual_scale_stack_prob")
                eta_p = doc_v22.get("estimated_llm_mixture_eta")
            p30 = v30_res["v30_ai_prob"]
            h30, e30 = v30_res["threshold_1pct_fpr"], v30_res["threshold_5pct_fpr"]
            doc = dict(
                status="OK",
                engine_mode=engine_mode,
                n_sents=n_clean,
                routed_ai_prob=p30,
                risk_tier=tier(p30, h30, e30),
                threshold_1pct_fpr=h30,
                threshold_5pct_fpr=e30,
                length_bin=length_bin(n_clean),
                route_regime=f"holocadence_1d_w48 [{hygiene_meta['harmonized_genre']}]",
                dual_scale_wild_prob=wild_p,
                dual_scale_stack_prob=stack_p,
                estimated_llm_mixture_eta=eta_p,
                v30_class_probs=v30_res["v30_class_probs"],
                rhythm_profile=rhythm_30,
                homoglyph_audit=audit,
                hybrid_splice_alert=v30_res["hybrid_splice_alert"],
                generation_scores=generation_scores,
                syntactic_fingerprint_z_author=v30_res["syntactic_fingerprint_z_author"],
            )

        # Optional Mountable Lexical Bag-of-Words Add-on (off by default -> {"mounted": False})
        doc["lexical_addon"] = evaluate_lexical_addon(
            active_rows,
            structural_risk_tier=doc["risk_tier"],
            enabled=bool(lexical_addon),
            custom_lexicon_path=custom_lexicon_path or "",
        )

        sections = []
        for sec, group in active_groups:
            if len(group) >= 4:
                if engine_mode in ("v30", "v30_fusion"):
                    sec_v30 = self.v30.score_document([r.text for r in group], harmonized_genre=hygiene_meta["harmonized_genre"])
                    p_sec = sec_v30["v30_ai_prob"]
                    h_sec, e_sec = sec_v30["threshold_1pct_fpr"], sec_v30["threshold_5pct_fpr"]
                    sec_score = dict(
                        status="OK",
                        routed_ai_prob=p_sec,
                        v30_section_prob=p_sec,
                        threshold_1pct_fpr=h_sec,
                        threshold_5pct_fpr=e_sec,
                        risk_tier=tier(p_sec, h_sec, e_sec),
                    )
                else:
                    sec_score = self.score(page_features(group, discipline))
            else:
                sec_score = dict(status="TOO_SHORT", routed_ai_prob=None, risk_tier="TOO_SHORT")
            sections.append(
                dict(
                    sec_score,
                    section=sec.name,
                    n_sents=len(group),
                    sent_start=group[0].sentence_idx if group else None,
                    sent_end=group[-1].sentence_idx if group else None,
                )
            )

        # Attribution & switch-point localization:
        # Native 15-channel content-lexicon-blind IG + Haar + Multi-Peak Top-K NMS switch in v30/v30_fusion/v23; legacy v2.2 IG ONLY in v22 mode!
        if engine_mode == "v22":
            switches, ig = self.diagnostics_v22(active_rows, active_descs, active_groups)
        else:
            pf_list = [r.get("para_fused_nonhuman_prob") for r in localization["sentences"]]
            pf_arg = pf_list if (pf_list and all(v is not None for v in pf_list)) else None
            switches, ig = self.v30.diagnostics(active_rows, para_fused_scores=pf_arg)

        doc["language"] = doc_lang
        localization.update(section_scores=sections, switch_points=switches, integrated_gradients_top5=ig)
        return dict(
            source=paper.name,
            version=__version__,
            language=doc_lang,
            discipline=discipline,
            engine_mode=engine_mode,
            genre=hygiene_meta["harmonized_genre"],
            model=MODEL_LABELS[engine_mode],
            n_sentences=len(active_rows),
            document_level=doc,
            segment_localization=localization,
        )


def _describe_row(text: str):
    if not has_cjk(text):
        return rf.describe(text)
    ew = max(1, effective_word_count(text))
    clauses = len(re.findall(r"[,;—–，；：——]", text))
    clusters = len(rf.NUMBER.findall(text)) + len(re.findall(r"[(（\[]", text))
    return rf.Sentence(ew, ew * 5, 1, 0, clauses, clusters, 0, 0, 0, False, False, False)


def paragraph_metrics(rows, descriptions):
    triples = runs = 0
    grounding, hollow = [], []
    use_cjk = any(has_cjk(r.text) for r in rows)
    for _, indices in groupby(range(len(rows)), lambda i: rows[i].paragraph_idx):
        ix = list(indices)
        flags = [20 <= descriptions[i].words <= 32 for i in ix]
        runs += sum(all(flags[j : j + 3]) for j in range(len(ix) - 2))
        triples += max(0, len(ix) - 2)
        if len(ix) >= 2:
            def terms(i):
                if use_cjk:
                    return extract_cjk_content_terms(rows[i].text)
                return {w for w in rf.WORD.findall(rows[i].text.casefold()) if len(w) > 2 and w not in rf.CLOSED}
            sink = terms(ix[-1])
            incoming = sum(bool(terms(i) & sink) for i in ix[:-1])
            grounding.append(incoming / (len(ix) - 1))
            hollow.append(incoming == 0 and descriptions[ix[-1]].clusters == 0)
    return dict(
        monotone_run3_rate=runs / triples if triples else None,
        paragraph_dag_sink_grounding=float(np.mean(grounding)) if grounding else None,
        hollow_ending_rate=float(np.mean(hollow)) if hollow else None,
    )


@lru_cache(maxsize=1)
def default_detector():
    return Detector()


def scan(paper, **options):
    return default_detector().scan(paper, **options)
