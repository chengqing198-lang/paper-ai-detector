# HoloCadence-Qwen4-SegLoc-2520: Multi-Discipline Paragraph-Granularity AIGC Segment Localization Benchmark

**Author**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`)

## Overview / 数据集简介

`HoloCadence-Qwen4-SegLoc-2520` is an open, provenance-verified, full-text **paragraph-level AIGC splicing and segment localization benchmark** built from **`210` authentic pre-LLM (`2005–2020`) scientific manuscripts** (`1,680` consecutive narrative body paragraphs across `75` journals and preprint categories) paired 1:1 with **`Qwen/Qwen4-35B-A3B`** deterministic (`do_sample=False`, `enable_thinking=False`) fact-, quantity-, unit-, and citation-preserving scholarly paragraph rewrites across **`12` controlled `(Rewrite-Length × Full-Text Ratio × Spatial Topology)` regimes (`210 × 12 = 2,520` full-text manuscripts)**.

Unlike prompt-only synthetic essay datasets or early RLHF outputs rich in lexical clichés, **`Qwen/Qwen4-35B-A3B` emits `0.00` Tier-1 RLHF buzzwords per manuscript even under unconstrained `standard_scholarly` academic polishing** (`results/table4_discipline_genre_stealth_stratified_localization.csv`), establishing a rigorous open benchmark for **content-lexicon-blind 1D structural cadence & multi-boundary changepoint localization**.

---

## Corpus Composition (`N = 210` Base Manuscripts → `2,520` Full-Text Test Documents)

- **Archival Pre-LLM Sources (`2005–2020`)**:
  - `PMC_JATS_PreLLM`: `180` open-access JATS XML full texts balanced `6` per cell across **`6` Macro-Disciplines** (`BioMed`, `CompAI`, `EarthHydro`, `EcoEnv`, `EconSoc`, `PhysEng`) × **`5` Harmonized Genres** (`Empirical_Research`, `Review_Survey`, `BriefLetter_Communication`, `ClinicalTrial_MetaAnalysis`, `Perspective_Thematic`).
  - `arXiv_Pre2020`: `30` pre-2020 LaTeX preprints across quantitative, computational, physical, and socio-economic domains.
- **Paragraph Granularity**: `8` consecutive narrative body paragraphs per manuscript (`1,680` paired human vs. `Qwen4-35B-A3B` paragraphs; mean `42.4` narrative sentences per manuscript, `5.3` sentences per paragraph).
- **Prompt Stratification (`50/50`)**: `105` base manuscripts (`840` paragraphs) rewritten under `standard_scholarly` polishing and `105` base manuscripts (`840` paragraphs) rewritten under `stealth_nobuzz` instructions.
- **`12` Controlled Splicing Topologies (`0%` to `100%`)**:
  - `R00_PureHuman_0pct`: `0/8` rewritten (`0.0%` unmodified pre-LLM specificity control, `K = 0` switches)
  - `R12_SinglePara_12pct`: `1/8` rewritten (`12.5%` nominal / `10.21%` empirical sentence share, `{4}`, `K = 2` switches)
  - `R25_TwoPara_Contig_25pct`: `2/8` contiguous (`25.0%` / `21.19%`, `{4,5}`, `K = 2` switches)
  - `R25_TwoPara_Dispersed_25pct`: `2/8` dispersed islands (`25.0%` / `20.96%`, `{2,6}`, `K = 4` switches)
  - `R37_ThreePara_Contig_37pct`: `3/8` contiguous (`37.5%` / `32.65%`, `{3,4,5}`, `K = 2` switches)
  - `R50_FourPara_Prefix_50pct`: `4/8` prefix (`50.0%` / `44.27%`, `{1,2,3,4}`, `K = 1` switch)
  - `R50_FourPara_Suffix_50pct`: `4/8` suffix (`50.0%` / `44.80%`, `{5,6,7,8}`, `K = 1` switch)
  - `R50_FourPara_Interior_50pct`: `4/8` interior sandwich (`50.0%` / `44.56%`, `{3,4,5,6}`, `K = 2` switches)
  - `R50_FourPara_Alternating_50pct`: `4/8` odd-even alternating (`50.0%` / `43.89%`, `{2,4,6,8}`, `K = 7` switches)
  - `R62_FivePara_Contig_62pct`: `5/8` contiguous (`62.5%` / `57.60%`, `{3,4,5,6,7}`, `K = 2` switches)
  - `R75_SixPara_Contig_75pct`: `6/8` contiguous (`75.0%` / `70.69%`, `{2,3,4,5,6,7}`, `K = 2` switches)
  - `R100_FullRewrite_100pct`: `8/8` full paragraph-by-paragraph fact-anchored polish (`100.0%`, `K = 0` switches).

---

## Directory Layout (Zero Git-LFS Required; Every File `< 3.2 MB`)

```text
holocadence_qwen4_segloc_2520/
├── README.md                                              # Dataset card, schema, quick-start & reference leaderboard
├── SHA256SUMS.txt                                         # SHA-256 checksums for all 14 benchmark & result files
├── evaluate_holocadence_segment_localization.py           # Standalone multi-core reproduction script
├── data/
│   ├── holocadence_qwen4_210_paired_manuscripts.jsonl     # Self-contained 210 paired (Pre-LLM Human + Qwen4) 8-para docs
│   ├── holocadence_qwen4_2520_assembled_regimes.jsonl.gz  # Ready-to-score 2,520 full-text manuscripts + ground-truth labels
│   ├── pre_llm_210_base_manuscripts.json                  # Raw 210 pre-LLM base manuscripts with provenance metadata
│   └── qwen4_rewritten_paragraphs_1680.jsonl              # Raw 1,680 Qwen4-35B-A3B paragraph rewrites
└── results/
    ├── BENCHMARK_INTERPRETATION_REPORT.md                 # Full mechanistic analysis & localization findings
    ├── HOLOCADENCE_SEGMENT_BENCH_RECEIPT.json             # Evaluation provenance & 5%-FPR threshold calibration receipt
    ├── per_document_localization_scores.csv               # All 2,520 document & segment localization measurements
    ├── table1_12regime_length_ratio_localization_summary.csv
    ├── table2_window_preset_resolution_ablation.csv
    ├── table3_haar_wavelet_switch_boundary_accuracy.csv
    ├── table4_discipline_genre_stealth_stratified_localization.csv
    └── table5_native_nonhuman_para_and_multipeak_ablation.csv
```

---

## Quick-Start Python Loader (`2,520` Ready-to-Evaluate Manuscripts)

```python
import gzip
import json

with gzip.open("data/holocadence_qwen4_2520_assembled_regimes.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        item = json.loads(line)
        # item["full_text"]: full 8-paragraph manuscript text
        # item["paragraphs"]: list of 8 paragraph strings
        # item["paragraph_labels"]: list of 8 binary ground-truth labels (0 = Pre-LLM Human, 1 = Qwen4-35B-A3B)
        # item["discipline"], item["declared_genre"], item["regime"], item["topology"]
```

To reproduce all benchmark tables with `paper-ai-detector` (`v2.1.0+`):

```bash
python -B evaluate_holocadence_segment_localization.py --workers 8 --out-subdir results
```

---

## Reference Leaderboard Highlights (`HoloCadence-1D` vs. Surface Lexical Watchlist)

1. **Zero-Buzzword Frontier Blind Spot & Pre-LLM Conformal Specificity**: `Qwen4-35B-A3B` emits **`0.00` Tier-1 RLHF buzzwords per manuscript** across both `standard_scholarly` and `stealth_nobuzz` prompts (`0.5000` lexical AUROC). On `R00_PureHuman_0pct` (`210` pre-2021 human papers), `HoloCadence-1D` achieves **`2.86%` empirical FPR at the `5%` conformal cutoff** and **`0.95%` at the `1%` cutoff** (`0.00%` on `arXiv_Pre2020` and `Review_Survey`), scaling to **`0.8999` Document AUROC** on `100%` fact-anchored paragraph polish.
2. **Paragraph-Scale Window Matching (`W = 6 / stride = 2` vs. `W = 16 / stride = 4`)**: Matching localization scale to natural paragraph length (`~5.3` sentences) boosts sentence-level `F1` by **`2.24×` to `4.54×`** (`0.0533 → 0.2420` on single-paragraph `12.5%` splices; `0.0800 → 0.3470` on dispersed 2-paragraph islands; `0.6853` `F1` and `79.73%` precision at `75%` rewrite) and lifts dispersed-island sentence AUROC by **`+12.65` to `+15.10 pp`** (`0.5342 → 0.6852`).
3. **Multi-Peak `Haar + Posterior-Gradient` Top-$K$ Non-Maximum Suppression ($\Delta k \ge 4$ sentences)**: Cuts multi-boundary (`K >= 2`) localization error by **`60%–96%`** relative to single-point `Top-1` readout: **`4.68` sentences** (`median 2.5`) on `12.5%` single-paragraph insertions (`K = 2`), **`2.36` sentences** (`median 2.0`, `91.55%` within `±6` sentences) on `25%` dispersed islands (`K = 4`), and **`0.58` sentences** (`90.61%` within `±2` sentences) on `50%` alternating paragraphs (`K = 7`).

See [`results/BENCHMARK_INTERPRETATION_REPORT.md`](results/BENCHMARK_INTERPRETATION_REPORT.md) for the complete mechanistic breakdown.
