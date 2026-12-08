# Mechanistic Evaluation & Interpretation Report: `HoloCadence-Qwen4-SegLoc-2520`

**Author**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`)

---

## 1. Benchmark Motivation & Experimental Design

When researchers deploy frontier large language models to polish individual paragraphs while preserving every experimental fact, numerical measurement, unit, and bibliographic citation, two failure modes cripple conventional AI-text detectors:
1. **Complete disappearance of stock RLHF buzzwords**: Frontier post-trained models no longer rely on early-2023 lexical giveaways (*delve, tapestry, pivotal, underscore*).
2. **Spatial dilution and multi-boundary cancellation**: Coarse document averages or single-changepoint (`Top-1`) estimators miss `1–2` polished paragraphs embedded inside unedited human prose or non-adjacent paragraph islands (`Human → LLM → Human → LLM → Human`).

`HoloCadence-Qwen4-SegLoc-2520` tests both failure modes across **`210` authentic pre-LLM (`2005–2020`) manuscripts** (`180` PMC JATS articles balanced across `6` disciplines × `5` genres `= 30` cells × `6` papers, plus `30` pre-2020 `arXiv` preprints across `75` venues; `8` consecutive body paragraphs per paper `= 1,680` paragraphs, mean `42.4` sentences/paper) paired 1:1 with deterministic **`Qwen/Qwen4-35B-A3B`** paragraph rewrites (`105` papers under `standard_scholarly` and `105` under `stealth_nobuzz`) assembled across `12` splicing topologies (`210 × 12 = 2,520` full-text manuscripts).

---

## 2. Twelve-Topology Detection & Segment Localization Summary (`Table 1` – `Table 3`)

| Splicing Regime (`n = 210` each) | Rewritten Paras | Empirical AI Sent Share | True Switches (`K`) | Tier-1 Buzzwords / Doc | `HoloCadence-1D` Doc AUROC | Doc Flag (`5%` / `1%` Cutoff) | Within-Doc Sent AUROC (`W=16` → Para-Fused) | Sent `F1` (`W=16` → `W=6`) | Multi-Switch `MAE` (`Top-1 Haar` → `Top-K NMS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R00_PureHuman_0pct` | `0/8` | `0.00%` | `0` | `0.00` | — | **`2.86%` / `0.95%`** | — | — (`0.90%` sent FPR) | — |
| `R12_SinglePara_12pct` | `1/8` | `10.21%` | `2` | `0.00` | `0.5536` | `5.24%` / `1.43%` | `0.6306` → **`0.6865`** | `0.0533` → **`0.2420` (`4.54×`)** | `12.55` → **`4.68` sents** |
| `R25_TwoPara_Contig_25pct` | `2/8` | `21.19%` | `2` | `0.00` | `0.6369` | `7.14%` / `3.33%` | `0.6734` → **`0.7036`** | `0.1484` → **`0.4118` (`2.77×`)** | `12.87` → **`4.68` sents** |
| `R25_TwoPara_Dispersed_25pct` | `2/8` | `20.96%` | `4` | `0.00` | `0.6110` | `6.67%` / `1.90%` | `0.5342` → **`0.6852` (`+15.1 pp`)** | `0.0800` → **`0.3470` (`4.34×`)** | `14.34` → **`2.36` sents** |
| `R37_ThreePara_Contig_37pct` | `3/8` | `32.65%` | `2` | `0.00` | `0.6925` | `10.48%` / `4.29%` | `0.6930` → **`0.7206`** | `0.2326` → **`0.5218` (`2.24×`)** | `11.72` → **`4.64` sents** |
| `R50_FourPara_Prefix_50pct` | `4/8` | `44.27%` | `1` | `0.00` | **`0.7577`** | `23.81%` / `7.62%` | **`0.7940`** → `0.7741` | `0.3302` → **`0.6008` (`1.82×`)** | `10.84` → **`6.62` sents (`CUSUM`)** |
| `R50_FourPara_Suffix_50pct` | `4/8` | `44.80%` | `1` | `0.00` | **`0.7456`** | `12.38%` / `4.76%` | **`0.7362`** → `0.6914` | `0.2759` → **`0.5811` (`2.11×`)** | `12.95` → **`7.98` sents (`NMS`)** |
| `R50_FourPara_Interior_50pct` | `4/8` | `44.56%` | `2` | `0.00` | **`0.7340`** | `15.24%` / `5.24%` | `0.6509` → **`0.7114` (`+6.1 pp`)** | `0.2941` → **`0.5970` (`2.03×`)** | `13.04` → **`5.06` sents** |
| `R50_FourPara_Alternating_50pct` | `4/8` | `43.89%` | `7` | `0.00` | **`0.7188`** | `14.76%` / `5.24%` | `0.5276` → **`0.6541` (`+12.7 pp`)** | `0.1757` → **`0.4626` (`2.63×`)** | `14.50` → **`0.58` sents** |
| `R62_FivePara_Contig_62pct` | `5/8` | `57.60%` | `2` | `0.00` | **`0.7805`** | `16.19%` / `7.14%` | `0.6277` → **`0.6842`** | `0.3345` → **`0.6494` (`1.94×`)** | `14.35` → **`6.10` sents** |
| `R75_SixPara_Contig_75pct` | `6/8` | `70.69%` | `2` | `0.00` | **`0.8217`** | `26.19%` / `10.95%` | `0.5890` → **`0.6604`** | `0.4170` → **`0.6853` (`Prec 79.7%`)** | `14.50` → **`6.84` sents** |
| `R100_FullRewrite_100pct` | `8/8` | `100.00%` | `0` | `0.00` | **`0.8999`** | **`37.62%` / `25.71%`** | — | `0.6853–0.7973` | — |

---

## 3. Five Core Mechanistic Laws

1. **Frontier Zero-Buzzword Convergence (`Table 4`)**: Even without anti-buzzword prompting (`standard_scholarly`, `n = 105` base papers / `840` paragraphs), `Qwen4-35B-A3B` emits **`0.00` Tier-1 RLHF buzzwords per manuscript** across every discipline (`BioMed`, `CompAI`, `EarthHydro`, `EcoEnv`, `EconSoc`, `PhysEng`) and genre, leaving lexical watchlists at exact `0.5000` AUROC. Because `HoloCadence-1D` erases `100%` of open-class stems (`|Σ| = 48`), its accuracy is invariant between `standard_scholarly` (`0.7201` `25–50%` hybrid doc AUROC; `0.7126` sentence AUROC) and `stealth_nobuzz` (`0.7091` doc AUROC; `0.7278` sentence AUROC).
2. **Exact Split-Conformal Pre-LLM False-Positive Control (`Table 1` & `Table 4`)**: On unmodified pre-2021 human manuscripts (`R00`, `n = 210`), `HoloCadence-1D` yields **`2.86%` empirical FPR (`6/210`) at the nominal `5%` cutoff** and **`0.95%` (`2/210`) at the `1%` cutoff** (`0.00%` on `arXiv_Pre2020`, `0.00%` on `Review_Survey`, and `1.52%` on `Empirical_Research`).
3. **Paragraph-Scale Resolution Matching (`Table 2`)**: An average body paragraph spans `~5.3` sentences, so a `16`-sentence section window (`min_reliable`) spans three paragraphs and suffers `>= 67%` unedited human dilution on single-paragraph or dispersed edits. Aligning the sliding window to paragraph scale (`W = 6, stride = 2`, `--window-mode paragraph_adaptive`) boosts sentence `F1` by **`4.54×`** on single-paragraph splices (`0.0533 → 0.2420`) and **`4.34×`** on dispersed two-paragraph islands (`0.0800 → 0.3470`).
4. **Non-Cyclic Palindrome Mirror Reflection & Paragraph-Fused `1 - P(Human)` (`Table 5`)**: Projecting `4–7`-sentence paragraphs onto the `W = 48` Nyquist horizon via palindrome edge-mirror reflection (`[0, 1, ..., k-1, k-1, ..., 0]`, `|idx[t+1] - idx[t]| <= 1` everywhere) avoids cyclic wrap-around self-similarity artifacts while lifting dispersed-island within-document sentence ranking AUROC by **`+15.10 pp`** (`0.5342 → 0.6852`, paragraph AUROC `0.6988`) on `{2,6}` and **`+12.65 pp`** (`0.5276 → 0.6541`, paragraph AUROC `0.6955`) on `{2,4,6,8}`.
5. **Complementarity of Global `CUSUM` (`K = 1`) and Multi-Peak `Haar + Posterior-Gradient` Top-$K$ NMS (`K >= 2`, `Table 3`)**: Global multivariate `CUSUM` excels on `K = 1` half-manuscript splits (`6.62`-sentence `MAE` on `50%` prefix), whereas greedy Top-$K$ Non-Maximum Suppression ($\Delta k \ge 4$ sentences) over joint normalized TCN `Haar` wavelet flux and paragraph-fused posterior gradients (`switch_points["multi_peak_nms"]`) cuts `K >= 2` multi-boundary `MAE` by **`60%–96%`** (`14.34 → 2.36` sentences on `K = 4` dispersed islands, `91.55%` within `±6` sentences; `14.50 → 0.58` sentences on `K = 7` alternating paragraphs, `90.61%` within `±2` sentences).
