# HoloCadence-1D · Paper AI Detector v2.2.0 / 科研论文词盲一维结构 AI 检测与多峰小波段落定位工具（原生支持中英文与双语混排）

<p align="center">
  <img src="assets/cover_banner_v2.png" alt="HoloCadence-1D · Paper AI Detector v2.2.0 — 126-Year Stylistic Velocity Jump (dψ1/dt) & Symbolic-Spectral Wavelet Architecture" width="100%">
</p>

<p align="center">
  <em><strong>Repository Cover (<a href="assets/cover_banner_v2.pdf">Vector PDF</a>):</strong> (Left) 126-year first-order stylistic derivative <code>dψ₁/dt</code> across <code>1,065,777</code> papers (<code>1900–2026</code>, <code>29,444</code> journal × genre × modality fixed-effect cells) revealing 122 years of <code>±2σ</code> pre-LLM stationarity shattered by the <code>+0.050 SD/yr</code> (<code>z = 6.3, p = 3e−10</code>) post-2023 velocity jump; (Right) <code>HoloCadence-1D</code> content-lexicon-blind symbolic-spectral &amp; multi-peak Haar wavelet hybrid localizer (<a href="assets/cover_architecture.pdf">Architecture Vector PDF</a> · <a href="assets/cover_architecture.png">High-Res PNG</a>).</em>
</p>

[![Release](https://img.shields.io/badge/Release-v2.2.0-005C47)](https://github.com/chengqing198-lang/paper-ai-detector/releases)
[![Preprint Concept DOI](https://img.shields.io/badge/Preprint_DOI-10.5281%2Fzenodo.24832556-0B5394)](https://doi.org/10.5281/zenodo.24832556)
[![Replication Concept DOI](https://img.shields.io/badge/Replication_DOI-10.5281%2Fzenodo.24833680-FD550A)](https://doi.org/10.5281/zenodo.24833680)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)

---

## What's New in v2.2.0 / v2.2.0 原生中文与中英双语升级

- **Native Chinese & Bilingual (`zh` / `zh-en` / `en`) `|Σ|_ZH = 48` Content-Lexicon-Blind Front-End (`paper_ai_detector/cjk_tokenizer.py`)**:
  - **Bit-Exact English Invariance (`0.0` drift)**: Pure-English manuscripts (`language="en"`) execute the exact unmodified `v2.1.0` pipeline (`17/17` SHA-256 frozen weights & calibration tables untouched).
  - **100% Content-Lexicon-Blind Chinese Projection**: Automatically detects Chinese (`"zh"`) and bilingual (`"zh-en"`) manuscripts, splits on `。！？` + guarded ASCII `.!?`, strips Chinese C1–C3 back-matter boilerplate (`致谢 / 参考文献 / 数据可用性声明 / 生成式人工智能使用声明`) and Chinese Harvard citations `（王等，2021）`, and projects Mandarin closed-class particles, numeral-classifiers, derived nominalizations (`-化/-性`), adverbials (`-地`, disambiguated from `地` *dì* land/plot nouns), passive complements (`被/受/由/得以`), and post-comma resultative tail adjuncts (`，从而/进而/以此/借此`) onto `|Σ| = 48` while erasing **100% of open-class Chinese domain nouns/verbs** (`0.0` score drift under equal-length domain-term substitution).
  - **Native Chinese Entity-Bigram `DAG` Closure & Bilingual 3-Tier Lexical Add-on**: Computes Chinese paragraph-final entity `DAG` sink grounding via non-stopcharacter 2-hanzi bigrams and extends `--lexical-addon` / `--custom-lexicon` with Mandarin Tier-1 RLHF clichés, Tier-2 formulaic academic transitions, and boundary-safe CJK custom wordlists.

## Core Capabilities from v2.1.0 / v2.1.0 多峰段落定位底座

**English** — `paper-ai-detector v2.1.0` upgrades our pure-CPU **`HoloCadence-1D`** diagnostic suite (`~0.12 s/paper` on CPU, `2.2 MB` SHA-256 verified weights & tables, **zero `scikit-learn` or `pickle` runtime dependencies**) with paragraph-granularity multi-peak hybrid localization validated on a **`2,520`-manuscript (`1,680`-paragraph, `75`-journal, `6`-discipline × `5`-genre) frontier `Qwen4-35B-A3B` 12-topology paragraph-splicing benchmark**:

1. **Non-Cyclic Palindrome Mirror-Reflected Paragraph Encoding (`pad_mode="reflect"`)**:
   - Eliminates cyclic wrap-around boundary jumps (`|idx[t+1] − idx[t]| ≤ 1` everywhere with uniform per-sentence weight) when projecting `4–7`-sentence academic paragraphs onto the `W = 48` Nyquist spectral-wavelet horizon, while preserving exact conformal specificity on unmodified pre-LLM full texts (**`2.86%` empirical FPR at the `5%` cutoff; `0.95%` at the `1%` cutoff; `0.00%` on pre-2020 arXiv & Reviews**).
2. **Paragraph-Adaptive Multi-Resolution Localization (`--window-mode paragraph_adaptive`, `W = 6 / stride = 2`) & Paragraph-Fused Non-Human Profile (`para_fused_nonhuman_prob`)**:
   - Matching localization resolution to natural paragraph length (`~5.3` sentences) boosts sentence-level `F1` by **`2.24×` to `4.54×`** over coarse `16`-sentence section windows (`0.0533 → 0.2420` on single-paragraph `12.5%` splices; `0.0800 → 0.3470` on dispersed 2-paragraph islands; `0.6853` with `79.73%` precision on `75%` rewrites) and lifts dispersed-island within-document sentence AUROC by **`+12.65` to `+15.10 pp`** (`0.5342 → 0.6852`), while keeping document-level `routed_ai_prob` **`100%` invariant** to the chosen localization zoom preset.
   - Exposes per-sentence `para_fused_nonhuman_prob` and per-paragraph `paragraphs` / `paragraph_scores` arrays across CLI JSON, Web API, and Stdio MCP tools.
3. **Multi-Peak `Haar + Posterior-Gradient` Top-$K$ Non-Maximum Suppression (`switch_points["multi_peak_nms"]` / MCP `switch_points_multi`, $\Delta k \ge 4$ sentences)**:
   - Jointly normalizes TCN multi-scale Haar wavelet changepoint flux and paragraph-fused posterior first differences to detect multiple `Human ↔ LLM` transitions in dispersed or sandwich-edited manuscripts, slashing multi-boundary (`K ≥ 2`) localization error by **`60%–96%`** (`14.34 → 2.36` sentences `MAE` on dispersed 2-paragraph islands, `91.6%` within `±6` sentences; `14.50 → 0.58` sentences `MAE` on alternating paragraphs, `90.6%` within `±2` sentences).
4. **`100%` Open-Class Content-Lexicon Blind Core + Optional Mountable 3-Tier Lexical Add-on (`--lexical-addon` / `--custom-lexicon`)**:
   - Frontier `Qwen4-35B-A3B` emits **`0.00` Tier-1 RLHF buzzwords per manuscript even without stealth prompting**, rendering surface lexical watchlists completely blind (`0.5000` AUROC), whereas `HoloCadence-1D` maintains identical accuracy across `standard_scholarly` (`0.7126` sentence AUROC) and `stealth_nobuzz` (`0.7278` sentence AUROC) regimes. When explicitly mounted, `--lexical-addon` audits Tier-1 RLHF words, Tier-2 EAP templates, and Tier-3 custom `.txt`/`.json` wordlists inside a **2×2 Structure × Lexicon Diagnostic Quadrant**.

**中文说明** — `paper-ai-detector v2.1.0` 在纯 CPU 离线词盲一维流形检测引擎 **`HoloCadence-1D`** 基础上，正式合入基于 **`2,520` 篇（`210` 篇 2005–2020 真实全文 × `12` 种改写比例与拓扑结构、`75` 本期刊、`6` 大学科 × `5` 大体裁）`Qwen4-35B-A3B` 事实锚定段落级混写基准**验证的三项核心定位升级：
1. **非周期镜像反射短窗口编码（`pad_mode="reflect"`）**：消除 `4–7` 句自然学术段落在 `W = 48` 频谱-小波视界上的首尾环绕伪跳变，在未改写 2020 年前人类全文上保持 **`2.86%`（5% 共形档）/ `0.95%`（1% 共形档）** 严格低假阳性（arXiv 与综述类 **`0.00%`**）。
2. **段落自适应多分辨率定位预设（`--window-mode paragraph_adaptive`，`6` 句窗 / 步长 `2`）与段落融合非人类概率曲线（`para_fused_nonhuman_prob`）**：将定位分辨率与学术正文自然段落尺度对齐，在单段（`12.5%`）与离散双段（`25%`）混写上将句级 `F1` 提升 **`4.34×–4.54×`**，将离散岛屿句级排序 AUROC 提升 **`+12.65` 至 `+15.10 pp`**，且全文级风险裁决对局部窗口预设保持 **`100%` 严格不变性**。
3. **多峰 `Haar 小波通量 + 后验一阶差分` Top-$K$ 非极大值抑制边界定位（`multi_peak_nms` / MCP `switch_points_multi`，最小间距 `4` 句）**：在多边界（`K ≥ 2`）夹心与离散段落拼接稿上将切换边界平均绝对误差（`MAE`）降低 **`60%–96%`**（离散双段 `MAE` 从 `14.34` 句降至 **`2.36` 句**，奇偶交替段降至 **`0.58` 句**）。
4. **前沿模型零高频词盲区验证 + 可选挂载三层词袋插件（`--lexical-addon`）**：实测表明 `Qwen4-35B-A3B` 即使在未加任何规避提示的常规学术润色下，全文 Tier-1 RLHF 高频词命中率亦已降至 **`0.00` 次/篇**（传统词表 `AUROC = 0.5000` 完全失明），而词盲 `HoloCadence-1D` 在常规润色与隐身润色下表现完全一致；按需挂载 `--lexical-addon` 或 `--custom-lexicon` 可同步输出 **2×2「一维结构 × 表层词袋」四象限诊断**。

---

## Architecture & Multi-Cohort Empirical Validation / 模型架构与多队列实证性能

<p align="center">
  <img src="assets/cover_architecture.png" alt="HoloCadence-1D Symbolic-Spectral & Multi-Peak Haar Wavelet Architecture Diagram" width="92%">
</p>

<p align="center">
  <img src="assets/benchmark_century_1m.png" alt="1,065,777-Paper Century Cadence Manifold (1900–2026), Quasi-Causal ITS Velocity Breaks, and Precision Scaling" width="92%">
</p>

<p align="center">
  <em>Full standalone vector plates: <a href="assets/cover_architecture.pdf"><code>cover_architecture.pdf</code></a> (<code>HoloCadence-1D</code> Architecture) &amp; <a href="assets/benchmark_century_1m.pdf"><code>benchmark_century_1m.pdf</code></a> (126-Year First-Order Stylistic Derivative <code>dψ₁/dt</code> across <code>1,065,777</code> Papers).</em>
</p>

| Benchmark Cohort & Evaluation Regime | Sample Size | Surface Lexical / Heuristic Baseline | **`HoloCadence-1D` (100% Content-Lexicon Blind)** |
|---|---:|---:|---:|
| **Pre-2021 Compiled 2-Column arXiv PDF Specificity (5% / 1% cutoff)** | `144` PDFs | Commercial 20% / 30% gates: `28.4% / 11.9%` humanities FPR | **`2.08% / 0.69%` FPR** |
| **Pre-LLM (`≤ 2022`) Full-Text JATS Specificity (1% cutoff)** | `9,211` papers | — | **`0.85%` FPR** (`0.50%` Empirical, `0.58%` Review) |
| **Pre-2023 University Doctoral & Master's Thesis Body Specificity** | `160` theses (`1908–2026`) | Commercial 20% gate: `28.4%` FPR | **`0.00%` pre-2023 body FPR** vs **`12.24%`** (`2023–2026`) |
| **Strict Zero-Buzzword (`hits = 0`) 5-Family Stealth LLM Arena** | `7,383` docs (5-fold OOF) | Tier-1 RLHF Watchlist: `0.5000` AUROC (`0.0%` recall) | **`0.9697` AUROC / `0.9875` PR-AUC** |
| **Section-Level (`25%` + `50%`) Zero-Buzzword Full-Text Hybrids** | `800` vs `9,211` (5-fold OOF) | Tier-1 RLHF Watchlist: `0.5000` AUROC | **`0.8509` AUROC / `56.00%` Recall@5%FPR** |
| **Frontier `Qwen4-35B-A3B` Fact-Anchored 12-Topology Full-Text Benchmark** | `2,520` full texts (`1,680` paras) | `0.00` Tier-1 buzzwords/paper (`0.5000` AUROC) | **`2.86% / 0.95%` Pre-LLM FPR** · **`0.8999` Full-Polish AUROC** |
| **`Qwen4` Dispersed / Single-Paragraph Localization (`W=6` vs `W=16`)** | `210 × 10` hybrid texts | Coarse `W=16` Sentence `F1`: `0.053–0.080` (`1–2` paras) | **`4.34×–4.54×` `F1` jump (`0.242–0.347`; `0.685` @ 75%)** |
| **`Qwen4` Multi-Boundary (`K ≥ 2`) Top-$K$ Haar + Grad NMS Switch Error** | `210 × 8` multi-switch texts | Single-point `Top-1` Haar `MAE`: `11.72–14.50` sents | **`0.58` sents (`K=7`), `2.36` sents (`K=4`), `4.64–5.06` (`K=2`)** |
| **Cross-Topic Syntactic Author-Group Verification (`z_author`, `W_reg ⊥ W_auth`)** | `36` pre-LLM lab profiles | Nyquist gate disabled below `24` sentences (`0.6029` @ `W=8`) | **`0.8450` AUROC @ `W=24` → `0.9080` AUROC @ `W=50`** |

---

## Installation / 安装

Requires Python `3.10+` (CPU-only PyTorch; **no `scikit-learn` or GPU required**):

```bash
git clone https://github.com/chengqing198-lang/paper-ai-detector.git
cd paper-ai-detector
pip install -r requirements.txt
# Optional: editable install for console commands `paper-ai-detector` & `paper-ai-detector-mcp`
pip install -e .
```

> All `17` frozen weights, JSON tree evaluators, and conformal calibration tables (`2.2 MB`) live under `artifacts/` and pass SHA-256 verification (`ARTIFACTS_SHA256.json`) at startup.

---

## 1. Local Web UI / 本地网页版

Launch the offline local dashboard (`127.0.0.1:8765`, zero external requests, in-memory upload handling):

```bash
# Windows: double-click launch_web.bat, or run:
python -B -m paper_ai_detector serve --host 127.0.0.1 --port 8765

# macOS / Linux:
./launch_web.sh
```

Open **http://127.0.0.1:8765/** to upload `.pdf`, `.docx`, `.xml`, `.tex`, `.md`, or `.txt` files (or paste text), choose **Genre** (`Auto-Detect` or any of the 5 canonical genres), **Discipline**, **Localization Window** (`paragraph_adaptive` `6/2` for fine paragraph/multi-peak localization, `min_reliable` `16/4` default, or `section` `24/6`), and optionally toggle **Mount Lexical Bag-of-Words Add-on**.

---

## 2. Command-Line Interface & Paragraph-Adaptive Multi-Peak Localization / 命令行用法

```bash
# 1. Default whole-paper conformal scan (HoloCadence-1D, 100% content-lexicon blind, auto-detected genre)
python -B -m paper_ai_detector scan path/to/paper.pdf --json-out out/scan.json --html-out out/report.html

# 2. Paragraph-adaptive multi-peak localization (W=6, stride=2 mirror-reflected windows + Top-K Haar/Posterior NMS)
python -B -m paper_ai_detector scan path/to/hybrid_draft.docx --window-mode paragraph_adaptive --html-out out/para_loc.html

# 3. Mount the optional Lexical Bag-of-Words Add-on (Tier-1 RLHF buzzwords + Tier-2 EAP templates + 2x2 quadrant)
python -B -m paper_ai_detector scan path/to/paper.pdf --lexical-addon --html-out out/report_with_lexicon.html

# 4. Mount a custom user word/phrase bag (.txt one phrase per line, or .json list/object)
python -B -m paper_ai_detector scan path/to/draft.docx --custom-lexicon path/to/my_watchlist.txt --json-out out/custom_lex.json

# 5. Recursive batch folder scan with CSV/JSON summary and per-paper offline HTML reports
python -B -m paper_ai_detector batch path/to/manuscripts_dir --out-dir out/batch --window-mode paragraph_adaptive --lexical-addon --html
```

*(Note on CLI backward compatibility: `--engine v30` is the default `HoloCadence-1D` engine; legacy `--engine v23` and `--engine v22` flags remain preserved solely for bit-exact archival script reproduction.)*

---

## 3. Agent MCP Tool Integration / 智能体 MCP 工具服务端

`paper_ai_detector/mcp_server.py` provides a zero-dependency newline-delimited **JSON-RPC 2.0 Stdio MCP Server** (`serverInfo.version = "2.1.0"`, cold handshake `< 80 ms`). Configure your MCP client (see [mcp_config.example.json](mcp_config.example.json)):

```json
{
  "mcpServers": {
    "paper_ai_detector": {
      "command": "python",
      "args": [
        "-B",
        "-u",
        "/absolute/path/to/paper-ai-detector/paper_ai_detector/mcp_server.py"
      ],
      "env": {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

All 4 MCP tools (`scan_paper_ai_risk`, `localize_high_ai_segments`, `compare_revision_ai_risk`, `batch_scan_papers`) accept `window_mode` (`"min_reliable"` default, `"paragraph_adaptive"`, `"floor"`, `"fine"`, `"section"`), `genre` (`"auto"` default), `lexical_addon` (`false` default), and `custom_lexicon_path`, returning `generation_scores`, `hybrid_splice_alert`, `paragraph_scores`, multi-boundary `switch_points_multi` (alongside single-boundary `switch_points_summary`), native 15-channel `integrated_gradients_top5`, and `lexical_addon`.

---

## 4. Bundled Public Benchmark: `HoloCadence-Qwen4-SegLoc-2520` (`N = 2,520` Full Texts) / 内置公开分段定位基准语料库

`paper-ai-detector v2.1.0` bundles the complete, provenance-verified **`HoloCadence-Qwen4-SegLoc-2520`** public benchmark directly under [`benchmarks/holocadence_qwen4_segloc_2520/`](benchmarks/holocadence_qwen4_segloc_2520/README.md) (`~9.1 MB`, zero Git-LFS required):
- **`210` paired pre-LLM (`2005–2020`) base manuscripts + `1,680` deterministic `Qwen/Qwen4-35B-A3B` fact-anchored paragraph rewrites** across `75` journals, `6` macro-disciplines × `5` genres, and `50/50` `standard_scholarly` vs. `stealth_nobuzz` prompts (`data/holocadence_qwen4_210_paired_manuscripts.jsonl`);
- **`2,520` ready-to-evaluate spliced full-text manuscripts** spanning `12` rewrite-ratio (`0%` to `100%`) and spatial topology (`contiguous`, `prefix/suffix`, `interior sandwich`, `dispersed islands`, `odd-even alternating`) regimes with exact paragraph & sentence ground-truth labels (`data/holocadence_qwen4_2520_assembled_regimes.jsonl.gz`);
- **One-command standalone reproduction script & mechanistic report**: [`evaluate_holocadence_segment_localization.py`](benchmarks/holocadence_qwen4_segloc_2520/evaluate_holocadence_segment_localization.py) and [`results/BENCHMARK_INTERPRETATION_REPORT.md`](benchmarks/holocadence_qwen4_segloc_2520/results/BENCHMARK_INTERPRETATION_REPORT.md).

---

## Responsible Use & Scope / 使用边界与负责任声明

- Validated for **English, Chinese (`zh`), and Bilingual (`zh-en`)** scientific prose (`≥ 4` narrative sentences for risk triage; `≥ 24` narrative sentences required for `z_author` syntactic fingerprinting). PDF files require a selectable text layer.
- Structural cadence probabilities and wavelet splice alerts serve as **quantitative editorial triage signals**, never as standalone proof of authorship misconduct. Always combine automated diagnostics with transparent editorial review.

---

## Citation & License / 引用与开源协议

```bibtex
@misc{wang2026holocadence,
  author       = {Wang, Chenchen and Liu, Hengyuan},
  title        = {One hundred twenty-six years of scientific prose reveal a post-2022 LLM structural phase transition beneath lexical evasion and institutional screening},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {2.2.0},
  doi          = {10.5281/zenodo.24832556},
  url          = {https://doi.org/10.5281/zenodo.24832556}
}
```

Released under the [MIT License](LICENSE). Companion replication archive: https://doi.org/10.5281/zenodo.24833680 (`https://github.com/chengqing198-lang/scientific-prose-rhythm-replication`).
