# HoloCadence-1D · Paper AI Detector v2.3.1 / 科研论文词盲一维结构 AI 检测与多峰小波段落定位工具（原生支持中英文与双语混排）

<p align="center">
  <img src="assets/cover_banner_v2.png" alt="HoloCadence-1D · Paper AI Detector v2.3.1 — 126-Year Stylistic Velocity Jump (dψ1/dt) & Symbolic-Spectral Wavelet Architecture" width="100%">
</p>

<p align="center">
  <em><strong>Repository Cover (<a href="assets/cover_banner_v2.pdf">Vector PDF</a>):</strong> (Left) 126-year first-order stylistic derivative <code>dψ₁/dt</code> across <code>1,065,777</code> papers (<code>1900–2026</code>, <code>29,444</code> journal × genre × modality fixed-effect cells) revealing 122 years of <code>±2σ</code> pre-LLM stationarity shattered by the <code>+0.050 SD/yr</code> (<code>z = 6.3, p = 3e−10</code>) post-2023 velocity jump; (Right) <code>HoloCadence-1D</code> content-lexicon-blind symbolic-spectral &amp; multi-peak Haar wavelet hybrid localizer (<a href="assets/cover_architecture.pdf">Architecture Vector PDF</a> · <a href="assets/cover_architecture.png">High-Res PNG</a>).</em>
</p>

[![Release](https://img.shields.io/badge/Release-v2.3.1-005C47)](https://github.com/chengqing198-lang/paper-ai-detector/releases)
[![Preprint version DOI](https://img.shields.io/badge/Preprint_DOI-10.5281%2Fzenodo.25081672-0B5394)](https://doi.org/10.5281/zenodo.25081672)
[![Replication Concept DOI](https://img.shields.io/badge/Replication_DOI-10.5281%2Fzenodo.24833680-FD550A)](https://doi.org/10.5281/zenodo.24833680)
[![License: MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)

---

**Default · HoloCadence-1D** runs offline on CPU for English (`en`), Chinese (`zh`) and mixed manuscripts (`zh-en`). It screens whole papers using structural cadence and supports paragraph review with `--window-mode paragraph_adaptive`. The content-lexicon-blind core retains structural cues such as length and suffix class. Swaps that preserve the encoding leave the score unchanged. All 17 v2.2.0 artifacts retain their original SHA-256 hashes.

**默认引擎 HoloCadence-1D** 在本地 CPU 上处理英文、中文及中英混排论文。整篇初筛使用词盲结构节律，段落复核可启用 `--window-mode paragraph_adaptive`。词盲编码保留长度和后缀类别等结构信息，编码不变的替换不会改变得分。v2.2.0 的 17 个模型与配套文件逐字节保留。

```bash
python -m paper_ai_detector scan examples/sample_parity.txt --window-mode paragraph_adaptive
```

## Frozen TIFS benchmark in v2.3.1 / 匿名特征矩阵

The [benchmark directory](benchmarks/ap_ds_hsmm_tifs_7120/README.md) pairs 7,120 anonymized document records with numerical span scores. The source archive includes the decoder, frozen weights and historical prediction masks. From the repository root, run the following on CPU with Python 3.10+ and NumPy.

```sh
python -B -m paper_ai_detector.reproduce_tifs_benchmark --parity-only
python -B -m paper_ai_detector.reproduce_tifs_benchmark --out tifs_results
python -B -m unittest discover -s tests -v
```

The parity test compares both thresholds on 5,320 test documents (10,640 masks). The full replay calculates Table II from historical scores and masks for R1–R8 and newly decoded R9 and R10 predictions. It also runs the matched comparisons, sham splices, signed and fixed-cut diagnostics, and paired bootstraps. The full 20-test suite needs the application's dependencies. The optional raw-text adapter remains experimental.

An earlier gated run used all 400 human calibration records and the same tests. Gate removal and alternative splits were examined before final selection. Only the final selection program excluded the 240 reserved human calibration documents. The benchmark cannot establish prospective validity on a new review population.

本版提供 7,120 篇文档的匿名标签、切分标记和冻结特征。仅凭这些矩阵即可在本地 CPU 回放双流模型。早期实验使用过全部 400 篇人类校准文档和相同测试集。最后的选择程序排除了其中 240 篇，该隔离不能证明整个研究过程独立。

## AP-DS-HSMM / AP-DS-LTT

**Gate-Free Hybrid Dual-Stream Adaptive-Profile Semi-Markov Authorship-Transition Localizer**  
**无门控双流自适应剖面半马尔可夫作者身份转换定位器**

Use this opt-in localizer to ask where a document changes style. Supply ordered spans such as paragraphs. Both modes find the same candidate path and compute the same document statistic `T`. Choose `conformal` for the primary benchmark setting or `ltt` for a higher alarm threshold. A detected transition is a place to review, never proof of a change in authorship.

按原文顺序输入段落等文本片段，即可定位可能的写作风格转折。两种模式共享候选路径和文档统计量 `T`。主基准使用 `conformal`，如需减少误报可选阈值更高的 `ltt`。转折点仅供人工复核，不能据此判定作者身份。

[![Two streams, adaptive profile decoding and human-null calibration / 双流特征、剖面解码与纯人类文本校准](assets/ap_ds_hsmm_architecture.png)](assets/ap_ds_hsmm_architecture.pdf)

### Reproduce a decision / 复现实例

From the repository root, Python 3.10+ and NumPy suffice for feature decoding. The [JSON weights](artifacts/ap_ds_hsmm_v2_1_clean.json) include all 135 numerical trees. Inference uses neither scikit-learn nor pickle.  
在仓库根目录运行以下命令。特征矩阵解码仅依赖 Python 3.10+ 和 NumPy，全部 135 棵树均以 JSON 保存。

```bash
python -m paper_ai_detector.ap_ds_hsmm --input examples/sample_ap_ds_hsmm_raid4682.json --calibration conformal --json-out raid.json
python -m paper_ai_detector scan examples/sample_ap_ds_hsmm_human_null.json --hybrid-hsmm --calibration ltt
```

```python
from paper_ai_detector import APDSHSMMDecoder
from paper_ai_detector.ap_ds_hsmm import decode_dualstream_document, decode_dualstream_features

result = decode_dualstream_document("examples/sample_ap_ds_hsmm_raid4682.json")
assert result["transitions"] == [3, 7, 9]
# For repeated calls, use APDSHSMMDecoder().decode(matrix, "ltt")
# or decode_dualstream_features(matrix, calibration="conformal").
```

* [RAID #4682](examples/sample_ap_ds_hsmm_raid4682.json) has ten spans under a misspelling attack. `T = 12.3421` yields `[0,0,0,1,1,1,1,0,0,1]`. Review spans 4–7 and 10. Each transition counts spans **before** the cut.
* [Human control #1800](examples/sample_ap_ds_hsmm_human_null.json) scores `0.2295`. The decoder retains its best alternative in `path`. Only `T > q` activates the reported `mask`. Otherwise the mask is all zeros and `transitions` is empty.

RAID #4682 含拼写扰动，共十段。边界 `[3, 7, 9]` 表示在第 3、7、9 段之后发生切换，应复核第 4–7 段及第 10 段。纯人类对照 #1800 未超过阈值，输出九个零。即使未报警，`path` 仍保留最优备择路径，实际报告以 `mask` 为准。

### What the decoder sees / 解码器的输入

Provide a finite numeric `[m, 11]` matrix, either directly or as `{"span_features": [...]}`. One row represents one span. The implementation accepts 1–256 rows to bound the memory used by the multi-start search. No generator, attack, language, domain, label, gate or RoBERTa score enters the decoder. The LM stream uses token probabilities, so the lexicon-blind property belongs to the default HoloCadence engine.

输入为按原文顺序排列的有限数值矩阵，每行一个片段。为控制多起点搜索的内存占用，每次支持 1–256 段。解码不读取生成器、攻击类型、语种、领域、标签、门控值或 RoBERTa 分数。语言模型流使用词元概率，默认引擎的词盲特性仅适用于 HoloCadence。

| Column / 列 | Feature / 特征 |
|---|---|
| 1 | Frozen syntax emission (`emissions[:, 0]`, 48-symbol stream) / 冻结句法流得分 |
| 2 | Token-variance-normalized log probability curvature / 词元方差归一化的对数概率曲率 |
| 3 | Observer NLL divided by observer–performer cross-entropy / 负对数似然与双模型交叉熵之比 |
| 4 | NLL divided by mean log rank / 负对数似然与平均对数排名之比 |
| 5 | Mean negative log likelihood (NLL) / 平均负对数似然 |
| 6 | Number of scored next tokens / 参与评分的下一词元数 |
| 7–11 | Log-transformed Mexican-hat wavelet energies of centered log probabilities at scales 1, 2, 4, 8, 16 / 五个尺度的中心化对数概率小波能量，经 log1p 变换 |

**Adaptive profile.** Training used 1,200 documents. Human spans anchor length-conditioned ridge estimates of location, scale and noise. Three block logits inform edge contrasts. A full logistic model and boosted trees contribute 65% and 35% of the fused logit. The decoder estimates two empirical-Bayes centers with an isotonic constraint and profiles a shared variance. Its Studentized log-RSS objective penalizes switches, singletons and a wholly positive path. It enumerates every path through 11 spans. Longer documents use multi-start coordinate Viterbi, an approximate search.

**自适应剖面。** 模型在 1,200 篇训练文档上拟合，以人写片段估计长度相关的位置、尺度和噪声。三个分组逻辑回归模型辅助估计边界强度。全特征逻辑回归与提升树按 65% 和 35% 混合。解码器在保序约束下估计两个经验贝叶斯中心，并对共享方差做剖面估计。学生化对数残差平方和目标函数对切换、单段状态和全文阳性路径施加惩罚。最多 11 段时穷举全部路径，较长文档用多起点坐标维特比近似搜索。

### Calibration and transfer / 校准与跨域表现

The locked configuration used **240 reserved human calibration documents** for final calibration. Under exchangeability with those controls, split conformal uses rank 229 (`q = 5.059104129560827`) with a marginal bound of **12/241 = 4.9793%**. Learn-Then-Test uses rank 234 (`q = 5.465175442182857`) with a **4.8744%** one-sided 95% upper limit under its sampling assumptions. These statements concern document alarms on the calibration population. Shifts in domain, granularity or feature extraction can change the false-positive rate (FPR).

锁定参数后，用 240 篇未进入最终选择程序的保留人类文档校准。在可交换条件下，分割保形校准取第 229 个顺序统计量，边际误报率上界为 4.9793%。先学习后检验（LTT）取第 234 位，在相应抽样假设下，误报率的单侧 95% 置信上限为 4.8744%。这些界限针对校准总体的文档级报警，跨域、改变分段粒度或替换特征提取器后需重新验证。

**7,120 documents** across RAID, MAGE and SeqXGPT-Bench comprise 1,200 training, 360 tuning, 240 calibration and **5,320 test** documents. Rows report results on previously examined test partitions. Means weight the six sets equally. H = AP-DS-HSMM, L = AP-DS-LTT, R = fine-tuned RoBERTa-DP. Both AP modes share the AUROC.  
共 7,120 篇，其中训练 1,200 篇、调参 360 篇、校准 240 篇、测试 5,320 篇。下表仅统计测试集，各组等权平均。精确边界 F1 要求切换位置完全一致，两种 AP 模式的文档 AUROC 相同。

| Test / 测试集 | n | Exact F1 H / L | AUROC | Human FPR H / L / R | Root95 L |
|---|---:|---:|---:|---:|---:|
| RAID in-domain / 域内 | 900 | 0.6708 / 0.6603 | 0.9532 | 3.89% / 3.89% / 3.61% | 5.97% |
| RAID unseen domains / 新领域 | 810 | 0.4436 / 0.4172 | 0.7869 | 4.72% / 3.06% / 14.17% | 4.72% |
| RAID held-out GPT-4 & Cohere Chat / 未见生成器 | 810 | 0.4332 / 0.4004 | 0.8643 | 2.78% / 1.94% / 3.61% | 3.17% |
| RAID adversarial evasion / 对抗规避 | 900 | 0.5030 / 0.4646 | 0.8979 | 3.33% / 1.94% / 2.78% | 3.17% |
| MAGE wild / 开放域 | 1,000 | 0.2124 / 0.1882 | 0.6823 | 6.25% / 4.75% / 25.00% | 6.50% |
| SeqXGPT-Bench native / 原生句级 | 900 | 0.1454 / 0.1363 | 0.6698 | 10.67% / 7.67% / 13.33% | 10.33% |
| **Mean / 均值** | **5,320 total** | **0.4014 / 0.3778** | **0.8091** | **5.27% / 3.88% / 10.42%** | — |

**Where caution matters.** Root95 is the 95th percentile of human FPR after resampling groups connected by shared source roots. Only **3/6** sets meet `Root95 ≤ 5%` for LTT, and **1/6** for H. Sentence-level localization on SeqXGPT-Bench is particularly difficult. RoBERTa-DP scores higher on span classification (mixed-span F1 **0.5842** vs H **0.4923**), at a higher mean human FPR. On MAGE, LTT flags 19 of 400 human documents, H flags 25 and RoBERTa-DP flags 100.

**适用边界。** Root95 按共享来源聚类重采样，取纯人类文档误报率的第 95 百分位。LTT 仅有 3/6 个测试集达到 5% 以内，H 仅有 1/6 个。SeqXGPT-Bench 原生句级切分尤其困难。RoBERTa-DP 的混合文档片段 F1 较高（0.5842，相比 H 的 0.4923），平均误报率也更高。在 MAGE 的 400 篇纯人类文档中，LTT、H 和 RoBERTa-DP 分别误报 19、25 和 100 篇。

### MCP and experimental raw text / MCP 与实验性原文输入

Call `localize_hybrid_ap_ds_hsmm` with exactly one of `span_features`, `file_path` (local JSON), `spans` or `text` (one span per nonempty line), plus optional `calibration`. For raw spans, install `pip install -e ".[qwen]"` and cache both **Qwen/Qwen2.5-1.5B** and **Qwen/Qwen2.5-1.5B-Instruct** locally. The CPU adapter loads both models in float32, truncates each span to 160 tokens and never downloads weights. Each span needs at least two tokens.

**Experimental only.** The training records contain no raw spans or encoded syntax sequences for refitting HoloCadenceSynNet. Raw input uses the bundled HoloCadence-1D log odds as a proxy for column 1. The published results and calibration bounds apply to frozen features only. Python callers with aligned original emissions can pass `syntax_scores=` to `extract_dualstream_span_features` (alias `extract_dualstream_features_qwen`).

MCP 工具接受上述四种输入之一，`text` 每个非空行算一段。原文模式需预先在本地缓存两个 Qwen 模型，CPU 以单精度同时加载，每段至少两个词元，最多截取 160 个。训练记录未保存原文及句法序列，无法重训 HoloCadenceSynNet。原文模式以现有 HoloCadence-1D 的对数几率代替第一列，**仅供实验，不能沿用表中性能或校准界限**。若已有原始句法得分，可按片段顺序传入 `syntax_scores`。

---

## HoloCadence-1D · Chinese and bilingual support / 中文与中英混排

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

`paper_ai_detector/mcp_server.py` provides a zero-dependency newline-delimited **JSON-RPC 2.0 Stdio MCP Server** (`serverInfo.version = "2.3.1"`, cold handshake `< 80 ms`). Configure your MCP client (see [mcp_config.example.json](mcp_config.example.json)):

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

The four manuscript tools (`scan_paper_ai_risk`, `localize_high_ai_segments`, `compare_revision_ai_risk`, `batch_scan_papers`) accept `window_mode` (`"min_reliable"` default, `"paragraph_adaptive"`, `"floor"`, `"fine"`, `"section"`), `genre` (`"auto"` default), `lexical_addon` (`false` default), and `custom_lexicon_path`, returning `generation_scores`, `hybrid_splice_alert`, `paragraph_scores`, multi-boundary `switch_points_multi` (alongside single-boundary `switch_points_summary`), native 15-channel `integrated_gradients_top5`, and `lexical_addon`.

---

## 4. Earlier paragraph benchmark / 早期段落基准

The lightweight distribution retains the SegLoc-2520 evaluator and results but omits the third-party full text. From the [SegLoc directory](benchmarks/holocadence_qwen4_segloc_2520/README.md), point `--data-dir` at the four authorized historical files from the v2.3.0 / Zenodo archive. The default is `./data` beside the evaluator. Missing files or SHA-256 mismatches produce a JSON diagnostic and exit 2. The independent TIFS replay needs none of these files.

```sh
python -B evaluate_holocadence_segment_localization.py --data-dir /path/to/historical/data --check-manifest
python -B evaluate_holocadence_segment_localization.py --data-dir /path/to/historical/data --workers 8 --out-subdir replay
```

## Responsible Use & Scope / 使用边界与负责任声明

- The default HoloCadence-1D engine supports **English, Chinese (`zh`), and Bilingual (`zh-en`)** scientific prose (`≥ 4` narrative sentences for risk triage; `≥ 24` narrative sentences required for `z_author` syntactic fingerprinting). PDF files require a selectable text layer.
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
  doi          = {10.5281/zenodo.25081672},
  url          = {https://doi.org/10.5281/zenodo.25081672}
}
```

Released under the [MIT License](LICENSE). Companion replication archive: https://doi.org/10.5281/zenodo.24833680 (`https://github.com/chengqing198-lang/scientific-prose-rhythm-replication`).
