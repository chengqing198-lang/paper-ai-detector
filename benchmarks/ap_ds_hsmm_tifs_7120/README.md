# Locating Human–LLM Authorship Changes Under Evasion and Generator Shift

Run from the unpacked repository root with NumPy and Python 3.10 or later. No GPU, checkpoints from a model hub or network connection are needed. For repeatable floating point reductions, set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.

```sh
python -B -m paper_ai_detector.reproduce_tifs_benchmark --out tifs_results
```

## Matrix layout

Each gzip file contains UTF-8 JSON lines. Join the three tables using the integer id. Only the first two cover every record.

* `documents_anonymized.jsonl.gz` includes 1,200 train, 200 val (formerly mixed calibration), 400 cal and 5,320 test documents in six named suites. The boolean `is_cal_final_240` marks reserved human calibration records. The other 160 cal records support tuning. A 1 in y_mask means a machine span. Each boundary counts spans before a switch. Labels, domain, generator, cluster, attack and roots are evaluation metadata.
* Source identifiers are the first 16 hexadecimal digits of SHA-256 over the original UTF-8 identifier with a root_ prefix. All 12,189 observed root classes survive. The hashes allow linkage and are pseudonyms, not a guarantee against dictionary matching. Hashed source identifiers preserve source-group membership. Original prompt text and raw prompt lengths are unavailable. `prompt_count` counts upstream prompt identifiers per document, including zero when none were recorded. Legacy `prompt_char_lens` lists the 64-character widths of those upstream SHA-256 hex digests (7,404 entries, all 64). Neither field recovers the native prompt boundary used during preprocessing.
* `span_scores.jsonl.gz` stores id, emissions, gate, roberta and lm unchanged. Concatenating emissions[:,0] and lm yields the 11 inputs. LM columns are curvature, Binoculars ratio, log likelihood ratio based on rank, negative log likelihood, scored length and five Ricker energies. Historical four-score logistic and RoBERTa logits are emissions columns 3 and 5, zero-based. No raw benchmark text or prompts are included.
* `reference_predictions.jsonl.gz` stores test id and [score, mask] for historical methods 1 to 10. Index 4 means RWCP-SSE (R4a). R4b is the new Huber fit. Reference predictions enter evaluation only.

## Results and limits

The accompanying expected CSVs and JSONs support numerical comparisons. Table II pools human alarms and averages suite F1. The original R1–R8 rows used 400 controls. In matched.csv the rule is strict exceedance of rank 229 among 240 reserved human controls, except R10 at rank 234. R9 and R10 yield 0.4014 and 0.3778 mean exact F1, respectively. Their five constructed suites yield 78 and 58 human alarms. Native SeqXGPT-Bench contributes another 32 and 23. The original study used all 400 controls in earlier experiments and inspected the test suites before final selection.

The common search maximizes 0.6 exact plus 0.4 span F1 on 200 mixtures using rank 153 on the tuning controls. SSE also reports selection by mean document span accuracy before thresholding. Each search keeps the first tie. Common rows can coincide with primary rows. The Huber objective and six starts follow Tian et al., [Eq. 6 and Appendix B.3](https://arxiv.org/html/2609.36888v1). Inputs, reliability proxies and the one-state versus two-state gain alarm are local adaptations. Compare huber_before_alarm.csv to separate the effects of segmentation and alarm filtering.

Donors are [test id, inclusive start, exclusive end] triples. The 1,000 HH and 1,000 MM sequences use the same templates with 200 of each change count. MM draws contiguous, single-root machine windows from test mixtures. No standalone pure-machine documents were available. The only genuine joins in sham.csv are those on the constructed mixed tests. A positive machine-document flag on MM is distinct from a false boundary. In fixed_cut.csv gate 0 always fires and cuts are capped at length minus one. The third cut was chosen post hoc. Direction 1 means entry into machine text. The bootstrap pairs R9 with historical R4a and compares cluster means with pooled root-component resampling. A component count of five in the generator test limits inference.

The pooled sham mixes domains, generators, suites and attacks. R9 marks 885/3,000 MM joins (29.50%). Of these 3,000 joins, 2,745 cross domains and 2,714 cross generators. Only 8/46 (17.39%) are marked when both match. Within the original constructed mixtures R9 marks 22/358 (6.15%) HH and 60/493 (12.17%) MM same-class root switches.

## Within-cell matched sham control

Seed 1872 reuses the 1,000 templates per class drawn with seed 1871. Each template draws uniformly among feasible test cells matching domain, suite and attack within the sequence, additionally fixing generator for MM. In descending run length order the sampler draws an unused eligible root uniformly, then a contiguous window uniformly within that root. Roots may recur across sequences. Training, validation and calibration roots are disjoint from all donors. `expected/sham_matched.csv` reports 58/3,000 HH and 494/3,000 MM hits. `sham_breakdown` gives crossing counts by field and `sham_strata` lists domain/generator strata and within-mixture switches. The latter inherit document metadata. Replay also writes `donors_matched.json` with donor indices and R9 masks. These descriptive controls cannot eliminate topic variation or donor selection effects.

The archive supports frozen-feature evaluation. It omits source text, the original syntax network training checkpoints, edited-token matrices and historical training pipelines. The experimental adapter cannot replace these inputs. Source benchmarks are [RAID](https://aclanthology.org/2024.acl-long.674/), [MAGE](https://aclanthology.org/2024.acl-long.3/) and [SeqXGPT](https://aclanthology.org/2023.emnlp-main.73/). The software license does not grant rights to upstream corpora.
