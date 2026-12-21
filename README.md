# FLINT

FLINT interprets relational web tables against Wikidata. It predicts the property that links each ordered pair of columns (column property annotation, CPA) and the type of each entity column (column type annotation, CTA). Both tasks use a small set of closed-form features, gradient-boosted tree rankers and, for CPA, a structural decoder over the column graph. Everything below runs on a CPU from local caches; the only GPU use is an optional neural control.

![Method overview](figures/method_overview.png)

## Method

1. **Entity linking.** Each cell is linked to the top Wikidata search hit. A column counts as an entity column, without any labels, when fewer than half of its cells look numeric and at least half of its non-empty cells return a search hit. Runs marked "gold entities" use the annotated cell links instead; they isolate the rest of the pipeline from linking errors.
2. **Candidates.** For every ordered pair of entity columns, a property is a candidate when a statement of a linked subject has that property and its value matches the object cell in the same row. Matchers: G0 matches entity IDs and plain literals, G1 adds entity labels, G2 adds qualifier values, G3 adds normalized dates, numbers, units and ordinals, and G4 adds aliases. The default generator is G1 ("enriched"); G4 is called "recovery".
3. **Ranker.** Thirteen features per (pair, property): entity, literal and total statement support, support rank, candidate count, subject-row coverage, header-to-property similarity for the object and subject headers from a frozen sentence encoder (all-MiniLM-L6-v2), the log training-set frequency of the property (training tables only), whether the subject column is the best-supported one, presence, and two columns that are constant in practice (object is an entity, matched). A five-member histogram gradient-boosting ensemble scores each candidate. The best candidate of a pair is kept when its score reaches a null threshold.
4. **Null threshold.** The threshold is tuned on inner 5-fold out-of-fold scores of the outer training tables (grid 0.02 to 0.96, step 0.02, ties to the smallest value). No test table influences its own threshold.
5. **Decoders.** D0 keeps every pair above the threshold. D1 keeps at most one incoming edge per object column. D2 is a maximum-weight arborescence (Edmonds), which is D1 without cycles. At a shared threshold D1 and D2 output subsets of D0.

CTA ranks the types of the linked cells of a column with two gradient-boosted regressors over eleven features (type coverage, hierarchy position, header and context similarity, training-set type frequency).

## Datasets

| Dataset | Tables | Gold | Use |
|---|---|---|---|
| 250WT (sm-datasets v1.5) | 250 | 591 CPA relations | Main CPA and CTA benchmark, open setting (pairs are not supplied) |
| HardTables 2022 R1 | 3,889 (200 Valid, 3,689 Test) | 6,063 CPA targets | SemTab, targets given |
| WikidataTables 2023 R1 | 10,089 (485 Valid, 9,604 Test) | 15,123 CPA targets | SemTab, targets given |
| tFood 2023 (horizontal Test) | 3,664 | 15,863 CPA targets | Zero-shot ranking transfer from 250WT |
| ToughTables 2T_WD | 180 | CTA only | Entity linking and CTA; it has no CPA gold |

250WT has 65 tables with more than one subject column, one object column with two gold parents and no cycles, so 590 of 591 gold relations are representable by a single-parent tree. Every HardTables and WikidataTables table is a single-subject star, which leaves nothing for structural decoding to do there. tFood puts every subject in column 0 under an anonymized code; only 59,904 of its 68,931 rows have a usable subject ID.

Facts come from Wikidata API records cached in June and July 2026 (gold-entity and SemTab records) and in December 2026 (records for every entity the linker predicts on 250WT, and the tFood records). No Wikidata dump is used.

## Evaluation

- **250WT CPA.** Five frozen 5-fold table-level splits, one per seed (seeds 0 to 4). A prediction is an exact (table, subject column, object column, property) tuple. Micro-F1 is pooled over all 591 gold relations per seed as 2TP / (2TP + FP + FN), including relations that never become candidates; the tables report the mean and sample SD over the five seeds. Mean per-table F1 is reported separately.
- **Ranking metrics.** Top-1 accuracy and MRR over gold pairs whose gold property is among the candidates. Supplied-pair F1 follows the SemTab scorer: precision over the pairs given a prediction, recall over all gold pairs.
- **Paired comparisons.** Table bootstrap with 10,000 replicates (seed 0). Table IDs are resampled jointly for both runs and all seeds, and micro-F1 is recomputed from counts per seed and averaged over seeds. The 95% interval is the 2.5th to 97.5th percentile range. A per-table exact sign test is also given. Intervals are conditional on the fitted runs.
- **SemTab.** Valid to Test: fit on the released Valid tables, predict Test once. CV over the union of Valid and Test is reported for comparison only, because it trains on Test labels. CPA predicts one property per supplied target and is also scored with the official evaluator shipped with each dataset.
- **Baselines.** GRAMS+, MTab and DAGOBAH predictions on 250WT are read from the GRAMS+ artifact and scored with the same exact-tuple metric.

Floating-point results depend on thread counts, so these are pinned in code (encoder and boosted trees: 4 threads, MLP: 2 threads). With the pins and the pinned library versions, reruns reproduce the released scores exactly on the same hardware; other CPUs may differ in the last digits.

## Results

250WT CPA, five seeds; each decoder uses its own tuned threshold.

| Setting | Decoder | P | R | Micro-F1 | Mean table F1 |
|---|---|---|---|---|---|
| Predicted entities, enriched | D0 | 0.721 | 0.547 | 0.622 ± 0.007 | 0.652 |
| Predicted entities, enriched | D1 | 0.771 | 0.556 | 0.646 ± 0.005 | 0.669 |
| Predicted entities, enriched | D2 | 0.771 | 0.564 | 0.652 ± 0.007 | 0.672 |
| Predicted entities, recovery | D2 | 0.775 | 0.583 | 0.665 ± 0.005 | 0.686 |
| Gold entities, enriched | D2 | 0.788 | 0.609 | 0.687 ± 0.008 | 0.718 |
| Gold entities, recovery | D2 | 0.785 | 0.631 | 0.699 ± 0.006 | 0.731 |

Published systems on the same tables and metric: GRAMS+ 0.629, DAGOBAH 0.551, MTab 0.476 micro-F1. FLINT with predicted entities and D2 minus GRAMS+ is +0.023 (95% CI -0.017 to +0.061; 66 tables better, 73 worse), so the two are not distinguishable. FLINT exceeds DAGOBAH (+0.101, CI +0.060 to +0.140) and MTab (+0.176, CI +0.125 to +0.226).

Paired differences (micro-F1, 95% CI), predicted entities unless noted:

| Comparison | Difference |
|---|---|
| D1 minus D0, shared threshold | +0.021 (+0.011 to +0.031) |
| D2 minus D1, shared threshold | +0.004 (+0.001 to +0.007) |
| D2 minus D1, shared threshold, gold entities | +0.002 (-0.001 to +0.004) |
| Recovery (G4) minus G0, scorer refit | +0.047 (+0.022 to +0.072) |
| Recovery (G4) minus G0, scorer frozen at G0 | +0.017 (-0.004 to +0.038) |
| MLP scorer minus boosted trees, same features | -0.045 (-0.064 to -0.026) |
| Cross-encoder scorer minus boosted trees | -0.055 (-0.079 to -0.030) |
| Blank headers minus verbatim headers | -0.024 (-0.039 to -0.010) |
| Blank headers minus verbatim headers, gold entities | -0.027 (-0.041 to -0.014) |

Most of the structural gain comes from the one-parent constraint; removing cycles adds little. Neither a task-trained MLP on the identical feature matrix nor a fine-tuned cross-encoder improves on the boosted trees.

Where the errors arise. Every gold relation is assigned one outcome (mean over seeds, D2). With predicted entities, 165 of 591 gold relations (28%) never become candidates: 33 lie in a subject column the linker did not select, 81 have no statement with the gold property and 51 have a statement whose value no matcher accepts. Unavailable candidates account for 64% of all misses; with gold entities the share is 55%.

![Error ledger](figures/error_ledger_250wt.png)

SemTab CPA, targets given, gold entities, five seeds:

| Dataset | Protocol | Headers | F1 (official scorer) |
|---|---|---|---|
| HardTables | Valid to Test | verbatim / blank | 0.962 / 0.962 |
| WikidataTables | Valid to Test | verbatim / blank | 0.971 / 0.969 |
| HardTables | CV over Valid and Test | verbatim | 0.974 |
| WikidataTables | CV over Valid and Test | verbatim | 0.981 |

CTA (approximate cscore micro-F1, gold entities):

| Dataset | Protocol | FLINT | Counting | GRAMS+ CTA rule |
|---|---|---|---|---|
| 250WT | 5-fold CV, verbatim / blank headers | 0.782 / 0.782 | 0.722 | 0.732 |
| HardTables | Valid to Test | 0.869 | 0.914 | 0.919 |
| WikidataTables | Valid to Test | 0.853 | 0.924 | 0.932 |
| HardTables | CV over Valid and Test | 0.950 | 0.915 | 0.919 |
| WikidataTables | CV over Valid and Test, verbatim / blank headers | 0.937 / 0.937 | 0.924 | 0.932 |

On the SemTab sets the CTA ranker trails both rule baselines when fitted on Valid alone. The training-set type frequency feature is the cause: most Test types never occur among the Valid tables. Holding that feature constant (a diagnostic chosen after seeing these results) gives 0.921 on HardTables and 0.935 on WikidataTables, level with the rule baseline. The CV rows train on Test labels and are given for comparison only. On WikidataTables CV, FLINT has the higher micro-F1 but wins fewer tables than it loses against the GRAMS+ rule (711 to 807, sign test p = 0.014).

tFood (zero-shot from 250WT): 95.7% of gold properties are reachable among the candidates, and the ranker picks the gold property on 74 to 75% of reachable pairs. Counting statement support alone reaches 85.8%. Most tFood gold properties never occur in 250WT gold, and the learned frequency feature penalizes them; holding it constant raises the ranker to 84.1% (seed 0).

Entity linking on 250WT gold cells: top-1 accuracy 0.563, recall@5 0.698, recall@10 0.738.

Runtime on warm local caches (40-core CPU, 4 threads, no network, three repeats): the 250WT pipeline for one outer fold (loading, candidates for all 250 tables, features, fitting, calibration, inference and decoding) takes 88 to 93 s, of which candidate generation (reading 15,671 fact records) is about 52 s. Fitting the ensemble takes 1.2 to 1.4 s, threshold calibration 12 to 14 s, and inference plus decoding on 50 test tables under 0.1 s. Median per-table latency from cached records is 0.17 s, peak memory 0.9 GB, and the fitted ensemble is 1.1 MB.

## Reproducing

Python 3.12 on Linux. Install the pinned environment and the package:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Download the public datasets and the GRAMS+ artifact (sm-datasets, SemTab HardTables and WikidataTables, ToughTables, tFood):

```bash
bash scripts/download_data.sh
```

Place the Wikidata caches. Every reported number was computed from the archive `flint-caches.tar.gz` published with this repository's release; unpack it at the repository root so that it fills `data/cache/`. To rebuild the caches from live Wikidata instead, run `python scripts/cpa/build_prediction_cache.py`; current Wikidata will differ from the cached records, so results will move slightly.

Run the tests (the label-invariance test is slow and runs only with `FLINT_SLOW=1`):

```bash
PYTHONPATH=src pytest tests
```

Reproduce every experiment, table and figure (about 8 hours on a 40-core CPU; the neural control needs one GPU):

```bash
bash scripts/run_all.sh
```

Single runs and re-evaluation:

```bash
export PYTHONPATH=src
python scripts/cpa/run_cpa.py --seeds 0 --out experiments/cpa/runs/check_p1                   # predicted entities, enriched, D0/D1/D2
python scripts/cpa/run_cpa.py --entities gold --cache warm --generator recovery --seeds 0 --out experiments/cpa/runs/check_gold_recovery
python scripts/cpa/evaluate_runs.py check_p1                                                  # writes eval.json and predictions.json
python scripts/cpa/compare_runs.py p1_recovery p1_main D2@own                                 # paired bootstrap of two released runs
python scripts/cpa/check_counts.py                                                            # independent count check of every run
python scripts/cpa/make_tables.py --no-eval                                                   # all result tables as CSV
```

The released `experiments/` folder already holds the per-pair scores of every run (`scores_s*.json.gz`), their evaluations and per-table predictions, the analysis outputs and the result tables in `experiments/cpa/tables/`, so tables and figures can be regenerated without refitting. With the cache archive and the pinned environment, a refit reproduces the released scores exactly; `experiments/cpa/runs/check_p1/scores_s0.json.gz` should equal `experiments/cpa/runs/p1_main/scores_s0.json.gz` row for row.

## Repository layout

```
src/flint/cpa/        candidates, features and rankers, null threshold, decoders, evaluation
src/flint/data/       dataset loaders, frozen splits, cached Wikidata access
src/flint/eval/       CTA scoring and the GRAMS+ artifact reader
scripts/cpa/          CPA experiments, analyses, tables and figures
scripts/              CTA ranker, ToughTables transfer, cache builders, data download, run_all.sh
data/processed/splits frozen fold assignments
experiments/          run outputs, analyses and result tables
tests/                unit and integration tests
```

## License

MIT.
