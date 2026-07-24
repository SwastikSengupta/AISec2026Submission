# SFCD: A Diagnostic Decomposition for Intrusion-Detection Benchmark Evaluation

Artifact for the AISec 2026 submission. This repository reproduces every
number, table, and figure in the paper with a single command, on both
benchmarks (NSL-KDD and UNSW-NB15).

SFCD is not a detector. It is a measurement protocol: given a model and a
dataset, it returns a decomposition vector `(C, S, F)` that attributes
held-out detection performance to model capacity (C), an input's novelty
relative to the training support (S), and the training frequency of its class
(F), together with a failure taxonomy. This repository is the harness that
computes it.

## Requirements

- Python 3.12 (tested on 3.12.3)
- `pip install -r requirements.txt`

`scikit-learn` is pinned to 1.8.0 on purpose: the random-forest and
gradient-boosting implementations shift the reported numbers slightly across
versions, so pin it to reproduce the paper exactly.

## Data

The two benchmarks are public and are **not** redistributed here. Fetch them:

```bash
bash data/download.sh
```

This populates `data/` (NSL-KDD: `KDDTrain+.txt`, `KDDTest+.txt`) and
`data_unsw/` (UNSW-NB15: `train.csv`, `test.csv`). Official sources and the
required layout are documented in `data/README.md`.

## Reproduce everything

```bash
bash run_all.sh
```

The script downloads the data if it is missing, then runs the full pipeline
end to end (about 30 to 45 minutes single-core). Every seed is fixed (42 for
headline results). The values it prints and writes should match those in
`reference_outputs/`, which are the exact JSON outputs behind the paper.

## What each script produces

| Script | Produces | Paper result |
|---|---|---|
| `run_experiments.py` | `results.json` | Held-out ensemble metrics (F1 0.790, recall 0.666, precision 0.970, AUC 0.960), 5-fold CV, weight grid search |
| `ablation_and_iso_analysis.py` | `ablation_results.json`, `figures/ablation.png`, `figures/iso_score_dist.png` | Leave-one-out ablation (Fig. 1); isolation-forest score distributions (Fig. 3) |
| `full_analysis.py` | `full_stats.json`, several figures | McNemar tests, bootstrap/Wilson intervals, per-family recall, ROC, confusion matrix, recall-vs-frequency (Fig. 2) |
| `lit_and_robustness.py` | `lit_and_robustness.json`, `lit_stats_v2.json`, `figures/lit_protocol_box.png` | 72-result protocol comparison (Fig. 4) and 7-seed robustness |
| `sfcd_analysis.py` | `sfcd_analysis.json`, `decomposition.json` | Support-novelty (S = 0.48) and frequency (F = 0.75) on NSL-KDD |
| `sfcd_stability.py` | `sfcd_stability.json` | Decomposition stability under scaling/seed/PCA perturbations |
| `unsw_sfcd.py` | `unsw_sfcd.json`, `figures/cross_dataset_decomposition.png` | UNSW-NB15 external validation; cross-dataset vector (Fig. 5) |
| `capacity_ladder.py` | `capacity_ladder.json` | Low-to-high capacity sweep (Section 4.1) |
| `statistical_tests.py` | `statistical_tests.json` | Supplementary significance tests |

`lit_review_verified.csv` is the annotated 72-result literature corpus
(41 distinct studies) used in Section 4.6.

## Key numbers to expect

- Held-out ensemble: F1 0.790, recall 0.666, precision 0.970, AUC 0.960.
- Decomposition (NSL-KDD): C = -0.007, S = 0.48, F = 0.75.
- Capacity ladder (held-out F1): logistic regression 0.744, random forest
  0.755, gradient boosting 0.797, deeper gradient boosting 0.784, MLP 0.803.
- Decomposition (UNSW-NB15): C = -0.009, S = 0.00, F = -0.01.

## Environment used

Python 3.12.3, scikit-learn 1.8.0, NumPy 2.4.4, SciPy 1.17.1, Linux, single
core. Seed 42 for headline results; seeds 0, 1, 7, 21, 99, 2024 for stability.

## License

Code is MIT (see `LICENSE`). The datasets belong to their respective creators
and are subject to their own terms; this repository does not redistribute them.
