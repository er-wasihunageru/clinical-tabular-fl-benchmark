# Leakage-Controlled Evaluation of Federated Learning for Clinical Tabular Prediction
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25192278.svg)](https://doi.org/10.5281/zenodo.25192278)

Reproducibility bundle for our IJCNN 2027 paper evaluating nine federated learning algorithms against tuned centralized neural, tree-based, linear, foundation-model (`TabPFN-v2`), and local-only baselines across seven clinical tabular cohorts ($N = 400$ to $253{,}680$).

## Repository Contents

* `fedbench.py` - Core benchmark engine, deterministic dataset loaders, leakage-controlled preprocessors, FL optimizers (`FedAvg`, `FedProx`, `FedAdam`, `FedYogi`, `FedNova`, `SCAFFOLD`, `FedAvg-SGD`, `AdaptiveFedProx`, `FedXGBoost`), parity baselines, and pitfall toggles (P1-P6).
* `tune_dev.py` - Record-disjoint 20% development-split 24-trial hyperparameter tuner (including dev-tuned focal-loss and boundary-extension checks).
* `run_all_experiments.py` - End-to-end experiment runner across all stages (`main`, `cal_bce`, `cal_wbce`, `pitfalls`, `t7_p5_same`, `t8_matched_loss`, `t11_focal`, `t12_boundary`, `loso`, `realism`).
* `analysis.py` - Statistical inference (Nadeau-Bengio corrected paired $t$-tests, Holm-adjusted difference and TOST equivalence tests, Bayesian ROPE, P1 minority-count power-law fits), vector figure generation, and automated LaTeX macro export (`numbers.tex`).
* `test_fedbench.py` - 66-test automated verification suite covering zero-leakage invariants, record parity, optimizer correctness, statistical routines, and manuscript-to-CSV synchronization.
* `ANALYSIS_PLAN.md` - Pre-specified contrasts, equivalence margins, and protocol addendum.
* `results_v2/` - Per-split and summary CSVs (`csv/`), summary tables (`tables/`), TrueType vector figures (`figures/`), `paper_numbers.json`, and auto-generated `numbers.tex` (3,060 macros).
* `paper_ijcnn2027/` - Camera-ready LaTeX source (`paper.tex`), `references.bib`, `numbers.tex`, synced figures, and compiled PDF.

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Run the 66-Test Verification Suite
```bash
python -u -m pytest -q -rs test_fedbench.py
```

### 2. Regenerate All Tables, Figures, and LaTeX Macros from Saved Results
```bash
python -u analysis.py --out-dir results_v2 --paper-dir paper_ijcnn2027
```

### 3. Re-Run Experiments from Scratch (Requires Datasets in `data/`)
```bash
python -u run_all_experiments.py --out-dir results_v2 --device cuda
```
Individual stages can be run selectively via `--stage` (e.g., `--stage main`, `--stage t7_p5_same`, `--stage t8_matched_loss`, `--stage t11_focal`).

## Data Availability

All seven cohorts are publicly available from the UCI Machine Learning Repository and Kaggle:
1. UCI Heart Disease (4-Site: Cleveland, Hungarian, Switzerland, VA Long Beach)
2. Kaggle Healthcare Stroke Prediction Dataset
3. UCI Diabetes 130-US Hospitals (1999-2008)
4. CDC BRFSS 2015 Diabetes Health Indicators
5. PIMA Indians Diabetes (secondary)
6. Wisconsin Breast Cancer Diagnostic (secondary)
7. Chronic Kidney Disease (secondary)
