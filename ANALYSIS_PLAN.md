# Analysis Plan (v2): Leakage-Controlled Evaluation of Federated Learning for Clinical Tabular Prediction

* **Date Finalized:** 9 December 2026 (first committed to Git on 14 December 2026, commit `6dce360`)
* **Target Venue:** IEEE/INNS IJCNN 2027 (6 pages including figures, tables, and references; US Letter)
* **Output Directory:** `results_v2/` (clean directory; zero legacy rows from earlier runs)
* **Hardware Target:** NVIDIA RTX A400 GPU (`fp32` deterministic execution verified by CUDA determinism unit tests) + 24-thread CPU workers for small tables

## 1. Datasets, Cleaning, and Record-Disjoint Split Protocol

All raw datasets are verified by MD5 checksum. Categorical vocabularies are fixed constants from published data dictionaries (zero encoding statistics learned from data).

* **Primary Datasets:**
  1. **UCI Heart Disease (4-Site Natural Federation, $N = 920$):** Cleveland, Hungarian, Switzerland, VA Long Beach; nominal variables (`cp`, `restecg`, `thal`) one-hot encoded ($d = 20$); natural $K = 4$ hospital partition.
  2. **UCI Diabetes 130-US ($N = 69{,}990$):** 30-day readmission (`<30`); expired/hospice discharges excluded; deduplicated to first encounter per `patient_nbr` ($d = 74$); Dirichlet $K = 5, \alpha = 0.5$.
  3. **CDC BRFSS Diabetes ($N = 253{,}680$):** Binary target `Diabetes_binary`; distinct survey respondents retained ($d = 21$); Dirichlet $K = 5, \alpha = 0.5$.
  4. **Stroke Prediction ($N = 5{,}109$, $4.87\%$ positive):** Extreme-imbalance stress test (`id` and `gender == "Other"` removed; $d = 17$); Dirichlet $K = 5, \alpha = 0.5$.
* **Secondary / Sanity-Check Datasets:** PIMA ($N = 768$, impossible zeros recoded as missing), Wisconsin Breast Cancer ($N = 569$), UCI CKD ($N = 400$).
* **Strict Record-Disjoint Tuning Partition:** Before any cross-validation, each dataset is partitioned once (seed `20261209`, stratified on `(site, y)` for `heart_4site` and on `y` otherwise) into:
  * **Development Partition (`20%` of records):** Used exclusively for hyperparameter search (`tune_dev.py`).
  * **Evaluation Partition (`80%` of records):** Used exclusively for outer cross-validation (`J = 50` splits on small/natural tables; `J = 25` splits on large tables; seeds `{42, 52, 62, 72, 82}`).
  * Enforced by unit test: zero overlap between development and evaluation record indices.

## 2. Hyperparameter Tuning (Equal-Budget, Widened Grids, Loss Included)

* Every neural FL model, centralized MLP, classical baseline, and `FedXGBoost` receives an equal tuning budget on the `20%` development partition maximizing pooled validation PR-AUC.
* Loss/class-weighting (`bce` vs. `wbce` for neural models; `class_weight` for LR/RF; `scale_pos_weight` for XGBoost/FedXGBoost) is included inside every tuning grid so no model family is structurally confounded.
* Grids are widened relative to v1 (`lr`, `weight_decay`, `C`, `learning_rate`, `fedprox_mu`, `sgd_lr` with/without clipping) to avoid boundary truncation; any remaining boundary optimum is explicitly reported.

## 3. Metrics, Calibration Arms, and Local-Only Scoring

* **Primary Metrics:** PR-AUC, ROC-AUC, and MCC (unified validation-MCC threshold rule across all datasets/models; ties toward `0.5`).
* **Calibration Comparison (Unconfounded):** Evaluate `{weighted (wbce), unweighted (bce)} x {raw, validation-fitted Platt/temperature recalibrated}` for `CentralizedMLP-Parity`, `FedAvg`, and remaining FL learners alongside `LR-Parity`, `XGBoost-Parity`, and `FedXGBoost`. Report Brier score, 10-bin ECE, calibration slope, and calibration intercept.
* **Local-Only Evaluation (Dual Scoring):** Score every client's local-only model on both:
  1. The **pooled outer test fold** (`LocalOnly-Mean`, `LocalOnly-Weighted`), and
  2. The **site-specific test subset** (each hospital's own held-out test records on 4-site Heart; matched class-conditional client test partitions on Dirichlet datasets), paired directly against federated and centralized parity models on those exact site-specific records.

## 4. Confirmatory Inference, Equivalence Margins, and Controls

* **Confirmatory Holm Family (8 contrasts per dataset x 2 primary metrics = 64 primary contrasts; all rows reported in repository):**
  1. `CentralizedMLP-Parity` vs. `FedAvg`
  2. `FedAvg` vs. `LocalOnly-Weighted` (pooled & site-specific)
  3. `FedProx` vs. `FedAvg`
  4. `FedAdam` vs. `FedAvg`
  5. `FedNova` vs. `FedAvg`
  6. `SCAFFOLD` vs. `FedAvg-SGD`
  7. `FedXGBoost` vs. `FedAvg`
  8. `XGBoost-Parity` vs. `FedXGBoost`
* **Multiplicity:** Nadeau--Bengio corrected resampled $t$-tests ($n_{\text{test}}/n_{\text{train}} = 0.25$) with Holm adjustment applied to both the difference tests and the TOST equivalence tests.
* **Equivalence Margins & Sensitivity:** Primary margins ($\pm 0.03$ MCC, $\pm 0.02$ PR-AUC) are anchored to empirical threshold noise and accompanied by a margin sensitivity table ($\pm 0.01, \pm 0.02, \pm 0.03$ and relative $10\%$/$20\%$ of lift over prevalence) plus negative controls (`LocalOnly` on natural Heart; 1-round `FedAvg`) confirming TOST does not declare genuinely inferior learners equivalent.

## 5. Pitfall Ablation & Clean-vs.-Clean Null Control

* **Split Budget:** 50 paired splits on `heart_4site` and `stroke`; 25 paired splits on `diabetes_130` and `cdc_diabetes`. All per-split pitfall results exported to CSV.
* **Clean-vs.-Clean Null Control:** Re-run the clean pipeline on identical outer splits with fresh training/init seeds; report Spearman $\rho$, Kendall $\tau$, and $P(\text{top-1 flip})$ with split-level paired bootstrap 95% CIs alongside leaky-vs.-clean values.
* **Pitfalls Evaluated:**
  * `P1`: Test-fold oracle threshold selection + scaling curve across subsampled $n_{\text{test}} \in \{500, 1\text{k}, 5\text{k}, 20\text{k}\}$ on large cohorts.
  * `P2`: Preprocessing fitted on all records before splitting.
  * `P3`: Validation-contaminated preprocessing (fitted on outer train+validation).
  * `P4`: Checkpoint round/epoch selected on test fold.
  * `P5`: No patient-level deduplication on `diabetes_130` (repeat encounters across train/test).
  * `P6`: Hyperparameters tuned on evaluation records instead of the disjoint 20% development partition.

## 6. Exploratory Realism, Scaling & Reproducibility Pipeline

* **4-Site Heart LOSO:** Includes `LR`, `RF`, `XGB`, `TabPFN-v2`, `LocalOnly`, and FL models with per-site rows.
* **Scaling & Skew Sweeps:** $K \in \{5, 10, 20\}$, $f = 0.5$ partial participation, and $\alpha \in \{0.1, 0.5, 1.0\}$ with 95% CIs on both `diabetes_130` and `cdc_diabetes`.
* **FedXGBoost IID Sanity Check:** Unit test verifying horizontal `FedXGBoost` closely tracks centralized `XGBoost` on an IID partition.
* **Automated Numbers Pipeline:** All manuscript numbers generated into `paper_ijcnn2027/numbers.tex` from `results_v2/paper_numbers.json` and audited by `test_fedbench.py`.

## 7. Round-3 Sensitivity & Audit Addendum (14 December 2026)

Sensitivity and audit analyses added after internal review (committed at 14 December 2026 10:56 +05:30 / 05:26 UTC, commit `3778b6a`; T7--T12 outputs generated 12:52--14:24 +05:30 / 07:22--08:54 UTC):

* **T7 (Single-Cohort Paired P5 Redesign):** Evaluate repeat-patient leakage strictly on the single non-deduplicated UCI Diabetes 130-US cohort ($N = 99{,}343$, $11.389\%$ positive), excluding all $13{,}998$ development-partition patients so tuning remains strictly patient-disjoint. Compare patient-grouped 5-fold CV (`StratifiedGroupKFold` by `patient_nbr`, grouped clients & inner val; $0.0\%$ patient overlap) against record-level 5-fold CV (`StratifiedKFold`; repeat patients across train/test) across $J = 25$ splits (`seeds = 42, 52, 62, 72, 82`). Report per-model $\Delta\text{ROC-AUC}$, $\Delta\text{PR-AUC}$, and $\Delta\text{MCC}$ with Nadeau--Bengio 95% CIs, Holm-adjusted $p$-values, and exact patient overlap.
* **T8 (Selected-Loss Audit & Matched-Loss Contrasts):** Export the manifest-verified selected-loss table across all 7 datasets $\times$ 14 models and run matched-loss (`bce` and `wbce`) paired contrasts for every mismatched neural anchor and `SCAFFOLD` vs. `FedAvg-SGD` pair on Heart ($J = 50$), Stroke ($J = 50$), and CDC BRFSS ($J = 25$).
* **T9 (Pitfall Nadeau--Bengio CIs & Table IV Alignment):** Report Nadeau--Bengio corrected 95% CIs alongside split-level bootstrap CIs for pitfall mean inflation, include Stroke MCC rows in Table IV, and report P1 strictly as a magnitude estimate rather than a null-hypothesis significance test.
* **T10 (P1 Scaling Against Minority-Class Count $n_{\text{pos}}$):** Fit log-log power-law slopes with 95% bootstrap CIs for P1 $\Delta\text{MCC}$ against both $n_{\text{test}}$ and minority-class count $n_{\text{pos}}$ across all four primary cohorts and subsamples.
* **T11 (Focal-Loss Dev-Partition Tuning):** Tune focal `focal_gamma` and `lr` on the 20% development partition of Stroke and Diabetes 130-US (24-trial budget), rerun $J = 25$ splits, and log prediction-dispersion collapse diagnostics (`PredStd`, `FracPosPred`).
* **T12 (Anchor Boundary-Optima Audit & 1-Step Dev Extension):** Export per-dataset boundary-optima counts and extend `CentralizedMLP-Parity` and `FedAvg` grids one step (`lr = 0.1`, `weight_decay = 0.03`) strictly on the 20% development partition of Diabetes 130-US, Stroke, and Heart to quantify plateau behavior.

## 8. Out-of-Sample P1 Validation, Monte Carlo Slope Check & Sample-Size Rule (16 December 2026)

Specified prior to deriving out-of-sample P1 results on secondary cohorts:

* **T13 (Out-of-Sample P1 Validation on PIMA):** Using the frozen 11-point primary-cohort log-log fit (slope `-0.6777`, intercept `-0.2920` vs. minority-class test count $n_{\text{pos}}$), PIMA ($N_{\text{eval}} = 614$, 5-fold $\implies n_{\text{test}} \approx 122.8$, prevalence $34.90\%$ $\implies n_{\text{pos}} \approx 42.9$) is predicted a priori to exhibit P1 oracle-threshold optimism $\Delta\text{MCC} = +0.0585$ (95% prediction interval `[+0.0341, +0.1003]`). Breast Cancer and CKD are pre-designated ceiling-saturated boundary controls (clean $\text{PR-AUC} \approx 0.99$, $\text{MCC} \ge 0.95$) and excluded from the out-of-sample accuracy check.
* **T14 (Monte Carlo Slope Verification):** Simulate a calibrated binormal classifier across five prevalence/signal regimes matching Heart, Stroke, Diabetes 130-US, CDC BRFSS, and PIMA (400 replications per $(p, n_{\text{test}})$ cell, seed `20261216`), comparing test-oracle $\max_\tau \text{MCC}(\tau)$ against both population-optimal $\tau^*$ and validation-tuned $\hat{\tau}_{\text{val}}$ ($n_{\text{val}} = 0.8\,n_{\text{test}}$) to test whether the empirical $-0.68$ slope matches cube-root threshold asymptotics ($n^{-2/3} \approx n^{-0.67}$).
* **T15 (Minimum Evaluation Size Rule):** Derive implied minimum $N_{\text{eval}}$ and per-fold minority-class test events $n_{\text{minor}}$ for 80%-powered $\pm 0.03$ MCC equivalence from `power_mde_by_dataset.csv`.
