"""
fedbench — leakage-controlled federated-learning benchmark for chronic-disease
prediction on public tabular data.

Design rules enforced in this module:
  * Train/validation splits are created FIRST. Imputation and scaling are then
    fitted only on training records: the inner-training split for centralized /
    classical models, and the pooled client-TRAINING records for FL. Validation
    and test records are only transformed. One-hot vocabularies come from the
    published data dictionaries (fixed constants), so nothing is fitted on them.
  * No training function receives test data. Per-round convergence is logged on
    pooled client-validation data. The outer test fold is transformed and scored
    once per model, after training and threshold selection are complete.
  * Thresholds are selected on validation data only.
  * Within one (seed, repetition, fold, alpha) every FL algorithm receives the
    identical client partition, identical client train/validation splits,
    identical initial weights and identical mini-batch order.
  * FedProx uses the squared L2 proximal term (mu/2)*||w - w_t||^2.
  * Adaptive FedProx computes the drift D_i AFTER local training and uses it to
    set mu_i for the NEXT round (causal, non-zero, normalized and clipped).
  * FedNova uses the actual number of local steps tau_i of each client.
  * SCAFFOLD is canonical (Karimireddy et al., 2020, Alg. 1): local SGD with the
    corrected gradient g - c_k + c, option-II control-variate update
    c_k+ = c_k - c + (x - y_k)/(K_k * lr), uniform averaging, server lr = 1.
    "FedAvg-SGD" is the matched control (identical, without control variates).
  * Optional deterministic GPU execution (float32, GPU-resident tensors, manual
    batching, CPU-seeded shuffling) via Config.device = "cuda" or "auto".
"""
from __future__ import annotations

import os

# Must be set before cuBLAS initializes to guarantee deterministic CUDA GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import hashlib
import json
import time
import warnings
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. Configuration and runtime determinism
# =============================================================================
@dataclass
class Config:
    # evaluation protocol
    seeds: Tuple[int, ...] = (42, 52, 62, 72, 82)
    n_splits: int = 5
    n_repeats: int = 2
    inner_val_frac: float = 0.20          # validation fraction (client-local / centralized)
    # compute device & determinism
    device: str = "cpu"                   # 'cpu' | 'cuda' | 'auto'
    deterministic: bool = True
    train_seed_offset: int = 0            # >0 changes training/init RNGs on identical splits (N1 null control)
    group_by_patient: bool = False        # patient-grouped CV, client partition & inner val (T7/P5 clean arm)
    # federated setup
    num_clients: int = 5
    client_fraction: float = 1.0          # fraction of clients participating per round (0 < f <= 1)
    rounds: int = 20
    local_epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: Optional[float] = 1.0
    min_pos_per_client: int = 5
    min_neg_per_client: int = 5
    min_client_size: int = 20
    max_partition_attempts: int = 1000
    # FedProx / Adaptive FedProx
    fedprox_mus: Tuple[float, ...] = (0.01, 0.02, 0.1)
    fedprox_mu: float = 0.01
    afp_mu0: float = 0.01
    afp_lambda: float = 1.0
    afp_clip: float = 5.0                 # max normalized drift
    # SCAFFOLD / FedAvg-SGD local SGD learning rate
    sgd_lr: float = 0.03
    # server optimizers (Reddi et al., 2021)
    server_lr: float = 0.01
    server_beta1: float = 0.9
    server_beta2: float = 0.99
    server_tau: float = 1e-3
    # centralized MLP
    central_max_epochs: int = 100          # = rounds * local_epochs
    central_patience: int = 10
    # loss
    loss: str = "wbce"                     # 'bce' | 'wbce' | 'focal'
    focal_gamma: float = 2.0
    # validation-based round/epoch selection (primary protocol)
    select_best_round: bool = True
    round_selection_metric: str = "pr_auc" # 'pr_auc' | 'roc_auc' | 'val_loss'
    # local optimizer state policy: Adam moment buffers reset every communication round
    reset_local_opt_state: bool = True
    # unified threshold selection (validation only)
    threshold_objective: str = "mcc"       # 'mcc' | 'f1' | 'f2' | 'fixed_sensitivity'
    threshold_min_recall: float = 0.0
    threshold_grid: Tuple[float, ...] = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))
    # Federated XGBoost (horizontal bagging aggregation)
    fedxgb_lr: float = 0.1
    fedxgb_max_depth: int = 6
    fedxgb_min_child_weight: float = 1.0
    fedxgb_reg_lambda: float = 1.0
    fedxgb_local_rounds: int = 1
    fedxgb_scale_pos_weight: object = 1.0  # float or 'balanced' (client-local n_neg/n_pos)
    # TabPFN v2 centralized small-data baseline
    tabpfn_max_train_rows: int = 10000
    tabpfn_n_estimators: int = 4
    # pitfall ablation switches (ALL MUST BE False IN THE CLEAN PROTOCOL)
    pitfall_threshold_on_test: bool = False  # P1: select decision threshold on test fold
    pitfall_prep_all_data: bool = False      # P2: fit preprocessor on all rows before CV
    pitfall_prep_train_val: bool = False     # P3: fit preprocessor on train + val rows
    pitfall_round_on_test: bool = False      # P4: select best round/epoch on test fold

    def to_json(self) -> str:
        d = asdict(self)
        d["threshold_grid"] = [float(self.threshold_grid[0]), float(self.threshold_grid[-1]), 0.01]
        return json.dumps(d, indent=2)


FL_ALGORITHMS_DEFAULT = ["FedAvg", "FedProx(0.01)", "FedProx(0.02)", "FedProx(0.1)",
                         "FedAdam", "FedYogi", "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx"]
SGD_ALGORITHMS = ("FedAvg-SGD", "SCAFFOLD")

DATASET_LABELS = {"heart": "UCI Heart (Cleveland)", "heart_4site": "UCI Heart (4-Site)",
                  "pima": "PIMA", "breast_cancer": "Breast Cancer",
                  "kidney": "CKD", "stroke": "Stroke",
                  "diabetes_130": "UCI Diabetes 130-US", "cdc_diabetes": "CDC BRFSS Diabetes"}

THRESHOLD_OBJECTIVE: Dict[str, Tuple[str, float]] = {}  # unified rule via Config.threshold_objective

PITFALL_MODES: Dict[str, Dict[str, bool]] = {
    "clean": dict(pitfall_threshold_on_test=False, pitfall_prep_all_data=False,
                  pitfall_prep_train_val=False, pitfall_round_on_test=False),
    "p1_thr_test": dict(pitfall_threshold_on_test=True, pitfall_prep_all_data=False,
                        pitfall_prep_train_val=False, pitfall_round_on_test=False),
    "p2_prep_all": dict(pitfall_threshold_on_test=False, pitfall_prep_all_data=True,
                        pitfall_prep_train_val=False, pitfall_round_on_test=False),
    "p3_prep_trainval": dict(pitfall_threshold_on_test=False, pitfall_prep_all_data=False,
                             pitfall_prep_train_val=True, pitfall_round_on_test=False),
    "p4_round_test": dict(pitfall_threshold_on_test=False, pitfall_prep_all_data=False,
                          pitfall_prep_train_val=False, pitfall_round_on_test=True),
    "p_all_leaky": dict(pitfall_threshold_on_test=True, pitfall_prep_all_data=True,
                        pitfall_prep_train_val=False, pitfall_round_on_test=True),
}


def pitfall_label(cfg: Config) -> str:
    """Canonical label describing active pitfall switches ('clean' when all False)."""
    if cfg.pitfall_prep_all_data and cfg.pitfall_prep_train_val:
        raise ValueError("pitfall_prep_all_data and pitfall_prep_train_val are mutually exclusive.")
    active = []
    if cfg.pitfall_threshold_on_test:
        active.append("thr_test")
    if cfg.pitfall_prep_all_data:
        active.append("prep_all")
    if cfg.pitfall_prep_train_val:
        active.append("prep_trainval")
    if cfg.pitfall_round_on_test:
        active.append("round_test")
    return "+".join(active) if active else "clean"


def pitfall_config(cfg: Config, mode: str) -> Config:
    """Return a copy of `cfg` configured for the named pitfall-ablation preset."""
    if mode not in PITFALL_MODES:
        raise KeyError(f"Unknown pitfall mode {mode!r}; expected one of {list(PITFALL_MODES)}")
    return replace(cfg, **PITFALL_MODES[mode])


def resolve_device(device: str = "cpu") -> torch.device:
    """Resolve device flag ('cpu', 'cuda', 'cuda:N', or 'auto') to a torch.device."""
    d = str(device).strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d == "cpu":
        return torch.device("cpu")
    if d == "cuda" or d.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {device!r} requested, but torch.cuda.is_available() is False.")
        return torch.device(d)
    raise ValueError(f"Unsupported device specification: {device!r}")


def configure_runtime(device: torch.device, deterministic: bool = True) -> None:
    """Enforce deterministic fp32 execution on CPU or CUDA."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = False
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = False


def seed_dropout(seed: int, device: torch.device) -> None:
    """Seed both CPU and CUDA generators explicitly for paired dropout masks."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def stable_seed(*parts) -> int:
    """Deterministic 31-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


# =============================================================================
# 2. Data loading (RAW — no fitted transformation happens here)
# =============================================================================
DATA_FILES = {
    "heart": "processed.cleveland.data",
    "pima": "pima-indians-diabetes.data.csv",
    "breast_cancer": "wdbc.data",
    "kidney": "chronic_kidney_disease.csv",
    "stroke": "healthcare-dataset-stroke-data.csv",
    "diabetes_130": "diabetic_data.csv",
    "cdc_diabetes": "cdc_diabetes_health_indicators.csv",
}

SMALL_DATASETS = ("heart", "pima", "breast_cancer", "kidney", "stroke")
LARGE_DATASETS = ("diabetes_130", "cdc_diabetes")

HEART_SITE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}

DATA_URLS = {
    "heart": ["https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
              "https://raw.githubusercontent.com/StatQuest/logistic_regression_demo/master/processed.cleveland.data",
              "https://raw.githubusercontent.com/avestura/scikit-heart-disease-classifier/master/processed.cleveland.data"],
    "pima": ["https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"],
    "breast_cancer": ["https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"],
    "kidney": ["https://raw.githubusercontent.com/junaidqazi/DataSets_Practice_ScienceAcademy/master/chronic_kidney_disease.csv"],
    "stroke": ["https://raw.githubusercontent.com/reinpmomz/Data_sets/main/Data/healthcare-dataset-stroke-data.csv",
               "https://raw.githubusercontent.com/shahriyarcse-arch/DataScience_FinalTerm_Project/main/healthcare-dataset-stroke-data.csv"],
    "diabetes_130": ["https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"],
    "cdc_diabetes": ["https://archive.ics.uci.edu/static/public/891/data.csv"],
}

HEART_SITE_URLS = {
    "cleveland": DATA_URLS["heart"],
    "hungarian": ["https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data"],
    "switzerland": ["https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data"],
    "va": ["https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data"],
}

# One-hot vocabularies from published data dictionaries (UCI Heart Disease;
# UCI CKD attribute list; Kaggle Stroke data card; UCI Diabetes 130-US / Strack et al. 2014).
# Fixed constants: zero encoding statistics are learned from any record.
_HEART_VOCAB = {
    "cp": ["1", "2", "3", "4"],
    "restecg": ["0", "1", "2"],
    "thal": ["3", "6", "7"],
}
_ICD9_GROUPS = [
    "Circulatory", "Respiratory", "Digestive", "Diabetes",
    "Injury", "Musculoskeletal", "Genitourinary", "Neoplasms", "Other",
]
_DIAB130_VOCAB = {
    "race": ["AfricanAmerican", "Asian", "Caucasian", "Hispanic", "Other"],
    "gender": ["Female", "Male"],
    "admission_type": ["Emergency", "Urgent", "Elective", "Other"],
    "discharge_group": ["Home", "Facility", "HomeHealth", "Other"],
    "admission_source": ["EmergencyRoom", "PhysicianReferral", "Transfer", "Other"],
    "diag_1_group": _ICD9_GROUPS,
    "diag_2_group": _ICD9_GROUPS,
    "diag_3_group": _ICD9_GROUPS,
    "max_glu_serum": ["None", "Norm", ">200", ">300"],
    "A1Cresult": ["None", "Norm", ">7", ">8"],
    "insulin": ["No", "Down", "Steady", "Up"],
    "metformin": ["No", "Down", "Steady", "Up"],
    "change": ["No", "Ch"],
    "diabetesMed": ["No", "Yes"],
}
CATEGORY_VOCAB = {
    "heart": _HEART_VOCAB,
    "heart_4site": _HEART_VOCAB,
    "kidney": {"rbc": ["abnormal", "normal"], "pc": ["abnormal", "normal"], "pcc": ["notpresent", "present"],
               "ba": ["notpresent", "present"], "htn": ["no", "yes"], "dm": ["no", "yes"], "cad": ["no", "yes"],
               "appet": ["good", "poor"], "pe": ["no", "yes"], "ane": ["no", "yes"]},
    "stroke": {"gender": ["Female", "Male"], "ever_married": ["No", "Yes"],
               "work_type": ["Govt_job", "Never_worked", "Private", "Self-employed", "children"],
               "Residence_type": ["Rural", "Urban"],
               "smoking_status": ["Unknown", "formerly smoked", "never smoked", "smokes"]},
    "diabetes_130": _DIAB130_VOCAB,
}

CDC_DIABETES_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

_DIAB130_MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
_DIAB130_EXPIRED_HOSPICE_IDS = {11, 13, 14, 19, 20, 21}


@dataclass
class RawDataset:
    key: str
    X: pd.DataFrame
    y: pd.Series
    numeric: List[str]
    categorical: List[str]
    notes: Dict[str, object] = field(default_factory=dict)
    sites: Optional[pd.Series] = None


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(urls: List[str], path: str, min_bytes: int = 1000, timeout: int = 60) -> bool:
    import urllib.request
    for url in urls * 3:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) >= min_bytes:
                with open(path, "wb") as f:
                    f.write(data)
                return True
        except Exception:
            if os.path.exists(path):
                os.remove(path)
            time.sleep(1)
    return False


def _download_zip_member(urls: List[str], member_name: str, dest_path: str) -> bool:
    import io, urllib.request, zipfile
    for url in urls * 3:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                match = [n for n in zf.namelist() if os.path.basename(n) == member_name]
                if not match:
                    continue
                with zf.open(match[0]) as src_f, open(dest_path, "wb") as dst_f:
                    dst_f.write(src_f.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
                return True
        except Exception:
            if os.path.exists(dest_path):
                os.remove(dest_path)
            time.sleep(1)
    return False


def ensure_data(data_dir: str, include_large: bool = False) -> Dict[str, str]:
    """Download any missing dataset file from the listed sources. Returns md5 per file."""
    os.makedirs(data_dir, exist_ok=True)
    md5s = {}
    targets = [(k, DATA_FILES[k]) for k in SMALL_DATASETS] + [
        (f"heart_{s}", fname) for s, fname in HEART_SITE_FILES.items() if s != "cleveland"
    ]
    if include_large:
        targets += [(k, DATA_FILES[k]) for k in LARGE_DATASETS]
    for key, fname in targets:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            if key == "diabetes_130":
                _download_zip_member(DATA_URLS[key], "diabetic_data.csv", path)
            else:
                urls = DATA_URLS[key] if key in DATA_URLS else HEART_SITE_URLS[key.split("_", 1)[1]]
                _download_file(urls, path)
        if not os.path.exists(path) and key == "breast_cancer":
            from sklearn.datasets import load_breast_cancer
            d = load_breast_cancer()
            df = pd.DataFrame(d.data)
            df.insert(0, "diag", np.where(d.target == 0, "M", "B"))
            df.insert(0, "id", np.arange(len(df)))
            df.to_csv(path, header=False, index=False)
        if os.path.exists(path):
            md5s[fname] = _md5(path)
        else:
            urls = DATA_URLS[key] if key in DATA_URLS else HEART_SITE_URLS[key.split("_", 1)[1]]
            raise FileNotFoundError(f"{fname}: download failed from all sources {urls}; "
                                    f"place the file in {data_dir} manually")
    # Also record MD5s for any large files already present locally
    for k in LARGE_DATASETS:
        fname = DATA_FILES[k]
        path = os.path.join(data_dir, fname)
        if fname not in md5s and os.path.exists(path):
            md5s[fname] = _md5(path)
    return md5s


def _fmt_int_cat(s: pd.Series) -> pd.Series:
    """Normalize integer-coded categorical values (e.g. 3 or 3.0 -> '3'), preserving np.nan."""
    num = pd.to_numeric(s, errors="coerce")
    return pd.Series([str(int(round(v))) if pd.notna(v) else np.nan for v in num],
                     index=s.index, dtype=object)


def _icd9_group(code) -> object:
    """Deterministic Strack et al. (2014) 9-group ICD-9 diagnosis mapping."""
    if pd.isna(code):
        return np.nan
    s = str(code).strip()
    if not s or s == "?":
        return np.nan
    if s[0] in ("V", "v", "E", "e"):
        return "Other"
    if s.startswith("250"):
        return "Diabetes"
    try:
        v = float(s)
    except ValueError:
        return "Other"
    if (390 <= v <= 459) or v == 785:
        return "Circulatory"
    if (460 <= v <= 519) or v == 786:
        return "Respiratory"
    if (520 <= v <= 579) or v == 787:
        return "Digestive"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if (580 <= v <= 629) or v == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def _load_heart_site_df(path: str) -> Tuple[pd.DataFrame, pd.Series, Dict[str, int]]:
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "num"]
    df = pd.read_csv(path, header=None, names=cols, na_values=["?", " ", ""])
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    zero_recoded = {}
    for c in ("trestbps", "chol"):
        z = int((df[c] == 0).sum())
        if z > 0:
            zero_recoded[c] = z
            df[c] = df[c].replace(0, np.nan)
    y = (df["num"] > 0).astype(int)
    X = df.drop(columns="num").copy()
    for c in ("cp", "restecg", "thal"):
        X[c] = _fmt_int_cat(X[c])
    return X, y, zero_recoded


def load_raw(key: str, data_dir: str, dedup_patients: bool = True) -> RawDataset:
    if key == "heart":
        path = os.path.join(data_dir, DATA_FILES[key])
        X, y, zero_recoded = _load_heart_site_df(path)
        categorical = ["cp", "restecg", "thal"]
        numeric = [c for c in X.columns if c not in categorical]
        notes = dict(initial_records=len(y), missing=int(X.isna().sum().sum()),
                     missing_by_col={c: int(v) for c, v in X.isna().sum().items() if v},
                     zero_recoded_as_missing=zero_recoded,
                     target="num>0 (1-4) vs 0", duplicates=int(pd.concat([X, y], axis=1).duplicated().sum()))
        return RawDataset(key, X, y, numeric, categorical, notes)

    if key == "heart_4site":
        Xs, ys, sites_list = [], [], []
        per_site = {}
        zero_total: Dict[str, int] = {}
        for site_name, fname in HEART_SITE_FILES.items():
            path = os.path.join(data_dir, fname)
            Xs_i, ys_i, zr_i = _load_heart_site_df(path)
            Xs.append(Xs_i); ys.append(ys_i)
            sites_list.append(pd.Series([site_name] * len(ys_i), dtype=object))
            per_site[site_name] = dict(n=len(ys_i), pos=int(ys_i.sum()),
                                       pos_pct=round(100.0 * float(ys_i.mean()), 2),
                                       missing=int(Xs_i.isna().sum().sum()))
            for col, cnt in zr_i.items():
                zero_total[col] = zero_total.get(col, 0) + cnt
        X = pd.concat(Xs, ignore_index=True)
        y = pd.concat(ys, ignore_index=True).astype(int)
        sites = pd.concat(sites_list, ignore_index=True)
        categorical = ["cp", "restecg", "thal"]
        numeric = [c for c in X.columns if c not in categorical]
        notes = dict(initial_records=len(y), missing=int(X.isna().sum().sum()),
                     missing_by_col={c: int(v) for c, v in X.isna().sum().items() if v},
                     zero_recoded_as_missing=zero_total, sites=per_site,
                     target="num>0 (1-4) vs 0",
                     duplicates=int(pd.concat([X, y, sites.rename("site")], axis=1).duplicated().sum()))
        return RawDataset(key, X, y, numeric, categorical, notes, sites=sites)

    path = os.path.join(data_dir, DATA_FILES[key])
    if key == "pima":
        cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
        df = pd.read_csv(path, header=None, names=cols)
        if not pd.api.types.is_numeric_dtype(df["Outcome"]):
            df = pd.read_csv(path)
            df.columns = cols
        n0 = len(df)
        zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        zeros = {c: int((df[c] == 0).sum()) for c in zero_as_missing}
        for c in zero_as_missing:
            df[c] = df[c].replace(0, np.nan)
        y = df["Outcome"].astype(int)
        X = df.drop(columns="Outcome")
        notes = dict(initial_records=n0, zero_recoded_as_missing=zeros,
                     target="Outcome (1 = diabetes)", duplicates=int(df.duplicated().sum()))
        return RawDataset(key, X, y, list(X.columns), [], notes)

    if key == "breast_cancer":
        df = pd.read_csv(path, header=None)
        n0 = len(df)
        y = df.iloc[:, 1].map({"M": 1, "B": 0}).astype(int)
        X = df.iloc[:, 2:].copy()
        X.columns = [f"f{i}" for i in range(X.shape[1])]
        notes = dict(initial_records=n0, id_column_dropped=True, target="M = 1, B = 0",
                     duplicates=int(df.iloc[:, 1:].duplicated().sum()))
        return RawDataset(key, X, y, list(X.columns), [], notes)

    if key == "kidney":
        df = pd.read_csv(path, na_values=["?", "\t?", " ", ""], dtype=str)
        df.columns = [c.strip().strip("'\"").lower() for c in df.columns]
        if "id" in df.columns:
            df = df.drop(columns="id")
        tcol = "class" if "class" in df.columns else "classification"
        for c in df.columns:
            df[c] = df[c].str.strip().str.replace("\t", "", regex=False)
        df = df.replace({"?": np.nan, "": np.nan})
        n0 = len(df)
        y = df[tcol].map(lambda v: 0 if str(v).startswith("notckd") else (1 if str(v).startswith("ckd") else np.nan))
        keep = y.notna()
        df, y = df[keep], y[keep].astype(int)
        X = df.drop(columns=tcol)
        if "wc" in X.columns:
            X = X.rename(columns={"wc": "wbcc", "rc": "rbcc"})
        numeric = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot",
                   "hemo", "pcv", "wbcc", "rbcc"]
        categorical = [c for c in X.columns if c not in numeric]
        for c in numeric:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        notes = dict(initial_records=n0, missing=int(X.isna().sum().sum()),
                     rows_with_missing=int(X.isna().any(axis=1).sum()),
                     target="ckd = 1, notckd = 0", duplicates=int(df.duplicated().sum()),
                     numeric=len(numeric), categorical=len(categorical))
        return RawDataset(key, X, y, numeric, categorical, notes)

    if key == "stroke":
        df = pd.read_csv(path)
        n0 = len(df)
        n_other = int((df["gender"] == "Other").sum())
        df = df[df["gender"] != "Other"].drop(columns="id")
        y = df["stroke"].astype(int)
        X = df.drop(columns="stroke")
        numeric = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
        categorical = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
        notes = dict(initial_records=n0, removed_gender_other=n_other,
                     bmi_missing=int(X["bmi"].isna().sum()), id_column_dropped=True,
                     target="stroke = 1", duplicates=int(df.duplicated().sum()))
        return RawDataset(key, X, y, numeric, categorical, notes)

    if key == "diabetes_130":
        # Preserve literal 'None' in max_glu_serum and A1Cresult (meaning 'not measured')
        df = pd.read_csv(path, na_values=["?"], keep_default_na=False)
        n0 = len(df)
        for col in ("encounter_id", "patient_nbr", "admission_type_id",
                    "discharge_disposition_id", "admission_source_id"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # Exclude encounters ending in death or hospice (30-day readmission impossible)
        mask_valid_discharge = ~df["discharge_disposition_id"].isin(_DIAB130_EXPIRED_HOSPICE_IDS)
        n_excluded_discharge = int((~mask_valid_discharge).sum())
        df = df[mask_valid_discharge].copy()
        # Keep first encounter per patient (dedup_patients=True) unless Pitfall P5 is explicitly enabled
        df = df.sort_values("encounter_id", kind="mergesort")
        n_before_dedup = len(df)
        if dedup_patients:
            df = df.drop_duplicates(subset="patient_nbr", keep="first").reset_index(drop=True)
            n_dropped_repeat = n_before_dedup - len(df)
            assert df["patient_nbr"].is_unique, "patient_nbr must be unique after first-encounter deduplication"
        else:
            df = df.reset_index(drop=True)
            n_dropped_repeat = 0

        y = (df["readmitted"].astype(str).str.strip() == "<30").astype(int)

        age_map = {f"[{i}-{i + 10})": float(i + 5) for i in range(0, 100, 10)}
        med_cols = [c for c in _DIAB130_MED_COLS if c in df.columns]
        med_mat = df[med_cols].astype(str)
        num_active_meds = (med_mat != "No").sum(axis=1).astype(float)
        num_med_changes = med_mat.isin(["Up", "Down"]).sum(axis=1).astype(float)

        X = pd.DataFrame(index=df.index)
        X["age_num"] = df["age"].astype(str).map(age_map)
        for c in ("time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                  "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"):
            X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        X["num_active_meds"] = num_active_meds
        X["num_med_changes"] = num_med_changes

        X["race"] = df["race"].replace({"": np.nan, "?": np.nan})
        X["gender"] = df["gender"].replace({"Unknown/Invalid": np.nan, "": np.nan, "?": np.nan})
        X["admission_type"] = df["admission_type_id"].map({1: "Emergency", 2: "Urgent", 3: "Elective"}).fillna("Other")
        X["discharge_group"] = df["discharge_disposition_id"].map({
            1: "Home", 6: "HomeHealth", 8: "HomeHealth",
            3: "Facility", 4: "Facility", 5: "Facility", 15: "Facility", 22: "Facility", 23: "Facility", 24: "Facility",
        }).fillna("Other")
        X["admission_source"] = df["admission_source_id"].map({
            7: "EmergencyRoom", 1: "PhysicianReferral", 2: "PhysicianReferral", 3: "PhysicianReferral",
            4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
            18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
        }).fillna("Other")
        X["diag_1_group"] = df["diag_1"].map(_icd9_group)
        X["diag_2_group"] = df["diag_2"].map(_icd9_group)
        X["diag_3_group"] = df["diag_3"].map(_icd9_group)
        X["max_glu_serum"] = df["max_glu_serum"].replace({"": "None"}).fillna("None")
        X["A1Cresult"] = df["A1Cresult"].replace({"": "None"}).fillna("None")
        X["insulin"] = df["insulin"].replace({"": np.nan})
        X["metformin"] = df["metformin"].replace({"": np.nan})
        X["change"] = df["change"].replace({"": np.nan})
        X["diabetesMed"] = df["diabetesMed"].replace({"": np.nan})

        numeric = [
            "age_num", "time_in_hospital", "num_lab_procedures", "num_procedures",
            "num_medications", "number_outpatient", "number_emergency",
            "number_inpatient", "number_diagnoses", "num_active_meds", "num_med_changes",
        ]
        categorical = list(_DIAB130_VOCAB.keys())
        notes = dict(
            initial_records=n0,
            excluded_expired_hospice=n_excluded_discharge,
            dropped_repeat_patient_encounters=n_dropped_repeat,
            unique_patients=int(df["patient_nbr"].nunique()),
            dedup_patients=bool(dedup_patients),
            patient_ids=df["patient_nbr"].values.astype(np.int64),
            missing=int(X.isna().sum().sum()),
            missing_by_col={c: int(v) for c, v in X.isna().sum().items() if v},
            id_columns_dropped=True,
            target="readmitted == '<30' (30-day readmission)",
            duplicates=int(pd.concat([X, y], axis=1).duplicated().sum()),
        )
        return RawDataset(key, X, y, numeric, categorical, notes)

    if key == "cdc_diabetes":
        df = pd.read_csv(path)
        n0 = len(df)
        for id_col in ("ID", "id", "Id"):
            if id_col in df.columns:
                df = df.drop(columns=id_col)
        if "Diabetes_binary" not in df.columns:
            raise ValueError(f"Expected 'Diabetes_binary' column in {path}; found {list(df.columns)}")
        missing_cols = [c for c in CDC_DIABETES_FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing expected CDC BRFSS columns: {missing_cols}")
        y = pd.to_numeric(df["Diabetes_binary"], errors="raise").astype(int)
        X = df[CDC_DIABETES_FEATURES].apply(pd.to_numeric, errors="coerce").astype(np.float32)
        notes = dict(
            initial_records=n0,
            missing=int(X.isna().sum().sum()),
            target="Diabetes_binary (1 = prediabetes/diabetes)",
            duplicates=int(pd.concat([X, y], axis=1).duplicated().sum()),
            duplicates_retained=True,
        )
        return RawDataset(key, X, y, list(CDC_DIABETES_FEATURES), [], notes)

    raise KeyError(key)


class _SafeCatImputer(BaseEstimator, TransformerMixin):
    """Per-column training-mode imputer that falls back to '__MISSING__' on all-NaN columns."""

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        stats = []
        for i in range(df.shape[1]):
            s = df.iloc[:, i].dropna()
            stats.append(str(s.mode().iloc[0]) if len(s) else "__MISSING__")
        self.statistics_ = np.array(stats, dtype=object)
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        cols = []
        for i in range(df.shape[1]):
            fill = self.statistics_[i]
            s = df.iloc[:, i].astype(object)
            cols.append(s.where(s.notna(), fill).astype(str).to_numpy(dtype=object))
        return np.column_stack(cols) if cols else np.empty((len(df), 0), dtype=object)


def encoded_dim(ds: RawDataset) -> int:
    """Model input dimension implied by the schema (no fitting)."""
    voc = CATEGORY_VOCAB.get(ds.key, {})
    return len(ds.numeric) + sum(1 if len(voc[c]) == 2 else len(voc[c]) for c in ds.categorical)


def make_preprocessor(ds: RawDataset) -> ColumnTransformer:
    """Unfitted preprocessor. MUST be fitted on training records only."""
    transformers = []
    if ds.numeric:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                                              ("sc", StandardScaler())]), ds.numeric))
    if ds.categorical:
        transformers.append(("cat", Pipeline([("imp", _SafeCatImputer()),
                                              ("oh", OneHotEncoder(categories=[CATEGORY_VOCAB[ds.key][c] for c in ds.categorical],
                                                                   drop="if_binary", handle_unknown="ignore",
                                                                   sparse_output=False))]),
                             ds.categorical))
    return ColumnTransformer(transformers)


# =============================================================================
# 3. Dirichlet label-skew partitioning
# =============================================================================
def dirichlet_label_partition(y: np.ndarray, num_clients: int, alpha: float, seed: int,
                              min_pos: int = 5, min_neg: int = 5, min_size: int = 20,
                              max_attempts: int = 1000):
    """Class-wise Dirichlet partition (Hsu et al., 2019).

    For each class c: reserve `min_c` samples per client (guarantees every client
    holds both classes), then split the remaining class-c samples with
    proportions p_c ~ Dir(alpha * 1_K). Repeated with a new draw until every
    client has >= min_size samples. Returns (list of index arrays, attempts).
    """
    y = np.asarray(y)
    classes = {1: np.where(y == 1)[0], 0: np.where(y == 0)[0]}
    mins = {1: min_pos, 0: min_neg}
    for c in (0, 1):
        if len(classes[c]) < num_clients * mins[c]:
            raise ValueError(f"class {c}: {len(classes[c])} samples < {num_clients}x{mins[c]}")
    if len(y) < num_clients * min_size:
        raise ValueError("not enough samples for min_size")
    for attempt in range(1, max_attempts + 1):
        rng = np.random.default_rng(stable_seed("partition", seed, attempt))
        parts = [[] for _ in range(num_clients)]
        for c in (0, 1):
            idx = rng.permutation(classes[c])
            m = mins[c]
            for k in range(num_clients):
                parts[k].extend(idx[k * m:(k + 1) * m])
            rest = idx[num_clients * m:]
            p = rng.dirichlet(alpha * np.ones(num_clients))
            counts = rng.multinomial(len(rest), p)
            start = 0
            for k in range(num_clients):
                parts[k].extend(rest[start:start + counts[k]])
                start += counts[k]
        if all(len(pk) >= min_size for pk in parts):
            return [np.sort(np.array(pk, dtype=int)) for pk in parts], attempt
    raise RuntimeError(f"partition failed after {max_attempts} attempts (alpha={alpha})")



DEV_EVAL_SPLIT_SEED = 20261209


def split_dev_eval(ds: RawDataset, dev_frac: float = 0.20,
                   split_seed: int = DEV_EVAL_SPLIT_SEED) -> Tuple[RawDataset, RawDataset, np.ndarray, np.ndarray]:
    """Deterministically split a RawDataset into record-disjoint dev (20%) and eval (80%) subsets.

    Stratifies jointly on (site, y) when natural site labels exist with >= 5 samples per stratum,
    otherwise stratifies on y. Guarantees zero record overlap between dev and eval partitions.
    """
    n = len(ds.y)
    idx_all = np.arange(n, dtype=int)
    y_arr = ds.y.values.astype(int)
    strat = y_arr
    if ds.sites is not None:
        joint = pd.Series(ds.sites.values.astype(str)) + "__" + pd.Series(y_arr.astype(str))
        if int(joint.value_counts().min()) >= 5:
            strat = joint.values
    eval_idx, dev_idx = train_test_split(
        idx_all, test_size=float(dev_frac), random_state=int(split_seed), stratify=strat
    )
    dev_idx = np.sort(dev_idx)
    eval_idx = np.sort(eval_idx)
    assert len(np.intersect1d(dev_idx, eval_idx)) == 0
    assert len(dev_idx) + len(eval_idx) == n

    def _subset(rows: np.ndarray, role: str) -> RawDataset:
        sub_sites = ds.sites.iloc[rows].reset_index(drop=True) if ds.sites is not None else None
        sub_notes = dict(
            ds.notes,
            partition_role=role,
            dev_eval_split_seed=int(split_seed),
            dev_frac=float(dev_frac),
            source_indices_sha256=_ids_hash(rows),
            source_n=int(n),
        )
        if "patient_ids" in ds.notes and ds.notes["patient_ids"] is not None:
            sub_notes["patient_ids"] = np.asarray(ds.notes["patient_ids"], dtype=np.int64)[rows]
        return RawDataset(
            key=ds.key,
            X=ds.X.iloc[rows].reset_index(drop=True),
            y=ds.y.iloc[rows].reset_index(drop=True),
            numeric=list(ds.numeric),
            categorical=list(ds.categorical),
            notes=sub_notes,
            sites=sub_sites,
        )

    return _subset(dev_idx, "dev"), _subset(eval_idx, "eval"), dev_idx, eval_idx


def filter_eval_by_dedup_patients(ds_nodedup: RawDataset, ds_dedup: RawDataset,
                                  dev_frac: float = 0.20,
                                  split_seed: int = DEV_EVAL_SPLIT_SEED) -> Tuple[RawDataset, np.ndarray, np.ndarray]:
    """Exclude all encounters of the 20% dedup dev-partition patients from the non-dedup table.

    Guarantees 0% patient overlap between dev tuning and the single-cohort P5 evaluation table.
    """
    _, _, dev_idx_d, _ = split_dev_eval(ds_dedup, dev_frac=dev_frac, split_seed=split_seed)
    dev_pids = np.unique(np.asarray(ds_dedup.notes["patient_ids"], dtype=np.int64)[dev_idx_d])
    all_pids = np.asarray(ds_nodedup.notes["patient_ids"], dtype=np.int64)
    eval_mask = ~np.isin(all_pids, dev_pids)
    eval_rows = np.sort(np.where(eval_mask)[0])
    assert len(np.intersect1d(all_pids[eval_rows], dev_pids)) == 0
    sub_notes = dict(
        ds_nodedup.notes,
        partition_role="eval_same_cohort_p5",
        dev_eval_split_seed=int(split_seed),
        dev_frac=float(dev_frac),
        source_indices_sha256=_ids_hash(eval_rows),
        source_n=int(len(ds_nodedup.y)),
        patient_ids=all_pids[eval_rows],
        unique_patients=int(len(np.unique(all_pids[eval_rows]))),
    )
    sub_sites = ds_nodedup.sites.iloc[eval_rows].reset_index(drop=True) if ds_nodedup.sites is not None else None
    ds_eval = RawDataset(
        key=ds_nodedup.key,
        X=ds_nodedup.X.iloc[eval_rows].reset_index(drop=True),
        y=ds_nodedup.y.iloc[eval_rows].reset_index(drop=True),
        numeric=list(ds_nodedup.numeric),
        categorical=list(ds_nodedup.categorical),
        notes=sub_notes,
        sites=sub_sites,
    )
    return ds_eval, dev_pids, eval_rows


def dirichlet_group_partition(y: np.ndarray, groups: np.ndarray, num_clients: int, alpha: float, seed: int,
                              min_pos: int, min_neg: int, min_size: int, max_attempts: int):
    """Patient-grouped Dirichlet partition: all encounters of a patient go to the same client."""
    uniq_g, inv = np.unique(groups, return_inverse=True)
    # Assign each unique patient a binary stratification label (1 if any encounter is positive)
    g_pos = np.zeros(len(uniq_g), dtype=int)
    np.maximum.at(g_pos, inv, np.asarray(y, dtype=int))
    g_parts, attempts = dirichlet_label_partition(
        g_pos, num_clients, alpha, seed,
        min_pos=max(2, min_pos // 2), min_neg=max(2, min_neg // 2),
        min_size=max(10, min_size // 2), max_attempts=max_attempts,
    )
    enc_parts = []
    for gp in g_parts:
        g_set = uniq_g[gp]
        enc_idx = np.sort(np.where(np.isin(groups, g_set))[0])
        enc_parts.append(enc_idx)
    return enc_parts, attempts


def grouped_client_split(idx: np.ndarray, y: np.ndarray, groups: np.ndarray, frac: float, seed: int):
    """Patient-grouped stratified train/val split within one client (0% patient overlap between train & val)."""
    g_sub = groups[idx]
    y_sub = np.asarray(y[idx], dtype=int)
    uniq_g, inv = np.unique(g_sub, return_inverse=True)
    g_pos = np.zeros(len(uniq_g), dtype=int)
    np.maximum.at(g_pos, inv, y_sub)
    vals, cnts = np.unique(g_pos, return_counts=True)
    n_va = int(np.ceil(len(uniq_g) * float(frac)))
    can_strat = (len(vals) >= 2) and (int(cnts.min()) >= 2) and (n_va >= len(vals)) and ((len(uniq_g) - n_va) >= len(vals))
    g_tr, g_va = train_test_split(uniq_g, test_size=frac, random_state=seed, stratify=(g_pos if can_strat else None))
    tr = np.sort(idx[np.isin(g_sub, g_tr)])
    va = np.sort(idx[np.isin(g_sub, g_va)])
    return tr, va


def stratified_client_split(idx: np.ndarray, y: np.ndarray, frac: float, seed: int):
    """Client-local stratified train/validation split (falls back cleanly if a class has <2 rows)."""
    y_sub = np.asarray(y[idx], dtype=int)
    vals, counts = np.unique(y_sub, return_counts=True)
    n_va = int(np.ceil(len(idx) * float(frac)))
    can_strat = (len(vals) >= 2) and (int(counts.min()) >= 2) and (n_va >= len(vals)) and ((len(idx) - n_va) >= len(vals))
    tr, va = train_test_split(idx, test_size=frac, random_state=seed, stratify=(y_sub if can_strat else None))
    return np.sort(tr), np.sort(va)


# =============================================================================
# 4. Model, losses, metrics, thresholds
# =============================================================================
class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(d: int) -> int:
    return 64 * d + 64 + 64 * 32 + 32 + 32 + 1


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017), mean over local samples.

    L = -(1/|D_k|) * sum_i a_t (1 - p_t)^gamma log(p_t),
    a_t = a_pos for y=1 and (1 - a_pos) for y=0.
    a_pos is computed from the CLIENT'S OWN labels: a_pos = n_neg,k / n_k,
    so no global class statistics are needed.
    """

    def __init__(self, gamma: float, a_pos: float):
        super().__init__()
        self.gamma, self.a_pos = gamma, a_pos

    def forward(self, logits, y):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p_t = torch.exp(-bce)
        a_t = torch.where(y > 0.5, torch.full_like(y, self.a_pos), torch.full_like(y, 1 - self.a_pos))
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


def make_loss(kind: str, y_local: np.ndarray, gamma: float = 2.0,
              device: Optional[torch.device] = None) -> nn.Module:
    n_pos = float((y_local == 1).sum()); n = float(len(y_local)); n_neg = n - n_pos
    if kind == "bce":
        loss_fn: nn.Module = nn.BCEWithLogitsLoss()
    elif kind == "wbce":
        pos_w = torch.tensor(n_neg / max(n_pos, 1.0), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    elif kind == "focal":
        loss_fn = FocalLoss(gamma, n_neg / n)
    else:
        raise ValueError(kind)
    return loss_fn.to(device) if device is not None else loss_fn


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width Expected Calibration Error (ECE) on [0, 1]."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0 or not np.all(np.isfinite(p)):
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Logistic calibration slope (ideal=1.0) and intercept (ideal=0.0) on log-odds."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=np.float64)
    if len(y_arr) < 10 or len(np.unique(y_arr)) < 2 or not np.all(np.isfinite(p_arr)):
        return float("nan"), float("nan")
    z = _safe_logit(p_arr)
    if float(np.std(z)) < 1e-8:
        return float("nan"), float("nan")
    try:
        lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
        lr.fit(z.reshape(-1, 1), y_arr)
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except Exception:
        return float("nan"), float("nan")


def fit_platt_calibrator(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, float]:
    """Fit Platt/logistic recalibration (slope, intercept) strictly on VALIDATION predictions."""
    slope, intercept = calibration_slope_intercept(y_val, p_val)
    if not (np.isfinite(slope) and np.isfinite(intercept)) or slope <= 0.0:
        return 1.0, 0.0
    return float(slope), float(intercept)


def apply_platt_calibrator(p: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Apply frozen validation-fitted Platt parameters to probability vector `p`."""
    z = _safe_logit(p)
    m = np.clip(float(intercept) + float(slope) * z, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-m))).astype(np.float32)


def partition_test_by_site(y_te: np.ndarray, parts_tr: List[np.ndarray], y_tr: np.ndarray,
                           seed: int) -> List[np.ndarray]:
    """Assign outer test indices to K clients matching each client's class-conditional training proportions."""
    K = len(parts_tr)
    y_te = np.asarray(y_te, dtype=int)
    y_tr = np.asarray(y_tr, dtype=int)
    rng = np.random.default_rng(int(seed))
    client_te: List[List[int]] = [[] for _ in range(K)]
    for c in (0, 1):
        te_c = rng.permutation(np.where(y_te == c)[0])
        if len(te_c) == 0:
            continue
        counts_tr = np.array([int((y_tr[p] == c).sum()) for p in parts_tr], dtype=np.float64)
        probs = (counts_tr / counts_tr.sum()) if counts_tr.sum() > 0 else np.full(K, 1.0 / K)
        raw = probs * len(te_c)
        alloc = np.floor(raw).astype(int)
        rem = len(te_c) - int(alloc.sum())
        if rem > 0:
            order = np.argsort(-(raw - alloc), kind="mergesort")
            alloc[order[:rem]] += 1
        start = 0
        for k in range(K):
            end = start + int(alloc[k])
            if end > start:
                client_te[k].extend(te_c[start:end].tolist())
            start = end
    return [np.sort(np.array(arr, dtype=int)) for arr in client_te]


def metrics_from_probs(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    pred = (p_arr >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    f2 = 5 * prec * sens / (4 * prec + sens) if 4 * prec + sens else 0.0
    denom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (float(tp) * tn - float(fp) * fn) / denom if denom > 0 else 0.0
    brier = float(np.mean((p_arr - y) ** 2)) if len(y) and np.all(np.isfinite(p_arr)) else np.nan
    ece = expected_calibration_error(y, p_arr, n_bins=10)
    c_slope, c_int = calibration_slope_intercept(y, p_arr)
    out = dict(Accuracy=(tp + tn) / len(y) if len(y) else np.nan,
               BalancedAccuracy=0.5 * (sens + spec), Precision=prec,
               Recall=sens, Specificity=spec, F1=f1, F2=f2, MCC=mcc,
               Brier=brier, ECE=ece, CalSlope=c_slope, CalIntercept=c_int,
               PredStd=(float(np.std(p_arr)) if len(p_arr) and np.all(np.isfinite(p_arr)) else np.nan),
               FracPosPred=(float(np.mean(pred)) if len(pred) else np.nan),
               TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn), Threshold=float(thr), n_test=len(y))
    if len(np.unique(y)) == 2:
        out["ROC_AUC"] = roc_auc_score(y, p_arr)
        out["PR_AUC"] = average_precision_score(y, p_arr)
    else:
        out["ROC_AUC"] = out["PR_AUC"] = np.nan
    return out


def select_threshold(y_val: np.ndarray, p_val: np.ndarray, grid, objective="mcc", min_recall=0.0) -> float:
    """Threshold chosen on VALIDATION data only. Ties -> closest to 0.5.

    Supported objectives:
      * 'mcc': maximize Matthews correlation coefficient (unified primary rule)
      * 'f1' / 'f2': maximize F1 or F2 score
      * 'fixed_sensitivity': maximize specificity subject to recall >= min_recall
        (defaults to min_recall = 0.80 if min_recall <= 0.0)
    """
    y_val = np.asarray(y_val).astype(int)
    p_val = np.asarray(p_val, dtype=float)
    if objective not in ("mcc", "f1", "f2", "fixed_sensitivity"):
        raise ValueError(f"Unsupported threshold objective: {objective!r}")
    eff_min_rec = (0.80 if min_recall <= 0.0 else float(min_recall)) if objective == "fixed_sensitivity" else float(min_recall)
    best, best_s, best_d = 0.5, -2.0, 1.0
    pos = y_val == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_val) - n_pos
    candidates = []
    for t in grid:
        pred = p_val >= t
        tp = int(np.sum(pred & pos))
        fp = int(np.sum(pred & ~pos))
        fn = n_pos - tp
        tn = n_neg - fp
        rec = tp / n_pos if n_pos else 0.0
        spec = tn / n_neg if n_neg else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        if objective == "mcc":
            denom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
            s = (float(tp) * tn - float(fp) * fn) / denom if denom > 0 else 0.0
        elif objective == "f2":
            s = 5 * prec * rec / (4 * prec + rec) if (4 * prec + rec) else 0.0
        elif objective == "f1":
            s = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        else:  # fixed_sensitivity: maximize specificity at target recall
            s = spec
        candidates.append((float(t), float(s), float(rec)))
    pool = [c for c in candidates if c[2] >= eff_min_rec]
    if not pool:
        # Fallback if no threshold reaches eff_min_rec: maximize recall, then score
        max_rec = max(c[2] for c in candidates)
        pool = [c for c in candidates if abs(c[2] - max_rec) <= 1e-12]
    for t, s, _ in pool:
        d = abs(t - 0.5)
        if s > best_s + 1e-12 or (abs(s - best_s) <= 1e-12 and d < best_d):
            best, best_s, best_d = t, s, d
    return float(best)


# =============================================================================
# 5. Federated training core (CPU & deterministic GPU)
# =============================================================================
def _flat(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _set_flat(model: nn.Module, vec: torch.Tensor):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[i:i + n].to(device=p.device, dtype=p.dtype).view_as(p))
            i += n


def _predict(model: nn.Module, X: torch.Tensor, batch_size: int = 65536) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n <= batch_size:
        with torch.no_grad():
            return torch.sigmoid(model(X.to(device=dev, dtype=torch.float32))).detach().cpu().numpy()
    chunks = []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            xb = X[s:s + batch_size].to(device=dev, dtype=torch.float32)
            chunks.append(torch.sigmoid(model(xb)).detach().cpu().numpy())
    return np.concatenate(chunks)


@dataclass
class Client:
    Xtr: torch.Tensor
    ytr: torch.Tensor
    Xva: torch.Tensor
    yva: torch.Tensor
    loss_fn: nn.Module

    def is_on(self, device: torch.device) -> bool:
        if self.Xtr.device != device or self.Xtr.dtype != torch.float32:
            return False
        return all(b.device == device for b in self.loss_fn.buffers())

    def to(self, device: torch.device) -> "Client":
        return Client(
            Xtr=self.Xtr.to(device=device, dtype=torch.float32),
            ytr=self.ytr.to(device=device, dtype=torch.float32),
            Xva=self.Xva.to(device=device, dtype=torch.float32),
            yva=self.yva.to(device=device, dtype=torch.float32),
            loss_fn=copy.deepcopy(self.loss_fn).to(device),
        )


def local_train(model: nn.Module, client: Client, global_vec: torch.Tensor, cfg: Config,
                gen: torch.Generator, mu: float = 0.0) -> int:
    """E local epochs of Adam on the client objective. Returns number of local steps.

    Objective: F_k(w) + (mu/2) * ||w - w_t||_2^2   (squared L2, FedProx eq.)
    Local Adam optimizer state (first/second moments) is freshly initialized (reset)
    at the start of every communication round (cfg.reset_local_opt_state=True).
    Shuffling uses the CPU generator `gen`; tensors remain resident on `model`'s device.
    """
    if not cfg.reset_local_opt_state:
        raise NotImplementedError("Persistent cross-round client Adam state is not supported.")
    model.train()
    dev = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = client.Xtr.shape[0]
    steps = 0
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    if mu > 0:
        g_vec = global_vec.to(device=dev, dtype=torch.float32)
        g_chunks = [c.view_as(p) for c, p in zip(torch.split(g_vec, sizes), params)]
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, generator=gen)
        if dev.type != "cpu":
            perm = perm.to(dev)
        X_ep = client.Xtr[perm]
        y_ep = client.ytr[perm]
        for s in range(0, n, cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = client.loss_fn(model(X_ep[s:s + cfg.batch_size]), y_ep[s:s + cfg.batch_size])
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(params, g_chunks))
                loss = loss + 0.5 * mu * prox
            loss.backward()
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            steps += 1
    return steps


def local_train_sgd(model: nn.Module, client: Client, cfg: Config, gen: torch.Generator,
                    correction: Optional[torch.Tensor] = None) -> int:
    """E local epochs of plain SGD (no momentum, no weight decay), used by SCAFFOLD and FedAvg-SGD.

    Each step: g = clip(grad F_k(w; batch), max_grad_norm); w <- w - lr * (g + correction),
    with correction = c - c_k for SCAFFOLD and None (zero) for FedAvg-SGD.
    """
    model.train()
    dev = next(model.parameters()).device
    params = list(model.parameters())
    sizes = [p.numel() for p in params]
    corr = list(torch.split(correction.to(device=dev, dtype=torch.float32), sizes)) if correction is not None else None
    n = client.Xtr.shape[0]
    steps = 0
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, generator=gen)
        if dev.type != "cpu":
            perm = perm.to(dev)
        X_ep = client.Xtr[perm]
        y_ep = client.ytr[perm]
        for s in range(0, n, cfg.batch_size):
            model.zero_grad(set_to_none=True)
            client.loss_fn(model(X_ep[s:s + cfg.batch_size]), y_ep[s:s + cfg.batch_size]).backward()
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            with torch.no_grad():
                for i, p in enumerate(params):
                    upd = p.grad if corr is None else p.grad + corr[i].view_as(p)
                    p.add_(upd, alpha=-cfg.sgd_lr)
            steps += 1
    return steps


def federated_val_probs(model: nn.Module, clients: List["Client"]) -> Tuple[np.ndarray, np.ndarray]:
    """Pooled client-local validation predictions.

    Equivalent to each client reporting per-threshold confusion counts on its own
    validation split and the server summing them (no raw data leaves a client).
    """
    ps, ys = [], []
    for c in clients:
        ps.append(_predict(model, c.Xva))
        ys.append(c.yva.detach().cpu().numpy())
    return np.concatenate(ps), np.concatenate(ys)


def run_federated(alg: str, clients: List[Client], d: int, init_vec: torch.Tensor,
                  cfg: Config, run_seed: int, log_rounds: bool = True,
                  collect_round_states: bool = False):
    """Run one FL algorithm on client TRAINING data. Returns (final_model, history_rows, extra).

    No test data is passed to this function. Per-round history and round selection
    use clients' local VALIDATION splits only (pooled predictions, size-weighted loss).
    Supports full (client_fraction=1.0) and partial client participation per round.
    """
    dev = resolve_device(cfg.device)
    configure_runtime(dev, cfg.deterministic)
    clients_dev = [c if c.is_on(dev) else c.to(dev) for c in clients]
    K = len(clients_dev)
    if not (0.0 < float(cfg.client_fraction) <= 1.0):
        raise ValueError(f"client_fraction must be in (0, 1], got {cfg.client_fraction}")
    m_part = K if float(cfg.client_fraction) >= 1.0 else max(1, int(round(float(cfg.client_fraction) * K)))

    sizes = np.array([c.Xtr.shape[0] for c in clients_dev], dtype=float)
    p_np = sizes / sizes.sum()
    p = torch.tensor(p_np, dtype=torch.float32, device=dev)
    w = init_vec.to(device=dev, dtype=torch.float32).clone()
    model = MLP(d).to(dev)
    P = w.numel()
    mu = 0.0
    if alg == "FedProx":
        mu = float(cfg.fedprox_mu)
    elif alg.startswith("FedProx("):
        mu = float(alg[len("FedProx("):-1])
    m_s = torch.zeros(P, dtype=torch.float32, device=dev)
    v_s = torch.full((P,), cfg.server_tau ** 2, dtype=torch.float32, device=dev)
    c_glob = torch.zeros(P, dtype=torch.float32, device=dev)
    c_loc = [torch.zeros(P, dtype=torch.float32, device=dev) for _ in range(K)]
    afp_mu = np.full(K, cfg.afp_mu0)
    hist, afp_log, scaf_log = [], [], []
    # Keep shuffling generators strictly on CPU so batch order is identical on CPU and GPU.
    gens = [torch.Generator().manual_seed(stable_seed("batches", run_seed, k)) for k in range(K)]
    if cfg.round_selection_metric not in ("pr_auc", "roc_auc", "val_loss"):
        raise ValueError(f"Unsupported round_selection_metric: {cfg.round_selection_metric!r}")
    bytes_per_vec = 4 * P
    comm_bytes = 0
    vsizes = np.array([c.Xva.shape[0] for c in clients_dev], dtype=float)
    minimize_sel = cfg.round_selection_metric == "val_loss"
    best_score = np.inf if minimize_sel else -np.inf
    best_vec: Optional[torch.Tensor] = None
    best_round = cfg.rounds
    round_states: List[torch.Tensor] = []
    taus: List[int] = []

    for r in range(1, cfg.rounds + 1):
        if m_part == K:
            sel = list(range(K))
            p_s_np = p_np
            p_s = p
        else:
            rng_p = np.random.default_rng(stable_seed("participate", run_seed, r))
            sel = sorted(int(i) for i in rng_p.choice(K, size=m_part, replace=False))
            p_s_np = sizes[sel] / sizes[sel].sum()
            p_s = torch.tensor(p_s_np, dtype=torch.float32, device=dev)

        new_vecs, taus, drifts = [], [], []
        dc_sum = torch.zeros(P, dtype=torch.float32, device=dev)
        for k in sel:
            cl = clients_dev[k]
            _set_flat(model, w)
            seed_dropout(stable_seed("dropout", run_seed, r, k), dev)
            if alg in SGD_ALGORITHMS:
                corr = (c_glob - c_loc[k]) if alg == "SCAFFOLD" else None
                tau = local_train_sgd(model, cl, cfg, gens[k], correction=corr)
            else:
                this_mu = float(afp_mu[k]) if alg == "AdaptiveFedProx" else mu
                tau = local_train(model, cl, w, cfg, gens[k], mu=this_mu)
            wk = _flat(model)
            new_vecs.append(wk); taus.append(tau)
            drifts.append(float(torch.linalg.vector_norm(wk - w).item()))
            if alg == "SCAFFOLD":
                c_new = c_loc[k] - c_glob + (w - wk) / (tau * cfg.sgd_lr)
                dc_sum += c_new - c_loc[k]
                c_loc[k] = c_new
            comm_bytes += 2 * bytes_per_vec * (2 if alg == "SCAFFOLD" else 1)
            if alg == "AdaptiveFedProx":
                comm_bytes += 4

        W = torch.stack(new_vecs)                                # |S| x P
        if alg in ("FedAvg", "FedProx", "AdaptiveFedProx") or alg.startswith("FedProx("):
            w = (p_s[:, None] * W).sum(0)
        elif alg in SGD_ALGORITHMS:
            w = w + 1.0 * (W - w).mean(0)
            if alg == "SCAFFOLD":
                c_glob = c_glob + dc_sum / K                     # canonical partial-participation update
                scaf_log.append(dict(Round=r, c_norm=float(torch.linalg.vector_norm(c_glob).item())))
        elif alg in ("FedAdam", "FedYogi"):
            delta = (p_s[:, None] * (W - w)).sum(0)
            m_s = cfg.server_beta1 * m_s + (1 - cfg.server_beta1) * delta
            if alg == "FedAdam":
                v_s = cfg.server_beta2 * v_s + (1 - cfg.server_beta2) * delta ** 2
            else:
                v_s = v_s - (1 - cfg.server_beta2) * delta ** 2 * torch.sign(v_s - delta ** 2)
            w = w + cfg.server_lr * m_s / (torch.sqrt(v_s) + cfg.server_tau)
        elif alg == "FedNova":
            tau_t = torch.tensor(taus, dtype=torch.float32, device=dev)
            d_norm = (w - W) / tau_t[:, None]
            tau_eff = float((p_s * tau_t).sum().item())
            w = w - tau_eff * (p_s[:, None] * d_norm).sum(0)
        else:
            raise ValueError(alg)

        if not torch.isfinite(w).all():
            if log_rounds:
                hist.append(dict(Round=r, ValROC_AUC=np.nan, ValPR_AUC=np.nan,
                                 ValAccuracy05=np.nan, ValLoss=np.nan, MeanDrift=np.nan))
            break

        if alg == "AdaptiveFedProx":
            D_s = np.array(drifts)
            D_bar = float((p_s_np * D_s).sum())
            rel_s = np.clip(D_s / max(D_bar, 1e-12), 0.0, cfg.afp_clip)
            D_full = np.full(K, np.nan); rel_full = np.full(K, np.nan)
            for idx_i, k in enumerate(sel):
                D_full[k] = D_s[idx_i]; rel_full[k] = rel_s[idx_i]
            afp_log.append(dict(Round=r, **{f"D_{k}": D_full[k] for k in range(K)},
                                **{f"mu_used_{k}": afp_mu[k] for k in range(K)},
                                **{f"rel_{k}": rel_full[k] for k in range(K)}))
            for idx_i, k in enumerate(sel):
                afp_mu[k] = cfg.afp_mu0 * (1.0 + cfg.afp_lambda * rel_s[idx_i])

        if collect_round_states:
            round_states.append(w.detach().cpu().clone())

        if log_rounds or cfg.select_best_round:
            _set_flat(model, w)
            pv, yv = federated_val_probs(model, clients_dev)
            model.eval()
            with torch.no_grad():
                vl = [float(c.loss_fn(model(c.Xva), c.yva).item()) for c in clients_dev]
            val_loss = float(np.dot(vsizes / vsizes.sum(), vl))
            yv_int = yv.astype(int)
            ok = bool(np.all(np.isfinite(pv))) and (len(np.unique(yv_int)) == 2)
            val_roc = float(roc_auc_score(yv_int, pv)) if ok else np.nan
            val_pr = float(average_precision_score(yv_int, pv)) if ok else np.nan
            if log_rounds:
                hist.append(dict(Round=r,
                                 ValROC_AUC=val_roc,
                                 ValPR_AUC=val_pr,
                                 ValAccuracy05=float(((pv >= 0.5).astype(int) == yv_int).mean()) if np.all(np.isfinite(pv)) else np.nan,
                                 ValLoss=val_loss,
                                 MeanDrift=float(np.mean(drifts))))
            if cfg.select_best_round:
                cur = val_loss if minimize_sel else (val_pr if cfg.round_selection_metric == "pr_auc" else val_roc)
                if np.isfinite(cur):
                    improved = (cur < best_score - 1e-12) if minimize_sel else (cur > best_score + 1e-12)
                    if improved or best_vec is None:
                        best_score = cur
                        best_vec = w.clone()
                        best_round = r

    if cfg.select_best_round and best_vec is not None:
        _set_flat(model, best_vec)
        selected_round = best_round
        selected_val_score = float(best_score)
    else:
        _set_flat(model, w)
        selected_round = cfg.rounds
        selected_val_score = float(best_score) if np.isfinite(best_score) else np.nan
    extra = dict(comm_MB=comm_bytes / 1e6, mean_local_steps=float(np.mean(taus)) if taus else 0.0,
                 afp_log=afp_log, scaffold_log=scaf_log, local_steps=list(taus), device=str(dev),
                 selected_round=int(selected_round), selected_val_score=selected_val_score,
                 round_selection_metric=cfg.round_selection_metric,
                 round_states=round_states)
    return model, hist, extra


@dataclass
class FedXGBEnsemble:
    """Horizontal tree-bagging federated XGBoost ensemble (Flower/NVFLARE bagging protocol).

    Global margin after R rounds: F^R(x) = base_logit + sum_{r=1}^R sum_{(w_k, f_k) in S_r} w_k * f_k(x).
    Supports both full and partial participation per round.
    """
    base_logit: float
    rounds: List[List[Tuple[float, object]]]  # list[round] of (weight, xgboost.Booster)

    def predict_margin(self, X: np.ndarray, up_to_round: Optional[int] = None) -> np.ndarray:
        import xgboost as xgb
        X_arr = np.asarray(X, dtype=np.float32)
        dmat = xgb.DMatrix(X_arr)
        margin = np.full(X_arr.shape[0], self.base_logit, dtype=np.float64)
        n_r = len(self.rounds) if up_to_round is None else min(int(up_to_round), len(self.rounds))
        for r in range(n_r):
            for w_k, bst in self.rounds[r]:
                margin += float(w_k) * bst.predict(dmat, output_margin=True).astype(np.float64)
        return margin

    def predict_proba(self, X: np.ndarray, up_to_round: Optional[int] = None) -> np.ndarray:
        m = np.clip(self.predict_margin(X, up_to_round=up_to_round), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-m))).astype(np.float32)

    def truncate(self, n_rounds: int) -> "FedXGBEnsemble":
        return FedXGBEnsemble(self.base_logit, list(self.rounds[:int(n_rounds)]))


def run_federated_xgboost(clients: List[Client], cfg: Config, run_seed: int,
                          log_rounds: bool = True, collect_round_states: bool = False):
    """Run horizontal bagging Federated XGBoost on client TRAINING data only.

    No test data is passed to this function. Per-round history and round selection
    use pooled client-VALIDATION predictions only.
    """
    import xgboost as xgb
    if cfg.round_selection_metric not in ("pr_auc", "roc_auc", "val_loss"):
        raise ValueError(f"Unsupported round_selection_metric: {cfg.round_selection_metric!r}")
    K = len(clients)
    if not (0.0 < float(cfg.client_fraction) <= 1.0):
        raise ValueError(f"client_fraction must be in (0, 1], got {cfg.client_fraction}")
    m_part = K if float(cfg.client_fraction) >= 1.0 else max(1, int(round(float(cfg.client_fraction) * K)))

    Xtrs = [c.Xtr.detach().cpu().numpy().astype(np.float32) for c in clients]
    ytrs = [c.ytr.detach().cpu().numpy().astype(np.float32) for c in clients]
    Xvas = [c.Xva.detach().cpu().numpy().astype(np.float32) for c in clients]
    yvas = [c.yva.detach().cpu().numpy().astype(np.float32) for c in clients]

    sizes = np.array([len(y) for y in ytrs], dtype=np.float64)
    p_np = sizes / sizes.sum()
    vsizes = np.array([len(y) for y in yvas], dtype=np.float64)

    pos_rate = float(np.clip(sum(float(y.sum()) for y in ytrs) / sizes.sum(), 1e-6, 1.0 - 1e-6))
    base_logit = float(np.log(pos_rate / (1.0 - pos_rate)))

    tr_margins = [np.full(len(y), base_logit, dtype=np.float64) for y in ytrs]
    va_margins = [np.full(len(y), base_logit, dtype=np.float64) for y in yvas]
    dtr_eval = [xgb.DMatrix(X) for X in Xtrs]
    dva_eval = [xgb.DMatrix(X) for X in Xvas]
    yv_all = np.concatenate(yvas).astype(int)

    rounds_boosters: List[List[Tuple[float, object]]] = []
    hist = []
    comm_bytes = 0
    accum_model_bytes = 0

    minimize_sel = cfg.round_selection_metric == "val_loss"
    best_score = np.inf if minimize_sel else -np.inf
    best_round = cfg.rounds

    for r in range(1, cfg.rounds + 1):
        if m_part == K:
            sel = list(range(K))
            p_s_np = p_np
        else:
            rng_p = np.random.default_rng(stable_seed("participate", run_seed, r))
            sel = sorted(int(i) for i in rng_p.choice(K, size=m_part, replace=False))
            p_s_np = sizes[sel] / sizes[sel].sum()

        comm_bytes += len(sel) * accum_model_bytes
        round_entries: List[Tuple[float, object]] = []
        round_upload_bytes = 0
        for idx_i, k in enumerate(sel):
            dtr_k = xgb.DMatrix(Xtrs[k], label=ytrs[k])
            dtr_k.set_base_margin(tr_margins[k].astype(np.float32))
            spw_cfg = cfg.fedxgb_scale_pos_weight
            if isinstance(spw_cfg, str) and spw_cfg.lower() == "balanced":
                n_pos_k = float((ytrs[k] == 1).sum())
                spw_k = float((len(ytrs[k]) - n_pos_k) / max(n_pos_k, 1.0))
            else:
                spw_k = float(1.0 if spw_cfg is None else spw_cfg)
            params = {
                "objective": "binary:logistic",
                "base_score": 0.5,
                "tree_method": "hist",
                "eta": float(cfg.fedxgb_lr),
                "max_depth": int(cfg.fedxgb_max_depth),
                "min_child_weight": float(cfg.fedxgb_min_child_weight),
                "reg_lambda": float(cfg.fedxgb_reg_lambda),
                "scale_pos_weight": spw_k,
                "nthread": 1,
                "verbosity": 0,
                "seed": stable_seed("fedxgb", run_seed, r, k),
            }
            bst = xgb.train(params, dtr_k, num_boost_round=int(cfg.fedxgb_local_rounds))
            round_entries.append((float(p_s_np[idx_i]), bst))
            n_bytes = len(bst.save_raw(raw_format="ubj"))
            comm_bytes += n_bytes
            round_upload_bytes += n_bytes

        accum_model_bytes += round_upload_bytes
        rounds_boosters.append(round_entries)

        for k in range(K):
            delta_tr = np.zeros(len(ytrs[k]), dtype=np.float64)
            delta_va = np.zeros(len(yvas[k]), dtype=np.float64)
            for wj, bst in round_entries:
                delta_tr += wj * bst.predict(dtr_eval[k], output_margin=True).astype(np.float64)
                delta_va += wj * bst.predict(dva_eval[k], output_margin=True).astype(np.float64)
            tr_margins[k] += delta_tr
            va_margins[k] += delta_va

        if log_rounds or cfg.select_best_round:
            pv_parts = [1.0 / (1.0 + np.exp(-np.clip(m, -30.0, 30.0))) for m in va_margins]
            pv = np.concatenate(pv_parts)
            vl = []
            for pv_k, yv_k in zip(pv_parts, yvas):
                pc = np.clip(pv_k, 1e-7, 1.0 - 1e-7)
                vl.append(float(-np.mean(yv_k * np.log(pc) + (1.0 - yv_k) * np.log(1.0 - pc))))
            val_loss = float(np.dot(vsizes / vsizes.sum(), vl))
            ok = bool(np.all(np.isfinite(pv))) and (len(np.unique(yv_all)) == 2)
            val_roc = float(roc_auc_score(yv_all, pv)) if ok else np.nan
            val_pr = float(average_precision_score(yv_all, pv)) if ok else np.nan
            if log_rounds:
                hist.append(dict(
                    Round=r, ValROC_AUC=val_roc, ValPR_AUC=val_pr,
                    ValAccuracy05=float(((pv >= 0.5).astype(int) == yv_all).mean()) if np.all(np.isfinite(pv)) else np.nan,
                    ValLoss=val_loss, MeanDrift=np.nan,
                ))
            if cfg.select_best_round:
                cur = val_loss if minimize_sel else (val_pr if cfg.round_selection_metric == "pr_auc" else val_roc)
                if np.isfinite(cur):
                    improved = (cur < best_score - 1e-12) if minimize_sel else (cur > best_score + 1e-12)
                    if improved or r == 1:
                        best_score = cur
                        best_round = r

    full_ens = FedXGBEnsemble(base_logit=base_logit, rounds=rounds_boosters)
    sel_round = int(best_round) if cfg.select_best_round else int(cfg.rounds)
    sel_ens = full_ens.truncate(sel_round) if cfg.select_best_round else full_ens
    extra = dict(
        comm_MB=comm_bytes / 1e6,
        mean_local_steps=float(cfg.fedxgb_local_rounds),
        afp_log=[], scaffold_log=[], local_steps=[int(cfg.fedxgb_local_rounds)] * K,
        device="cpu",
        selected_round=sel_round,
        selected_val_score=float(best_score) if np.isfinite(best_score) else np.nan,
        round_selection_metric=cfg.round_selection_metric,
        round_states=[],
        full_ensemble=full_ens if collect_round_states else None,
    )
    return sel_ens, hist, extra


def _make_tabpfn_v2(device: torch.device, seed: int, n_estimators: int = 4):
    """Instantiate TabPFN v2 classifier across tabpfn 2.x and 3.x releases."""
    from tabpfn import TabPFNClassifier
    dev_str = "cuda" if device.type == "cuda" else "cpu"
    kwargs = dict(device=dev_str, n_estimators=int(n_estimators), random_state=int(seed))
    if hasattr(TabPFNClassifier, "create_default_for_version"):
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kwargs)
    return TabPFNClassifier(**kwargs)


# =============================================================================
# 6. Centralized baselines
# =============================================================================
def train_central_mlp(Xtr, ytr, Xva, yva, d, init_vec, cfg: Config, seed: int, state_log: Optional[List[torch.Tensor]] = None):
    dev = resolve_device(cfg.device)
    configure_runtime(dev, cfg.deterministic)
    Xtr = Xtr.to(device=dev, dtype=torch.float32)
    ytr = ytr.to(device=dev, dtype=torch.float32)
    Xva = Xva.to(device=dev, dtype=torch.float32)
    yva = yva.to(device=dev, dtype=torch.float32)
    model = MLP(d).to(dev)
    _set_flat(model, init_vec.to(device=dev, dtype=torch.float32))
    loss_fn = make_loss(cfg.loss, ytr.detach().cpu().numpy(), cfg.focal_gamma, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(stable_seed("central", seed))
    seed_dropout(stable_seed("central-dropout", seed), dev)
    if cfg.round_selection_metric not in ("pr_auc", "roc_auc", "val_loss"):
        raise ValueError(f"Unsupported round_selection_metric: {cfg.round_selection_metric!r}")
    minimize_sel = cfg.round_selection_metric == "val_loss"
    best = np.inf if minimize_sel else -np.inf
    best_state, bad = None, 0
    yva_np = yva.detach().cpu().numpy().astype(int)
    has_two_classes = len(np.unique(yva_np)) == 2
    n = Xtr.shape[0]
    epochs_run = 0
    for ep in range(cfg.central_max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        if dev.type != "cpu":
            perm = perm.to(dev)
        X_ep = Xtr[perm]
        y_ep = ytr[perm]
        for s in range(0, n, cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_ep[s:s + cfg.batch_size]), y_ep[s:s + cfg.batch_size]); loss.backward()
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
        epochs_run = ep + 1
        if state_log is not None:
            state_log.append(_flat(model).detach().cpu().clone())
        model.eval()
        if minimize_sel or not has_two_classes:
            with torch.no_grad():
                cur = float(loss_fn(model(Xva), yva).item())
            improved = np.isfinite(cur) and (cur < best - 1e-6) if minimize_sel else (np.isfinite(cur) and (-cur > best + 1e-6))
            cur_val = cur if minimize_sel else -cur
        else:
            pv = _predict(model, Xva)
            if np.all(np.isfinite(pv)):
                cur_val = float(average_precision_score(yva_np, pv)) if cfg.round_selection_metric == "pr_auc" else float(roc_auc_score(yva_np, pv))
                improved = cur_val > best + 1e-6
            else:
                cur_val, improved = np.nan, False
        if improved or (best_state is None and np.isfinite(cur_val)):
            best, best_state, bad = cur_val, _flat(model).clone(), 0
        else:
            bad += 1
            if bad >= cfg.central_patience:
                break
    if best_state is not None:
        _set_flat(model, best_state)
    return model, epochs_run


def classical_models(seed: int, overrides: Optional[Dict[str, Dict[str, object]]] = None,
                     y_train: Optional[np.ndarray] = None):
    from xgboost import XGBClassifier
    ov = overrides or {}
    lr_kw = dict(max_iter=2000, random_state=seed)
    lr_kw.update(ov.get("LogisticRegression", {}))
    rf_kw = dict(n_estimators=200, random_state=seed, n_jobs=1)
    rf_kw.update(ov.get("RandomForest", {}))
    xgb_kw = dict(eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    xgb_kw.update(ov.get("XGBoost", {}))
    spw = xgb_kw.get("scale_pos_weight", 1.0)
    if isinstance(spw, str) and spw.lower() == "balanced":
        if y_train is not None and len(y_train) > 0:
            y_arr = np.asarray(y_train, dtype=int)
            n_pos = float((y_arr == 1).sum())
            xgb_kw["scale_pos_weight"] = float((len(y_arr) - n_pos) / max(n_pos, 1.0))
        else:
            xgb_kw["scale_pos_weight"] = 1.0
    elif spw is None:
        xgb_kw["scale_pos_weight"] = 1.0
    return {
        "LogisticRegression": LogisticRegression(**lr_kw),
        "RandomForest": RandomForestClassifier(**rf_kw),
        "XGBoost": XGBClassifier(**xgb_kw),
    }


def _apply_cfg_override(cfg: Config, overrides: Optional[Dict[str, Dict[str, object]]], *names: str) -> Config:
    """Return a copy of `cfg` updated with the first matching override dict in `names`."""
    if not overrides:
        return cfg
    for name in names:
        if name in overrides and overrides[name]:
            valid = {k: v for k, v in overrides[name].items() if hasattr(cfg, k)}
            return replace(cfg, **valid)
    return cfg


def _classical_override_map(overrides: Optional[Dict[str, Dict[str, object]]], suffix: str = "") -> Dict[str, Dict[str, object]]:
    """Extract classical-model hyperparameter dicts, preferring suffixed keys (e.g. 'XGBoost-Parity')."""
    if not overrides:
        return {}
    out: Dict[str, Dict[str, object]] = {}
    for base_name in ("LogisticRegression", "RandomForest", "XGBoost"):
        if suffix and f"{base_name}{suffix}" in overrides:
            out[base_name] = dict(overrides[f"{base_name}{suffix}"])
        elif base_name in overrides:
            out[base_name] = dict(overrides[base_name])
    return out


# =============================================================================
# 7. One outer split = one experimental unit
# =============================================================================
def _ids_hash(rows: np.ndarray) -> str:
    """Deterministic digest of a sorted index set for record-set parity audits."""
    arr = np.sort(np.asarray(rows, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def fit_preprocessor(ds: RawDataset, fit_rows: np.ndarray) -> ColumnTransformer:
    """Fit imputation/scaling on the given (training) dataset rows only."""
    return make_preprocessor(ds).fit(ds.X.iloc[fit_rows])


def _tx(pre: ColumnTransformer, ds: RawDataset, rows: np.ndarray) -> np.ndarray:
    return pre.transform(ds.X.iloc[rows]).astype(np.float32)


def _select_checkpoint_on_eval(states: List[torch.Tensor], d: int, X_eval_t: torch.Tensor,
                               y_eval: np.ndarray, metric: str, dev: torch.device) -> Tuple[nn.Module, int, float, np.ndarray]:
    """Select the saved checkpoint maximizing/minimizing `metric` on an evaluation tensor.

    Used strictly inside the score phase when cfg.pitfall_round_on_test=True (Pitfall 4).
    """
    mdl = MLP(d).to(dev)
    minimize = (metric == "val_loss")
    best_score = np.inf if minimize else -np.inf
    best_idx = len(states)
    best_vec = states[-1]
    best_probs = None
    y_int = np.asarray(y_eval, dtype=int)
    has_two = len(np.unique(y_int)) == 2
    for idx, vec in enumerate(states, 1):
        _set_flat(mdl, vec)
        p = _predict(mdl, X_eval_t)
        if not np.all(np.isfinite(p)):
            continue
        if minimize or not has_two:
            p_clip = np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7)
            cur = float(-np.mean(y_int * np.log(p_clip) + (1 - y_int) * np.log(1.0 - p_clip)))
            improved = (cur < best_score - 1e-12) if minimize else (-cur > best_score + 1e-12)
            score_val = cur if minimize else -cur
        else:
            score_val = float(average_precision_score(y_int, p)) if metric == "pr_auc" else float(roc_auc_score(y_int, p))
            improved = score_val > best_score + 1e-12
        if improved or best_probs is None:
            best_score = score_val
            best_idx = idx
            best_vec = vec
            best_probs = p
    _set_flat(mdl, best_vec)
    if best_probs is None:
        best_probs = np.nan_to_num(_predict(mdl, X_eval_t), nan=0.5)
    return mdl, int(best_idx), float(best_score) if np.isfinite(best_score) else np.nan, best_probs


def _select_fedxgb_round_on_eval(ens: FedXGBEnsemble, X_eval_np: np.ndarray, y_eval: np.ndarray,
                                 metric: str) -> Tuple[int, float, np.ndarray]:
    """Select best boosting round of a FedXGBEnsemble on an evaluation set (Pitfall 4 only)."""
    import xgboost as xgb
    dmat = xgb.DMatrix(np.asarray(X_eval_np, dtype=np.float32))
    margin = np.full(X_eval_np.shape[0], ens.base_logit, dtype=np.float64)
    minimize = (metric == "val_loss")
    best_score = np.inf if minimize else -np.inf
    best_r = len(ens.rounds)
    best_p = None
    y_int = np.asarray(y_eval, dtype=int)
    has_two = len(np.unique(y_int)) == 2
    for r, entries in enumerate(ens.rounds, 1):
        for w_k, bst in entries:
            margin += float(w_k) * bst.predict(dmat, output_margin=True).astype(np.float64)
        p = (1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0)))).astype(np.float32)
        if not np.all(np.isfinite(p)):
            continue
        if minimize or not has_two:
            pc = np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7)
            cur = float(-np.mean(y_int * np.log(pc) + (1 - y_int) * np.log(1.0 - pc)))
            improved = (cur < best_score - 1e-12) if minimize else (-cur > best_score + 1e-12)
            score_val = cur if minimize else -cur
        else:
            score_val = float(average_precision_score(y_int, p)) if metric == "pr_auc" else float(roc_auc_score(y_int, p))
            improved = score_val > best_score + 1e-12
        if improved or best_p is None:
            best_score = score_val
            best_r = r
            best_p = p
    if best_p is None:
        best_p = np.full(X_eval_np.shape[0], 0.5, dtype=np.float32)
    return int(best_r), float(best_score) if np.isfinite(best_score) else np.nan, best_p


def run_split(ds: RawDataset, tr_idx: np.ndarray, te_idx: np.ndarray, seed: int, rep: int, fold: int,
              cfg: Config, alphas: List[float], algorithms: List[str],
              run_central: bool = True, save_preds: bool = False, tag: str = "main",
              run_parity: bool = False, run_local_only: bool = False,
              model_overrides: Optional[Dict[str, Dict[str, object]]] = None,
              run_tabpfn: bool = False):
    """Execute every model for one (seed, repetition, fold).

    Clean protocol order of operations (when all cfg.pitfall_* flags are False):
      1. train/validation splits are formed from tr_idx using labels only;
      2. a preprocessor is fitted on the TRAINING rows of that design only;
      3. models are trained and thresholds are selected on VALIDATION rows;
      4. only then are the test rows transformed and scored (phase 'score').
    Test rows (te_idx) are never passed to any training or selection function.

    Pitfall switches (disabled by default; used strictly for the controlled pitfall ablation):
      * cfg.pitfall_threshold_on_test (P1): tune threshold on test fold in score phase.
      * cfg.pitfall_prep_all_data (P2): fit preprocessor on all dataset rows before CV.
      * cfg.pitfall_prep_train_val (P3): fit preprocessor on train + val rows combined.
      * cfg.pitfall_round_on_test (P4): select best round/epoch checkpoint on test fold in score phase.
    """
    pmode = pitfall_label(cfg)
    dev = resolve_device(cfg.device)
    configure_runtime(dev, cfg.deterministic)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    key = ds.key
    obj, min_rec = THRESHOLD_OBJECTIVE.get(key, (cfg.threshold_objective, cfg.threshold_min_recall))
    y_all = ds.y.values.astype(int)
    ytr_all = y_all[tr_idx]
    all_rows = np.arange(len(y_all))
    d = encoded_dim(ds)
    split_seed = stable_seed(key, seed, rep, fold)
    train_seed = split_seed if int(cfg.train_seed_offset) == 0 else stable_seed(split_seed, "tseed", int(cfg.train_seed_offset))
    cls_seed = seed if int(cfg.train_seed_offset) == 0 else stable_seed(seed, "cls_tseed", int(cfg.train_seed_offset))
    # Initial weights are generated on CPU for identical initialization across CPU and CUDA.
    torch.manual_seed(stable_seed("init", train_seed))
    init_vec = _flat(MLP(d)).clone()
    pat_overlap = np.nan
    if "patient_ids" in ds.notes and ds.notes["patient_ids"] is not None:
        pids = np.asarray(ds.notes["patient_ids"], dtype=np.int64)
        tr_pids = set(pids[tr_idx].tolist())
        te_pids = pids[te_idx]
        pat_overlap = float(np.mean([int(pid) in tr_pids for pid in te_pids])) if len(te_pids) else 0.0
    base = dict(Dataset=key, Seed=seed, Repetition=rep + 1, Fold=fold + 1, Tag=tag, PitfallMode=pmode,
                TrainSeedOffset=int(cfg.train_seed_offset), PatientOverlapFrac=pat_overlap,
                InputDim=d, n_train_outer=len(tr_idx), n_test=len(te_idx))
    rows, hist_rows, afp_rows, pred_rows, part_rows, scaf_rows, prep_rows, local_only_rows, site_eval_rows = [], [], [], [], [], [], [], [], []
    cfg_central_train = replace(cfg, central_patience=cfg.central_max_epochs) if cfg.pitfall_round_on_test else cfg

    def _platt_from_val(yv_arr: np.ndarray, pv_arr: np.ndarray) -> Tuple[float, float, float]:
        if not np.all(np.isfinite(pv_arr)):
            return 1.0, 0.0, 0.5
        sl, ic = fit_platt_calibrator(yv_arr, pv_arr)
        pv_cal = apply_platt_calibrator(pv_arr, sl, ic)
        thr_c = select_threshold(yv_arr, pv_cal, cfg.threshold_grid, obj, min_rec)
        return sl, ic, thr_c

    def score(model_name, category, thr, p_test, alpha=np.nan, extra=None, runtime=np.nan,
              cal_params: Tuple[float, float, float] = (1.0, 0.0, 0.5), loss_used: Optional[str] = None):
        """Final, single use of the test labels for this model (raw + validation-fitted Platt recalibrated)."""
        yte = y_all[te_idx]
        cal_sl, cal_ic, thr_cal = cal_params
        p_cal = apply_platt_calibrator(p_test, cal_sl, cal_ic)
        if cfg.pitfall_threshold_on_test:
            finite_te = bool(np.all(np.isfinite(p_test)))
            thr = select_threshold(yte, p_test, cfg.threshold_grid, obj, min_rec) if finite_te else 0.5
            thr_cal = select_threshold(yte, p_cal, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(p_cal)) else 0.5
        m = metrics_from_probs(yte, p_test, thr)
        m05 = metrics_from_probs(yte, p_test, 0.5)
        mc = metrics_from_probs(yte, p_cal, thr_cal)
        row = dict(
            base, test_pos=int(yte.sum()), Model=model_name, Category=category, Alpha=alpha,
            Loss=(loss_used if loss_used is not None else cfg.loss),
            LocalEpochs=cfg.local_epochs, **m,
            MCC_at_0p5=m05["MCC"], F1_at_0p5=m05["F1"],
            Brier_Cal=mc["Brier"], ECE_Cal=mc["ECE"],
            CalSlope_Cal=mc["CalSlope"], CalIntercept_Cal=mc["CalIntercept"],
            MCC_Cal=mc["MCC"], Threshold_Cal=float(thr_cal),
            PlattSlope=float(cal_sl), PlattIntercept=float(cal_ic),
            Runtime_s=runtime,
        )
        if extra:
            row.update(extra)
        rows.append(row)
        if save_preds:
            pred_rows.append(pd.DataFrame(dict(Dataset=key, Seed=seed, Repetition=rep + 1, Fold=fold + 1,
                                               PitfallMode=pmode, Model=model_name, Alpha=alpha, idx=te_idx, y=yte,
                                               p=p_test.astype(np.float32),
                                               p_cal=p_cal.astype(np.float32),
                                               yhat=(p_test >= thr).astype(np.int8))))

    # ---------------- centralized & classical (independent inner split) -------
    if run_central:
        pos_itr, pos_iva = train_test_split(np.arange(len(tr_idx)), test_size=cfg.inner_val_frac,
                                            random_state=split_seed % (2**31 - 1), stratify=ytr_all)
        r_tr, r_va = tr_idx[pos_itr], tr_idx[pos_iva]
        fit_c = all_rows if cfg.pitfall_prep_all_data else (tr_idx if cfg.pitfall_prep_train_val else r_tr)
        pre_c = fit_preprocessor(ds, fit_c)
        prep_rows.append(dict(base, Design="central", fit_rows=len(fit_c), val_rows=len(r_va),
                              fit_ids_sha256=_ids_hash(fit_c),
                              train_ids_sha256=_ids_hash(r_tr), val_ids_sha256=_ids_hash(r_va)))
        Xtr, Xva = _tx(pre_c, ds, r_tr), _tx(pre_c, ds, r_va)
        ytr, yva = y_all[r_tr], y_all[r_va]
        trained = []
        for name, clf in classical_models(cls_seed, _classical_override_map(model_overrides), y_train=ytr).items():
            t0 = time.time()
            clf.fit(Xtr, ytr)
            pv_cl = clf.predict_proba(Xva)[:, 1]
            thr = select_threshold(yva, pv_cl, cfg.threshold_grid, obj, min_rec)
            cal_p = _platt_from_val(yva, pv_cl)
            trained.append((name, "Classical ML", thr, (lambda c=clf: (lambda X: c.predict_proba(X)[:, 1]))(),
                            None, time.time() - t0, None, cal_p, "classical"))
        t0 = time.time()
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
        ytr_t = torch.tensor(ytr, dtype=torch.float32, device=dev)
        Xva_t = torch.tensor(Xva, dtype=torch.float32, device=dev)
        yva_t = torch.tensor(yva, dtype=torch.float32, device=dev)
        c_states: Optional[List[torch.Tensor]] = [] if cfg.pitfall_round_on_test else None
        cmlp_cfg = _apply_cfg_override(cfg_central_train, model_overrides, "CentralizedMLP", "CentralizedMLP-Parity")
        mdl, ep = train_central_mlp(Xtr_t, ytr_t, Xva_t, yva_t, d, init_vec, cmlp_cfg, train_seed,
                                    state_log=c_states)
        pv_cm = _predict(mdl, Xva_t)
        thr = select_threshold(yva, pv_cm, cfg.threshold_grid, obj, min_rec)
        cal_cm = _platt_from_val(yva, pv_cm)
        trained.append(("CentralizedMLP", "Centralized DL", thr,
                        (lambda m_=mdl: (lambda X: _predict(m_, torch.tensor(X, dtype=torch.float32, device=dev))))(),
                        dict(CentralEpochs=ep), time.time() - t0, (c_states, Xva_t, yva), cal_cm, cmlp_cfg.loss))
        # ---- score phase (test rows transformed only now) ----
        Xte_c = _tx(pre_c, ds, te_idx)
        Xte_c_t = torch.tensor(Xte_c, dtype=torch.float32, device=dev) if cfg.pitfall_round_on_test else None
        yte = y_all[te_idx]
        for name, cat, thr, predict, extra, rt, state_info, cal_p, loss_u in trained:
            if cfg.pitfall_round_on_test and state_info is not None and state_info[0]:
                states_list, xva_eval, yva_eval = state_info
                mdl_sel, best_ep, best_sc, pt = _select_checkpoint_on_eval(
                    states_list, d, Xte_c_t, yte, cfg.round_selection_metric, dev)
                extra = dict(extra or {}, SelectedRound=best_ep, SelectedValMetric=best_sc)
                if not cfg.pitfall_threshold_on_test:
                    pv_sel = _predict(mdl_sel, xva_eval)
                    thr = select_threshold(yva_eval, pv_sel, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pv_sel)) else 0.5
                    cal_p = _platt_from_val(yva_eval, pv_sel)
            else:
                pt = predict(Xte_c)
            score(name, cat, thr, pt, extra=extra, runtime=rt, cal_params=cal_p, loss_used=loss_u)

    # ---------------- federated, parity-centralized & local-only --------------
    for alpha in alphas:
        is_natural = (alpha is None) or (isinstance(alpha, str) and alpha.lower() == "natural")
        alpha_val = np.nan if is_natural else float(alpha)
        alpha_key = "natural" if is_natural else alpha
        part_mode = "natural" if is_natural else "dirichlet"
        if is_natural:
            if ds.sites is None:
                raise ValueError(f"Dataset {key!r} has no natural site assignments for natural federation.")
            site_vals = ds.sites.values[tr_idx]
            unique_sites = sorted(pd.unique(site_vals))
            parts = [np.sort(np.where(site_vals == s)[0]) for s in unique_sites]
            client_names = [str(s) for s in unique_sites]
            attempts = 1
        else:
            if cfg.group_by_patient and ("patient_ids" in ds.notes) and (ds.notes["patient_ids"] is not None):
                pids_tr = np.asarray(ds.notes["patient_ids"], dtype=np.int64)[tr_idx]
                parts, attempts = dirichlet_group_partition(
                    ytr_all, pids_tr, cfg.num_clients, float(alpha), stable_seed(split_seed, alpha),
                    cfg.min_pos_per_client, cfg.min_neg_per_client, cfg.min_client_size, cfg.max_partition_attempts)
            else:
                parts, attempts = dirichlet_label_partition(
                    ytr_all, cfg.num_clients, float(alpha), stable_seed(split_seed, alpha),
                    cfg.min_pos_per_client, cfg.min_neg_per_client, cfg.min_client_size, cfg.max_partition_attempts)
            client_names = [f"client_{k + 1}" for k in range(len(parts))]
        csplits = []
        for k, pos in enumerate(parts):
            if cfg.group_by_patient and ("patient_ids" in ds.notes) and (ds.notes["patient_ids"] is not None):
                pids_tr = np.asarray(ds.notes["patient_ids"], dtype=np.int64)[tr_idx]
                ctr, cva = grouped_client_split(pos, ytr_all, pids_tr, cfg.inner_val_frac, stable_seed(split_seed, alpha_key, k))
            else:
                ctr, cva = stratified_client_split(pos, ytr_all, cfg.inner_val_frac, stable_seed(split_seed, alpha_key, k))
            csplits.append((tr_idx[ctr], tr_idx[cva]))
        union_tr = np.sort(np.concatenate([a for a, _ in csplits]))
        union_va = np.sort(np.concatenate([b for _, b in csplits]))
        tr_hash, va_hash = _ids_hash(union_tr), _ids_hash(union_va)
        fit_f = all_rows if cfg.pitfall_prep_all_data else (tr_idx if cfg.pitfall_prep_train_val else union_tr)
        fit_f_hash = _ids_hash(fit_f)
        pre_f = fit_preprocessor(ds, fit_f)
        prep_rows.append(dict(base, Design="federated", Partition=part_mode, Alpha=alpha_val,
                              fit_rows=len(fit_f), val_rows=len(union_va),
                              fit_ids_sha256=fit_f_hash, train_ids_sha256=tr_hash, val_ids_sha256=va_hash))

        # Shared client tensors; loss functions instantiated per loss kind so per-alg tuned loss is honored cleanly
        Xtrs_dev = [torch.tensor(_tx(pre_f, ds, r_tr), dtype=torch.float32, device=dev) for r_tr, _ in csplits]
        ytrs_np = [y_all[r_tr] for r_tr, _ in csplits]
        ytrs_dev = [torch.tensor(yk, dtype=torch.float32, device=dev) for yk in ytrs_np]
        Xvas_dev = [torch.tensor(_tx(pre_f, ds, r_va), dtype=torch.float32, device=dev) for _, r_va in csplits]
        yvas_dev = [torch.tensor(y_all[r_va], dtype=torch.float32, device=dev) for _, r_va in csplits]
        clients_cache: Dict[str, List[Client]] = {}

        def _get_clients(loss_kind: str) -> List[Client]:
            if loss_kind not in clients_cache:
                clients_cache[loss_kind] = [
                    Client(Xtrs_dev[k], ytrs_dev[k], Xvas_dev[k], yvas_dev[k],
                           make_loss(loss_kind, ytrs_np[k], cfg.focal_gamma, device=dev))
                    for k in range(len(csplits))
                ]
            return clients_cache[loss_kind]

        clients = _get_clients(cfg.loss)
        for k, (r_tr, r_va) in enumerate(csplits):
            part_rows.append(dict(base, Partition=part_mode, Alpha=alpha_val, Client=k + 1, Site=client_names[k],
                                  n=len(r_tr) + len(r_va),
                                  pos=int(y_all[r_tr].sum() + y_all[r_va].sum()),
                                  neg=int(len(r_tr) + len(r_va) - y_all[r_tr].sum() - y_all[r_va].sum()),
                                  n_train=len(r_tr), n_val=len(r_va), val_pos=int(y_all[r_va].sum()), attempts=attempts))
        run_seed = stable_seed(train_seed, alpha_key, "run")

        # --- Federated algorithms (neural FL + FedXGBoost) ---
        trained = []
        for alg in algorithms:
            t0 = time.time()
            alg_cfg = _apply_cfg_override(cfg, model_overrides, alg)
            alg_clients = _get_clients(alg_cfg.loss)
            if alg == "FedXGBoost":
                mdl, hist, extra = run_federated_xgboost(
                    alg_clients, alg_cfg, run_seed, collect_round_states=cfg.pitfall_round_on_test
                )
                rt = time.time() - t0
                pv = np.concatenate([mdl.predict_proba(c.Xva.detach().cpu().numpy()) for c in alg_clients])
                yv = np.concatenate([c.yva.detach().cpu().numpy() for c in alg_clients])
                state_payload = extra["full_ensemble"]
                loss_used = f"xgb_spw={alg_cfg.fedxgb_scale_pos_weight}"
            else:
                mdl, hist, extra = run_federated(alg, alg_clients, d, init_vec, alg_cfg, run_seed,
                                                 collect_round_states=cfg.pitfall_round_on_test)
                rt = time.time() - t0
                pv, yv = federated_val_probs(mdl, alg_clients)
                state_payload = extra["round_states"]
                loss_used = alg_cfg.loss
            finite = bool(np.all(np.isfinite(pv)))
            thr = select_threshold(yv, pv, cfg.threshold_grid, obj, min_rec) if finite else 0.5
            cal_p = _platt_from_val(yv, pv) if finite else (1.0, 0.0, 0.5)
            trained.append((alg, thr, mdl, dict(Comm_MB=extra["comm_MB"], MeanLocalSteps=extra["mean_local_steps"],
                                                SelectedRound=extra["selected_round"],
                                                SelectedValMetric=extra["selected_val_score"],
                                                PartitionAttempts=attempts, Diverged=not finite),
                            rt, state_payload, cal_p, loss_used, alg_clients))
            for h in hist:
                hist_rows.append(dict(base, Model=alg, Partition=part_mode, Alpha=alpha_val, Loss=loss_used, LocalEpochs=cfg.local_epochs, **h))
            for a in extra["afp_log"]:
                afp_rows.append(dict(base, Partition=part_mode, Alpha=alpha_val, Loss=loss_used, LocalEpochs=cfg.local_epochs, **a))
            for a in extra["scaffold_log"]:
                scaf_rows.append(dict(base, Partition=part_mode, Alpha=alpha_val, Loss=loss_used, **a))

        # --- Parity centralized baselines (exact union of client train/val) ---
        parity_trained = []
        if run_parity:
            prep_rows.append(dict(base, Design="central_parity", Partition=part_mode, Alpha=alpha_val,
                                  fit_rows=len(fit_f), val_rows=len(union_va),
                                  fit_ids_sha256=fit_f_hash, train_ids_sha256=tr_hash, val_ids_sha256=va_hash))
            Xtr_p, Xva_p = _tx(pre_f, ds, union_tr), _tx(pre_f, ds, union_va)
            ytr_p, yva_p = y_all[union_tr], y_all[union_va]
            cls_ov_p = _classical_override_map(model_overrides, suffix="-Parity")
            for name, clf in classical_models(cls_seed, cls_ov_p, y_train=ytr_p).items():
                t0 = time.time()
                clf.fit(Xtr_p, ytr_p)
                pv_cl = clf.predict_proba(Xva_p)[:, 1]
                thr_p = select_threshold(yva_p, pv_cl, cfg.threshold_grid, obj, min_rec)
                cal_p = _platt_from_val(yva_p, pv_cl)
                c_ov = cls_ov_p.get(name, {})
                cw_lbl = c_ov.get("class_weight", c_ov.get("scale_pos_weight", "none"))
                parity_trained.append((f"{name}-Parity", "Classical ML", thr_p,
                                       (lambda c=clf: (lambda X_np, _X_t: c.predict_proba(X_np)[:, 1]))(),
                                       dict(Partition=part_mode), time.time() - t0, None, cal_p, f"classical_w={cw_lbl}"))
            t0 = time.time()
            Xtr_pt = torch.tensor(Xtr_p, dtype=torch.float32, device=dev)
            ytr_pt = torch.tensor(ytr_p, dtype=torch.float32, device=dev)
            Xva_pt = torch.tensor(Xva_p, dtype=torch.float32, device=dev)
            yva_pt = torch.tensor(yva_p, dtype=torch.float32, device=dev)
            p_states: Optional[List[torch.Tensor]] = [] if cfg.pitfall_round_on_test else None
            pmlp_cfg = _apply_cfg_override(cfg_central_train, model_overrides, "CentralizedMLP-Parity", "CentralizedMLP")
            mdl_p, ep_p = train_central_mlp(Xtr_pt, ytr_pt, Xva_pt, yva_pt, d, init_vec, pmlp_cfg,
                                            stable_seed(train_seed, alpha_key, "parity"), state_log=p_states)
            pv_p = _predict(mdl_p, Xva_pt)
            finite_p = bool(np.all(np.isfinite(pv_p)))
            thr_p = select_threshold(yva_p, pv_p, cfg.threshold_grid, obj, min_rec) if finite_p else 0.5
            cal_pm = _platt_from_val(yva_p, pv_p) if finite_p else (1.0, 0.0, 0.5)
            parity_trained.append(("CentralizedMLP-Parity", "Centralized DL", thr_p,
                                   (lambda m_=mdl_p: (lambda _X_np, X_t: _predict(m_, X_t)))(),
                                   dict(Partition=part_mode, CentralEpochs=ep_p, Diverged=not finite_p),
                                   time.time() - t0, (p_states, Xva_pt, yva_p), cal_pm, pmlp_cfg.loss))
            if run_tabpfn and len(union_tr) <= cfg.tabpfn_max_train_rows:
                t0 = time.time()
                tpfn = _make_tabpfn_v2(dev, cls_seed, n_estimators=cfg.tabpfn_n_estimators)
                tpfn.fit(Xtr_p, ytr_p)
                pv_tp = tpfn.predict_proba(Xva_p)[:, 1]
                finite_tp = bool(np.all(np.isfinite(pv_tp)))
                thr_tp = select_threshold(yva_p, pv_tp, cfg.threshold_grid, obj, min_rec) if finite_tp else 0.5
                cal_tp = _platt_from_val(yva_p, pv_tp) if finite_tp else (1.0, 0.0, 0.5)
                parity_trained.append(("TabPFN-v2-Parity", "Foundation Model", thr_tp,
                                       (lambda c=tpfn: (lambda X_np, _X_t: c.predict_proba(X_np)[:, 1]))(),
                                       dict(Partition=part_mode, Diverged=not finite_tp),
                                       time.time() - t0, None, cal_tp, "tabpfn_v2"))

        # --- Local-only client training (client-private preprocessing & models) ---
        local_trained = []
        if run_local_only:
            lo_cfg = _apply_cfg_override(cfg_central_train, model_overrides, "LocalOnly", "CentralizedMLP-Parity", "CentralizedMLP")
            for k, (r_tr, r_va) in enumerate(csplits):
                fit_k = all_rows if cfg.pitfall_prep_all_data else (
                    np.sort(np.concatenate([r_tr, r_va])) if cfg.pitfall_prep_train_val else r_tr
                )
                pre_k = fit_preprocessor(ds, fit_k)
                prep_rows.append(dict(base, Design=f"local_only_c{k + 1}", Partition=part_mode, Alpha=alpha_val,
                                      Site=client_names[k], fit_rows=len(fit_k), val_rows=len(r_va),
                                      fit_ids_sha256=_ids_hash(fit_k),
                                      train_ids_sha256=_ids_hash(r_tr), val_ids_sha256=_ids_hash(r_va)))
                Xtr_k = torch.tensor(_tx(pre_k, ds, r_tr), dtype=torch.float32, device=dev)
                ytr_k = torch.tensor(y_all[r_tr], dtype=torch.float32, device=dev)
                Xva_k = torch.tensor(_tx(pre_k, ds, r_va), dtype=torch.float32, device=dev)
                yva_k = torch.tensor(y_all[r_va], dtype=torch.float32, device=dev)
                t0 = time.time()
                k_states: Optional[List[torch.Tensor]] = [] if cfg.pitfall_round_on_test else None
                mdl_k, ep_k = train_central_mlp(Xtr_k, ytr_k, Xva_k, yva_k, d, init_vec, lo_cfg,
                                                stable_seed(run_seed, "local_only", k), state_log=k_states)
                rt_k = time.time() - t0
                pv_k = _predict(mdl_k, Xva_k)
                finite_k = bool(np.all(np.isfinite(pv_k)))
                thr_k = select_threshold(y_all[r_va], pv_k, cfg.threshold_grid, obj, min_rec) if finite_k else 0.5
                cal_k = _platt_from_val(y_all[r_va], pv_k) if finite_k else (1.0, 0.0, 0.5)
                local_trained.append((k, client_names[k], len(r_tr), len(r_va), pre_k, mdl_k, thr_k,
                                      ep_k, finite_k, rt_k, k_states, Xva_k, y_all[r_va], cal_k, lo_cfg.loss))

        # ---- score phase (test rows transformed only now) ----
        Xte_f_np = _tx(pre_f, ds, te_idx)
        Xte_f = torch.tensor(Xte_f_np, dtype=torch.float32, device=dev)
        yte = y_all[te_idx]
        model_test_preds: Dict[str, Tuple[str, np.ndarray, float, Tuple[float, float, float], str]] = {}

        for alg, thr, mdl, extra, rt, r_states, cal_p, loss_u, alg_clients in trained:
            extra = dict(extra, Partition=part_mode)
            if alg == "FedXGBoost":
                if cfg.pitfall_round_on_test and isinstance(r_states, FedXGBEnsemble):
                    best_r, best_sc, pt = _select_fedxgb_round_on_eval(
                        r_states, Xte_f_np, yte, cfg.round_selection_metric
                    )
                    extra["SelectedRound"] = best_r
                    extra["SelectedValMetric"] = best_sc
                    if not cfg.pitfall_threshold_on_test:
                        ens_sel = r_states.truncate(best_r)
                        pv_sel = np.concatenate([ens_sel.predict_proba(c.Xva.detach().cpu().numpy()) for c in alg_clients])
                        yv_sel = np.concatenate([c.yva.detach().cpu().numpy() for c in alg_clients])
                        thr = select_threshold(yv_sel, pv_sel, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pv_sel)) else 0.5
                        cal_p = _platt_from_val(yv_sel, pv_sel)
                else:
                    pt = mdl.predict_proba(Xte_f_np)
            elif cfg.pitfall_round_on_test and r_states:
                mdl_sel, best_r, best_sc, pt = _select_checkpoint_on_eval(
                    r_states, d, Xte_f, yte, cfg.round_selection_metric, dev)
                extra["SelectedRound"] = best_r
                extra["SelectedValMetric"] = best_sc
                if not cfg.pitfall_threshold_on_test:
                    pv_sel, yv_sel = federated_val_probs(mdl_sel, alg_clients)
                    thr = select_threshold(yv_sel, pv_sel, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pv_sel)) else 0.5
                    cal_p = _platt_from_val(yv_sel, pv_sel)
            else:
                pt = _predict(mdl, Xte_f)
            if not np.all(np.isfinite(pt)):
                pt = np.nan_to_num(pt, nan=0.5)
            score(alg, "Federated", thr, pt, alpha=alpha_val, extra=extra, runtime=rt, cal_params=cal_p, loss_used=loss_u)
            model_test_preds[alg] = ("Federated", pt, thr, cal_p, loss_u)

        for name, cat, thr_p, predict_p, extra_p, rt_p, state_info, cal_p, loss_u in parity_trained:
            if cfg.pitfall_round_on_test and state_info is not None and state_info[0]:
                states_list, xva_eval, yva_eval = state_info
                mdl_sel, best_ep, best_sc, pt_p = _select_checkpoint_on_eval(
                    states_list, d, Xte_f, yte, cfg.round_selection_metric, dev)
                extra_p = dict(extra_p or {}, SelectedRound=best_ep, SelectedValMetric=best_sc)
                if not cfg.pitfall_threshold_on_test:
                    pv_sel = _predict(mdl_sel, xva_eval)
                    thr_p = select_threshold(yva_eval, pv_sel, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pv_sel)) else 0.5
                    cal_p = _platt_from_val(yva_eval, pv_sel)
            else:
                pt_p = predict_p(Xte_f_np, Xte_f)
            if not np.all(np.isfinite(pt_p)):
                pt_p = np.nan_to_num(pt_p, nan=0.5)
            score(name, cat, thr_p, pt_p, alpha=alpha_val, extra=extra_p, runtime=rt_p, cal_params=cal_p, loss_used=loss_u)
            model_test_preds[name] = (cat, pt_p, thr_p, cal_p, loss_u)

        if local_trained:
            # Build site-specific test subsets: exact hospital site for natural federation,
            # or class-conditional matched client partition for Dirichlet (skipped under LOSO where test is a single held-out site)
            if is_natural:
                te_sites = ds.sites.values[te_idx]
                site_te_rel = [np.sort(np.where(te_sites == cname)[0]) for cname in client_names]
                has_site_test = any(len(s_rel) > 0 for s_rel in site_te_rel)
            else:
                site_te_rel = partition_test_by_site(yte, parts, ytr_all, stable_seed(split_seed, alpha_key, "site_test"))
                has_site_test = True

            client_rows = []
            site_local_rows = []
            for k, site_k, n_tr_k, n_va_k, pre_k, mdl_k, thr_k, ep_k, finite_k, rt_k, k_states, xva_k, yva_k, cal_k, loss_k in local_trained:
                Xte_k = torch.tensor(_tx(pre_k, ds, te_idx), dtype=torch.float32, device=dev)
                if cfg.pitfall_round_on_test and k_states:
                    mdl_k, _, _, pt_k = _select_checkpoint_on_eval(
                        k_states, d, Xte_k, yte, cfg.round_selection_metric, dev)
                    if not cfg.pitfall_threshold_on_test:
                        pv_sel = _predict(mdl_k, xva_k)
                        thr_k = select_threshold(yva_k, pv_sel, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pv_sel)) else 0.5
                        cal_k = _platt_from_val(yva_k, pv_sel)
                else:
                    pt_k = _predict(mdl_k, Xte_k)
                if not np.all(np.isfinite(pt_k)):
                    pt_k = np.nan_to_num(pt_k, nan=0.5)
                cal_sl, cal_ic, thr_cal_k = cal_k
                pt_k_cal = apply_platt_calibrator(pt_k, cal_sl, cal_ic)
                if cfg.pitfall_threshold_on_test:
                    thr_k = select_threshold(yte, pt_k, cfg.threshold_grid, obj, min_rec)
                    thr_cal_k = select_threshold(yte, pt_k_cal, cfg.threshold_grid, obj, min_rec)
                m_k = metrics_from_probs(yte, pt_k, thr_k)
                m05_k = metrics_from_probs(yte, pt_k, 0.5)
                mc_k = metrics_from_probs(yte, pt_k_cal, thr_cal_k)
                crow = dict(
                    base, test_pos=int(yte.sum()), Client=k + 1, Site=site_k, n_train=n_tr_k, n_val=n_va_k,
                    Partition=part_mode, Alpha=alpha_val, Loss=loss_k, LocalEpochs=cfg.local_epochs,
                    LocalOnlyEpochs=ep_k, Comm_MB=0.0, Diverged=not finite_k,
                    **m_k, MCC_at_0p5=m05_k["MCC"], F1_at_0p5=m05_k["F1"],
                    Brier_Cal=mc_k["Brier"], ECE_Cal=mc_k["ECE"],
                    CalSlope_Cal=mc_k["CalSlope"], CalIntercept_Cal=mc_k["CalIntercept"],
                    MCC_Cal=mc_k["MCC"], Threshold_Cal=float(thr_cal_k),
                    Runtime_s=rt_k,
                )

                # Site-specific scoring on client k's own held-out test records
                if has_site_test and len(site_te_rel[k]) > 0:
                    s_rel = site_te_rel[k]
                    y_sk = yte[s_rel]
                    m_sk = metrics_from_probs(y_sk, pt_k[s_rel], thr_k)
                    crow["SiteTest_n"] = int(len(s_rel))
                    crow["SiteTest_pos"] = int(y_sk.sum())
                    crow["SiteTest_MCC"] = m_sk["MCC"]
                    crow["SiteTest_PR_AUC"] = m_sk["PR_AUC"]
                    crow["SiteTest_ROC_AUC"] = m_sk["ROC_AUC"]
                    crow["SiteTest_Brier"] = m_sk["Brier"]
                    crow["SiteTest_ECE"] = m_sk["ECE"]

                    lo_srow = dict(
                        base, Client=k + 1, Site=site_k, n_train=n_tr_k, n_site_test=int(len(s_rel)),
                        site_test_pos=int(y_sk.sum()), Partition=part_mode, Alpha=alpha_val,
                        Model="LocalOnly", Category="Local-Only", Loss=loss_k, **m_sk,
                    )
                    site_local_rows.append(lo_srow)
                    site_eval_rows.append(lo_srow)
                    # Evaluate every federated and parity model on this exact same site-specific test subset
                    for m_name, (m_cat, m_pt, m_thr, _, m_loss) in model_test_preds.items():
                        m_site = metrics_from_probs(y_sk, m_pt[s_rel], m_thr)
                        site_eval_rows.append(dict(
                            base, Client=k + 1, Site=site_k, n_train=n_tr_k, n_site_test=int(len(s_rel)),
                            site_test_pos=int(y_sk.sum()), Partition=part_mode, Alpha=alpha_val,
                            Model=m_name, Category=m_cat, Loss=m_loss, **m_site,
                        ))
                client_rows.append(crow)
                local_only_rows.append(crow)

            cdf = pd.DataFrame(client_rows)
            weights = cdf["n_train"].values.astype(float)
            weights = weights / weights.sum()
            agg_cols = ["Accuracy", "BalancedAccuracy", "Precision", "Recall", "Specificity",
                        "F1", "F2", "MCC", "Brier", "ECE", "CalSlope", "CalIntercept",
                        "ROC_AUC", "PR_AUC", "Threshold", "MCC_at_0p5", "F1_at_0p5",
                        "Brier_Cal", "ECE_Cal", "CalSlope_Cal", "CalIntercept_Cal", "MCC_Cal", "Threshold_Cal"]

            def _wavg(vals, w):
                arr = np.asarray(vals, dtype=float)
                mask = np.isfinite(arr)
                if not mask.any():
                    return float("nan")
                wm = w[mask]
                return float(np.dot(wm / wm.sum(), arr[mask]))

            for agg_name, wvec in [("LocalOnly-Mean", np.full(len(cdf), 1.0 / len(cdf))),
                                   ("LocalOnly-Weighted", weights)]:
                agg_vals = {c: _wavg(cdf[c].values, wvec) for c in agg_cols}
                rows.append(dict(base, test_pos=int(yte.sum()), Model=agg_name, Category="Local-Only",
                                 Partition=part_mode, Alpha=alpha_val, Loss=cdf["Loss"].iloc[0], LocalEpochs=cfg.local_epochs,
                                 **agg_vals, TP=np.nan, FP=np.nan, TN=np.nan, FN=np.nan,
                                 Runtime_s=float(cdf["Runtime_s"].sum()), Comm_MB=0.0,
                                 Diverged=bool(cdf["Diverged"].any())))

            # Also add site-specific LocalOnly aggregates into out["results"]
            if site_local_rows:
                sdf = pd.DataFrame(site_local_rows)
                sw_n = sdf["n_site_test"].values.astype(float)
                sw_n = sw_n / sw_n.sum()
                site_cols = ["Accuracy", "BalancedAccuracy", "Precision", "Recall", "Specificity",
                             "F1", "F2", "MCC", "Brier", "ECE", "CalSlope", "CalIntercept", "ROC_AUC", "PR_AUC", "Threshold"]
                for agg_name, wvec in [("LocalOnly-SiteMean", np.full(len(sdf), 1.0 / len(sdf))),
                                       ("LocalOnly-SiteWeighted", sw_n)]:
                    agg_vals = {c: _wavg(sdf[c].values, wvec) for c in site_cols}
                    rows.append(dict(base, test_pos=int(yte.sum()), Model=agg_name, Category="Local-Only-Site",
                                     Partition=part_mode, Alpha=alpha_val, Loss=sdf["Loss"].iloc[0], LocalEpochs=cfg.local_epochs,
                                     **agg_vals, TP=np.nan, FP=np.nan, TN=np.nan, FN=np.nan,
                                     Runtime_s=float(cdf["Runtime_s"].sum()), Comm_MB=0.0,
                                     Diverged=bool(cdf["Diverged"].any())))

    out = dict(results=pd.DataFrame(rows), history=pd.DataFrame(hist_rows), afp=pd.DataFrame(afp_rows),
               partitions=pd.DataFrame(part_rows), scaffold=pd.DataFrame(scaf_rows),
               preprocessing=pd.DataFrame(prep_rows), local_only=pd.DataFrame(local_only_rows),
               site_eval=pd.DataFrame(site_eval_rows))
    if save_preds and pred_rows:
        out["preds"] = pd.concat(pred_rows, ignore_index=True)
    return out


def iter_splits(ds: RawDataset, cfg: Config):
    """Yields (seed, rep, fold, tr_idx, te_idx): seeds x RepeatedStratifiedKFold(n_splits, n_repeats).

    When ds.sites is present and every (site, label) stratum has >= n_splits samples,
    stratifies jointly on (site, label) so every site is balanced across all folds.
    """
    strat_target = ds.y.values.astype(int)
    if ds.sites is not None:
        joint = pd.Series(ds.sites.values.astype(str)) + "__" + pd.Series(strat_target.astype(str))
        if int(joint.value_counts().min()) >= cfg.n_splits:
            strat_target = joint.values
    for seed in cfg.seeds:
        if cfg.group_by_patient:
            if "patient_ids" not in ds.notes or ds.notes["patient_ids"] is None:
                raise ValueError(f"Dataset {ds.key!r} has no patient_ids for group_by_patient CV.")
            pids = np.asarray(ds.notes["patient_ids"], dtype=np.int64)
            for rep in range(cfg.n_repeats):
                sgkf = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True,
                                            random_state=stable_seed("sgkf", seed, rep) % (2**31 - 1))
                for fold, (tr, te) in enumerate(sgkf.split(ds.X, ds.y.values.astype(int), groups=pids)):
                    assert len(np.intersect1d(tr, te)) == 0
                    assert len(np.intersect1d(pids[tr], pids[te])) == 0
                    yield seed, rep, fold, np.sort(tr), np.sort(te)
        else:
            rskf = RepeatedStratifiedKFold(n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, random_state=seed)
            for i, (tr, te) in enumerate(rskf.split(ds.X, strat_target)):
                assert len(np.intersect1d(tr, te)) == 0
                yield seed, i // cfg.n_splits, i % cfg.n_splits, tr, te


def iter_loso_splits(ds: RawDataset, cfg: Config):
    """Leave-One-Site-Out (LOSO) splits for natural-federation datasets (e.g., heart_4site).

    Yields (seed, rep=0, fold=site_idx, tr_idx, te_idx) where te_idx is all records
    from the held-out site and tr_idx is all records from the remaining K-1 sites.
    """
    if ds.sites is None:
        raise ValueError(f"Dataset {ds.key!r} has no natural site assignments for LOSO.")
    site_vals = ds.sites.values.astype(str)
    unique_sites = sorted(pd.unique(site_vals))
    for seed in cfg.seeds:
        for site_idx, held_out in enumerate(unique_sites):
            te = np.sort(np.where(site_vals == held_out)[0])
            tr = np.sort(np.where(site_vals != held_out)[0])
            assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(site_vals)
            yield seed, 0, site_idx, tr, te


def _job(args):
    ds, tr, te, seed, rep, fold, cfg, alphas, algs, run_central, save_preds, tag, run_parity, run_local_only, model_overrides, run_tabpfn, out_path = args
    if os.path.exists(out_path):
        return out_path
    res = run_split(ds, tr, te, seed, rep, fold, cfg, alphas, algs, run_central, save_preds, tag,
                    run_parity=run_parity, run_local_only=run_local_only, model_overrides=model_overrides,
                    run_tabpfn=run_tabpfn)
    tmp = out_path + ".tmp"
    pd.to_pickle(res, tmp)
    os.replace(tmp, out_path)
    return out_path


def run_experiment(tag: str, datasets: List[str], cfg: Config, alphas: List[float], algorithms: List[str],
                   data_dir: str, out_dir: str, run_central: bool = True, save_preds: bool = False,
                   n_jobs: int = 2, max_splits: Optional[int] = None, verbose: bool = True,
                   run_parity: bool = False, run_local_only: bool = False,
                   model_overrides: Optional[Dict[str, Dict[str, object]]] = None,
                   run_tabpfn: bool = False, loso: bool = False,
                   use_eval_partition: bool = False, dev_frac: float = 0.20,
                   dedup_patients: bool = True, ds_override: Optional[RawDataset] = None):
    """Resumable experiment runner: one pickle per outer split; skips finished splits.

    When `use_eval_partition=True`, restricts evaluation strictly to the 80% eval partition
    from `split_dev_eval`, guaranteeing zero record overlap with the 20% tuning partition.
    """
    import multiprocessing as mp
    dev = resolve_device(cfg.device)
    effective_jobs = 1 if dev.type == "cuda" else n_jobs
    jobs = []
    for key in datasets:
        if ds_override is not None:
            ds = ds_override
        else:
            ds = load_raw(key, data_dir, dedup_patients=dedup_patients)
            if use_eval_partition:
                _, ds, _, _ = split_dev_eval(ds, dev_frac=dev_frac)
        d_out = os.path.join(out_dir, tag, key)
        os.makedirs(d_out, exist_ok=True)
        split_gen = iter_loso_splits(ds, cfg) if loso else iter_splits(ds, cfg)
        for j, (seed, rep, fold, tr, te) in enumerate(split_gen):
            if max_splits is not None and j >= max_splits:
                break
            path = os.path.join(d_out, f"s{seed}_r{rep + 1}_f{fold + 1}.pkl")
            jobs.append((ds, tr, te, seed, rep, fold, cfg, alphas, algorithms, run_central,
                         save_preds, tag, run_parity, run_local_only, model_overrides, run_tabpfn, path))
    todo = [j for j in jobs if not os.path.exists(j[-1])]
    if verbose:
        print(f"[{tag}] {len(jobs)} split jobs, {len(todo)} to run, device={dev}, n_jobs={effective_jobs}", flush=True)
    t0 = time.time()
    if effective_jobs > 1 and len(todo) > 1:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(effective_jobs) as pool:
            for i, _ in enumerate(pool.imap_unordered(_job, todo), 1):
                if verbose and (i % 10 == 0 or i == len(todo)):
                    print(f"  [{tag}] {i}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    else:
        for i, j in enumerate(todo, 1):
            _job(j)
            if verbose and (i % 10 == 0 or i == len(todo)):
                print(f"  [{tag}] {i}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    return collect(tag, out_dir)


def collect(tag: str, out_dir: str) -> Dict[str, pd.DataFrame]:
    parts = {"results": [], "history": [], "afp": [], "partitions": [], "preds": [],
             "scaffold": [], "preprocessing": [], "local_only": [], "site_eval": []}
    base = os.path.join(out_dir, tag)
    if not os.path.isdir(base):
        return {k: pd.DataFrame() for k in parts}
    for key in sorted(os.listdir(base)):
        for f in sorted(os.listdir(os.path.join(base, key))):
            if f.endswith(".pkl"):
                r = pd.read_pickle(os.path.join(base, key, f))
                for k in parts:
                    if k in r and len(r[k]):
                        parts[k].append(r[k])
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in parts.items()}


def derive_p1_from_clean_result(clean_res: Dict[str, pd.DataFrame], cfg: Config,
                                models: Optional[List[str]] = None,
                                tag: str = "pitfall_p1_thr_test") -> Dict[str, pd.DataFrame]:
    """Derive exact Pitfall P1 (oracle test-fold threshold) split results from clean `results` + `preds`.

    Mathematically and bitwise identical to running `run_split(..., cfg=pitfall_config(cfg, 'p1_thr_test'))`
    because P1 alters neither training nor predicted probabilities.
    """
    res_df = clean_res["results"].copy()
    preds_df = clean_res["preds"]
    if models is not None:
        mset = set(models)
        res_df = res_df[res_df["Model"].isin(mset)].copy()
    obj = cfg.threshold_objective
    min_rec = cfg.threshold_min_recall
    out_rows = []
    for _, row in res_df.iterrows():
        mname = row["Model"]
        sub = preds_df[preds_df["Model"] == mname]
        if sub.empty:
            continue
        yte = sub["y"].values.astype(int)
        pt = sub["p"].values.astype(np.float64)
        pcal = sub["p_cal"].values.astype(np.float64) if "p_cal" in sub.columns else pt
        thr_o = select_threshold(yte, pt, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pt)) else 0.5
        thr_cal_o = select_threshold(yte, pcal, cfg.threshold_grid, obj, min_rec) if np.all(np.isfinite(pcal)) else 0.5
        m_o = metrics_from_probs(yte, pt, thr_o)
        mc_o = metrics_from_probs(yte, pcal, thr_cal_o)
        rdict = row.to_dict()
        rdict["Tag"] = tag
        rdict["PitfallMode"] = "thr_test"
        rdict.update(m_o)
        rdict["Brier_Cal"] = mc_o["Brier"]
        rdict["ECE_Cal"] = mc_o["ECE"]
        rdict["CalSlope_Cal"] = mc_o["CalSlope"]
        rdict["CalIntercept_Cal"] = mc_o["CalIntercept"]
        rdict["MCC_Cal"] = mc_o["MCC"]
        rdict["Threshold_Cal"] = float(thr_cal_o)
        out_rows.append(rdict)
    return dict(results=pd.DataFrame(out_rows))


def run_p1_from_main(datasets: List[str], out_dir: str, models: List[str],
                     cfg: Optional[Config] = None, tag: str = "pitfall_p1_thr_test",
                     verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Populate `out_dir/<tag>/<dataset>/*.pkl` directly from cached `out_dir/main/` split pickles."""
    use_cfg = cfg or Config(threshold_objective="mcc")
    for key in datasets:
        src_dir = os.path.join(out_dir, "main", key)
        dst_dir = os.path.join(out_dir, tag, key)
        os.makedirs(dst_dir, exist_ok=True)
        pkls = sorted(f for f in os.listdir(src_dir) if f.endswith(".pkl"))
        done = 0
        for fn in pkls:
            dst_p = os.path.join(dst_dir, fn)
            if os.path.exists(dst_p):
                continue
            clean_r = pd.read_pickle(os.path.join(src_dir, fn))
            p1_r = derive_p1_from_clean_result(clean_r, use_cfg, models=models, tag=tag)
            tmp = dst_p + ".tmp"
            pd.to_pickle(p1_r, tmp)
            os.replace(tmp, dst_p)
            done += 1
        if verbose:
            print(f"[{tag}:{key}] {len(pkls)} splits ready ({done} newly derived from main preds)", flush=True)
    return collect(tag, out_dir)


def run_p1_scaling_curve(datasets: List[str], out_dir: str, models: List[str],
                         n_grid: Tuple[int, ...] = (500, 1000, 5000, 20000),
                         cfg: Optional[Config] = None) -> pd.DataFrame:
    """Subsample outer test folds of large datasets to measure P1 oracle-threshold MCC inflation vs n_test."""
    use_cfg = cfg or Config(threshold_objective="mcc")
    rows = []
    for key in datasets:
        src_dir = os.path.join(out_dir, "main", key)
        pkls = sorted(f for f in os.listdir(src_dir) if f.endswith(".pkl"))
        for fn in pkls:
            clean_r = pd.read_pickle(os.path.join(src_dir, fn))
            res_df = clean_r["results"].set_index("Model")
            preds_df = clean_r["preds"]
            seed = int(clean_r["results"]["Seed"].iloc[0])
            rep = int(clean_r["results"]["Repetition"].iloc[0])
            fold = int(clean_r["results"]["Fold"].iloc[0])
            for mname in models:
                if mname not in res_df.index:
                    continue
                sub = preds_df[preds_df["Model"] == mname]
                if sub.empty:
                    continue
                yte = sub["y"].values.astype(int)
                pt = sub["p"].values.astype(np.float64)
                thr_clean = float(res_df.loc[mname, "Threshold"])
                n_full = len(yte)
                for n_sub in list(n_grid) + [n_full]:
                    if n_sub > n_full:
                        continue
                    if n_sub == n_full:
                        y_s, p_s = yte, pt
                        label_n = int(n_full)
                        is_full = True
                    else:
                        idx_s, _ = train_test_split(
                            np.arange(n_full), train_size=int(n_sub),
                            random_state=stable_seed("p1_scale", key, seed, rep, fold, n_sub) % (2**31 - 1),
                            stratify=yte,
                        )
                        y_s, p_s = yte[idx_s], pt[idx_s]
                        label_n = int(n_sub)
                        is_full = False
                    mcc_clean = metrics_from_probs(y_s, p_s, thr_clean)["MCC"]
                    thr_oracle = select_threshold(y_s, p_s, use_cfg.threshold_grid, use_cfg.threshold_objective, use_cfg.threshold_min_recall)
                    mcc_oracle = metrics_from_probs(y_s, p_s, thr_oracle)["MCC"]
                    rows.append(dict(
                        Dataset=key, Seed=seed, Repetition=rep, Fold=fold, Model=mname,
                        n_test_sub=label_n, is_full_fold=is_full, pos_sub=int(y_s.sum()),
                        MCC_Clean=float(mcc_clean), MCC_Oracle=float(mcc_oracle),
                        Delta_MCC=float(mcc_oracle - mcc_clean),
                    ))
    df_out = pd.DataFrame(rows)
    csv_dir = os.path.join(out_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    df_out.to_csv(os.path.join(csv_dir, "pitfall_p1_scaling_split_level.csv"), index=False)
    return df_out
