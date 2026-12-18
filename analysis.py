"""
analysis (v2) — Statistical analysis, equivalence/sensitivity/negative-control testing,
unconfounded calibration arms, site-specific evaluation, clean-vs-clean null control
for pitfall ablations, TrueType vector figures, and automated `numbers.tex` macro generation.

Reads strictly from `results_v2/` (zero legacy rows) and writes all CSVs, figures,
`paper_numbers.json`, and `paper_ijcnn2027/numbers.tex`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import shutil
import numpy as np
import pandas as pd
from scipy import stats

import fedbench as fb

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
})

ALL_DATASETS = [
    "heart_4site", "diabetes_130", "cdc_diabetes", "stroke",
    "pima", "breast_cancer", "kidney",
]
PRIMARY_DATASETS = ["heart_4site", "stroke", "diabetes_130", "cdc_diabetes"]
LARGE_DATASETS = ["diabetes_130", "cdc_diabetes"]

# Exact 8-contrast confirmatory Holm family (ANALYSIS_PLAN.md Section 4)
PRE_SPEC_COMPARISONS = [
    ("CentralizedMLP-Parity", "FedAvg"),
    ("FedAvg", "LocalOnly-Weighted"),
    ("FedProx", "FedAvg"),
    ("FedAdam", "FedAvg"),
    ("FedNova", "FedAvg"),
    ("SCAFFOLD", "FedAvg-SGD"),
    ("FedXGBoost", "FedAvg"),
    ("XGBoost-Parity", "FedXGBoost"),
]

# Exploratory paired contrasts (exported separately; outside confirmatory Holm family)
EXPLORATORY_COMPARISONS = [
    ("CentralizedMLP-Parity", "FedProx"),
    ("CentralizedMLP-Parity", "FedXGBoost"),
    ("FedYogi", "FedAvg"),
    ("AdaptiveFedProx", "FedProx"),
    ("FedAvg", "LocalOnly-SiteWeighted"),
    ("CentralizedMLP-Parity", "LogisticRegression-Parity"),
    ("CentralizedMLP-Parity", "XGBoost-Parity"),
]

PRIMARY_MARGINS = {"PR_AUC": 0.02, "ROC_AUC": 0.02, "MCC": 0.03}

PITFALL_MODELS = [
    "CentralizedMLP-Parity", "LogisticRegression-Parity", "RandomForest-Parity", "XGBoost-Parity",
    "FedAvg", "FedProx", "FedAdam", "FedAvg-SGD", "SCAFFOLD", "FedXGBoost",
]
PITFALL_TAGS = [
    ("clean_null", "Clean-Null (seed)"),
    ("pitfall_p1_thr_test", "P1: Test-Threshold"),
    ("pitfall_p2_prep_all", "P2: Global-Preproc"),
    ("pitfall_p3_prep_trainval", "P3: Val-Contam-Preproc"),
    ("pitfall_p4_round_test", "P4: Test-Round"),
    ("pitfall_p_all_leaky", "Combined (P1+P2+P4)"),
    ("pitfall_p6_tune_eval", "P6: Eval-Record-Tune"),
]


# =============================================================================
# 1. Fast selective pickle collector (avoids loading multi-GB preds unless asked)
# =============================================================================
def collect_keys(tag: str, out_dir: str, keys: Sequence[str] = ("results",)) -> Dict[str, pd.DataFrame]:
    parts: Dict[str, List[pd.DataFrame]] = {k: [] for k in keys}
    base = os.path.join(out_dir, tag)
    if not os.path.isdir(base):
        return {k: pd.DataFrame() for k in keys}
    for ds_key in sorted(os.listdir(base)):
        ds_path = os.path.join(base, ds_key)
        if not os.path.isdir(ds_path):
            continue
        for fn in sorted(os.listdir(ds_path)):
            if fn.endswith(".pkl"):
                r = pd.read_pickle(os.path.join(ds_path, fn))
                for k in keys:
                    if k in r and len(r[k]):
                        parts[k].append(r[k])
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in parts.items()}


# =============================================================================
# 2. Core statistical inference (Nadeau-Bengio, Holm, TOST, Bayesian ROPE)
# =============================================================================
def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    out = np.full(m, np.nan, dtype=float)
    finite_idx = np.where(np.isfinite(p))[0]
    if len(finite_idx) == 0:
        return out
    pf = p[finite_idx]
    k = len(pf)
    order = np.argsort(pf)
    adj = np.empty(k, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (k - rank) * float(pf[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out[finite_idx] = adj
    return out


def nadeau_bengio_stats(diffs: np.ndarray, ratio: float = 0.25,
                        margin: Optional[float] = None) -> Dict[str, float]:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    J = len(d)
    if J < 2:
        return dict(J=J, MeanDiff=np.nan, SD_diff=np.nan, SE_corr=np.nan,
                    CI95_low=np.nan, CI95_high=np.nan, t_stat=np.nan, p_raw=np.nan,
                    p_tost=np.nan, P_ROPE=np.nan, P_A_better=np.nan, P_B_better=np.nan,
                    MDE_80=np.nan, BayesianDecision="insufficient")
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_corr = float(np.sqrt((1.0 / J + ratio) * (sd_d ** 2)))
    df = J - 1
    t_crit = float(stats.t.ppf(0.975, df))
    t_pow = float(stats.t.ppf(0.80, df))
    ci_lo = mean_d - t_crit * se_corr
    ci_hi = mean_d + t_crit * se_corr
    mde_80 = (t_crit + t_pow) * se_corr

    if se_corr <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else np.sign(mean_d) * np.inf
        p_raw = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_stat = mean_d / se_corr
        p_raw = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df)))

    p_tost = np.nan
    p_rope = np.nan
    p_ab = np.nan
    p_ba = np.nan
    bdec = "no_margin"
    if margin is not None and margin > 0:
        if se_corr <= 1e-15:
            p_tost = 0.0 if abs(mean_d) < margin else 1.0
            p_rope = 1.0 if abs(mean_d) <= margin else 0.0
            p_ab = 1.0 if mean_d > margin else 0.0
            p_ba = 1.0 if mean_d < -margin else 0.0
        else:
            t1 = (mean_d + margin) / se_corr
            t2 = (margin - mean_d) / se_corr
            p_tost = float(max(1.0 - stats.t.cdf(t1, df), 1.0 - stats.t.cdf(t2, df)))
            cdf_hi = float(stats.t.cdf((margin - mean_d) / se_corr, df))
            cdf_lo = float(stats.t.cdf((-margin - mean_d) / se_corr, df))
            p_rope = max(0.0, min(1.0, cdf_hi - cdf_lo))
            p_ab = max(0.0, min(1.0, 1.0 - cdf_hi))
            p_ba = max(0.0, min(1.0, cdf_lo))
        if p_rope >= 0.95:
            bdec = "equivalent"
        elif p_ab >= 0.95:
            bdec = "A_better"
        elif p_ba >= 0.95:
            bdec = "B_better"
        else:
            bdec = "inconclusive"

    return dict(
        J=int(J), MeanDiff=mean_d, SD_diff=sd_d, SE_corr=se_corr,
        CI95_low=ci_lo, CI95_high=ci_hi, t_stat=float(t_stat), p_raw=float(p_raw),
        p_tost=float(p_tost) if np.isfinite(p_tost) else np.nan,
        P_ROPE=float(p_rope) if np.isfinite(p_rope) else np.nan,
        P_A_better=float(p_ab) if np.isfinite(p_ab) else np.nan,
        P_B_better=float(p_ba) if np.isfinite(p_ba) else np.nan,
        MDE_80=float(mde_80), BayesianDecision=bdec,
    )


def summarize_with_ci(df: pd.DataFrame, group_cols: List[str], metrics: Sequence[str],
                      ratio: float = 0.25) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["J"] = int(len(g))
        for met in metrics:
            if met not in g.columns:
                continue
            vals = g[met].dropna().values.astype(float)
            n = len(vals)
            if n == 0:
                row[f"{met}_mean"] = row[f"{met}_sd"] = row[f"{met}_ci95_low"] = row[f"{met}_ci95_high"] = np.nan
            else:
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
                se = sd / np.sqrt(n) if n > 1 else 0.0
                tc = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
                row[f"{met}_mean"] = mu
                row[f"{met}_sd"] = sd
                row[f"{met}_ci95_low"] = mu - tc * se
                row[f"{met}_ci95_high"] = mu + tc * se
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison_table(df: pd.DataFrame, metrics: Sequence[str],
                            comparisons: Sequence[Tuple[str, str]],
                            ratio: float = 0.25,
                            margins: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    m_map = PRIMARY_MARGINS if margins is None else margins
    rows = []
    for ds_key in ALL_DATASETS:
        sub = df[df["Dataset"] == ds_key]
        if sub.empty:
            continue
        for met in metrics:
            if met not in sub.columns:
                continue
            piv = sub.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
            margin = m_map.get(met, None)
            fam_rows = []
            for a, b in comparisons:
                if a not in piv.columns or b not in piv.columns:
                    continue
                pair = piv[[a, b]].dropna()
                if len(pair) < 2:
                    continue
                st = nadeau_bengio_stats(pair[a].values - pair[b].values, ratio=ratio, margin=margin)
                fam_rows.append(dict(Dataset=ds_key, Metric=met, A=a, B=b, Margin=margin, **st))
            if fam_rows:
                p_h = holm_adjust([r["p_raw"] for r in fam_rows])
                p_th = holm_adjust([r["p_tost"] for r in fam_rows])
                for r, ph, pth in zip(fam_rows, p_h, p_th):
                    r["p_holm"] = float(ph) if np.isfinite(ph) else np.nan
                    r["p_tost_holm"] = float(pth) if np.isfinite(pth) else np.nan
                    r["TOST_Equiv_Holm"] = bool(np.isfinite(pth) and pth < 0.05)
                    rows.append(r)
    return pd.DataFrame(rows)


# =============================================================================
# 3. Dataset reproducibility table (with 20/80 dev/eval split sizes + exact MissingCells + 4-site MD5s)
# =============================================================================
def build_dataset_table(data_dir: str, csv_dir: str) -> pd.DataFrame:
    rows = []
    for key in ALL_DATASETS:
        ds = fb.load_raw(key, data_dir)
        ds_dev, ds_eval, dev_idx, eval_idx = fb.split_dev_eval(ds, dev_frac=0.20)
        d = fb.encoded_dim(ds)
        if key == "heart_4site":
            fname = "processed.{cleveland,hungarian,switzerland,va}.data"
            site_hashes = []
            for sname in sorted(fb.HEART_SITE_FILES.keys()):
                sfile = fb.HEART_SITE_FILES[sname]
                sp = os.path.join(data_dir, sfile)
                h = hashlib.md5(open(sp, "rb").read()).hexdigest() if os.path.exists(sp) else "missing"
                site_hashes.append(f"{sname}:{h}")
            f_md5 = "; ".join(site_hashes)
            part = "Natural (4 hospitals)"
        else:
            fname = fb.DATA_FILES[key]
            sp = os.path.join(data_dir, fname)
            f_md5 = hashlib.md5(open(sp, "rb").read()).hexdigest() if os.path.exists(sp) else "missing"
            part = "Dirichlet (K=5)"
        rows.append(dict(
            Dataset=key,
            Label=fb.DATASET_LABELS[key],
            Partition=part,
            InitialRecords=int(ds.notes.get("initial_records", len(ds.y))),
            FinalRecords=int(len(ds.y)),
            DevRecords=int(len(dev_idx)),
            EvalRecords=int(len(eval_idx)),
            RawFeatures=int(ds.X.shape[1]),
            EncodedDim=int(d),
            Positives=int(ds.y.sum()),
            PositivePct=round(100.0 * float(ds.y.mean()), 2),
            Prevalence=float(ds.y.mean()),
            MissingCells=int(ds.X.isna().sum().sum()),
            File=fname,
            MD5=f_md5,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(csv_dir, "dataset_reproducibility_table.csv"), index=False)
    return df


# =============================================================================
# 4. Equivalence margin sensitivity & negative controls (N8 / P0-4)
# =============================================================================
def build_margin_sensitivity_and_negctrl(main_res: pd.DataFrame, neg_res: pd.DataFrame,
                                         ds_df: pd.DataFrame, csv_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    prev_map = ds_df.set_index("Dataset")["Prevalence"].to_dict()
    sens_rows = []
    target_pairs = [
        ("CentralizedMLP-Parity", "FedAvg"),
        ("FedAvg", "LocalOnly-Weighted"),
        ("FedProx", "FedAvg"),
        ("XGBoost-Parity", "FedXGBoost"),
    ]
    for ds_key in PRIMARY_DATASETS:
        sub = main_res[main_res["Dataset"] == ds_key]
        prev = float(prev_map[ds_key])
        for met in ("PR_AUC", "MCC"):
            piv = sub.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
            cmlp_mean = float(piv["CentralizedMLP-Parity"].mean()) if "CentralizedMLP-Parity" in piv.columns else np.nan
            lift = max(cmlp_mean - prev, 0.01) if met == "PR_AUC" else max(cmlp_mean, 0.01)
            margin_specs = [
                ("abs_0.01", 0.01),
                ("abs_0.02", 0.02),
                ("abs_0.03", 0.03),
                ("rel_10pct_lift", round(0.10 * lift, 4)),
                ("rel_20pct_lift", round(0.20 * lift, 4)),
            ]
            for a, b in target_pairs:
                if a not in piv.columns or b not in piv.columns:
                    continue
                pair = piv[[a, b]].dropna()
                if len(pair) < 2:
                    continue
                diffs = pair[a].values - pair[b].values
                for m_label, m_val in margin_specs:
                    st = nadeau_bengio_stats(diffs, ratio=0.25, margin=m_val)
                    sens_rows.append(dict(
                        Dataset=ds_key, Metric=met, A=a, B=b,
                        MarginLabel=m_label, MarginVal=float(m_val),
                        MeanDiff=st["MeanDiff"], CI95_low=st["CI95_low"], CI95_high=st["CI95_high"],
                        p_tost=st["p_tost"], P_ROPE=st["P_ROPE"],
                        TOST_Equiv=bool(np.isfinite(st["p_tost"]) and st["p_tost"] < 0.05),
                        BayesianDecision=st["BayesianDecision"],
                    ))
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(csv_dir, "equivalence_margin_sensitivity.csv"), index=False)

    # Negative controls: 1-round FedAvg vs CentralizedMLP-Parity + LocalOnly-Weighted vs FedAvg on natural Heart
    nc_rows = []
    for ds_key in ("heart_4site", "diabetes_130", "cdc_diabetes"):
        sub_m = main_res[(main_res["Dataset"] == ds_key) & (main_res["Model"] == "CentralizedMLP-Parity")]
        sub_n = neg_res[(neg_res["Dataset"] == ds_key) & (neg_res["Model"] == "FedAvg")]
        if not sub_m.empty and not sub_n.empty:
            merged = sub_m.merge(sub_n, on=["Dataset", "Seed", "Repetition", "Fold"], suffixes=("_A", "_B"))
            for met in ("PR_AUC", "MCC"):
                margin = PRIMARY_MARGINS[met]
                st = nadeau_bengio_stats(merged[f"{met}_A"].values - merged[f"{met}_B"].values, ratio=0.25, margin=margin)
                nc_rows.append(dict(
                    Dataset=ds_key, Metric=met, Control="C-MLP vs FedAvg(1-round)", Margin=margin,
                    MeanDiff=st["MeanDiff"], CI95_low=st["CI95_low"], CI95_high=st["CI95_high"],
                    p_raw=st["p_raw"], p_tost=st["p_tost"], P_ROPE=st["P_ROPE"],
                    TOST_Equiv=bool(np.isfinite(st["p_tost"]) and st["p_tost"] < 0.05),
                    BayesianDecision=st["BayesianDecision"],
                ))
    # Add natural Heart FedAvg vs LocalOnly-Weighted as second negative control
    sub_h = main_res[main_res["Dataset"] == "heart_4site"]
    for met in ("PR_AUC", "MCC"):
        piv = sub_h.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
        if {"FedAvg", "LocalOnly-Weighted"}.issubset(piv.columns):
            pair = piv[["FedAvg", "LocalOnly-Weighted"]].dropna()
            margin = PRIMARY_MARGINS[met]
            st = nadeau_bengio_stats(pair["FedAvg"].values - pair["LocalOnly-Weighted"].values, ratio=0.25, margin=margin)
            nc_rows.append(dict(
                Dataset="heart_4site", Metric=met, Control="FedAvg vs LocalOnly-Weighted (Heart)", Margin=margin,
                MeanDiff=st["MeanDiff"], CI95_low=st["CI95_low"], CI95_high=st["CI95_high"],
                p_raw=st["p_raw"], p_tost=st["p_tost"], P_ROPE=st["P_ROPE"],
                TOST_Equiv=bool(np.isfinite(st["p_tost"]) and st["p_tost"] < 0.05),
                BayesianDecision=st["BayesianDecision"],
            ))
    nc_df = pd.DataFrame(nc_rows)
    nc_df.to_csv(os.path.join(csv_dir, "tost_negative_controls.csv"), index=False)
    return sens_df, nc_df


# =============================================================================
# 5. Unconfounded Calibration Arms (N6 / P0-5)
# =============================================================================
def analyze_calibration_arms(out_dir: str, csv_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    bce_df = collect_keys("cal_bce", out_dir, ("results",))["results"]
    wbce_df = collect_keys("cal_wbce", out_dir, ("results",))["results"]
    if bce_df.empty or wbce_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    bce_df = bce_df.assign(Arm="unweighted_bce")
    wbce_df = wbce_df.assign(Arm="weighted_wbce")
    both = pd.concat([bce_df, wbce_df], ignore_index=True)

    cal_metrics = ["PR_AUC", "MCC", "Brier", "ECE", "CalSlope", "CalIntercept",
                   "Brier_Cal", "ECE_Cal", "CalSlope_Cal", "CalIntercept_Cal", "MCC_Cal"]
    cal_sum = summarize_with_ci(both, ["Dataset", "Arm", "Model"], cal_metrics)
    cal_sum.to_csv(os.path.join(csv_dir, "calibration_arms_summary.csv"), index=False)

    # Paired comparisons: (1) weighted vs unweighted raw, (2) Platt recalibrated vs raw within each arm
    paired_rows = []
    for ds_key in ("stroke", "diabetes_130", "cdc_diabetes"):
        b_s = bce_df[bce_df["Dataset"] == ds_key]
        w_s = wbce_df[wbce_df["Dataset"] == ds_key]
        models = sorted(set(b_s["Model"]).intersection(set(w_s["Model"])))
        for m in models:
            mb = b_s[b_s["Model"] == m]
            mw = w_s[w_s["Model"] == m]
            mg = mw.merge(mb, on=["Dataset", "Seed", "Repetition", "Fold"], suffixes=("_wbce", "_bce"))
            for met in ("ECE", "Brier", "MCC", "PR_AUC"):
                st = nadeau_bengio_stats(mg[f"{met}_wbce"].values - mg[f"{met}_bce"].values, ratio=0.25)
                paired_rows.append(dict(Dataset=ds_key, Model=m, Contrast="wbce_raw - bce_raw", Metric=met,
                                        MeanA=float(mg[f"{met}_wbce"].mean()), MeanB=float(mg[f"{met}_bce"].mean()), **st))
            for arm_lbl, sub_arm in [("weighted_wbce", mw), ("unweighted_bce", mb)]:
                for met, cal_col in [("ECE", "ECE_Cal"), ("Brier", "Brier_Cal"), ("MCC", "MCC_Cal")]:
                    st = nadeau_bengio_stats(sub_arm[cal_col].values - sub_arm[met].values, ratio=0.25)
                    paired_rows.append(dict(Dataset=ds_key, Model=m, Contrast=f"{arm_lbl}: platt - raw", Metric=met,
                                            MeanA=float(sub_arm[cal_col].mean()), MeanB=float(sub_arm[met].mean()), **st))
    cal_paired = pd.DataFrame(paired_rows)
    if not cal_paired.empty:
        cal_paired["p_holm"] = np.nan
        for (ds_k, ctr, met), idx in cal_paired.groupby(["Dataset", "Contrast", "Metric"]).groups.items():
            cal_paired.loc[idx, "p_holm"] = holm_adjust(cal_paired.loc[idx, "p_raw"].values)
        cal_paired.to_csv(os.path.join(csv_dir, "calibration_arms_paired.csv"), index=False)
    return cal_sum, cal_paired


# =============================================================================
# 6. Site-Specific Local-Only & Federated Scoring (N7 / P0-7)
# =============================================================================
def analyze_site_eval(site_eval: pd.DataFrame, csv_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if site_eval.empty:
        return pd.DataFrame(), pd.DataFrame()
    # 1. Per-site table for 4-site Heart
    h_se = site_eval[site_eval["Dataset"] == "heart_4site"]
    heart_per_site = summarize_with_ci(h_se, ["Site", "Model"], ["PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE", "n_site_test"])
    heart_per_site.to_csv(os.path.join(csv_dir, "site_eval_heart_per_site.csv"), index=False)

    # 2. Split-level size-weighted site-specific scores & paired test (FedAvg vs LocalOnly on each client's own test records)
    paired_rows = []
    for ds_key in PRIMARY_DATASETS:
        sub = site_eval[site_eval["Dataset"] == ds_key]
        if sub.empty:
            continue
        # Aggregate per (Seed, Repetition, Fold, Model) weighted by n_site_test
        agg_rows = []
        for (s, r, f, m), g in sub.groupby(["Seed", "Repetition", "Fold", "Model"]):
            w = g["n_site_test"].values.astype(float)
            w = w / w.sum()
            rec = dict(Dataset=ds_key, Seed=s, Repetition=r, Fold=f, Model=m)
            for met in ("PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE"):
                vals = g[met].values.astype(float)
                mask = np.isfinite(vals)
                rec[met] = float(np.dot(w[mask] / w[mask].sum(), vals[mask])) if mask.any() else np.nan
            agg_rows.append(rec)
        adf = pd.DataFrame(agg_rows)
        for a, b in [("FedAvg", "LocalOnly"), ("CentralizedMLP-Parity", "LocalOnly"), ("FedProx", "LocalOnly")]:
            for met in ("PR_AUC", "MCC"):
                piv = adf.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
                if a not in piv.columns or b not in piv.columns:
                    continue
                pair = piv[[a, b]].dropna()
                if len(pair) < 2:
                    continue
                st = nadeau_bengio_stats(pair[a].values - pair[b].values, ratio=0.25, margin=PRIMARY_MARGINS[met])
                paired_rows.append(dict(
                    Dataset=ds_key, Metric=met, A=a, B=b,
                    MeanA=float(pair[a].mean()), MeanB=float(pair[b].mean()), **st,
                ))
    site_paired = pd.DataFrame(paired_rows)
    if not site_paired.empty:
        site_paired["p_holm"] = np.nan
        for (ds_k, met), idx in site_paired.groupby(["Dataset", "Metric"]).groups.items():
            site_paired.loc[idx, "p_holm"] = holm_adjust(site_paired.loc[idx, "p_raw"].values)
        site_paired.to_csv(os.path.join(csv_dir, "site_eval_paired.csv"), index=False)
    return heart_per_site, site_paired


# =============================================================================
# 7. Pitfall Ablation + Clean-vs-Clean Null Control + Bootstrap CIs + P1 Scaling + P5 (N1-N4)
# =============================================================================
def _bootstrap_rank_and_mean(clean_piv: pd.DataFrame, comp_piv: pd.DataFrame,
                             n_boot: int = 2000, seed: int = 2026) -> Dict[str, object]:
    """Paired split-level bootstrap for mean inflation, Spearman rho, Kendall tau, and P(top-1 flip)."""
    common_idx = clean_piv.index.intersection(comp_piv.index)
    common_cols = [m for m in PITFALL_MODELS if m in clean_piv.columns and m in comp_piv.columns]
    A = clean_piv.loc[common_idx, common_cols].values.astype(float)  # (J, M)
    B = comp_piv.loc[common_idx, common_cols].values.astype(float)   # (J, M)
    valid = np.all(np.isfinite(A), axis=1) & np.all(np.isfinite(B), axis=1)
    A, B = A[valid], B[valid]
    J, M = A.shape
    if J < 2 or M < 3:
        return dict(J=J, MeanInfl=np.nan, MeanInfl_lo=np.nan, MeanInfl_hi=np.nan,
                    MeanInfl_NB_lo=np.nan, MeanInfl_NB_hi=np.nan, MeanInfl_NB_SE=np.nan, MeanInfl_NB_p=np.nan,
                    Spearman_rho=np.nan, Rho_lo=np.nan, Rho_hi=np.nan,
                    Kendall_tau=np.nan, Tau_lo=np.nan, Tau_hi=np.nan,
                    Top1_Clean="", Top1_Comp="", Top1_Changed=False, Boot_Top1_Flip_Rate=np.nan)

    mean_a = A.mean(axis=0)
    mean_b = B.mean(axis=0)
    mean_diff_models = mean_b - mean_a
    mean_infl = float(np.mean(mean_diff_models))
    rho = float(stats.spearmanr(mean_a, mean_b).statistic)
    tau = float(stats.kendalltau(mean_a, mean_b).statistic)
    top1_a = common_cols[int(np.argmax(mean_a))]
    top1_b = common_cols[int(np.argmax(mean_b))]
    top1_changed = bool(top1_a != top1_b)

    rng = np.random.default_rng(seed)
    b_infl = np.empty(n_boot, dtype=float)
    b_rho = np.empty(n_boot, dtype=float)
    b_tau = np.empty(n_boot, dtype=float)
    b_flip = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, J, size=J)
        ma = A[idx].mean(axis=0)
        mb = B[idx].mean(axis=0)
        b_infl[b] = float(np.mean(mb - ma))
        b_rho[b] = float(stats.spearmanr(ma, mb).statistic)
        b_tau[b] = float(stats.kendalltau(ma, mb).statistic)
        b_flip[b] = float(int(np.argmax(ma)) != int(np.argmax(mb)))

    # T9 (B5): Nadeau-Bengio corrected CI on the split-level across-model mean inflation
    nb_mean = nadeau_bengio_stats((B - A).mean(axis=1), ratio=0.25)

    return dict(
        J=int(J),
        MeanInfl=mean_infl,
        MeanInfl_lo=float(np.nanpercentile(b_infl, 2.5)),
        MeanInfl_hi=float(np.nanpercentile(b_infl, 97.5)),
        MeanInfl_NB_lo=float(nb_mean["CI95_low"]),
        MeanInfl_NB_hi=float(nb_mean["CI95_high"]),
        MeanInfl_NB_SE=float(nb_mean["SE_corr"]),
        MeanInfl_NB_p=float(nb_mean["p_raw"]),
        Spearman_rho=rho,
        Rho_lo=float(np.nanpercentile(b_rho, 2.5)),
        Rho_hi=float(np.nanpercentile(b_rho, 97.5)),
        Kendall_tau=tau,
        Tau_lo=float(np.nanpercentile(b_tau, 2.5)),
        Tau_hi=float(np.nanpercentile(b_tau, 97.5)),
        Top1_Clean=top1_a,
        Top1_Comp=top1_b,
        Top1_Changed=top1_changed,
        Boot_Top1_Flip_Rate=float(np.mean(b_flip)),
    )


def analyze_pitfalls(main_res: pd.DataFrame, out_dir: str, csv_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Export per-split pitfall CSV across all presets + clean + clean_null (P0-10)
    keep_cols = ["Dataset", "Seed", "Repetition", "Fold", "Tag", "PitfallMode", "Model",
                 "MCC", "PR_AUC", "ROC_AUC", "Brier", "ECE", "Threshold", "n_test"]
    split_frames = []
    clean_sub = main_res[main_res["Dataset"].isin(PRIMARY_DATASETS) & main_res["Model"].isin(PITFALL_MODELS)].copy()
    clean_sub["Preset"] = "clean"
    split_frames.append(clean_sub[[c for c in keep_cols if c in clean_sub.columns] + ["Preset"]])

    preset_dfs: Dict[str, pd.DataFrame] = {}
    for tag, label in PITFALL_TAGS:
        df_t = collect_keys(tag, out_dir, ("results",))["results"]
        if df_t.empty:
            continue
        df_t = df_t[df_t["Dataset"].isin(PRIMARY_DATASETS) & df_t["Model"].isin(PITFALL_MODELS)].copy()
        df_t["Preset"] = tag
        preset_dfs[tag] = df_t
        split_frames.append(df_t[[c for c in keep_cols if c in df_t.columns] + ["Preset"]])

    # Also include P5 in per-split export
    p5_df = collect_keys("pitfall_p5_no_dedup", out_dir, ("results",))["results"]
    if not p5_df.empty:
        p5_df = p5_df[p5_df["Model"].isin(PITFALL_MODELS)].copy()
        p5_df["Preset"] = "pitfall_p5_no_dedup"
        extra_c = ["PatientOverlapFrac"] if "PatientOverlapFrac" in p5_df.columns else []
        split_frames.append(p5_df[[c for c in keep_cols if c in p5_df.columns] + extra_c + ["Preset"]])

    pd.concat(split_frames, ignore_index=True).to_csv(os.path.join(csv_dir, "pitfall_split_level.csv"), index=False)

    # Paired per-model inflation + Holm adjustment + bootstrap rank/mean table
    infl_rows = []
    rank_rows = []
    for ds_key in PRIMARY_DATASETS:
        c_ds = clean_sub[clean_sub["Dataset"] == ds_key]
        for tag, label in PITFALL_TAGS:
            if tag not in preset_dfs:
                continue
            p_ds = preset_dfs[tag]
            p_ds = p_ds[p_ds["Dataset"] == ds_key]
            if p_ds.empty:
                continue
            for met in ("MCC", "PR_AUC", "ROC_AUC"):
                c_piv = c_ds.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
                p_piv = p_ds.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
                common_idx = c_piv.index.intersection(p_piv.index)
                fam = []
                for m in PITFALL_MODELS:
                    if m not in c_piv.columns or m not in p_piv.columns:
                        continue
                    pair = pd.DataFrame({"c": c_piv.loc[common_idx, m], "p": p_piv.loc[common_idx, m]}).dropna()
                    if len(pair) < 2:
                        continue
                    st = nadeau_bengio_stats(pair["p"].values - pair["c"].values, ratio=0.25)
                    fam.append(dict(Dataset=ds_key, Preset=tag, PresetLabel=label, Metric=met, Model=m,
                                    CleanMean=float(pair["c"].mean()), CompMean=float(pair["p"].mean()), **st))
                if not fam:
                    continue
                p_h = holm_adjust([r["p_raw"] for r in fam])
                for r, ph in zip(fam, p_h):
                    r["p_holm"] = float(ph) if np.isfinite(ph) else np.nan
                    infl_rows.append(r)

                # Bootstrap rank & across-model mean inflation
                bstat = _bootstrap_rank_and_mean(c_piv, p_piv, n_boot=2000, seed=fb.stable_seed("boot", ds_key, tag, met))
                max_row = max(fam, key=lambda x: x["MeanDiff"] if np.isfinite(x["MeanDiff"]) else -999)
                n_sig_raw = sum(1 for r in fam if np.isfinite(r["p_raw"]) and r["p_raw"] < 0.05)
                n_sig_holm = sum(1 for r in fam if np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05)

                # Gap distortion on THIS SAME metric only (zero metric mixing!)
                gap_dist = np.nan
                if {"CentralizedMLP-Parity", "FedAvg"}.issubset(c_piv.columns) and {"CentralizedMLP-Parity", "FedAvg"}.issubset(p_piv.columns):
                    g_c = float((c_piv.loc[common_idx, "CentralizedMLP-Parity"] - c_piv.loc[common_idx, "FedAvg"]).mean())
                    g_p = float((p_piv.loc[common_idx, "CentralizedMLP-Parity"] - p_piv.loc[common_idx, "FedAvg"]).mean())
                    gap_dist = g_p - g_c

                rank_rows.append(dict(
                    Dataset=ds_key, Preset=tag, PresetLabel=label, Metric=met,
                    **bstat,
                    MaxInfl_Model=max_row["Model"],
                    MaxInfl=max_row["MeanDiff"],
                    MaxInfl_CI_lo=max_row["CI95_low"],
                    MaxInfl_CI_hi=max_row["CI95_high"],
                    MaxInfl_p_holm=max_row["p_holm"],
                    N_Models_Sig_Raw=int(n_sig_raw),
                    N_Models_Sig_Holm=int(n_sig_holm),
                    GapDistortion_CMLP_minus_FedAvg=gap_dist,
                ))

    infl_df = pd.DataFrame(infl_rows)
    rank_df = pd.DataFrame(rank_rows)
    infl_df.to_csv(os.path.join(csv_dir, "pitfall_inflation_paired.csv"), index=False)
    rank_df.to_csv(os.path.join(csv_dir, "pitfall_rank_shifts.csv"), index=False)

    # P1 n_test scaling curve summary
    p1_sc_path = os.path.join(csv_dir, "pitfall_p1_scaling_split_level.csv")
    p1_sc_sum = pd.DataFrame()
    if os.path.exists(p1_sc_path):
        sc_df = pd.read_csv(p1_sc_path)
        p1_sc_sum = summarize_with_ci(sc_df, ["Dataset", "n_test_sub"], ["MCC_Clean", "MCC_Oracle", "Delta_MCC"])
        p1_sc_sum.to_csv(os.path.join(csv_dir, "pitfall_p1_scaling_summary.csv"), index=False)

    # P5 (no patient dedup on diabetes_130) summary (Welch comparison vs clean deduplicated diabetes_130)
    p5_rows = []
    if not p5_df.empty:
        c_d130 = clean_sub[clean_sub["Dataset"] == "diabetes_130"]
        pat_ov = float(p5_df["PatientOverlapFrac"].mean()) if "PatientOverlapFrac" in p5_df.columns else np.nan
        for m in PITFALL_MODELS:
            cm = c_d130[c_d130["Model"] == m]
            pm = p5_df[p5_df["Model"] == m]
            if cm.empty or pm.empty:
                continue
            for met in ("PR_AUC", "ROC_AUC", "MCC"):
                v_c = cm[met].dropna().values.astype(float)
                v_p = pm[met].dropna().values.astype(float)
                diff = float(v_p.mean() - v_c.mean())
                se_c = np.sqrt((1.0 / len(v_c) + 0.25) * np.var(v_c, ddof=1))
                se_p = np.sqrt((1.0 / len(v_p) + 0.25) * np.var(v_p, ddof=1))
                se_diff = float(np.sqrt(se_c ** 2 + se_p ** 2))
                df_w = min(len(v_c), len(v_p)) - 1
                tc = float(stats.t.ppf(0.975, df_w))
                p_val = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / max(se_diff, 1e-12), df_w)))
                p5_rows.append(dict(
                    Dataset="diabetes_130", Model=m, Metric=met,
                    PatientOverlapFrac=pat_ov,
                    CleanMean=float(v_c.mean()), P5_NoDedupMean=float(v_p.mean()),
                    Delta=diff, CI95_low=diff - tc * se_diff, CI95_high=diff + tc * se_diff,
                    p_raw=p_val,
                ))
    p5_sum = pd.DataFrame(p5_rows)
    if not p5_sum.empty:
        p5_sum["p_holm"] = np.nan
        for met, idx in p5_sum.groupby("Metric").groups.items():
            p5_sum.loc[idx, "p_holm"] = holm_adjust(p5_sum.loc[idx, "p_raw"].values)
        p5_sum.to_csv(os.path.join(csv_dir, "pitfall_p5_summary.csv"), index=False)

    return infl_df, rank_df, p1_sc_sum, p5_sum


# =============================================================================
# 8. Focal, LOSO & Realism Sweeps (with 95% CIs on BOTH large cohorts)
# =============================================================================
def analyze_p1_scaling_fit(main_res: pd.DataFrame, out_dir: str, ds_df: pd.DataFrame,
                           csv_dir: str, n_boot: int = 2000, seed: int = 2026) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Task T10 (B4): Combine P1 full-fold (Heart, Stroke) and subsampled (Diab130, BRFSS) Delta_MCC,
    and fit log-log power laws against both n_test and minority-class count n_pos with bootstrap 95% CIs.
    """
    prev_map = ds_df.set_index("Dataset")["PositivePct"].to_dict()
    split_rows = []

    sc_path = os.path.join(csv_dir, "pitfall_p1_scaling_split_level.csv")
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path)
        # Collapse 1-row full-fold rounding differences (11198/11199 -> 11198; 40588/40589 -> 40589)
        fixed_sub = {500, 1000, 5000, 20000}
        def _norm_nt(row):
            nt_i = int(round(float(row["n_test_sub"])))
            if nt_i in fixed_sub:
                return nt_i
            return 11198 if row["Dataset"] == "diabetes_130" else (40589 if row["Dataset"] == "cdc_diabetes" else nt_i)
        sc["n_test_bucket"] = sc.apply(_norm_nt, axis=1)
        gcols = [c for c in ["Dataset", "n_test_bucket", "Seed", "Repetition", "Fold"] if c in sc.columns]
        sc_agg = sc.groupby(gcols, as_index=False).agg(Delta_MCC=("Delta_MCC", "mean"), n_test_raw=("n_test_sub", "mean"))
        for _, r in sc_agg.iterrows():
            dk = str(r["Dataset"])
            nt = float(r["n_test_raw"])
            npos = nt * (float(prev_map[dk]) / 100.0)
            split_rows.append(dict(
                Dataset=dk, n_test_sub=int(r["n_test_bucket"]), n_test=nt, n_pos=npos,
                SplitKey=f"{int(r.get('Seed',0))}_{int(r.get('Repetition',0))}_{int(r.get('Fold',0))}",
                Delta_MCC=float(r["Delta_MCC"]),
            ))

    p1_res = collect_keys("pitfall_p1_thr_test", out_dir, ("results",))["results"]
    for dk in ("heart_4site", "stroke"):
        c_sub = main_res[(main_res["Dataset"] == dk) & (main_res["Model"].isin(PITFALL_MODELS))]
        p_sub = p1_res[(p1_res["Dataset"] == dk) & (p1_res["Model"].isin(PITFALL_MODELS))]
        if c_sub.empty or p_sub.empty:
            continue
        mg = p_sub.merge(c_sub, on=["Dataset", "Seed", "Repetition", "Fold", "Model"], suffixes=("_p", "_c"))
        mg["Delta_MCC"] = mg["MCC_p"] - mg["MCC_c"]
        if {"TP_c", "FN_c"}.issubset(mg.columns):
            mg["n_pos_split"] = mg["TP_c"] + mg["FN_c"]
        else:
            mg["n_pos_split"] = mg["n_test_c"] * (float(prev_map[dk]) / 100.0)
        sp = mg.groupby(["Seed", "Repetition", "Fold"], as_index=False).agg(
            Delta_MCC=("Delta_MCC", "mean"),
            n_test=("n_test_c", "mean"),
            n_pos=("n_pos_split", "mean"),
        )
        nt_round = int(round(float(sp["n_test"].mean())))
        for _, r in sp.iterrows():
            split_rows.append(dict(
                Dataset=dk, n_test_sub=nt_round, n_test=float(r["n_test"]), n_pos=float(r["n_pos"]),
                SplitKey=f"{int(r['Seed'])}_{int(r['Repetition'])}_{int(r['Fold'])}",
                Delta_MCC=float(r["Delta_MCC"]),
            ))

    sp_df = pd.DataFrame(split_rows)
    if sp_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    pts_rows = []
    for (dk, nts), grp in sp_df.groupby(["Dataset", "n_test_sub"]):
        vals = grp["Delta_MCC"].values.astype(float)
        mu = float(np.mean(vals))
        se = float(np.sqrt((1.0 / len(vals) + 0.25) * np.var(vals, ddof=1))) if len(vals) > 1 else 0.0
        tc = float(stats.t.ppf(0.975, len(vals) - 1)) if len(vals) > 1 else np.nan
        rng_p = np.random.default_rng(fb.stable_seed("p1pt", dk, int(nts)))
        bm = [float(np.mean(vals[rng_p.integers(0, len(vals), size=len(vals))])) for _ in range(1000)]
        pts_rows.append(dict(
            Dataset=dk, n_test_sub=int(nts), J=int(len(vals)),
            n_test_mean=float(grp["n_test"].mean()),
            n_pos_mean=float(grp["n_pos"].mean()),
            Delta_MCC_mean=mu,
            Boot_CI95_low=float(np.percentile(bm, 2.5)),
            Boot_CI95_high=float(np.percentile(bm, 97.5)),
            NB_CI95_low=mu - tc * se,
            NB_CI95_high=mu + tc * se,
        ))
    pts_df = pd.DataFrame(pts_rows).sort_values(["Dataset", "n_test_mean"]).reset_index(drop=True)
    pts_df.to_csv(os.path.join(csv_dir, "pitfall_p1_scaling_points.csv"), index=False)

    def _fit_ols(x_arr: np.ndarray, y_arr: np.ndarray) -> Tuple[float, float, float]:
        m = (x_arr > 0) & (y_arr > 0) & np.isfinite(x_arr) & np.isfinite(y_arr)
        lx, ly = np.log(x_arr[m]), np.log(y_arr[m])
        if len(lx) < 2:
            return np.nan, np.nan, np.nan
        b, a = np.polyfit(lx, ly, 1)
        yhat = a + b * lx
        ss_res = float(np.sum((ly - yhat) ** 2))
        ss_tot = float(np.sum((ly - ly.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return float(b), float(a), float(r2)

    specs = [
        ("diabetes_130", ["diabetes_130"], "n_test_mean"),
        ("cdc_diabetes", ["cdc_diabetes"], "n_test_mean"),
        ("pooled_4cohorts_ntest", ["heart_4site", "stroke", "diabetes_130", "cdc_diabetes"], "n_test_mean"),
        ("pooled_4cohorts_npos", ["heart_4site", "stroke", "diabetes_130", "cdc_diabetes"], "n_pos_mean"),
    ]
    fit_rows = []
    rng = np.random.default_rng(seed)
    for spec_name, ds_list, xcol in specs:
        sub_pts = pts_df[pts_df["Dataset"].isin(ds_list)].copy()
        slope, intercept, r2 = _fit_ols(sub_pts[xcol].values, sub_pts["Delta_MCC_mean"].values)

        ds_split_mats = {}
        for dk in ds_list:
            dsub = sp_df[sp_df["Dataset"] == dk]
            piv = dsub.pivot_table(index="SplitKey", columns="n_test_sub", values="Delta_MCC", aggfunc="first").dropna()
            if not piv.empty:
                x_lookup = pts_df[pts_df["Dataset"] == dk].set_index("n_test_sub")[xcol].to_dict()
                ds_split_mats[dk] = (piv.values, np.array([x_lookup[c] for c in piv.columns], dtype=float))

        b_slopes, b_r2s = [], []
        for _ in range(n_boot):
            xs_b, ys_b = [], []
            for dk, (mat, xvec) in ds_split_mats.items():
                idx = rng.integers(0, mat.shape[0], size=mat.shape[0])
                ys_b.append(mat[idx].mean(axis=0))
                xs_b.append(xvec)
            xb = np.concatenate(xs_b)
            yb = np.concatenate(ys_b)
            sb, _, r2b = _fit_ols(xb, yb)
            if np.isfinite(sb):
                b_slopes.append(sb)
                b_r2s.append(r2b)

        fit_rows.append(dict(
            Spec=spec_name,
            XVar=xcol.replace("_mean", ""),
            N_Points=int(len(sub_pts)),
            Slope=slope,
            Slope_CI95_low=float(np.percentile(b_slopes, 2.5)) if b_slopes else np.nan,
            Slope_CI95_high=float(np.percentile(b_slopes, 97.5)) if b_slopes else np.nan,
            Intercept=intercept,
            R2=r2,
            R2_CI95_low=float(np.percentile(b_r2s, 2.5)) if b_r2s else np.nan,
            R2_CI95_high=float(np.percentile(b_r2s, 97.5)) if b_r2s else np.nan,
        ))

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(os.path.join(csv_dir, "pitfall_p1_scaling_fit.csv"), index=False)
    return pts_df, fit_df


def analyze_exploratory(main_res: pd.DataFrame, out_dir: str, csv_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 1. Focal loss vs matched cal_wbce (and cal_bce) on identical 25 splits
    foc_df = collect_keys("loss_focal", out_dir, ("results",))["results"]
    wbce_df = collect_keys("cal_wbce", out_dir, ("results",))["results"]
    foc_rows = []
    if not foc_df.empty and not wbce_df.empty:
        for ds_key in ("stroke", "diabetes_130"):
            fs = foc_df[foc_df["Dataset"] == ds_key]
            ws = wbce_df[wbce_df["Dataset"] == ds_key]
            neural_foc = {"CentralizedMLP-Parity", "FedAvg", "FedProx", "AdaptiveFedProx"}
            models = sorted(set(fs["Model"]).intersection(set(ws["Model"])).intersection(neural_foc))
            for met in ("PR_AUC", "MCC", "Brier", "ECE"):
                fam = []
                for m in models:
                    mg = fs[fs["Model"] == m].merge(
                        ws[ws["Model"] == m], on=["Dataset", "Seed", "Repetition", "Fold"], suffixes=("_foc", "_wbce")
                    )
                    if len(mg) < 2:
                        continue
                    st = nadeau_bengio_stats(mg[f"{met}_foc"].values - mg[f"{met}_wbce"].values, ratio=0.25)
                    fam.append(dict(Dataset=ds_key, Model=m, Metric=met,
                                    WBCE_Mean=float(mg[f"{met}_wbce"].mean()),
                                    Focal_Mean=float(mg[f"{met}_foc"].mean()), **st))
                if fam:
                    ph = holm_adjust([r["p_raw"] for r in fam])
                    for r, p_ in zip(fam, ph):
                        r["p_holm"] = float(p_) if np.isfinite(p_) else np.nan
                        foc_rows.append(r)
    foc_paired = pd.DataFrame(foc_rows)
    if not foc_paired.empty:
        foc_paired.to_csv(os.path.join(csv_dir, "focal_ablation_paired.csv"), index=False)

    # 2. 4-Site Heart LOSO (includes LR, RF, XGB, TabPFN-v2, LocalOnly, FL)
    loso_res = collect_keys("loso", out_dir, ("results",))["results"]
    loso_sum = pd.DataFrame()
    if not loso_res.empty:
        site_map = {1: "cleveland", 2: "hungarian", 3: "switzerland", 4: "va"}
        loso_res["HeldOutSite"] = loso_res["Fold"].map(site_map)
        loso_res.to_csv(os.path.join(csv_dir, "loso_per_site_heart_4site.csv"), index=False)
        loso_sum = summarize_with_ci(loso_res, ["Model"], ["PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE"])
        loso_sum.to_csv(os.path.join(csv_dir, "loso_summary_heart_4site.csv"), index=False)

    # 3. Realism scaling sweeps on BOTH diabetes_130 and cdc_diabetes (with 95% CIs + paired C-MLP - FedAvg gap)
    r_frames = []
    base_large = main_res[main_res["Dataset"].isin(LARGE_DATASETS) & (main_res["Seed"].isin([42, 52, 62]))].copy()
    base_large["SweepLabel"] = "K=5, f=1.0, a=0.5"
    r_frames.append(base_large)
    for tag, lbl in [
        ("realism_K10", "K=10, f=1.0, a=0.5"),
        ("realism_K20", "K=20, f=1.0, a=0.5"),
        ("realism_K10_part0.5", "K=10, f=0.5, a=0.5"),
        ("realism_alpha0.1", "K=5, f=1.0, a=0.1"),
        ("realism_alpha1.0", "K=5, f=1.0, a=1.0"),
    ]:
        df_r = collect_keys(tag, out_dir, ("results",))["results"]
        if not df_r.empty:
            df_r["SweepLabel"] = lbl
            r_frames.append(df_r)
    real_all = pd.concat(r_frames, ignore_index=True)
    real_sum = summarize_with_ci(real_all, ["Dataset", "SweepLabel", "Model"], ["PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE"])
    real_sum.to_csv(os.path.join(csv_dir, "realism_summary_all.csv"), index=False)

    # Paired C-MLP - FedAvg gap in every realism regime (with 95% CI & TOST against +/-0.02 PR-AUC, +/-0.03 MCC)
    rgap_rows = []
    for (ds_k, sw_lbl), g in real_all.groupby(["Dataset", "SweepLabel"]):
        for met in ("PR_AUC", "MCC"):
            piv = g.pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=met, aggfunc="first")
            if {"CentralizedMLP-Parity", "FedAvg"}.issubset(piv.columns):
                pair = piv[["CentralizedMLP-Parity", "FedAvg"]].dropna()
                if len(pair) >= 2:
                    st = nadeau_bengio_stats(pair["CentralizedMLP-Parity"].values - pair["FedAvg"].values,
                                             ratio=0.25, margin=PRIMARY_MARGINS[met])
                    rgap_rows.append(dict(Dataset=ds_k, SweepLabel=sw_lbl, Metric=met,
                                          CMLP_Mean=float(pair["CentralizedMLP-Parity"].mean()),
                                          FedAvg_Mean=float(pair["FedAvg"].mean()), **st))
    pd.DataFrame(rgap_rows).to_csv(os.path.join(csv_dir, "realism_cmlp_fedavg_gaps.csv"), index=False)
    return foc_paired, loso_sum, real_sum


# =============================================================================
# 9. Publication Figures (TrueType pdf.fonttype = 42)
# =============================================================================
def build_pipeline_schematic(fig_dir: str) -> None:
    """Generate Fig. 0: Leakage-controlled 20/80 pipeline schematic with explicit green guards blocking P1-P6."""
    fig, ax = plt.subplots(figsize=(7.3, 2.35), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.5)
    ax.axis("off")

    c_data_bg, c_data_ec = "#EAF2FA", "#1F5A96"
    c_dev_bg,  c_dev_ec  = "#EEF7EE", "#2B7A3B"
    c_eval_bg, c_eval_ec = "#F4F6F9", "#3B4F63"
    c_box_bg,  c_box_ec  = "#FFFFFF", "#2C3E50"
    c_guard_bg, c_guard_ec = "#E8F8EE", "#1E8449"
    c_pit_bg,  c_pit_ec  = "#FDECEC", "#C0392B"
    c_test_bg, c_test_ec = "#FFF6E5", "#B9770E"

    def box(x, y, w, h, title, sub="", fc=c_box_bg, ec=c_box_ec, lw=1.05, title_fs=7.9, sub_fs=6.7, tc="#111111"):
        p_box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.32,rounding_size=1.0",
                               facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p_box)
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=4, linespacing=1.08)
            ax.text(x + w / 2, y + h * 0.24, sub, ha="center", va="center",
                    fontsize=sub_fs, color="#2C3E50", zorder=4, linespacing=1.12)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=4)

    def guard_pill(x, y, w, h, text):
        p_g = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.7",
                             facecolor=c_guard_bg, edgecolor=c_guard_ec, linewidth=0.95, zorder=5)
        ax.add_patch(p_g)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=6.3, fontweight="bold", color="#145A32", zorder=6)

    def pitfall_badge(x, y, w, h, label, desc):
        p_b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.75",
                             facecolor=c_pit_bg, edgecolor=c_pit_ec, linewidth=0.9, zorder=5)
        ax.add_patch(p_b)
        ax.text(x + w / 2, y + h * 0.67, label, ha="center", va="center",
                fontsize=6.2, fontweight="bold", color="#922B21", zorder=6)
        ax.text(x + w / 2, y + h * 0.26, desc, ha="center", va="center",
                fontsize=5.9, color="#78281F", zorder=6)

    def arrow(x1, y1, x2, y2, color="#2C3E50", lw=1.05, ls="-", z=4):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=4.0,head_width=2.2",
                              color=color, linewidth=lw, linestyle=ls, zorder=z)
        ax.add_patch(arr)

    def blocked_arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=3.5,head_width=2.0",
                              color="#C0392B", linewidth=1.05, linestyle=":", zorder=4)
        ax.add_patch(arr)
        ax.plot(x2, y2, marker="x", markersize=5.2, markeredgewidth=1.45, color="#C0392B", zorder=7)

    cv_frame = FancyBboxPatch((30.4, 12.4), 68.8, 21.2, boxstyle="round,pad=0.35,rounding_size=1.2",
                              facecolor="#F8FAFC", edgecolor="#7F8C8D", linewidth=0.9, linestyle="--", zorder=1)
    ax.add_patch(cv_frame)
    ax.text(31.4, 32.1, "80% Eval: Outer Paired CV (J = 50 small, J = 25 large)",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color="#34495E", zorder=2)

    box(0.8, 19.6, 12.6, 10.6, "Clinical\nCohort", "Cleaned +\nfixed vocab.", fc=c_data_bg, ec=c_data_ec, lw=1.1)
    box(15.8, 26.8, 12.4, 8.2, "20% Dev Split", "24-trial tuning\n(3 dev seeds)", fc=c_dev_bg, ec=c_dev_ec, lw=1.05)
    box(15.8, 16.4, 12.4, 8.2, "80% Eval Split", "Record-disjoint\nfrom 20% Dev", fc=c_eval_bg, ec=c_eval_ec, lw=1.05)
    arrow(13.8, 26.5, 15.4, 30.2)
    arrow(13.8, 22.8, 15.4, 20.5)

    box(31.5, 18.8, 14.8, 11.0, "Client Split &\nInner 80/20", "Natural (Heart) or\nDirichlet (labels)", fc=c_box_bg, ec=c_data_ec)
    box(48.7, 18.8, 14.8, 11.0, "Train-Only\nPreprocessing", "Impute, scale,\n& one-hot", fc=c_box_bg, ec=c_data_ec)
    box(65.9, 18.8, 15.4, 11.0, "FL / Parity &\nVal Selection", "Best round w*,\nPlatt & val MCC", fc=c_box_bg, ec=c_dev_ec)
    box(83.7, 18.8, 14.6, 11.0, "Held-Out Test\nScoring", "Pooled + site;\nTOST & ROPE", fc=c_test_bg, ec=c_test_ec, lw=1.1)

    arrow(28.6, 20.5, 31.1, 24.0)
    arrow(46.7, 24.3, 48.3, 24.3)
    arrow(63.9, 24.3, 65.5, 24.3)
    arrow(81.7, 24.3, 83.3, 24.3)

    ax.plot([22.0, 22.0, 77.6, 77.6], [35.4, 37.3, 37.3, 30.6], color="#2B7A3B", lw=1.05, ls="--", zorder=4)
    arrow(77.6, 31.5, 77.6, 30.2, color="#2B7A3B", lw=1.05, ls="-", z=5)
    ax.text(50.2, 37.3, " Frozen hyperparameters (zero eval-record access) ", ha="center", va="center",
            fontsize=6.7, style="italic", fontweight="bold", color="#1E6B30", zorder=5,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#2B7A3B", lw=0.65))

    guard_pill(0.8,  13.2, 12.6, 2.7, "Patient dedup.")
    guard_pill(15.6, 11.4, 12.8, 2.7, "20/80 dev/eval")
    guard_pill(48.2, 13.2, 15.8, 2.7, "Train-only fit")
    guard_pill(66.4, 13.2, 14.4, 2.7, "Val-only round")
    guard_pill(83.6, 13.2, 14.8, 2.7, "Val-frozen thr.")

    for gx, gy_top, gy_bot in [
        (7.1, 19.2, 16.2),
        (22.0, 16.0, 14.4),
        (56.1, 18.4, 16.2),
        (73.6, 18.4, 16.2),
        (91.0, 18.4, 16.2),
    ]:
        ax.plot([gx, gx], [gy_top, gy_bot], color="#1E8449", lw=0.95, ls="-", zorder=2)

    bw, gap = 15.2, 1.4
    xs = [0.8 + i * (bw + gap) for i in range(6)]
    badges = [
        ("P5: Repeat Patients", "No patient dedup."),
        ("P6: Eval-Split Tune", "Tune on eval folds"),
        ("P2: Global Preproc.", "Fit on train + test"),
        ("P3: Val-Contam. Prep", "Fit on train + val"),
        ("P4: Test-Round Peek", "Pick round on test"),
        ("P1: Test-Threshold", "Pick MCC thr. on test"),
    ]
    for x0, (lbl, desc) in zip(xs, badges):
        pitfall_badge(x0, 2.8, bw, 5.4, lbl, desc)

    centers = [x0 + bw / 2 for x0 in xs]
    blocked_arrow(centers[0], 8.5,  7.1, 12.8)
    blocked_arrow(centers[1], 8.5, 22.0, 11.0)
    blocked_arrow(centers[2], 8.5, 52.8, 12.8)
    blocked_arrow(centers[3], 8.5, 59.4, 12.8)
    blocked_arrow(centers[4], 8.5, 73.6, 12.8)
    blocked_arrow(centers[5], 8.5, 91.0, 12.8)

    ax.text(50.0, 0.7, "Audited leakage modes (P1-P6, ordered left-to-right by pipeline entry stage); red crosses mark where each green guard blocks leakage.",
            ha="center", va="center", fontsize=6.2, style="italic", color="#555555", zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(os.path.join(fig_dir, "fig0_pipeline_schematic.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig0_pipeline_schematic.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def build_figures(main_sum: pd.DataFrame, rank_df: pd.DataFrame, p1_sc_sum: pd.DataFrame,
                  cal_sum: pd.DataFrame, heart_per_site: pd.DataFrame, real_sum: pd.DataFrame,
                  fig_dir: str, p1_pts: Optional[pd.DataFrame] = None,
                  p1_fit: Optional[pd.DataFrame] = None,
                  rgap_df: Optional[pd.DataFrame] = None) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    build_pipeline_schematic(fig_dir)

    # Fig 1 (Paper Fig 3): (a) Pitfall MCC inflation + Clean-Null (no legend overlap); (b) P1 scaling vs minority count n_pos
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.98))
    ax = axes[0]
    order_tags = ["clean_null", "pitfall_p1_thr_test", "pitfall_p2_prep_all",
                  "pitfall_p3_prep_trainval", "pitfall_p4_round_test", "pitfall_p_all_leaky", "pitfall_p6_tune_eval"]
    short_lbls = ["Clean-Null", "P1:Thr", "P2:AllPrep", "P3:ValPrep", "P4:Rnd", "Combined", "P6:EvalTune"]
    ds_show = [("heart_4site", "Heart (4-Site)", "#1f77b4"), ("stroke", "Stroke", "#d62728"),
               ("diabetes_130", "Diabetes-130", "#2ca02c"), ("cdc_diabetes", "CDC BRFSS", "#9467bd")]
    x = np.arange(len(order_tags))
    w = 0.19
    r_mcc = rank_df[rank_df["Metric"] == "MCC"]
    for i, (dk, dlbl, col) in enumerate(ds_show):
        sub = r_mcc[r_mcc["Dataset"] == dk].set_index("Preset")
        ys, elo, ehi = [], [], []
        for tg in order_tags:
            if tg in sub.index:
                v = float(sub.loc[tg, "MeanInfl"])
                ys.append(v)
                elo.append(max(0.0, v - float(sub.loc[tg, "MeanInfl_lo"])))
                ehi.append(max(0.0, float(sub.loc[tg, "MeanInfl_hi"]) - v))
            else:
                ys.append(0.0); elo.append(0.0); ehi.append(0.0)
        ax.bar(x + (i - 1.5) * w, ys, width=w, label=dlbl, color=col, alpha=0.88,
               yerr=[elo, ehi], capsize=1.5, error_kw=dict(lw=0.7))
    ax.axhline(0.0, color="black", lw=0.6)
    ax.set_ylim(-0.008, 0.115)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=22, ha="right", fontsize=7.8)
    ax.set_ylabel(r"Mean $\Delta$MCC (vs. Clean)")
    ax.set_title("(a) Pitfall MCC Inflation vs. Clean-Null (95% Boot CI)")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.01),
              fontsize=7.6, columnspacing=0.8, handletextpad=0.35)
    ax.grid(axis="y", ls=":", alpha=0.45)

    ax2 = axes[1]
    if p1_pts is not None and not p1_pts.empty:
        for dk, dlbl, col, mk in [("diabetes_130", "Diab-130 (9.0%)", "#2ca02c", "o"),
                                  ("cdc_diabetes", "BRFSS (13.9%)", "#9467bd", "s")]:
            s = p1_pts[p1_pts["Dataset"] == dk].sort_values("n_pos_mean")
            if not s.empty:
                xv = s["n_pos_mean"].values
                yv = s["Delta_MCC_mean"].values
                elo = np.maximum(0.0, yv - s["Boot_CI95_low"].values)
                ehi = np.maximum(0.0, s["Boot_CI95_high"].values - yv)
                ax2.errorbar(xv, yv, yerr=[elo, ehi], marker=mk, lw=1.3, ms=3.8, capsize=2, color=col, label=dlbl)
        for dk, dlbl, col, mk in [("heart_4site", "Heart (4-Site)", "#1f77b4", "^"),
                                  ("stroke", "Stroke (4.9%)", "#d62728", "D")]:
            s = p1_pts[p1_pts["Dataset"] == dk]
            if not s.empty:
                xv = s["n_pos_mean"].values
                yv = s["Delta_MCC_mean"].values
                elo = np.maximum(0.0, yv - s["Boot_CI95_low"].values)
                ehi = np.maximum(0.0, s["Boot_CI95_high"].values - yv)
                ax2.errorbar(xv, yv, yerr=[elo, ehi], fmt=mk, ms=5.0, capsize=2.2, color=col, label=dlbl, zorder=5)
        if p1_fit is not None and not p1_fit.empty:
            fsub = p1_fit[p1_fit["Spec"] == "pooled_4cohorts_npos"]
            if not fsub.empty:
                sl = float(fsub["Slope"].iloc[0])
                ic = float(fsub["Intercept"].iloc[0])
                r2 = float(fsub["R2"].iloc[0])
                xgrid = np.logspace(np.log10(p1_pts["n_pos_mean"].min() * 0.85),
                                    np.log10(p1_pts["n_pos_mean"].max() * 1.15), 80)
                ygrid = np.exp(ic) * (xgrid ** sl)
                ax2.plot(xgrid, ygrid, color="black", ls="--", lw=0.95, alpha=0.8,
                         label=rf"Fit $\propto n_{{\mathrm{{pos}}}}^{{{sl:.2f}}}$ ($R^2{{=}}{r2:.2f}$)")
        csv_dir_f = os.path.join(os.path.dirname(fig_dir), "csv")
        oos_csv = os.path.join(csv_dir_f, "p1_oos_pima_validation.csv")
        mc_csv = os.path.join(csv_dir_f, "p1_mc_simulation_fit.csv")
        if p1_fit is not None and not p1_fit.empty:
            fsub = p1_fit[p1_fit["Spec"] == "pooled_4cohorts_npos"]
            if not fsub.empty:
                sl = float(fsub["Slope"].iloc[0])
                ic = float(fsub["Intercept"].iloc[0])
                lx_tr = np.log(p1_pts["n_pos_mean"].values.astype(float))
                ly_tr = np.log(p1_pts["Delta_MCC_mean"].values.astype(float))
                n_tr = len(lx_tr)
                s_err = float(np.sqrt(np.sum((ly_tr - (ic + sl * lx_tr)) ** 2) / max(1, n_tr - 2)))
                lx_bar = float(np.mean(lx_tr))
                s_xx = float(np.sum((lx_tr - lx_bar) ** 2))
                t_c = float(stats.t.ppf(0.975, df=max(1, n_tr - 2)))
                xgrid = np.logspace(np.log10(p1_pts["n_pos_mean"].min() * 0.85),
                                    np.log10(p1_pts["n_pos_mean"].max() * 1.15), 80)
                lxg = np.log(xgrid)
                pi_h = t_c * s_err * np.sqrt(1.0 + 1.0 / n_tr + ((lxg - lx_bar) ** 2) / s_xx)
                ax2.fill_between(xgrid, np.exp(ic + sl * lxg - pi_h), np.exp(ic + sl * lxg + pi_h),
                                 color="#999999", alpha=0.16, zorder=1)
                if os.path.exists(mc_csv):
                    mcf = pd.read_csv(mc_csv)
                    mrow = mcf[(mcf["Scope"] == "POOLED_ALL_5_REGIMES") & (mcf["Mode"] == "vs_val_tau")]
                    if not mrow.empty:
                        mc_sl = float(mrow["Slope"].iloc[0])
                        y_mc = np.exp(ic + (sl - mc_sl) * lx_bar) * (xgrid ** mc_sl)
                        ax2.plot(xgrid, y_mc, color="#555555", ls=":", lw=1.15, alpha=0.9,
                                 label=rf"MC ref. ({mc_sl:.2f})")
        if os.path.exists(oos_csv):
            oos_df = pd.read_csv(oos_csv)
            prow = oos_df[oos_df["Dataset"] == "pima"]
            if not prow.empty:
                pr = prow.iloc[0]
                px = float(pr["n_minor_mean"])
                py = float(pr["Obs_Delta_MCC"])
                elo = max(0.0, py - float(pr["Boot_CI95_low"]))
                ehi = max(0.0, float(pr["Boot_CI95_high"]) - py)
                ax2.errorbar([px], [py], yerr=[[elo], [ehi]], fmt="*", ms=7.6, color="#E67E22",
                             mec="black", mew=0.45, capsize=2.0, label="PIMA (OOS, 34.9%)", zorder=6)
        ax2.set_xscale("log")
        ax2.set_ylim(0.0, 0.112)
        ax2.set_xlabel(r"Minority-Class Test Count $n_{\mathrm{pos}}$ (log scale)")
        ax2.set_ylabel(r"P1 Oracle $\Delta$MCC")
        ax2.set_title(r"(b) P1 Optimism vs. $n_{\mathrm{pos}}$ & OOS Check")
        ax2.legend(frameon=False, loc="upper right", fontsize=7.4, labelspacing=0.15, handletextpad=0.35)
        ax2.grid(True, ls=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_pitfall_ablation.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig1_pitfall_ablation.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 2 (Paper Fig 1): Main Benchmark PR-AUC Forest Plot (4 primary datasets)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.34), sharey=True)
    m_order = [
        ("CentralizedMLP-Parity", "C-MLP (Parity)"), ("LogisticRegression-Parity", "LR (Parity)"),
        ("RandomForest-Parity", "RF (Parity)"), ("XGBoost-Parity", "XGB (Parity)"),
        ("TabPFN-v2-Parity", "TabPFN-v2"), ("LocalOnly-Weighted", "Local (Pool)"),
        ("LocalOnly-SiteWeighted", "Local (Site)"), ("FedAvg", "FedAvg"),
        ("FedProx", "FedProx"), ("FedAdam", "FedAdam"), ("FedYogi", "FedYogi"),
        ("FedAvg-SGD", "FedAvg-SGD"), ("SCAFFOLD", "SCAFFOLD"),
        ("FedNova", "FedNova"), ("AdaptiveFedProx", "AdaptFedProx"), ("FedXGBoost", "FedXGBoost"),
    ]
    y_pos = np.arange(len(m_order))[::-1]
    for ax, (dk, title) in zip(axes, [("heart_4site", "Heart (4-Site)"), ("stroke", "Stroke"),
                                      ("diabetes_130", "Diabetes-130"), ("cdc_diabetes", "CDC BRFSS")]):
        sub = main_sum[main_sum["Dataset"] == dk].set_index("Model")
        for yi, (mk, _) in zip(y_pos, m_order):
            if mk not in sub.index or not np.isfinite(sub.loc[mk, "PR_AUC_mean"]):
                continue
            mu = float(sub.loc[mk, "PR_AUC_mean"])
            lo = float(sub.loc[mk, "PR_AUC_ci95_low"])
            hi = float(sub.loc[mk, "PR_AUC_ci95_high"])
            col = "#1f77b4" if "Parity" in mk else ("#d62728" if "LocalOnly" in mk else "#2ca02c")
            ax.errorbar(mu, yi, xerr=[[max(0, mu - lo)], [max(0, hi - mu)]], fmt="o", ms=3.5, lw=1.0, color=col, capsize=1.5)
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("PR-AUC", fontsize=8.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=7.8)
        ax.grid(axis="x", ls=":", alpha=0.45)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in m_order], fontsize=8.0)
    fig.tight_layout(w_pad=0.95)
    fig.savefig(os.path.join(fig_dir, "fig2_main_benchmark_prauc.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig2_main_benchmark_prauc.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3 (Repository): Unconfounded Calibration Arms (including SCAFFOLD per N1)
    if not cal_sum.empty:
        fig, axes = plt.subplots(2, 1, figsize=(3.48, 1.92), sharex=True, sharey=True)
        cal_models = [("CentralizedMLP-Parity", "C-MLP"), ("FedAvg", "FedAvg"), ("FedProx", "FedProx"),
                      ("SCAFFOLD", "SCAFF"), ("LogisticRegression-Parity", "LR"),
                      ("XGBoost-Parity", "XGB"), ("FedXGBoost", "FedXGB")]
        xm = np.arange(len(cal_models))
        bw = 0.26
        for ax, (dk, title) in zip(axes, [("diabetes_130", "(a) UCI Diabetes 130-US"), ("cdc_diabetes", "(b) CDC BRFSS Diabetes")]):
            sub_w = cal_sum[(cal_sum["Dataset"] == dk) & (cal_sum["Arm"] == "weighted_wbce")].set_index("Model")
            sub_b = cal_sum[(cal_sum["Dataset"] == dk) & (cal_sum["Arm"] == "unweighted_bce")].set_index("Model")
            y_wr = [float(sub_w.loc[m, "ECE_mean"]) if m in sub_w.index else 0.0 for m, _ in cal_models]
            y_br = [float(sub_b.loc[m, "ECE_mean"]) if m in sub_b.index else 0.0 for m, _ in cal_models]
            y_wp = [float(sub_w.loc[m, "ECE_Cal_mean"]) if m in sub_w.index else 0.0 for m, _ in cal_models]
            ax.bar(xm - bw, y_wr, width=bw, label="Weighted (Raw)", color="#d62728", alpha=0.88)
            ax.bar(xm, y_br, width=bw, label="Unweighted", color="#1f77b4", alpha=0.88)
            ax.bar(xm + bw, y_wp, width=bw, label="Weighted+Platt", color="#2ca02c", alpha=0.88)
            ax.set_ylim(0.0, 0.44)
            ax.set_yticks([0.0, 0.2, 0.4])
            ax.tick_params(axis="y", labelsize=8.0)
            ax.set_ylabel("ECE", fontsize=8.5)
            ax.set_title(title, fontsize=8.6, pad=2.5)
            ax.grid(axis="y", ls=":", alpha=0.45)
        axes[1].set_xticks(xm)
        axes[1].set_xticklabels([lbl for _, lbl in cal_models], fontsize=7.6, rotation=16, ha="right")
        handles_c, labels_c = axes[0].get_legend_handles_labels()
        fig.legend(handles_c, labels_c, frameon=False, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.50, 1.04), fontsize=7.4, columnspacing=0.60, handlelength=1.2, handletextpad=0.30)
        fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.40)
        fig.savefig(os.path.join(fig_dir, "fig3_calibration_reliability.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, "fig3_calibration_reliability.png"), bbox_inches="tight")
        plt.close(fig)

    # Fig 4 (Paper Fig 3): (a) 4-site Heart site-specific; (b) Scaling & skew sweep WITH NB 95% CIs & clean labels
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.92))
    ax = axes[0]
    if not heart_per_site.empty:
        sites = ["cleveland", "hungarian", "switzerland", "va"]
        xs = np.arange(len(sites))
        bw = 0.25
        for j, (m, lbl, col) in enumerate([("LocalOnly", "LocalOnly (Site)", "#d62728"),
                                           ("FedAvg", "FedAvg", "#2ca02c"),
                                           ("CentralizedMLP-Parity", "C-MLP (Parity)", "#1f77b4")]):
            sub = heart_per_site[heart_per_site["Model"] == m].set_index("Site")
            ys = [float(sub.loc[s, "PR_AUC_mean"]) if s in sub.index else np.nan for s in sites]
            err = [((float(sub.loc[s, "PR_AUC_ci95_high"]) - float(sub.loc[s, "PR_AUC_ci95_low"])) / 2.0)
                   if s in sub.index else 0.0 for s in sites]
            ax.bar(xs + (j - 1) * bw, ys, width=bw, yerr=err, capsize=1.5, label=lbl, color=col, alpha=0.88)
        ax.set_xticks(xs)
        ax.set_xticklabels(["Cleveland\n(n=48)", "Hungarian\n(n=47)", "Switzerland\n(n=20)", "VA\n(n=32)"], fontsize=7.8)
        ax.set_ylim(0.55, 1.02)
        ax.set_ylabel("Site-Specific Test PR-AUC")
        ax.set_title("(a) Natural 4-Site Heart: Site-Specific Test")
        ax.legend(frameon=False, loc="lower right", fontsize=7.8)
        ax.grid(axis="y", ls=":", alpha=0.45)

    ax2 = axes[1]
    sweeps = ["K=5, f=1.0, a=1.0", "K=5, f=1.0, a=0.5", "K=10, f=1.0, a=0.5",
              "K=10, f=0.5, a=0.5", "K=20, f=1.0, a=0.5", "K=5, f=1.0, a=0.1"]
    sw_clean = [r"$K{=}5$" + "\n" + r"$\alpha{=}1.0$", r"$K{=}5$" + "\n" + r"$\alpha{=}0.5$",
                r"$K{=}10$" + "\n" + r"$\alpha{=}0.5$", r"$K{=}10$" + "\n" + r"$f{=}0.5$",
                r"$K{=}20$" + "\n" + r"$\alpha{=}0.5$", r"$K{=}5$" + "\n" + r"$\alpha{=}0.1$"]
    xsw = np.arange(len(sweeps), dtype=float)
    for dk, dlbl, col, mk, dx in [("diabetes_130", "Diab-130: C-MLP $-$ FedAvg", "#2ca02c", "o", -0.09),
                                  ("cdc_diabetes", "BRFSS: C-MLP $-$ FedAvg", "#9467bd", "s", +0.09)]:
        if rgap_df is not None and not rgap_df.empty:
            sg = rgap_df[(rgap_df["Dataset"] == dk) & (rgap_df["Metric"] == "PR_AUC")].set_index("SweepLabel")
            gaps, elo, ehi = [], [], []
            for sw in sweeps:
                if sw in sg.index:
                    v = float(sg.loc[sw, "MeanDiff"])
                    gaps.append(v)
                    elo.append(max(0.0, v - float(sg.loc[sw, "CI95_low"])))
                    ehi.append(max(0.0, float(sg.loc[sw, "CI95_high"]) - v))
                else:
                    gaps.append(np.nan); elo.append(0.0); ehi.append(0.0)
            ax2.errorbar(xsw + dx, gaps, yerr=[elo, ehi], marker=mk, lw=1.3, ms=3.8, capsize=2.0,
                         color=col, label=dlbl)
        else:
            sub_c = real_sum[(real_sum["Dataset"] == dk) & (real_sum["Model"] == "CentralizedMLP-Parity")].set_index("SweepLabel")
            sub_f = real_sum[(real_sum["Dataset"] == dk) & (real_sum["Model"] == "FedAvg")].set_index("SweepLabel")
            gaps = [float(sub_c.loc[sw, "PR_AUC_mean"] - sub_f.loc[sw, "PR_AUC_mean"])
                    if (sw in sub_c.index and sw in sub_f.index) else np.nan for sw in sweeps]
            ax2.plot(xsw + dx, gaps, marker=mk, lw=1.4, ms=4, color=col, label=dlbl)
    ax2.axhline(0.02, color="#d62728", ls="--", lw=1.0, label=r"Margin $\Delta_{\mathrm{PR}}=0.02$")
    ax2.axhline(0.0, color="black", lw=0.5)
    ax2.set_xticks(xsw)
    ax2.set_xticklabels(sw_clean, fontsize=7.6)
    ax2.set_ylabel(r"$\Delta$PR-AUC (C-MLP $-$ FedAvg)", fontsize=8.0)
    ax2.set_title(r"(b) Scaling & Skew Gap (95% NB CI)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax2.grid(True, ls=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_realism_sensitivity.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig4_realism_sensitivity.png"), bbox_inches="tight")
    plt.close(fig)


def _tex_safe_key(name: str) -> str:
    """Convert arbitrary token to ASCII-letters-only LaTeX macro suffix."""
    repl = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
            "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    s = "".join(repl.get(ch, ch) for ch in name)
    parts = re.findall(r"[A-Za-z]+", s)
    return "".join(p[0].upper() + p[1:] for p in parts if p)


def _fmt_int_tex(val: int) -> str:
    """Format integers with math-safe {,} thousands separator (renders identically in text and math mode)."""
    return f"{int(val):,}".replace(",", "{,}")


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "---"
    return f"{p:.3f}" if p >= 0.001 else "$<0.001$"


def export_numbers_and_macros(ds_df: pd.DataFrame, main_sum: pd.DataFrame, stats_df: pd.DataFrame,
                              power_df: pd.DataFrame, cal_sum: pd.DataFrame, site_paired: pd.DataFrame,
                              rank_df: pd.DataFrame, p5_sum: pd.DataFrame, nc_df: pd.DataFrame,
                              out_dir: str, paper_dir: Optional[str],
                              expl_df: Optional[pd.DataFrame] = None,
                              heart_per_site: Optional[pd.DataFrame] = None,
                              loso_sum: Optional[pd.DataFrame] = None,
                              rgap_df: Optional[pd.DataFrame] = None,
                              p1_pts: Optional[pd.DataFrame] = None,
                              p1_fit: Optional[pd.DataFrame] = None) -> Dict[str, str]:
    macros: Dict[str, str] = {}
    used: Dict[str, str] = {}
    csv_dir = os.path.join(out_dir, "csv")

    def put(mname: str, val_str: str, key_alias: Optional[str] = None):
        macros[mname] = val_str
        used[key_alias or mname] = val_str

    # 1. Dataset sizes (math-safe {,} separators)
    for _, r in ds_df.iterrows():
        dk = _tex_safe_key(r["Dataset"])
        put(f"numN{dk}", _fmt_int_tex(int(r["FinalRecords"])))
        put(f"numNDev{dk}", _fmt_int_tex(int(r["DevRecords"])))
        put(f"numNEval{dk}", _fmt_int_tex(int(r["EvalRecords"])))
        put(f"numPrev{dk}", f"{r['PositivePct']:.2f}\\%")

    # 2. Power / CI half-widths & MDEs (all 7 datasets)
    for _, r in power_df.iterrows():
        dk = _tex_safe_key(r["Dataset"])
        mk = _tex_safe_key(r["Metric"])
        put(f"numCIHW{dk}{mk}", f"{r['CI95_HalfWidth']:.3f}")
        put(f"numMDE{dk}{mk}", f"{r['MDE_80pct_Power']:.3f}")

    # 3. Main benchmark cell values for primary datasets
    ms = main_sum.set_index(["Dataset", "Model"])
    for dk_raw in PRIMARY_DATASETS:
        dk = _tex_safe_key(dk_raw)
        for m_raw in main_sum["Model"].unique():
            if (dk_raw, m_raw) not in ms.index:
                continue
            r = ms.loc[(dk_raw, m_raw)]
            mk = _tex_safe_key(m_raw)
            for met, sfx in [("PR_AUC", "PR"), ("MCC", "MCC"), ("Brier", "Brier"), ("ECE", "ECE"),
                             ("Brier_Cal", "BrierCal"), ("ECE_Cal", "ECECal")]:
                if f"{met}_mean" in r and np.isfinite(r[f"{met}_mean"]):
                    val = f"{r[f'{met}_mean']:.3f}"
                    put(f"num{dk}{mk}{sfx}", val, key_alias=f"{met}|{dk_raw}|{m_raw}")
                    if f"{met}_ci95_low" in r and np.isfinite(r[f"{met}_ci95_low"]):
                        ci_s = f"{r[f'{met}_mean']:.3f} [{r[f'{met}_ci95_low']:.3f},{r[f'{met}_ci95_high']:.3f}]".replace("0.", ".")
                        used[f"{met}_CI|{dk_raw}|{m_raw}"] = ci_s

    # 4. Pre-specified paired stats (8-pair Holm family) + Exploratory contrasts
    for _, r in stats_df.iterrows():
        if r["Dataset"] not in PRIMARY_DATASETS or r["Metric"] not in ("PR_AUC", "MCC"):
            continue
        tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Metric'])}{_tex_safe_key(r['A'])}Vs{_tex_safe_key(r['B'])}"
        put(f"numDelta{tag}", f"{r['MeanDiff']:+.3f}")
        put(f"numCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
        put(f"numPHolm{tag}", _fmt_p(float(r["p_holm"])))
        put(f"numPTostHolm{tag}", _fmt_p(float(r["p_tost_holm"])))
        put(f"numPRope{tag}", f"{r['P_ROPE']:.3f}")

    if expl_df is not None and not expl_df.empty:
        for _, r in expl_df.iterrows():
            if r["Dataset"] not in PRIMARY_DATASETS or r["Metric"] not in ("PR_AUC", "MCC"):
                continue
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Metric'])}{_tex_safe_key(r['A'])}Vs{_tex_safe_key(r['B'])}"
            put(f"numExplDelta{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numExplCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numExplPRope{tag}", f"{r['P_ROPE']:.3f}")

    # 4b. TOST negative controls (all 8 rows + min p_tost) & margin sensitivity
    if not nc_df.empty:
        put("numNegCtrlCount", str(len(nc_df)))
        put("numNegCtrlMinPTost", f"{float(nc_df['p_tost'].min()):.3f}")
        for _, r in nc_df.iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Metric'])}{_tex_safe_key(r['Control'])}"
            put(f"numNCDelta{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numNCCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numNCPTost{tag}", f"{r['p_tost']:.3f}")
            put(f"numNCPRope{tag}", f"{r['P_ROPE']:.3f}")

    sens_path = os.path.join(csv_dir, "equivalence_margin_sensitivity.csv")
    if os.path.exists(sens_path):
        sdf = pd.read_csv(sens_path)
        for _, r in sdf.iterrows():
            if r["Dataset"] in ("cdc_diabetes", "diabetes_130", "heart_4site") and r["Metric"] in ("PR_AUC", "MCC"):
                tag = (f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Metric'])}"
                       f"{_tex_safe_key(r['A'])}Vs{_tex_safe_key(r['B'])}{_tex_safe_key(str(r['MarginLabel']))}")
                put(f"numSensPTost{tag}", _fmt_p(float(r["p_tost"])))
                put(f"numSensMargin{tag}", f"{float(r['MarginVal']):.3f}")
                put(f"numSensPRope{tag}", f"{float(r['P_ROPE']):.3f}")

    # 5. Calibration arms: ALL 9 models (N1) + Platt slopes & MCC delta
    if not cal_sum.empty:
        for _, r in cal_sum.iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Arm'])}{_tex_safe_key(r['Model'])}"
            put(f"numCalECE{tag}", f"{r['ECE_mean']:.3f}")
            put(f"numCalBrier{tag}", f"{r['Brier_mean']:.3f}")
            put(f"numCalECEPlatt{tag}", f"{r['ECE_Cal_mean']:.3f}")
            put(f"numCalBrierPlatt{tag}", f"{r['Brier_Cal_mean']:.3f}")
            if "CalSlope_Cal_mean" in r and np.isfinite(r["CalSlope_Cal_mean"]):
                put(f"numCalSlopePlatt{tag}", f"{r['CalSlope_Cal_mean']:.2f}")
            if "MCC_mean" in r and "MCC_Cal_mean" in r and np.isfinite(r["MCC_mean"]) and np.isfinite(r["MCC_Cal_mean"]):
                put(f"numCalMCCRaw{tag}", f"{r['MCC_mean']:.3f}")
                put(f"numCalMCCPlatt{tag}", f"{r['MCC_Cal_mean']:.3f}")
                put(f"numCalDeltaMCCPlatt{tag}", f"{(r['MCC_Cal_mean'] - r['MCC_mean']):+.3f}")

    # 6. Site-specific FedAvg vs LocalOnly + Heart per-site means & fold sizes (B6 #3 & #7)
    if not site_paired.empty:
        for _, r in site_paired[site_paired["A"] == "FedAvg"].iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Metric'])}"
            put(f"numSiteDeltaFedAvgLocal{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numSiteCIFedAvgLocal{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numSitePRawFedAvgLocal{tag}", _fmt_p(float(r["p_raw"])))
            put(f"numSitePHolmFedAvgLocal{tag}", _fmt_p(float(r["p_holm"])))
            put(f"numSitePTostFedAvgLocal{tag}", _fmt_p(float(r["p_tost"])))
            put(f"numSitePRopeFedAvgLocal{tag}", f"{r['P_ROPE']:.3f}")

    if heart_per_site is not None and not heart_per_site.empty:
        for _, r in heart_per_site.iterrows():
            if r["Model"] not in ("LocalOnly", "FedAvg", "CentralizedMLP-Parity"):
                continue
            tag = f"{_tex_safe_key(r['Site'])}{_tex_safe_key(r['Model'])}"
            put(f"numHeartSitePR{tag}", f"{r['PR_AUC_mean']:.3f}")
            put(f"numHeartSiteMCC{tag}", f"{r['MCC_mean']:.3f}")
            if r["Model"] == "FedAvg" and "n_site_test_mean" in r:
                put(f"numHeartSiteNTest{_tex_safe_key(r['Site'])}", f"{r['n_site_test_mean']:.1f}")

    # 6b. LOSO (Heart 4-site) & Realism scaling sweeps
    if loso_sum is not None and not loso_sum.empty:
        for _, r in loso_sum.iterrows():
            mk = _tex_safe_key(r["Model"])
            put(f"numLosoPR{mk}", f"{r['PR_AUC_mean']:.3f}")
            put(f"numLosoPRSD{mk}", f"{r['PR_AUC_sd']:.3f}")
            put(f"numLosoMCC{mk}", f"{r['MCC_mean']:.3f}")
            put(f"numLosoMCCSD{mk}", f"{r['MCC_sd']:.3f}")

    if rgap_df is not None and not rgap_df.empty:
        for _, r in rgap_df.iterrows():
            if r["Metric"] not in ("PR_AUC", "MCC"):
                continue
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['SweepLabel'])}{_tex_safe_key(r['Metric'])}"
            put(f"numRealDelta{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numRealCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numRealPTost{tag}", _fmt_p(float(r["p_tost"])))

    # 7. Pitfall & Clean-Null summary macros (T9: Boot CI + NB CI + Sig count)
    if not rank_df.empty:
        for _, r in rank_df[rank_df["Metric"].isin(["MCC", "PR_AUC"])].iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Preset'])}{_tex_safe_key(r['Metric'])}"
            put(f"numPitMean{tag}", f"{r['MeanInfl']:+.3f}")
            put(f"numPitCI{tag}", f"[{r['MeanInfl_lo']:+.3f}, {r['MeanInfl_hi']:+.3f}]")
            if "MeanInfl_NB_lo" in r and np.isfinite(r["MeanInfl_NB_lo"]):
                put(f"numPitNBCI{tag}", f"[{r['MeanInfl_NB_lo']:+.3f}, {r['MeanInfl_NB_hi']:+.3f}]")
            put(f"numPitRho{tag}", f"{r['Spearman_rho']:.2f}")
            put(f"numPitTau{tag}", f"{r['Kendall_tau']:.2f}")
            put(f"numPitFlip{tag}", f"{100.0 * r['Boot_Top1_Flip_Rate']:.0f}\\%")
            put(f"numPitSig{tag}", str(int(r["N_Models_Sig_Holm"])))

    # 7b. T10 P1 scaling power-law fits & points
    if p1_fit is not None and not p1_fit.empty:
        for _, r in p1_fit.iterrows():
            sk = _tex_safe_key(r["Spec"])
            put(f"numPOneSlope{sk}", f"{r['Slope']:.2f}")
            put(f"numPOneSlopeCI{sk}", f"[{r['Slope_CI95_low']:.2f}, {r['Slope_CI95_high']:.2f}]")
            put(f"numPOneRTwo{sk}", f"{r['R2']:.2f}")
    if p1_pts is not None and not p1_pts.empty:
        for _, r in p1_pts.iterrows():
            tk = f"{_tex_safe_key(r['Dataset'])}N{_tex_safe_key(str(int(r['n_test_sub'])))}"
            put(f"numPOnePtDelta{tk}", f"{r['Delta_MCC_mean']:+.3f}")
            put(f"numPOnePtNPos{tk}", f"{r['n_pos_mean']:.0f}")

    # 8. Legacy P5 (cohort-shift) + T7 Single-Cohort Paired P5 (B2)
    if not p5_sum.empty:
        put("numPFivePatientOverlap", f"{100.0 * float(p5_sum['PatientOverlapFrac'].iloc[0]):.1f}\\%")
        for met in ("PR_AUC", "MCC"):
            sub = p5_sum[(p5_sum["Model"] == "FedAvg") & (p5_sum["Metric"] == met)]
            if not sub.empty:
                r = sub.iloc[0]
                put(f"numPFiveFedAvgDelta{_tex_safe_key(met)}", f"{r['Delta']:+.3f}")
                put(f"numPFiveFedAvgCI{_tex_safe_key(met)}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")

    # --- Phase-1 summary/range macros (T16: eliminate hand-typed result decimals) ---
    cal_path = os.path.join(csv_dir, "calibration_arms_summary.csv")
    if os.path.exists(cal_path):
        cdf = pd.read_csv(cal_path)
        tab3_models = ["CentralizedMLP-Parity", "FedAvg", "LogisticRegression-Parity", "XGBoost-Parity", "FedXGBoost"]
        fl_models = ["FedAvg", "FedProx", "FedAdam", "SCAFFOLD", "FedXGBoost"]
        cent_models = ["CentralizedMLP-Parity", "LogisticRegression-Parity", "RandomForest-Parity", "XGBoost-Parity"]
        w_lg = cdf[(cdf["Dataset"].isin(["diabetes_130", "cdc_diabetes"])) & (cdf["Arm"] == "weighted_wbce") & (cdf["Model"].isin(tab3_models))]
        if len(w_lg):
            put("numCalWeightedRawECEMin", f"{w_lg['ECE_mean'].min():.2f}")
            put("numCalWeightedRawECEMax", f"{w_lg['ECE_mean'].max():.2f}")
            put("numCalPlattECEMin", f"{w_lg['ECE_Cal_mean'].min():.3f}")
            put("numCalPlattECEMax", f"{w_lg['ECE_Cal_mean'].max():.3f}")
            put("numCalPlattSlopeMin", f"{w_lg['CalSlope_Cal_mean'].min():.2f}")
            put("numCalPlattSlopeMax", f"{w_lg['CalSlope_Cal_mean'].max():.2f}")
            put("numCalPlattMaxMCCDelta", f"{(w_lg['MCC_Cal_mean'] - w_lg['MCC_mean']).abs().max():.3f}")
        w_st = cdf[(cdf["Dataset"] == "stroke") & (cdf["Arm"] == "weighted_wbce") & (cdf["Model"].isin(tab3_models))]
        if len(w_st):
            put("numCalStrokeWeightedECEMin", f"{w_st['ECE_mean'].min():.2f}")
            put("numCalStrokeWeightedECEMax", f"{w_st['ECE_mean'].max():.2f}")
        w_st_all = cdf[(cdf["Dataset"] == "stroke") & (cdf["Arm"] == "weighted_wbce")]
        if len(w_st_all):
            put("numCalStrokeAllWeightedECEMin", f"{w_st_all['ECE_mean'].min():.3f}")
            put("numCalStrokeAllWeightedECEMax", f"{w_st_all['ECE_mean'].max():.3f}")
            put("numCalStrokeAllPlattECEMin", f"{w_st_all['ECE_Cal_mean'].min():.3f}")
            put("numCalStrokeAllPlattECEMax", f"{w_st_all['ECE_Cal_mean'].max():.3f}")
            put("numCalStrokeAllPlattMaxMCCDelta", f"{(w_st_all['MCC_Cal_mean'] - w_st_all['MCC_mean']).abs().max():.3f}")
        u_br_fl = cdf[(cdf["Dataset"] == "cdc_diabetes") & (cdf["Arm"] == "unweighted_bce") & (cdf["Model"].isin(fl_models))]
        u_br_ce = cdf[(cdf["Dataset"] == "cdc_diabetes") & (cdf["Arm"] == "unweighted_bce") & (cdf["Model"].isin(cent_models))]
        if len(u_br_fl) and len(u_br_ce):
            put("numCalBrfssUnweightedFLECEMin", f"{u_br_fl['ECE_mean'].min():.3f}")
            put("numCalBrfssUnweightedFLECEMax", f"{u_br_fl['ECE_mean'].max():.3f}")
            put("numCalBrfssUnweightedCentECEMin", f"{u_br_ce['ECE_mean'].min():.3f}")
            put("numCalBrfssUnweightedCentECEMax", f"{u_br_ce['ECE_mean'].max():.3f}")

    st_path = os.path.join(csv_dir, "stats_main_paired.csv")
    if os.path.exists(st_path):
        sdf = pd.read_csv(st_path)
        opt_pairs = [
            ("FedProx", "FedAvg"), ("FedAdam", "FedAvg"), ("FedNova", "FedAvg"),
            ("SCAFFOLD", "FedAvg-SGD"), ("FedXGBoost", "FedAvg"),
        ]
        opt_mask = sdf["Dataset"].isin(["diabetes_130", "cdc_diabetes"]) & (sdf["Metric"] == "PR_AUC") & (
            sdf.apply(lambda r: (r["A"], r["B"]) in opt_pairs, axis=1)
        )
        if opt_mask.any():
            put("numOptLargeMaxPTostHolm", _fmt_p(float(sdf.loc[opt_mask, "p_tost_holm"].max())))
        xgb_lg = sdf[sdf["Dataset"].isin(["diabetes_130", "cdc_diabetes"]) & (sdf["Metric"] == "PR_AUC") & (sdf["A"] == "XGBoost-Parity") & (sdf["B"] == "FedXGBoost")]
        if len(xgb_lg):
            put("numXGBLargeMaxPTostHolm", _fmt_p(float(xgb_lg["p_tost_holm"].max())))
            put("numXGBLargeMinPRope", f"{xgb_lg['P_ROPE'].min():.3f}")

    site_p_path = os.path.join(csv_dir, "site_eval_paired.csv")
    if os.path.exists(site_p_path):
        sp = pd.read_csv(site_p_path)
        sp_lg = sp[(sp["Dataset"].isin(["diabetes_130", "cdc_diabetes"])) & (sp["A"] == "FedAvg") & (sp["Metric"].isin(["PR_AUC", "MCC"]))]
        if len(sp_lg):
            put("numSiteLargeMaxAbsDelta", f"{sp_lg['MeanDiff'].abs().max():.3f}")
            put("numSiteLargeMinPRope", f"{sp_lg['P_ROPE'].min():.3f}")

    loso_path = os.path.join(csv_dir, "loso_summary_heart_4site.csv")
    if os.path.exists(loso_path):
        ldf = pd.read_csv(loso_path)
        put("numLosoPRSDMin", f"{ldf['PR_AUC_sd'].min():.2f}")
        put("numLosoPRSDMax", f"{ldf['PR_AUC_sd'].max():.2f}")
        put("numLosoMCCSDMin", f"{ldf['MCC_sd'].min():.2f}")
        put("numLosoMCCSDMax", f"{ldf['MCC_sd'].max():.2f}")

    rgap_path = os.path.join(csv_dir, "realism_cmlp_fedavg_gaps.csv")
    if os.path.exists(rgap_path):
        rdf = pd.read_csv(rgap_path)
        br_mod = rdf[(rdf["Dataset"] == "cdc_diabetes") & (~rdf["SweepLabel"].str.contains("a=0.1"))]
        if len(br_mod):
            put("numRealBrfssModMaxPTost", f"{br_mod['p_tost'].max():.4f}")

    rk_path = os.path.join(csv_dir, "pitfall_rank_shifts.csv")
    if os.path.exists(rk_path):
        rk = pd.read_csv(rk_path)
        rk_pm = rk[rk["Metric"].isin(["MCC", "PR_AUC"])]
        cn = rk_pm[rk_pm["PresetLabel"].str.contains("Clean-Null")]
        prp = rk_pm[rk_pm["PresetLabel"].str.contains("P2:|P3:")]
        p6m = rk[(rk["Metric"] == "MCC") & (rk["PresetLabel"].str.contains("P6:"))]
        if len(cn):
            put("numPitCleanNullMaxAbs", f"{cn['MeanInfl'].abs().max():.3f}")
        if len(prp):
            put("numPitPrepMaxAbs", f"{prp['MeanInfl'].abs().max():.3f}")
        if len(p6m):
            put("numPitPSixMCCMin", f"{p6m['MeanInfl'].min():+.3f}")
            put("numPitPSixMCCMax", f"{p6m['MeanInfl'].max():.3f}")

    for p5_fn in ("pitfall_p5_no_dedup.csv", "pitfall_p5_diabetes130.csv", "pitfall_p5_repeat_patients.csv"):
        p5_nd_path = os.path.join(csv_dir, p5_fn)
        if os.path.exists(p5_nd_path):
            p5nd = pd.read_csv(p5_nd_path)
            pr_r = p5nd[p5nd["Metric"] == "PR_AUC"]
            mc_r = p5nd[p5nd["Metric"] == "MCC"]
            if len(pr_r):
                put("numPFiveNaivePRAUCMin", f"{pr_r['Delta'].min():+.3f}")
                put("numPFiveNaivePRAUCMax", f"{pr_r['Delta'].max():.3f}")
            if len(mc_r):
                put("numPFiveNaiveMCCMin", f"{mc_r['Delta'].min():+.3f}")
                put("numPFiveNaiveMCCMax", f"{mc_r['Delta'].max():.3f}")
            break

    p5_same_path = os.path.join(csv_dir, "pitfall_p5_paired_same_cohort.csv")
    if os.path.exists(p5_same_path):
        p5s = pd.read_csv(p5_same_path)
        put("numPFiveSameOverlapRec", f"{100.0 * float(p5s['OverlapRecord'].iloc[0]):.1f}\\%")
        put("numPFiveSameOverlapGrp", f"{100.0 * float(p5s['OverlapGrouped'].iloc[0]):.1f}\\%")
        _man_dir = os.path.join(os.path.dirname(csv_dir), "manifests")
        _m_grp_p = os.path.join(_man_dir, "p5_same_grouped_diabetes_130.json")
        _m_rec_p = os.path.join(_man_dir, "p5_same_record_diabetes_130.json")
        if os.path.exists(_m_grp_p):
            with open(_m_grp_p, "r", encoding="utf-8") as _fh:
                _m_grp = json.load(_fh)
            if os.path.exists(_m_rec_p):
                with open(_m_rec_p, "r", encoding="utf-8") as _fh:
                    _m_rec = json.load(_fh)
                assert int(_m_grp["cohort_n"]) == int(_m_rec["cohort_n"]), "P5 manifest cohort_n mismatch"
                assert abs(float(_m_grp["cohort_pos_rate"]) - float(_m_rec["cohort_pos_rate"])) < 1e-12, "P5 manifest pos_rate mismatch"
            _cn = int(_m_grp["cohort_n"])
            _cp = float(_m_grp["cohort_pos_rate"])
            _cu = int(_m_grp["cohort_unique_patients"])
            put("numPFiveSameCohortN", f"{_cn:,}".replace(",", "{,}"))
            put("numPFiveSameCohortPrev", f"{100.0 * _cp:.2f}\\%")
            put("numPFiveSameUniquePatients", f"{_cu:,}".replace(",", "{,}"))
            p5s["CohortN"] = _cn
            p5s["CohortUniquePatients"] = _cu
            p5s["CohortPosRate"] = _cp
            p5s.to_csv(p5_same_path, index=False)
        for met in ("ROC_AUC", "PR_AUC", "MCC"):
            mk = _tex_safe_key(met)
            sub_m = p5s[p5s["Metric"] == met]
            n_sig = int((sub_m["p_holm"] < 0.05).sum())
            put(f"numPFiveSameSig{mk}", str(n_sig))
            for m_raw in ("CentralizedMLP-Parity", "LogisticRegression-Parity", "RandomForest-Parity",
                          "XGBoost-Parity", "FedAvg", "FedProx", "FedAdam", "SCAFFOLD", "FedXGBoost"):
                rm = sub_m[sub_m["Model"] == m_raw]
                if not rm.empty:
                    r = rm.iloc[0]
                    tag = f"{_tex_safe_key(m_raw)}{mk}"
                    put(f"numPFiveSameDelta{tag}", f"{r['MeanDiff']:+.3f}")
                    put(f"numPFiveSameCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
                    put(f"numPFiveSamePHolm{tag}", _fmt_p(float(r["p_holm"])))

    # 9. T8 Matched-Loss Paired Contrasts (B3)
    if os.path.exists(os.path.join(csv_dir, "stats_matched_loss_paired.csv")):
        _ml_br = pd.read_csv(os.path.join(csv_dir, "stats_matched_loss_paired.csv"))
        _ml_br = _ml_br[
            (_ml_br["Dataset"] == "cdc_diabetes")
            & (_ml_br["A"] == "CentralizedMLP-Parity")
            & (_ml_br["B"] == "FedAvg")
            & (_ml_br["Metric"].isin(["PR_AUC", "MCC"]))
        ]
        if len(_ml_br):
            _mx = float(_ml_br["p_tost_holm"].max())
            put("numMLPTostHolmBrfssMatchedMaxFour", f"{_mx:.4f}")
            put("numMLPTostHolmBrfssMatchedMaxCeil", f"{np.ceil(_mx * 1000.0) / 1000.0:.3f}")

    ml_path = os.path.join(csv_dir, "stats_matched_loss_paired.csv")
    if os.path.exists(ml_path):
        mldf = pd.read_csv(ml_path)
        for _, r in mldf.iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Arm'])}{_tex_safe_key(r['Metric'])}{_tex_safe_key(r['A'])}Vs{_tex_safe_key(r['B'])}"
            put(f"numMLDelta{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numMLCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numMLPHolm{tag}", _fmt_p(float(r["p_holm"])))
            if "p_tost" in r.index:
                put(f"numMLPTost{tag}", _fmt_p(float(r["p_tost"])))
            put(f"numMLPTostHolm{tag}", _fmt_p(float(r["p_tost_holm"])))
            put(f"numMLPRope{tag}", f"{r['P_ROPE']:.3f}")

    # 10. T11 Dev-Tuned Focal Ablation (N2)
    ft_path = os.path.join(csv_dir, "focal_tuned_ablation_paired.csv")
    if os.path.exists(ft_path):
        ftdf = pd.read_csv(ft_path)
        for _, r in ftdf.iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Model'])}{_tex_safe_key(r['Metric'])}"
            put(f"numFocMean{tag}", f"{r['Focal_Mean']:.3f}")
            put(f"numFocDelta{tag}", f"{r['MeanDiff']:+.3f}")
            put(f"numFocCI{tag}", f"[{r['CI95_low']:+.3f}, {r['CI95_high']:+.3f}]")
            put(f"numFocPHolm{tag}", _fmt_p(float(r["p_holm"])))
        foc_res = collect_keys("loss_focal_tuned", out_dir, ("results",))["results"]
        if len(foc_res):
            foc_res.to_csv(os.path.join(csv_dir, "focal_tuned_split_level.csv"), index=False)
        if not foc_res.empty:
            for dk in ("stroke", "diabetes_130"):
                for m_raw in ("CentralizedMLP-Parity", "FedAvg", "FedProx"):
                    sub = foc_res[(foc_res["Dataset"] == dk) & (foc_res["Model"] == m_raw)]
                    if not sub.empty:
                        z_cnt = int((sub["MCC"].abs() < 1e-6).sum())
                        put(f"numFocZeroSplits{_tex_safe_key(dk)}{_tex_safe_key(m_raw)}", str(z_cnt))

    # 11. T12 Boundary Optima Audit & Extension (B9)
    ba_path = os.path.join(csv_dir, "tuning_boundary_audit_table.csv")
    if os.path.exists(ba_path):
        badf = pd.read_csv(ba_path)
        for _, r in badf.iterrows():
            dk = _tex_safe_key(r["Dataset"])
            put(f"numEdgeCnt{dk}", str(int(r["ModelsAtEdge"])))
            put(f"numTopTwoGapCMLP{dk}", f"{float(r['CMLP_Top1_Top2_Gap']):.4f}")
            put(f"numSeedSDCMLP{dk}", f"{float(r['CMLP_MeanSeedSD']):.4f}")

    be_path = os.path.join(csv_dir, "boundary_extension_audit.csv")
    if os.path.exists(be_path):
        bedf = pd.read_csv(be_path)
        for _, r in bedf[bedf["Label"] != "orig_verify"].iterrows():
            tag = f"{_tex_safe_key(r['Dataset'])}{_tex_safe_key(r['Model'])}{_tex_safe_key(r['Label'])}"
            put(f"numExtDelta{tag}", f"{float(r['DeltaValPR']):+.4f}")

    # Phase 2 (T13-T15): Out-of-sample PIMA P1 validation, Monte Carlo slope, & Min-N rule
    _p2_csv = os.path.join(out_dir, "csv")
    oos_path = os.path.join(_p2_csv, "p1_oos_pima_validation.csv")
    if os.path.exists(oos_path):
        oos_df = pd.read_csv(oos_path).set_index("Dataset")
        if "pima" in oos_df.index:
            pr = oos_df.loc["pima"]
            put("numPOneOosPimaNPos", f"{float(pr['n_minor_mean']):.0f}")
            put("numPOneOosPimaPred", f"{float(pr['Pred_Delta_MCC']):+.3f}")
            put("numPOneOosPimaPredPI", f"[{float(pr['Pred_PI95_low']):+.3f}, {float(pr['Pred_PI95_high']):+.3f}]")
            put("numPOneOosPimaObs", f"{float(pr['Obs_Delta_MCC']):+.3f}")
            put("numPOneOosPimaNBCI", f"[{float(pr['NB_CI95_low']):+.3f}, {float(pr['NB_CI95_high']):+.3f}]")
        if "breast_cancer" in oos_df.index:
            br = oos_df.loc["breast_cancer"]
            put("numPOneOosBcObs", f"{float(br['Obs_Delta_MCC']):+.3f}")
            put("numPOneOosBcCleanMCC", f"{float(br['Clean_MCC_mean']):.3f}")
        if "kidney" in oos_df.index:
            kr = oos_df.loc["kidney"]
            put("numPOneOosCkdObs", f"{float(kr['Obs_Delta_MCC']):+.3f}")
            put("numPOneOosCkdCleanMCC", f"{float(kr['Clean_MCC_mean']):.3f}")

    mc_path = os.path.join(_p2_csv, "p1_mc_simulation_fit.csv")
    if os.path.exists(mc_path):
        mcf = pd.read_csv(mc_path)
        rv = mcf[(mcf["Scope"] == "POOLED_ALL_5_REGIMES") & (mcf["Mode"] == "vs_val_tau")]
        if not rv.empty:
            put("numPOneMcSlopeVal", f"{float(rv['Slope'].iloc[0]):.2f}")
            put("numPOneMcRTwoVal", f"{float(rv['R2'].iloc[0]):.2f}")
        rs = mcf[(mcf["Scope"] == "POOLED_ALL_5_REGIMES") & (mcf["Mode"] == "vs_tau_star")]
        if not rs.empty:
            put("numPOneMcSlopeStar", f"{float(rs['Slope'].iloc[0]):.2f}")
            put("numPOneMcRTwoStar", f"{float(rs['R2'].iloc[0]):.2f}")

    minn_path = os.path.join(_p2_csv, "min_sample_size_rule.csv")
    if os.path.exists(minn_path):
        mdf = pd.read_csv(minn_path).set_index("Dataset")
        put("numMinNMinorMin", f"{int(mdf['Req_MinorEvents_PerFold'].min()):,}".replace(",", "{,}"))
        put("numMinNMinorMax", f"{int(mdf['Req_MinorEvents_PerFold'].max()):,}".replace(",", "{,}"))
        for dk, tag in [("heart_4site", "Heart"), ("pima", "Pima"), ("cdc_diabetes", "Brfss"),
                        ("diabetes_130", "Diab"), ("stroke", "Stroke")]:
            if dk in mdf.index:
                put(f"numMinNEval{tag}", f"{int(mdf.loc[dk, 'Req_EvalRecords']):,}".replace(",", "{,}"))
                put(f"numMinNMinor{tag}", f"{int(mdf.loc[dk, 'Req_MinorEvents_PerFold']):,}".replace(",", "{,}"))

    payload = dict(_used=used, macros=macros)
    pnum_path = os.path.join(out_dir, "paper_numbers.json")
    with open(pnum_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    tex_lines = [
        "% AUTO-GENERATED BY analysis.py FROM results_v2/paper_numbers.json — DO NOT EDIT BY HAND",
    ]
    for mname in sorted(macros.keys()):
        tex_lines.append(f"\\newcommand{{\\{mname}}}{{{macros[mname]}}}")
    tex_content = "\n".join(tex_lines) + "\n"

    Path(os.path.join(out_dir, "numbers.tex")).write_text(tex_content, encoding="utf-8")
    if paper_dir and os.path.isdir(paper_dir):
        Path(os.path.join(paper_dir, "numbers.tex")).write_text(tex_content, encoding="utf-8")
    return macros

# =============================================================================
# Main entry point
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Stage 4 statistical analysis & macro generation (v2)")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2"))
    ap.add_argument("--paper-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_ijcnn2027"))
    args = ap.parse_args()

    csv_dir = os.path.join(args.out_dir, "csv")
    tbl_dir = os.path.join(args.out_dir, "tables")
    fig_dir = os.path.join(args.out_dir, "figures")
    for d in (csv_dir, tbl_dir, fig_dir):
        os.makedirs(d, exist_ok=True)

    # 1. Dataset table
    ds_df = build_dataset_table(args.data_dir, csv_dir)
    print("=== 1. DATASET SUMMARY (20/80 RECORD-DISJOINT SPLIT) ===")
    print(ds_df[["Dataset", "Partition", "FinalRecords", "DevRecords", "EvalRecords",
                 "EncodedDim", "Positives", "PositivePct", "MissingCells"]].to_string(index=False))

    # 2. Main benchmark results
    main_dict = collect_keys("main", args.out_dir, ("results", "local_only", "site_eval", "partitions"))
    main_res = main_dict["results"]
    assert not main_res.empty, f"No main results found in {args.out_dir}/main"
    # Verify zero legacy heart rows
    assert "heart" not in set(main_res["Dataset"]), "Legacy Cleveland-only 'heart' rows found!"
    main_res.to_csv(os.path.join(csv_dir, "main_split_level_results.csv"), index=False)
    if not main_dict["local_only"].empty:
        main_dict["local_only"].to_csv(os.path.join(csv_dir, "local_only_per_client_main.csv"), index=False)
    if not main_dict["site_eval"].empty:
        main_dict["site_eval"].to_csv(os.path.join(csv_dir, "site_eval_split_level.csv"), index=False)

    all_metrics = ["PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE", "CalSlope", "CalIntercept",
                   "Brier_Cal", "ECE_Cal", "CalSlope_Cal", "CalIntercept_Cal", "MCC_Cal",
                   "BalancedAccuracy", "F1", "Recall", "Specificity"]
    main_sum = summarize_with_ci(main_res, ["Dataset", "Model"], all_metrics)
    main_sum.to_csv(os.path.join(csv_dir, "main_summary_ci.csv"), index=False)
    for met in ("PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE", "Brier_Cal", "ECE_Cal"):
        piv = main_sum.pivot(index="Model", columns="Dataset", values=f"{met}_mean")
        piv.to_csv(os.path.join(tbl_dir, f"table_main_{met}.csv"))

    print("\n=== 2. MAIN BENCHMARK (PRIMARY DATASETS: PR-AUC & MCC, MEAN [95% CI]) ===")
    for met in ("PR_AUC", "MCC"):
        print(f"\n--- {met} ---")
        sub = main_sum[main_sum["Dataset"].isin(PRIMARY_DATASETS)].copy()
        sub["Cell"] = sub.apply(
            lambda r: f"{r[f'{met}_mean']:.3f} [{r[f'{met}_ci95_low']:.3f}, {r[f'{met}_ci95_high']:.3f}]"
            if np.isfinite(r[f"{met}_mean"]) else "---", axis=1
        )
        print(sub.pivot(index="Model", columns="Dataset", values="Cell")[PRIMARY_DATASETS].to_string())

    # 3. Confirmatory 8-pair Holm + Holm-TOST + Bayesian ROPE (ALL rows) + Exploratory table
    stats_df = paired_comparison_table(main_res, ("PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE"), PRE_SPEC_COMPARISONS)
    stats_df.to_csv(os.path.join(csv_dir, "stats_main_paired.csv"), index=False)
    expl_df = paired_comparison_table(main_res, ("PR_AUC", "ROC_AUC", "MCC", "Brier", "ECE"), EXPLORATORY_COMPARISONS)
    expl_df.to_csv(os.path.join(csv_dir, "stats_exploratory_paired.csv"), index=False)

    # Power & MDE table anchored on CentralizedMLP-Parity vs FedAvg
    pow_rows = []
    for ds_key in ALL_DATASETS:
        for met in ("MCC", "PR_AUC", "ROC_AUC"):
            r = stats_df[(stats_df["Dataset"] == ds_key) & (stats_df["Metric"] == met)
                         & (stats_df["A"] == "CentralizedMLP-Parity") & (stats_df["B"] == "FedAvg")]
            if r.empty:
                continue
            row = r.iloc[0]
            margin = PRIMARY_MARGINS[met]
            hw = 0.5 * (row["CI95_high"] - row["CI95_low"])
            pow_rows.append(dict(
                Dataset=ds_key, Metric=met, J_splits=int(row["J"]),
                Anchor_MeanDiff=row["MeanDiff"], Implied_SD_diff=row["SD_diff"],
                Corrected_SE=row["SE_corr"], CI95_HalfWidth=hw,
                MDE_80pct_Power=row["MDE_80"], PreDeclared_Margin=margin,
                Adequately_Powered_For_Margin=bool(row["MDE_80"] <= margin),
            ))
    power_df = pd.DataFrame(pow_rows)
    power_df.to_csv(os.path.join(csv_dir, "power_mde_by_dataset.csv"), index=False)
    print("\n=== 3. POWER & MDE TABLE ===")
    print(power_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 4. CONFIRMATORY 8-PAIR HOLM + HOLM-TOST + BAYESIAN ROPE (PRIMARY DATASETS) ===")
    s_show = stats_df[stats_df["Dataset"].isin(PRIMARY_DATASETS) & stats_df["Metric"].isin(["PR_AUC", "MCC"])]
    print(s_show[["Dataset", "Metric", "A", "B", "MeanDiff", "CI95_low", "CI95_high",
                  "p_holm", "p_tost", "p_tost_holm", "P_ROPE", "BayesianDecision"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Margin sensitivity & negative controls
    neg_res = collect_keys("negctrl_1round", args.out_dir, ("results",))["results"]
    sens_df, nc_df = build_margin_sensitivity_and_negctrl(main_res, neg_res, ds_df, csv_dir)
    print("\n=== 5. TOST NEGATIVE CONTROLS ===")
    print(nc_df[["Dataset", "Metric", "Control", "Margin", "MeanDiff", "CI95_low", "CI95_high",
                 "p_tost", "P_ROPE", "TOST_Equiv", "BayesianDecision"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 5. Unconfounded calibration arms
    cal_sum, cal_paired = analyze_calibration_arms(args.out_dir, csv_dir)
    print("\n=== 6. UNCONFOUNDED CALIBRATION ARMS (WBCE vs BCE, RAW vs PLATT) ===")
    if not cal_sum.empty:
        c_show = cal_sum[cal_sum["Model"].isin(["CentralizedMLP-Parity", "FedAvg", "LogisticRegression-Parity",
                                                "XGBoost-Parity", "FedXGBoost"])]
        print(c_show[["Dataset", "Arm", "Model", "ECE_mean", "ECE_Cal_mean", "Brier_mean", "Brier_Cal_mean",
                      "CalSlope_mean", "CalSlope_Cal_mean", "MCC_mean", "MCC_Cal_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 6. Site-specific local-only & federated scoring
    heart_per_site, site_paired = analyze_site_eval(main_dict["site_eval"], csv_dir)
    print("\n=== 7. SITE-SPECIFIC SCORING: HEART PER-SITE & PRIMARY PAIRED GAINS ===")
    if not heart_per_site.empty:
        h_show = heart_per_site[heart_per_site["Model"].isin(["LocalOnly", "FedAvg", "FedProx", "CentralizedMLP-Parity",
                                                              "LogisticRegression-Parity", "XGBoost-Parity", "TabPFN-v2-Parity"])]
        print(h_show[["Site", "Model", "PR_AUC_mean", "MCC_mean", "n_site_test_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if not site_paired.empty:
        print("\n--- Site-Specific Paired (FedAvg vs LocalOnly on each client's own test set) ---")
        print(site_paired[site_paired["A"] == "FedAvg"][["Dataset", "Metric", "MeanA", "MeanB", "MeanDiff",
                                                         "CI95_low", "CI95_high", "p_holm", "p_tost", "P_ROPE"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 7. Pitfall ablation + clean_null + P1 scaling + P5
    infl_df, rank_df, p1_sc_sum, p5_sum = analyze_pitfalls(main_res, args.out_dir, csv_dir)
    print("\n=== 8. PITFALL ABLATION + CLEAN-VS-CLEAN NULL CONTROL (MCC & PR-AUC) ===")
    r_show = rank_df[rank_df["Metric"].isin(["MCC", "PR_AUC"])]
    print(r_show[["Dataset", "PresetLabel", "Metric", "MeanInfl", "MeanInfl_lo", "MeanInfl_hi",
                  "Spearman_rho", "Kendall_tau", "Boot_Top1_Flip_Rate",
                  "N_Models_Sig_Raw", "N_Models_Sig_Holm", "GapDistortion_CMLP_minus_FedAvg"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if not p1_sc_sum.empty:
        print("\n=== 9. P1 SCALING CURVE VS n_test ===")
        print(p1_sc_sum[["Dataset", "n_test_sub", "MCC_Clean_mean", "MCC_Oracle_mean",
                         "Delta_MCC_mean", "Delta_MCC_ci95_low", "Delta_MCC_ci95_high"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if not p5_sum.empty:
        print("\n=== 10. P5 REPEAT-PATIENT LEAKAGE (DIABETES-130, NO DEDUP) ===")
        print(p5_sum[p5_sum["Metric"].isin(["PR_AUC", "MCC"])][["Model", "Metric", "PatientOverlapFrac",
                                                                "CleanMean", "P5_NoDedupMean", "Delta",
                                                                "CI95_low", "CI95_high", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 8. Focal, LOSO & Realism sweeps
    foc_paired, loso_sum, real_sum = analyze_exploratory(main_res, args.out_dir, csv_dir)
    print("\n=== 11. FOCAL LOSS ABLATION (vs MATCHED WBCE) ===")
    if not foc_paired.empty:
        print(foc_paired[["Dataset", "Model", "Metric", "WBCE_Mean", "Focal_Mean", "MeanDiff",
                          "CI95_low", "CI95_high", "p_holm"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 12. 4-SITE HEART LOSO (+ LR, RF, XGB, TabPFN-v2) ===")
    if not loso_sum.empty:
        print(loso_sum[["Model", "PR_AUC_mean", "PR_AUC_sd", "MCC_mean", "MCC_sd", "Brier_mean", "ECE_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 13. REALISM SCALING & SKEW GAPS (C-MLP - FedAvg) ===")
    rgap_df = pd.read_csv(os.path.join(csv_dir, "realism_cmlp_fedavg_gaps.csv"))
    print(rgap_df[["Dataset", "SweepLabel", "Metric", "CMLP_Mean", "FedAvg_Mean", "MeanDiff",
                   "CI95_low", "CI95_high", "p_tost", "P_ROPE"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 8b. T10 P1 scaling power-law fit vs n_test and n_pos
    p1_pts, p1_fit = analyze_p1_scaling_fit(main_res, args.out_dir, ds_df, csv_dir)
    if not p1_fit.empty:
        print("\n=== 14. TASK T10 (B4): P1 LOG-LOG SCALING FITS (n_test vs n_pos) ===")
        print(p1_fit[["Spec", "XVar", "N_Points", "Slope", "Slope_CI95_low", "Slope_CI95_high", "R2"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        ))

    # 9. Figures & automated LaTeX macros
    build_figures(
        main_sum, rank_df, p1_sc_sum, cal_sum, heart_per_site, real_sum, fig_dir,
        p1_pts=p1_pts, p1_fit=p1_fit, rgap_df=rgap_df,
    )
    macros = export_numbers_and_macros(
        ds_df, main_sum, stats_df, power_df, cal_sum, site_paired, rank_df, p5_sum, nc_df,
        args.out_dir, args.paper_dir,
        expl_df=expl_df, heart_per_site=heart_per_site, loso_sum=loso_sum,
        rgap_df=rgap_df, p1_pts=p1_pts, p1_fit=p1_fit,
    )
    if args.paper_dir and os.path.isdir(args.paper_dir):
        pfig_dir = os.path.join(args.paper_dir, "figures")
        os.makedirs(pfig_dir, exist_ok=True)
        for fn in sorted(os.listdir(fig_dir)):
            if fn.startswith("fig") and fn.endswith(".pdf"):
                shutil.copy2(os.path.join(fig_dir, fn), os.path.join(pfig_dir, fn))
    print(f"\nGenerated 5 TrueType vector figures in {fig_dir} and {len(macros)} LaTeX macros in numbers.tex.")


if __name__ == "__main__":
    main()
