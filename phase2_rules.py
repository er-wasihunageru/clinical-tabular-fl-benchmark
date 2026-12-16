"""Phase 2 quantitative rules (T13-T15):
1. Pre-registered out-of-sample P1 validation on PIMA (+ saturation boundary check on Breast Cancer & CKD).
2. First-principles Monte Carlo simulation of P1 oracle-threshold optimism vs. minority-class count.
3. Implied minimum evaluation size & minority-class test events for 80%-powered +/-0.03 MCC equivalence.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import fedbench as fb

PITFALL_MODELS = [
    "CentralizedMLP-Parity", "LogisticRegression-Parity", "RandomForest-Parity", "XGBoost-Parity",
    "FedAvg", "FedProx", "FedAdam", "FedAvg-SGD", "SCAFFOLD", "FedXGBoost",
]


def _mcc_grid(y: np.ndarray, p: np.ndarray, taus: np.ndarray) -> np.ndarray:
    pos = int(y.sum())
    neg = len(y) - pos
    preds = p[:, None] >= taus[None, :]
    tp = (preds & (y[:, None] == 1)).sum(axis=0).astype(np.float64)
    fp = (preds & (y[:, None] == 0)).sum(axis=0).astype(np.float64)
    fn = pos - tp
    tn = neg - fp
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = np.zeros_like(denom)
    mask = denom > 0
    out[mask] = (tp[mask] * tn[mask] - fp[mask] * fn[mask]) / denom[mask]
    return out


def run_oos_pima_p1(out_dir: str = "results_v2") -> pd.DataFrame:
    csv_dir = os.path.join(out_dir, "csv")
    fit_df = pd.read_csv(os.path.join(csv_dir, "pitfall_p1_scaling_fit.csv"))
    pts_df = pd.read_csv(os.path.join(csv_dir, "pitfall_p1_scaling_points.csv"))
    ds_df = pd.read_csv(os.path.join(csv_dir, "dataset_reproducibility_table.csv")).set_index("Dataset")

    # Frozen 11-point log-log fit vs minority-class count (4 primary cohorts only)
    row_fit = fit_df[fit_df["Spec"] == "pooled_4cohorts_npos"].iloc[0]
    slope = float(row_fit["Slope"])
    intercept = float(row_fit["Intercept"])

    # 95% OLS prediction interval in log space from the 11 primary points
    lx_tr = np.log(pts_df["n_pos_mean"].values.astype(float))
    ly_tr = np.log(pts_df["Delta_MCC_mean"].values.astype(float))
    n_tr = len(lx_tr)
    yhat_tr = intercept + slope * lx_tr
    s_err = float(np.sqrt(np.sum((ly_tr - yhat_tr) ** 2) / (n_tr - 2)))
    lx_bar = float(np.mean(lx_tr))
    s_xx = float(np.sum((lx_tr - lx_bar) ** 2))
    t_crit = float(stats.t.ppf(0.975, df=n_tr - 2))

    # Derive P1 for secondary cohorts under an isolated tag (zero side effects on primary pitfall_p1_thr_test)
    oos_tag = "t13_p1_oos_secondary"
    cfg_p1 = fb.Config(threshold_objective="mcc")
    sec_keys = ["pima", "breast_cancer", "kidney"]
    oos_res = fb.run_p1_from_main(sec_keys, out_dir, models=PITFALL_MODELS, cfg=cfg_p1, tag=oos_tag, verbose=True)["results"]

    main_frames = []
    for dk in sec_keys:
        for pkl in sorted((Path(out_dir) / "main" / dk).glob("*.pkl")):
            main_frames.append(pd.read_pickle(pkl)["results"])
    main_res = pd.concat(main_frames, ignore_index=True)

    rows = []
    for dk in sec_keys:
        c_sub = main_res[(main_res["Dataset"] == dk) & (main_res["Model"].isin(PITFALL_MODELS))]
        p_sub = oos_res[(oos_res["Dataset"] == dk) & (oos_res["Model"].isin(PITFALL_MODELS))]
        mg = p_sub.merge(c_sub, on=["Dataset", "Seed", "Repetition", "Fold", "Model"], suffixes=("_p", "_c"))
        mg["Delta_MCC"] = mg["MCC_p"] - mg["MCC_c"]
        if {"TP_c", "FN_c", "TN_c", "FP_c"}.issubset(mg.columns):
            mg["n_pos_split"] = mg["TP_c"] + mg["FN_c"]
            mg["n_neg_split"] = mg["TN_c"] + mg["FP_c"]
            mg["n_minor_split"] = np.minimum(mg["n_pos_split"], mg["n_neg_split"])
        else:
            prev = float(ds_df.loc[dk, "PositivePct"]) / 100.0
            mg["n_pos_split"] = mg["n_test_c"] * prev
            mg["n_minor_split"] = mg["n_test_c"] * min(prev, 1.0 - prev)

        sp = mg.groupby(["Seed", "Repetition", "Fold"], as_index=False).agg(
            Delta_MCC=("Delta_MCC", "mean"),
            Clean_MCC=("MCC_c", "mean"),
            Clean_PRAUC=("PR_AUC_c", "mean"),
            n_test=("n_test_c", "mean"),
            n_pos=("n_pos_split", "mean"),
            n_minor=("n_minor_split", "mean"),
        )
        vals = sp["Delta_MCC"].values.astype(float)
        J = len(vals)
        obs_mean = float(np.mean(vals))
        nb_se = float(np.sqrt((1.0 / J + 0.25) * np.var(vals, ddof=1)))
        tc_nb = float(stats.t.ppf(0.975, df=J - 1))
        rng_b = np.random.default_rng(fb.stable_seed("p1oos", dk))
        bm = [float(np.mean(vals[rng_b.integers(0, J, size=J)])) for _ in range(2000)]

        x_eval = float(sp["n_minor"].mean())
        lx0 = float(np.log(x_eval))
        ly_hat = intercept + slope * lx0
        pi_half = t_crit * s_err * float(np.sqrt(1.0 + 1.0 / n_tr + ((lx0 - lx_bar) ** 2) / s_xx))
        pred_mean = float(np.exp(ly_hat))
        pred_lo = float(np.exp(ly_hat - pi_half))
        pred_hi = float(np.exp(ly_hat + pi_half))

        rows.append(dict(
            Dataset=dk,
            Role="OOS_Test" if dk == "pima" else "Ceiling_Boundary",
            J=J,
            n_test_mean=float(sp["n_test"].mean()),
            n_pos_mean=float(sp["n_pos"].mean()),
            n_minor_mean=x_eval,
            Clean_PRAUC_mean=float(sp["Clean_PRAUC"].mean()),
            Clean_MCC_mean=float(sp["Clean_MCC"].mean()),
            Pred_Delta_MCC=pred_mean,
            Pred_PI95_low=pred_lo,
            Pred_PI95_high=pred_hi,
            Obs_Delta_MCC=obs_mean,
            Boot_CI95_low=float(np.percentile(bm, 2.5)),
            Boot_CI95_high=float(np.percentile(bm, 97.5)),
            NB_CI95_low=obs_mean - tc_nb * nb_se,
            NB_CI95_high=obs_mean + tc_nb * nb_se,
            Abs_Error=abs(obs_mean - pred_mean),
            In_Pred_PI95=bool(pred_lo <= obs_mean <= pred_hi),
        ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(csv_dir, "p1_oos_pima_validation.csv"), index=False)
    return out_df


def run_mc_p1_simulation(out_dir: str = "results_v2", n_reps: int = 400, seed: int = 20261216):
    csv_dir = os.path.join(out_dir, "csv")
    rng = np.random.default_rng(seed)
    taus = np.linspace(0.01, 0.99, 99)

    regimes = [
        ("Stroke-like (p=0.05, d=0.90)",  0.05, 0.90, [800, 1500, 5000, 20000]),
        ("Diab130-like (p=0.09, d=0.55)", 0.09, 0.55, [500, 1000, 5000, 11200]),
        ("BRFSS-like (p=0.14, d=1.15)",   0.14, 1.15, [500, 1000, 5000, 20000, 40000]),
        ("PIMA-like (p=0.35, d=1.05)",    0.35, 1.05, [125, 300, 1000, 5000]),
        ("Heart-like (p=0.55, d=1.45)",   0.55, 1.45, [150, 400, 1000, 5000]),
    ]
    pt_rows = []
    for label, prev, d, n_list in regimes:
        N_pop = 100_000
        y_pop = (rng.random(N_pop) < prev).astype(int)
        s_pop = rng.normal(0.0, 1.0, N_pop) + d * y_pop
        p_pop = 1.0 / (1.0 + np.exp(-(d * s_pop - 0.5 * d**2 + np.log(prev / (1.0 - prev)))))
        tau_star_idx = int(np.argmax(_mcc_grid(y_pop, p_pop, taus)))

        for n_test in n_list:
            n_pos = max(5, int(round(n_test * prev)))
            n_minor = min(n_pos, n_test - n_pos)
            n_val = max(20, int(round(0.8 * n_test)))
            n_pos_val = max(4, int(round(n_val * prev)))

            d_pop = np.empty(n_reps, dtype=np.float64)
            d_val = np.empty(n_reps, dtype=np.float64)
            for r in range(n_reps):
                y = np.zeros(n_test, dtype=int); y[:n_pos] = 1
                s = rng.normal(0.0, 1.0, n_test) + d * y
                p = 1.0 / (1.0 + np.exp(-(d * s - 0.5 * d**2 + np.log(prev / (1.0 - prev)))))
                m_te = _mcc_grid(y, p, taus)

                yv = np.zeros(n_val, dtype=int); yv[:n_pos_val] = 1
                sv = rng.normal(0.0, 1.0, n_val) + d * yv
                pv = 1.0 / (1.0 + np.exp(-(d * sv - 0.5 * d**2 + np.log(prev / (1.0 - prev)))))
                tau_v_idx = int(np.argmax(_mcc_grid(yv, pv, taus)))

                d_pop[r] = m_te.max() - m_te[tau_star_idx]
                d_val[r] = m_te.max() - m_te[tau_v_idx]

            pt_rows.append(dict(
                Regime=label, Prevalence=prev, Sep_d=d,
                n_test=n_test, n_pos=n_pos, n_minor=n_minor, n_reps=n_reps,
                DeltaMCC_vs_TauStar_mean=float(d_pop.mean()),
                DeltaMCC_vs_TauStar_se=float(d_pop.std(ddof=1) / np.sqrt(n_reps)),
                DeltaMCC_vs_ValTau_mean=float(d_val.mean()),
                DeltaMCC_vs_ValTau_se=float(d_val.std(ddof=1) / np.sqrt(n_reps)),
            ))

    pts_df = pd.DataFrame(pt_rows)
    pts_df.to_csv(os.path.join(csv_dir, "p1_mc_simulation_points.csv"), index=False)

    def _fit(df_sub: pd.DataFrame, ycol: str):
        lx = np.log(df_sub["n_minor"].values.astype(float))
        ly = np.log(df_sub[ycol].values.astype(float))
        b, a = np.polyfit(lx, ly, 1)
        yhat = a + b * lx
        r2 = 1.0 - float(np.sum((ly - yhat) ** 2) / np.sum((ly - ly.mean()) ** 2))
        return float(b), float(a), float(r2)

    fit_rows = []
    for ycol, mode in [("DeltaMCC_vs_TauStar_mean", "vs_tau_star"), ("DeltaMCC_vs_ValTau_mean", "vs_val_tau")]:
        for reg, g in pts_df.groupby("Regime", sort=False):
            b, a, r2 = _fit(g, ycol)
            fit_rows.append(dict(Scope=reg, Mode=mode, N_Points=len(g), Slope=b, Intercept=a, R2=r2))
        b, a, r2 = _fit(pts_df, ycol)
        fit_rows.append(dict(Scope="POOLED_ALL_5_REGIMES", Mode=mode, N_Points=len(pts_df), Slope=b, Intercept=a, R2=r2))

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(os.path.join(csv_dir, "p1_mc_simulation_fit.csv"), index=False)
    return pts_df, fit_df


def compute_min_sample_size_rule(out_dir: str = "results_v2", target_mde: float = 0.03) -> pd.DataFrame:
    csv_dir = os.path.join(out_dir, "csv")
    pow_df = pd.read_csv(os.path.join(csv_dir, "power_mde_by_dataset.csv"))
    ds_df = pd.read_csv(os.path.join(csv_dir, "dataset_reproducibility_table.csv")).set_index("Dataset")

    non_sat = ["pima", "heart_4site", "stroke", "diabetes_130", "cdc_diabetes"]
    sub = pow_df[(pow_df["Metric"] == "MCC") & (pow_df["Dataset"].isin(non_sat))].copy()

    rows = []
    for _, r in sub.iterrows():
        dk = str(r["Dataset"])
        n_eval = int(ds_df.loc[dk, "EvalRecords"])
        prev = float(ds_df.loc[dk, "PositivePct"]) / 100.0
        minor_prev = min(prev, 1.0 - prev)
        mde = float(r["MDE_80pct_Power"])
        hw = float(r["CI95_HalfWidth"])
        scale = (mde / target_mde) ** 2
        req_neval = n_eval * scale
        req_ntest = req_neval / 5.0
        req_nminor_test = req_ntest * minor_prev
        rows.append(dict(
            Dataset=dk,
            EvalRecords_Current=n_eval,
            PositivePct=round(prev * 100.0, 2),
            MinorClassPct=round(minor_prev * 100.0, 2),
            Current_CI95_HW=round(hw, 4),
            Current_MDE80=round(mde, 4),
            Target_MDE80=target_mde,
            Req_EvalRecords=int(round(req_neval)),
            Req_TestFold_n=int(round(req_ntest)),
            Req_MinorEvents_PerFold=int(round(req_nminor_test)),
        ))

    out_df = pd.DataFrame(rows).sort_values("Req_EvalRecords").reset_index(drop=True)
    out_df.to_csv(os.path.join(csv_dir, "min_sample_size_rule.csv"), index=False)
    return out_df


def main() -> None:
    t0 = time.time()
    print("=== 1. OUT-OF-SAMPLE PIMA P1 VALIDATION (+ SATURATION BOUNDARY CHECK) ===")
    oos_df = run_oos_pima_p1("results_v2")
    print(oos_df[["Dataset", "Role", "n_minor_mean", "Clean_PRAUC_mean", "Clean_MCC_mean",
                  "Pred_Delta_MCC", "Pred_PI95_low", "Pred_PI95_high",
                  "Obs_Delta_MCC", "NB_CI95_low", "NB_CI95_high", "In_Pred_PI95"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"
    ))

    print("\n=== 2. MONTE CARLO SIMULATION OF P1 THRESHOLD OPTIMISM (400 REPS/CELL) ===")
    _, mc_fit = run_mc_p1_simulation("results_v2", n_reps=400, seed=20261216)
    print(mc_fit[mc_fit["Mode"] == "vs_val_tau"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nPooled comparison (vs_tau_star vs vs_val_tau):")
    print(mc_fit[mc_fit["Scope"] == "POOLED_ALL_5_REGIMES"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== 3. MINIMUM SAMPLE-SIZE RULE FOR 80%-POWERED +/-0.03 MCC EQUIVALENCE ===")
    min_df = compute_min_sample_size_rule("results_v2", target_mde=0.03)
    print(min_df.to_string(index=False))
    print(f"\nPhase 2 quantitative rules completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()