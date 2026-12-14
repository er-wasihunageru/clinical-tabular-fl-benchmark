"""
tune_dev — Equal-budget hyperparameter tuning on a strictly record-disjoint 20%
development partition (Task T2 / P0-6 & P0-5).
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import fedbench as fb

EVAL_SEEDS = (42, 52, 62, 72, 82)
DEV_SEEDS = (1001, 1002, 1003)
TRIAL_BUDGET = 24


def _grid(**kwargs) -> List[Dict[str, object]]:
    keys = list(kwargs.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(kwargs[k] for k in keys))]


# Widened, equal-budget (24 trials each) search spaces with loss/weighting in every grid
GRID_AXES: Dict[str, Dict[str, List[object]]] = {
    "FedAvg": dict(lr=[2e-4, 1e-3, 5e-3, 3e-2], weight_decay=[0.0, 1e-3, 1e-2], loss=["bce", "wbce"]),
    "FedProx": dict(lr=[3e-4, 2e-3, 1e-2], fedprox_mu=[0.001, 0.01, 0.05, 0.3], loss=["bce", "wbce"]),
    "FedAdam": dict(lr=[5e-4, 2e-3, 1e-2], server_lr=[0.001, 0.005, 0.02, 0.08], loss=["bce", "wbce"]),
    "FedYogi": dict(lr=[5e-4, 2e-3, 1e-2], server_lr=[0.001, 0.005, 0.02, 0.08], loss=["bce", "wbce"]),
    "FedAvg-SGD": dict(sgd_lr=[0.003, 0.01, 0.03, 0.1, 0.3, 0.8], max_grad_norm=[1.0, None], loss=["bce", "wbce"]),
    "SCAFFOLD": dict(sgd_lr=[0.003, 0.01, 0.03, 0.1, 0.3, 0.8], max_grad_norm=[1.0, None], loss=["bce", "wbce"]),
    "FedNova": dict(lr=[2e-4, 1e-3, 5e-3, 3e-2], weight_decay=[0.0, 1e-3, 1e-2], loss=["bce", "wbce"]),
    "AdaptiveFedProx": dict(lr=[5e-4, 2e-3, 1e-2], afp_mu0=[0.001, 0.01, 0.05, 0.2], loss=["bce", "wbce"]),
    "FedXGBoost": dict(fedxgb_max_depth=[2, 4, 7], fedxgb_lr=[0.02, 0.08, 0.2, 0.45], fedxgb_scale_pos_weight=[1.0, "balanced"]),
    "CentralizedMLP-Parity": dict(lr=[2e-4, 1e-3, 5e-3, 3e-2], weight_decay=[0.0, 1e-3, 1e-2], loss=["bce", "wbce"]),
    "LogisticRegression-Parity": dict(C=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0, 500.0], class_weight=[None, "balanced"]),
    "RandomForest-Parity": dict(max_depth=[4, 8, 16, None], min_samples_leaf=[1, 5, 20], class_weight=[None, "balanced"]),
    "XGBoost-Parity": dict(max_depth=[2, 4, 7], learning_rate=[0.01, 0.05, 0.15, 0.4], scale_pos_weight=[1.0, "balanced"]),
}

SEARCH_SPACES: Dict[str, List[Dict[str, object]]] = {
    m: _grid(**axes) for m, axes in GRID_AXES.items()
}

for _alg, _trials in SEARCH_SPACES.items():
    assert len(_trials) == TRIAL_BUDGET, f"{_alg} has {len(_trials)} trials != {TRIAL_BUDGET}"

FL_TUNED_MODELS = [
    "FedAvg", "FedProx", "FedAdam", "FedYogi",
    "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx", "FedXGBoost",
]
CENTRAL_TUNED_MODELS = [
    "CentralizedMLP-Parity", "LogisticRegression-Parity",
    "RandomForest-Parity", "XGBoost-Parity",
]
ALL_TUNED_MODELS = FL_TUNED_MODELS + CENTRAL_TUNED_MODELS


def assert_disjoint_dev_seeds(dev_seeds: Tuple[int, ...], eval_seeds: Tuple[int, ...] = EVAL_SEEDS) -> None:
    overlap = set(dev_seeds).intersection(set(eval_seeds))
    if overlap:
        raise ValueError(f"Development seeds {dev_seeds} overlap with evaluation seeds {eval_seeds}: {sorted(overlap)}")


def dataset_tuning_config(key: str, base_cfg: fb.Config) -> fb.Config:
    if key in fb.LARGE_DATASETS:
        return dataclasses.replace(base_cfg, batch_size=2048, min_client_size=200)
    return base_cfg


def audit_boundary_optima(best_params: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, str]]:
    """Flag any selected numeric hyperparameter lying on the min or max edge of its search axis."""
    report: Dict[str, Dict[str, str]] = {}
    for model_name, params in best_params.items():
        axes = GRID_AXES.get(model_name, {})
        hits: Dict[str, str] = {}
        for k, v in params.items():
            vals = axes.get(k, [])
            num_vals = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if len(num_vals) >= 3 and isinstance(v, (int, float)) and not isinstance(v, bool):
                lo, hi = min(num_vals), max(num_vals)
                if v == lo:
                    hits[k] = f"min_edge ({v})"
                elif v == hi:
                    hits[k] = f"max_edge ({v})"
        if hits:
            report[model_name] = hits
    return report


def _build_dev_contexts(ds_tune: fb.RawDataset, cfg: fb.Config, dev_seeds: Tuple[int, ...],
                        alpha: Optional[float], dev: torch.device):
    """Build client train/val contexts strictly inside `ds_tune` (no eval records ever seen)."""
    is_natural = (alpha is None) or (isinstance(alpha, str) and alpha.lower() == "natural")
    alpha_key = "natural" if is_natural else float(alpha)
    y_all = ds_tune.y.values.astype(int)
    n_all = len(y_all)
    tr_idx = np.arange(n_all, dtype=int)
    d = fb.encoded_dim(ds_tune)

    n_pos = int((y_all == 1).sum())
    n_neg = n_all - n_pos
    eff_min_size = min(cfg.min_client_size, max(10, n_all // (cfg.num_clients + 1)))
    eff_min_pos = min(cfg.min_pos_per_client, max(2, n_pos // (cfg.num_clients * 2)))
    eff_min_neg = min(cfg.min_neg_per_client, max(2, n_neg // (cfg.num_clients * 2)))

    contexts = []
    for s in dev_seeds:
        split_seed = fb.stable_seed(ds_tune.key, "dev_ctx", s)
        torch.manual_seed(fb.stable_seed("init", split_seed))
        init_vec = fb._flat(fb.MLP(d)).clone()

        if is_natural:
            if ds_tune.sites is None:
                raise ValueError(f"{ds_tune.key} has no natural site assignments.")
            site_vals = ds_tune.sites.values
            unique_sites = sorted(pd.unique(site_vals))
            parts = [np.sort(np.where(site_vals == st)[0]) for st in unique_sites]
        else:
            parts, _ = fb.dirichlet_label_partition(
                y_all, cfg.num_clients, float(alpha), fb.stable_seed(split_seed, float(alpha)),
                eff_min_pos, eff_min_neg, eff_min_size, cfg.max_partition_attempts,
            )

        csplits = []
        for k, pos in enumerate(parts):
            ctr, cva = fb.stratified_client_split(pos, y_all, cfg.inner_val_frac, fb.stable_seed(split_seed, alpha_key, k))
            csplits.append((tr_idx[ctr], tr_idx[cva]))

        union_tr = np.sort(np.concatenate([a for a, _ in csplits]))
        union_va = np.sort(np.concatenate([b for _, b in csplits]))
        pre = fb.fit_preprocessor(ds_tune, union_tr)

        Xtrs_np = [fb._tx(pre, ds_tune, r_tr).astype(np.float32) for r_tr, _ in csplits]
        ytrs_np = [y_all[r_tr].astype(np.float32) for r_tr, _ in csplits]
        Xvas_np = [fb._tx(pre, ds_tune, r_va).astype(np.float32) for _, r_va in csplits]
        yvas_np = [y_all[r_va].astype(np.float32) for _, r_va in csplits]

        Xtr_p = fb._tx(pre, ds_tune, union_tr).astype(np.float32)
        Xva_p = fb._tx(pre, ds_tune, union_va).astype(np.float32)
        ytr_p = y_all[union_tr].astype(np.int64)
        yva_p = y_all[union_va].astype(np.int64)
        contexts.append(dict(
            seed=int(s), split_seed=int(split_seed),
            run_seed=int(fb.stable_seed(split_seed, alpha_key, "run")),
            d=int(d), init_vec_np=init_vec.detach().cpu().numpy().astype(np.float32),
            Xtrs_np=Xtrs_np, ytrs_np=ytrs_np, Xvas_np=Xvas_np, yvas_np=yvas_np,
            Xtr_p=Xtr_p, ytr_p=ytr_p, Xva_p=Xva_p, yva_p=yva_p,
        ))
    return contexts


def _build_clients_from_ctx(ctx: dict, loss_kind: str, cfg: fb.Config, dev: torch.device) -> List[fb.Client]:
    return [
        fb.Client(
            torch.from_numpy(ctx["Xtrs_np"][k]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(ctx["ytrs_np"][k]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(ctx["Xvas_np"][k]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(ctx["yvas_np"][k]).to(device=dev, dtype=torch.float32),
            fb.make_loss(loss_kind, ctx["ytrs_np"][k], cfg.focal_gamma, device=dev),
        )
        for k in range(len(ctx["Xtrs_np"]))
    ]


def _eval_trial(model_name: str, params: Dict[str, object], ctx: dict, cfg: fb.Config) -> Dict[str, object]:
    t0 = time.time()
    diverged = False
    val_pr = np.nan
    val_roc = np.nan
    sel_round = np.nan
    dev = fb.resolve_device(cfg.device)

    if model_name == "FedXGBoost":
        tcfg = dataclasses.replace(cfg, **params)
        clients = _build_clients_from_ctx(ctx, "bce", tcfg, torch.device("cpu"))
        mdl, _, extra = fb.run_federated_xgboost(clients, tcfg, ctx["run_seed"], log_rounds=False)
        pv = np.concatenate([mdl.predict_proba(ctx["Xvas_np"][k]) for k in range(len(clients))])
        yv_int = np.concatenate(ctx["yvas_np"]).astype(int)
        if np.all(np.isfinite(pv)) and len(np.unique(yv_int)) == 2:
            val_pr = float(average_precision_score(yv_int, pv))
            val_roc = float(roc_auc_score(yv_int, pv))
        else:
            diverged = True
        sel_round = extra["selected_round"]
    elif model_name in FL_TUNED_MODELS:
        tcfg = dataclasses.replace(cfg, **params)
        clients = _build_clients_from_ctx(ctx, tcfg.loss, tcfg, dev)
        init_vec = torch.from_numpy(ctx["init_vec_np"])
        mdl, _, extra = fb.run_federated(model_name, clients, ctx["d"], init_vec, tcfg, ctx["run_seed"],
                                         log_rounds=False)
        pv, yv = fb.federated_val_probs(mdl, clients)
        yv_int = yv.astype(int)
        if np.all(np.isfinite(pv)) and len(np.unique(yv_int)) == 2:
            val_pr = float(average_precision_score(yv_int, pv))
            val_roc = float(roc_auc_score(yv_int, pv))
        else:
            diverged = True
        sel_round = extra["selected_round"]
    elif model_name == "CentralizedMLP-Parity":
        tcfg = dataclasses.replace(cfg, **params)
        init_vec = torch.from_numpy(ctx["init_vec_np"])
        Xtr_pt = torch.from_numpy(ctx["Xtr_p"]).to(device=dev, dtype=torch.float32)
        ytr_pt = torch.from_numpy(ctx["ytr_p"].astype(np.float32)).to(device=dev, dtype=torch.float32)
        Xva_pt = torch.from_numpy(ctx["Xva_p"]).to(device=dev, dtype=torch.float32)
        yva_pt = torch.from_numpy(ctx["yva_p"].astype(np.float32)).to(device=dev, dtype=torch.float32)
        mdl, ep = fb.train_central_mlp(Xtr_pt, ytr_pt, Xva_pt, yva_pt,
                                       ctx["d"], init_vec, tcfg, fb.stable_seed(ctx["split_seed"], "parity"))
        pv = fb._predict(mdl, Xva_pt)
        if np.all(np.isfinite(pv)) and len(np.unique(ctx["yva_p"])) == 2:
            val_pr = float(average_precision_score(ctx["yva_p"], pv))
            val_roc = float(roc_auc_score(ctx["yva_p"], pv))
        else:
            diverged = True
        sel_round = ep
    else:
        base_name = model_name.replace("-Parity", "")
        clf = fb.classical_models(ctx["seed"], overrides={base_name: params}, y_train=ctx["ytr_p"])[base_name]
        clf.fit(ctx["Xtr_p"], ctx["ytr_p"])
        pv = clf.predict_proba(ctx["Xva_p"])[:, 1]
        if np.all(np.isfinite(pv)) and len(np.unique(ctx["yva_p"])) == 2:
            val_pr = float(average_precision_score(ctx["yva_p"], pv))
            val_roc = float(roc_auc_score(ctx["yva_p"], pv))
        else:
            diverged = True

    return dict(
        ValPR_AUC=val_pr,
        ValROC_AUC=val_roc,
        SelectedRound=sel_round,
        Diverged=bool(diverged),
        Runtime_s=round(time.time() - t0, 4),
    )


_WORKER_CTXS = None
_WORKER_CFG = None


def _init_worker(contexts, cfg):
    global _WORKER_CTXS, _WORKER_CFG
    torch.set_num_threads(1)
    _WORKER_CTXS = contexts
    _WORKER_CFG = cfg


def _trial_pool_worker(args):
    mname, tid, params, cidx = args
    ctx = _WORKER_CTXS[cidx]
    res = _eval_trial(mname, params, ctx, _WORKER_CFG)
    return tid, json.dumps(params, sort_keys=True), ctx["seed"], res


def tune_dataset(key: str, data_dir: str, out_dir: str,
                 base_cfg: Optional[fb.Config] = None,
                 dev_seeds: Tuple[int, ...] = DEV_SEEDS,
                 models: Optional[List[str]] = None,
                 alpha: Optional[float] = 0.5,
                 verbose: bool = True,
                 ds_override: Optional[fb.RawDataset] = None,
                 n_jobs: int = 1,
                 use_dev_partition: bool = True,
                 dev_frac: float = 0.20,
                 out_subdir: str = "tuning") -> Tuple[Dict[str, Dict[str, object]], pd.DataFrame]:
    """Run equal-budget validation-only tuning for one dataset on its record-disjoint 20% dev split."""
    assert_disjoint_dev_seeds(dev_seeds)
    cfg = dataset_tuning_config(key, base_cfg or fb.Config())
    dev = fb.resolve_device(cfg.device)
    fb.configure_runtime(dev, cfg.deterministic)

    ds_full = ds_override if ds_override is not None else fb.load_raw(key, data_dir)
    if use_dev_partition:
        ds_tune, _, dev_idx, eval_idx = fb.split_dev_eval(ds_full, dev_frac=dev_frac)
        part_meta = dict(
            record_disjoint=True,
            dev_frac=float(dev_frac),
            dev_n=int(len(dev_idx)),
            eval_n=int(len(eval_idx)),
            dev_ids_sha256=fb._ids_hash(dev_idx),
            eval_ids_sha256=fb._ids_hash(eval_idx),
        )
    else:
        _, ds_tune, dev_idx, eval_idx = fb.split_dev_eval(ds_full, dev_frac=dev_frac)
        part_meta = dict(
            record_disjoint=False,
            pitfall_mode="p6_tune_on_eval",
            dev_frac=float(dev_frac),
            tune_n=int(len(eval_idx)),
            tune_ids_sha256=fb._ids_hash(eval_idx),
        )

    eff_alpha = None if (key == "heart_4site" and alpha == 0.5) else alpha
    model_list = list(models) if models is not None else list(ALL_TUNED_MODELS)
    for m in model_list:
        if m not in SEARCH_SPACES:
            raise KeyError(f"Unknown model {m!r}; expected one of {ALL_TUNED_MODELS}")

    t_dir = os.path.join(out_dir, out_subdir)
    ds_dir = os.path.join(t_dir, key)
    os.makedirs(ds_dir, exist_ok=True)

    contexts = None
    pool = None
    eff_jobs = 1 if dev.type == "cuda" else max(1, int(n_jobs))
    all_model_dfs = []
    best_params: Dict[str, Dict[str, object]] = {}

    try:
        for mname in model_list:
            trials = SEARCH_SPACES[mname]
            csv_path = os.path.join(ds_dir, f"trials_{mname}.csv")
            if os.path.exists(csv_path):
                mdf = pd.read_csv(csv_path)
                if verbose:
                    print(f"  [tune:{key}] {mname}: loaded cached {len(mdf)} rows", flush=True)
            else:
                if contexts is None:
                    contexts = _build_dev_contexts(ds_tune, cfg, dev_seeds, eff_alpha, dev)
                    if eff_jobs > 1:
                        import multiprocessing as mp
                        ctx_mp = mp.get_context("spawn")
                        pool = ctx_mp.Pool(min(eff_jobs, TRIAL_BUDGET * len(contexts)),
                                           initializer=_init_worker, initargs=(contexts, cfg))
                rows = []
                t_m0 = time.time()
                tasks = [(mname, tid, params, cidx)
                         for tid, params in enumerate(trials)
                         for cidx in range(len(contexts))]
                if pool is not None:
                    out_items = pool.map(_trial_pool_worker, tasks)
                else:
                    out_items = [
                        (tid, json.dumps(params, sort_keys=True), contexts[cidx]["seed"],
                         _eval_trial(mname, params, contexts[cidx], cfg))
                        for _, tid, params, cidx in tasks
                    ]
                for tid, p_json, dseed, res in out_items:
                    rows.append(dict(
                        Dataset=key, Model=mname, TrialID=tid,
                        ParamsJSON=p_json, DevSeed=dseed,
                        Alpha=np.nan if eff_alpha is None else float(eff_alpha),
                        RecordDisjoint=bool(use_dev_partition),
                        **res,
                    ))
                mdf = pd.DataFrame(rows)
                mdf.to_csv(csv_path, index=False)
                if verbose:
                    print(f"  [tune:{key}] {mname}: {len(trials)} trials x {len(dev_seeds)} seeds done in {time.time() - t_m0:.1f}s", flush=True)

            all_model_dfs.append(mdf)
            agg = mdf.groupby(["TrialID", "ParamsJSON"], as_index=False).agg(
                MeanValPR_AUC=("ValPR_AUC", "mean"),
                MeanValROC_AUC=("ValROC_AUC", "mean"),
                DivergedCount=("Diverged", "sum"),
            )
            valid = agg[(agg["DivergedCount"] == 0) & agg["MeanValPR_AUC"].notna()]
            if valid.empty:
                valid = agg[agg["MeanValPR_AUC"].notna()]
            if valid.empty:
                best_row = agg.sort_values("TrialID").iloc[0]
            else:
                best_row = valid.sort_values(["MeanValPR_AUC", "MeanValROC_AUC", "TrialID"],
                                             ascending=[False, False, True]).iloc[0]
            best_params[mname] = json.loads(best_row["ParamsJSON"])
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    full_df = pd.concat(all_model_dfs, ignore_index=True)
    full_df.to_csv(os.path.join(t_dir, f"tuning_trials_{key}.csv"), index=False)

    boundary_hits = audit_boundary_optima(best_params)
    payload = dict(
        dataset=key,
        dev_seeds=list(dev_seeds),
        eval_seeds_disjoint=list(EVAL_SEEDS),
        partition=part_meta,
        trial_budget=TRIAL_BUDGET,
        alpha=None if eff_alpha is None else float(eff_alpha),
        selection_metric="ValPR_AUC",
        boundary_audit=boundary_hits,
        best_params=best_params,
    )
    with open(os.path.join(t_dir, f"best_params_{key}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    return best_params, full_df



FOCAL_MODELS = ("CentralizedMLP-Parity", "FedAvg", "FedProx")


def focal_search_grid(mu_val: Optional[float] = None) -> List[Dict[str, object]]:
    """Equal 24-trial dev-partition search grid for focal loss: 3 gammas x 4 lrs x 2 weight decays."""
    grid = []
    for gamma in (0.5, 1.0, 2.0):
        for lr in (2e-4, 1e-3, 5e-3, 2e-2):
            for wd in (0.0, 1e-3):
                p: Dict[str, object] = dict(loss="focal", focal_gamma=float(gamma), lr=float(lr), weight_decay=float(wd))
                if mu_val is not None:
                    p["fedprox_mu"] = float(mu_val)
                grid.append(p)
    assert len(grid) == TRIAL_BUDGET == 24
    return grid


def tune_focal_dataset(key: str, data_dir: str, out_dir: str,
                       base_cfg: Optional[fb.Config] = None,
                       dev_seeds: Tuple[int, ...] = DEV_SEEDS,
                       models: Optional[List[str]] = None,
                       alpha: Optional[float] = 0.5,
                       verbose: bool = True,
                       ds_override: Optional[fb.RawDataset] = None,
                       dev_frac: float = 0.20,
                       out_subdir: str = "tuning_focal") -> Tuple[Dict[str, Dict[str, object]], pd.DataFrame]:
    """Task T11 (N2): 24-trial focal-loss tuning (gamma, lr, wd) strictly on the 20% dev partition."""
    assert_disjoint_dev_seeds(dev_seeds)
    cfg = dataset_tuning_config(key, base_cfg or fb.Config())
    dev = fb.resolve_device(cfg.device)
    fb.configure_runtime(dev, cfg.deterministic)

    ds_full = ds_override if ds_override is not None else fb.load_raw(key, data_dir)
    ds_tune, _, dev_idx, eval_idx = fb.split_dev_eval(ds_full, dev_frac=dev_frac)
    assert len(np.intersect1d(dev_idx, eval_idx)) == 0
    part_meta = dict(
        record_disjoint=True, dev_frac=float(dev_frac),
        dev_n=int(len(dev_idx)), eval_n=int(len(eval_idx)),
        dev_ids_sha256=fb._ids_hash(dev_idx), eval_ids_sha256=fb._ids_hash(eval_idx),
    )

    # Inherit tuned FedProx mu from main tuning if available
    mu_inherited = 0.01
    main_bp_path = os.path.join(out_dir, "tuning", f"best_params_{key}.json")
    if os.path.exists(main_bp_path):
        mu_inherited = float(json.loads(open(main_bp_path, encoding="utf-8").read())["best_params"].get("FedProx", {}).get("fedprox_mu", 0.01))

    eff_alpha = None if (key == "heart_4site" and alpha == 0.5) else alpha
    model_list = list(models) if models is not None else list(FOCAL_MODELS)
    t_dir = os.path.join(out_dir, out_subdir)
    ds_dir = os.path.join(t_dir, key)
    os.makedirs(ds_dir, exist_ok=True)

    contexts = None
    all_dfs = []
    best_params: Dict[str, Dict[str, object]] = {}

    for mname in model_list:
        trials = focal_search_grid(mu_val=(mu_inherited if mname == "FedProx" else None))
        csv_path = os.path.join(ds_dir, f"trials_{mname}.csv")
        if os.path.exists(csv_path):
            mdf = pd.read_csv(csv_path)
            if verbose:
                print(f"  [tune_focal:{key}] {mname}: loaded cached {len(mdf)} rows", flush=True)
        else:
            if contexts is None:
                contexts = _build_dev_contexts(ds_tune, cfg, dev_seeds, eff_alpha, dev)
            rows = []
            t0 = time.time()
            for tid, params in enumerate(trials):
                p_json = json.dumps(params, sort_keys=True)
                for ctx in contexts:
                    res = _eval_trial(mname, params, ctx, cfg)
                    rows.append(dict(
                        Dataset=key, Model=mname, TrialID=tid, ParamsJSON=p_json,
                        DevSeed=ctx["seed"], Alpha=(np.nan if eff_alpha is None else float(eff_alpha)),
                        RecordDisjoint=True, **res,
                    ))
            mdf = pd.DataFrame(rows)
            mdf.to_csv(csv_path, index=False)
            if verbose:
                print(f"  [tune_focal:{key}] {mname}: 24 trials x {len(dev_seeds)} seeds done in {time.time() - t0:.1f}s", flush=True)

        all_dfs.append(mdf)
        agg = mdf.groupby(["TrialID", "ParamsJSON"], as_index=False).agg(
            MeanValPR_AUC=("ValPR_AUC", "mean"),
            MeanValROC_AUC=("ValROC_AUC", "mean"),
            DivergedCount=("Diverged", "sum"),
        )
        valid = agg[(agg["DivergedCount"] == 0) & agg["MeanValPR_AUC"].notna()]
        if valid.empty:
            valid = agg[agg["MeanValPR_AUC"].notna()]
        best_row = valid.sort_values(["MeanValPR_AUC", "MeanValROC_AUC", "TrialID"], ascending=[False, False, True]).iloc[0]
        best_params[mname] = json.loads(best_row["ParamsJSON"])

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(os.path.join(t_dir, f"tuning_trials_{key}.csv"), index=False)
    payload = dict(
        dataset=key, task="T11_N2", dev_seeds=list(dev_seeds), eval_seeds_disjoint=list(EVAL_SEEDS),
        partition=part_meta, trial_budget=TRIAL_BUDGET, alpha=(None if eff_alpha is None else float(eff_alpha)),
        selection_metric="ValPR_AUC", best_params=best_params,
    )
    with open(os.path.join(t_dir, f"best_params_{key}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return best_params, full_df


def load_best_params(key: str, out_dir: str, out_subdir: str = "tuning") -> Dict[str, Dict[str, object]]:
    path = os.path.join(out_dir, out_subdir, f"best_params_{key}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["best_params"]


def main():
    ap = argparse.ArgumentParser(description="Record-disjoint 20% dev-partition tuning (equal 24-trial budget)")
    ap.add_argument("--datasets", nargs="+", default=["heart_4site", "stroke", "pima", "breast_cancer", "kidney"])
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2"))
    ap.add_argument("--out-subdir", default="tuning")
    ap.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--n-jobs", type=int, default=0, help="Parallel workers on CPU (0 = auto up to 12)")
    ap.add_argument("--pitfall-p6", action="store_true", help="Tune on 80%% eval partition (Pitfall P6 ablation)")
    ap.add_argument("--smoke", action="store_true", help="Fast 2-round / 1-seed smoke check")
    args = ap.parse_args()

    n_jobs = args.n_jobs if args.n_jobs > 0 else min(12, os.cpu_count() or 1)
    cfg = fb.Config(device=args.device, select_best_round=True, round_selection_metric="pr_auc",
                    threshold_objective="mcc")
    seeds = DEV_SEEDS
    if args.smoke:
        cfg = dataclasses.replace(cfg, rounds=2, local_epochs=1, central_max_epochs=3)
        seeds = (1001,)

    for key in args.datasets:
        mode_lbl = "P6_ON_EVAL" if args.pitfall_p6 else "RECORD_DISJOINT_20PCT_DEV"
        print(f"=== Tuning {key} [{mode_lbl}] (device={cfg.device}, n_jobs={n_jobs}, dev_seeds={seeds}) ===", flush=True)
        bp, _ = tune_dataset(
            key, args.data_dir, args.out_dir, base_cfg=cfg, dev_seeds=seeds,
            verbose=True, n_jobs=n_jobs, use_dev_partition=(not args.pitfall_p6),
            out_subdir=args.out_subdir,
        )
        b_hits = audit_boundary_optima(bp)
        print(f"  Best params for {key}: {json.dumps(bp, indent=2)}", flush=True)
        print(f"  Boundary audit for {key}: {json.dumps(b_hits)}", flush=True)


if __name__ == "__main__":
    main()
