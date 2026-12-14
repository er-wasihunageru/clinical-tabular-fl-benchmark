"""
run_all_experiments — Resumable Stage 2 & Stage 3 experiment runner for IJCNN 2027 (v2).

Writes strictly to `results_v2/` using the 80% record-disjoint evaluation partition
(`use_eval_partition=True`) and tuned parameters from `results_v2/tuning/best_params_<dataset>.json`.

Stages:
  1. main_small : 50 splits on heart_4site (natural) + 4 small tables (with TabPFN v2 & site-specific scoring)
  2. main_large : 25 splits on diabetes_130 & cdc_diabetes (with pooled + site-specific scoring)
  3. cal_arms   : 25 paired splits of matched unweighted (cal_bce) vs weighted (cal_wbce) arms on stroke, diabetes_130, cdc_diabetes
  4. focal      : 25 paired splits of client-local focal loss on stroke & diabetes_130
  5. realism    : 4-site Heart LOSO (with TabPFN v2) + K/f/alpha sweeps on diabetes_130 & cdc_diabetes + 1-round FedAvg negative control
  6. pitfall    : Controlled pitfall reruns (extended with null control, P5, P6 in Stage 3)
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import time
from typing import Dict, List

import fedbench as fb
import tune_dev as td

EVAL_SEEDS_50 = (42, 52, 62, 72, 82)   # 5 seeds x 5-fold x 2 repeats = 50 splits
EVAL_SEEDS_25 = (42, 52, 62, 72, 82)   # 5 seeds x 5-fold x 1 repeat  = 25 splits
EVAL_SEEDS_15 = (42, 52, 62)           # 3 seeds x 5-fold x 1 repeat  = 15 splits

SMALL_KEYS = ["heart_4site", "stroke", "pima", "breast_cancer", "kidney"]
LARGE_KEYS = ["diabetes_130", "cdc_diabetes"]

FL_MAIN_MODELS = [
    "FedAvg", "FedProx", "FedAdam", "FedYogi",
    "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx", "FedXGBoost",
]
FL_COMPACT_MODELS = [
    "FedAvg", "FedProx", "FedAdam", "FedAvg-SGD", "SCAFFOLD", "FedXGBoost",
]
FL_CAL_MODELS = [
    "FedAvg", "FedProx", "FedAdam", "SCAFFOLD", "FedXGBoost",
]
FL_REALISM_MODELS = [
    "FedAvg", "FedProx", "SCAFFOLD", "FedXGBoost",
]
PITFALL_PRESETS = [
    "p1_thr_test",
    "p2_prep_all",
    "p3_prep_trainval",
    "p4_round_test",
    "p_all_leaky",
]


def _base_eval_cfg(device: str, large: bool = False, n_repeats: int = 2,
                   seeds=EVAL_SEEDS_50, loss: str = "wbce") -> fb.Config:
    cfg = fb.Config(
        seeds=seeds,
        n_splits=5,
        n_repeats=n_repeats,
        device=device,
        deterministic=True,
        select_best_round=True,
        round_selection_metric="pr_auc",
        threshold_objective="mcc",
        loss=loss,
    )
    if large:
        cfg = dataclasses.replace(cfg, batch_size=2048, min_client_size=200)
    return cfg


def _force_loss_overrides(overrides: Dict[str, Dict[str, object]], mode: str) -> Dict[str, Dict[str, object]]:
    """Return a copy of `overrides` with loss/class-weighting forced to a matched arm ('bce' | 'wbce' | 'focal')."""
    out = copy.deepcopy(overrides)
    if mode not in ("bce", "wbce", "focal"):
        raise ValueError(f"Unsupported loss override mode: {mode!r}")

    neural_keys = {
        "FedAvg", "FedProx", "FedAdam", "FedYogi", "FedAvg-SGD", "SCAFFOLD",
        "FedNova", "AdaptiveFedProx", "CentralizedMLP-Parity", "CentralizedMLP", "LocalOnly",
    }
    for k, params in out.items():
        if k in neural_keys:
            params["loss"] = mode
        elif k in ("LogisticRegression-Parity", "RandomForest-Parity", "LogisticRegression", "RandomForest"):
            if mode == "bce":
                params["class_weight"] = None
            elif mode == "wbce":
                params["class_weight"] = "balanced"
        elif k in ("XGBoost-Parity", "XGBoost"):
            if mode == "bce":
                params["scale_pos_weight"] = 1.0
            elif mode == "wbce":
                params["scale_pos_weight"] = "balanced"
        elif k == "FedXGBoost":
            if mode == "bce":
                params["fedxgb_scale_pos_weight"] = 1.0
            elif mode == "wbce":
                params["fedxgb_scale_pos_weight"] = "balanced"
    return out


def _save_manifest(out_dir: str, name: str, payload: dict) -> None:
    mdir = os.path.join(out_dir, "manifests")
    os.makedirs(mdir, exist_ok=True)
    with open(os.path.join(mdir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _alphas_for(key: str) -> List[object]:
    return [None] if key == "heart_4site" else [0.5]


def run_main_small(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 2A: main_small (50 splits, 80% eval partition) ====================", flush=True)
    for key in SMALL_KEYS:
        overrides = td.load_best_params(key, out_dir)
        cfg = _base_eval_cfg(device=device, large=False, n_repeats=2, seeds=EVAL_SEEDS_50)
        alphas = _alphas_for(key)
        _save_manifest(out_dir, f"main_{key}", dict(
            tag="main", dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=alphas, algorithms=FL_MAIN_MODELS,
            run_parity=True, run_local_only=True, run_tabpfn=True,
            config=json.loads(cfg.to_json()), model_overrides=overrides,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="main", datasets=[key], cfg=cfg, alphas=alphas, algorithms=FL_MAIN_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=True,
            n_jobs=n_jobs, run_parity=True, run_local_only=True,
            model_overrides=overrides, run_tabpfn=True, use_eval_partition=True,
        )
        print(f"[main_small:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_main_large(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 2B: main_large (25 splits, 80% eval partition) ====================", flush=True)
    for key in LARGE_KEYS:
        overrides = td.load_best_params(key, out_dir)
        cfg = _base_eval_cfg(device=device, large=True, n_repeats=1, seeds=EVAL_SEEDS_25)
        alphas = [0.5]
        _save_manifest(out_dir, f"main_{key}", dict(
            tag="main", dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=alphas, algorithms=FL_MAIN_MODELS,
            run_parity=True, run_local_only=True, run_tabpfn=False,
            config=json.loads(cfg.to_json()), model_overrides=overrides,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="main", datasets=[key], cfg=cfg, alphas=alphas, algorithms=FL_MAIN_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=True,
            n_jobs=n_jobs, run_parity=True, run_local_only=True,
            model_overrides=overrides, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[main_large:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_calibration_arms(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 2C: calibration arms (cal_bce vs cal_wbce, 25 splits) ====================", flush=True)
    for key in ["stroke", "diabetes_130", "cdc_diabetes"]:
        base_ov = td.load_best_params(key, out_dir)
        is_large = key in LARGE_KEYS
        for arm_mode in ("bce", "wbce"):
            tag = f"cal_{arm_mode}"
            ov_arm = _force_loss_overrides(base_ov, arm_mode)
            cfg = _base_eval_cfg(device=device, large=is_large, n_repeats=1, seeds=EVAL_SEEDS_25, loss=arm_mode)
            _save_manifest(out_dir, f"{tag}_{key}", dict(
                tag=tag, arm_mode=arm_mode, dataset=key, use_eval_partition=True, dev_frac=0.20,
                alphas=[0.5], algorithms=FL_CAL_MODELS, run_parity=True,
                config=json.loads(cfg.to_json()), model_overrides=ov_arm,
            ))
            t0 = time.time()
            fb.run_experiment(
                tag=tag, datasets=[key], cfg=cfg, alphas=[0.5], algorithms=FL_CAL_MODELS,
                data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=True,
                n_jobs=n_jobs, run_parity=True, run_local_only=False,
                model_overrides=ov_arm, run_tabpfn=False, use_eval_partition=True,
            )
            print(f"[{tag}:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_focal_ablation(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 2D: focal loss ablation (25 paired splits) ====================", flush=True)
    focal_algs = ["FedAvg", "FedProx", "AdaptiveFedProx"]
    for key in ["stroke", "diabetes_130"]:
        ov_focal = _force_loss_overrides(td.load_best_params(key, out_dir), "focal")
        cfg = _base_eval_cfg(device=device, large=(key in LARGE_KEYS), n_repeats=1, seeds=EVAL_SEEDS_25, loss="focal")
        _save_manifest(out_dir, f"loss_focal_{key}", dict(
            tag="loss_focal", dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=[0.5], algorithms=focal_algs, run_parity=True,
            config=json.loads(cfg.to_json()), model_overrides=ov_focal,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="loss_focal", datasets=[key], cfg=cfg, alphas=[0.5], algorithms=focal_algs,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=True, run_local_only=False,
            model_overrides=ov_focal, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[loss_focal:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_realism_sweeps(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 2E: realism, LOSO (+TabPFN), scaling & TOST negative controls ====================", flush=True)
    # 1. Leave-One-Site-Out (LOSO) across the 4 UCI Heart hospital sites (includes LR, RF, XGB, TabPFN-v2)
    ov_heart = td.load_best_params("heart_4site", out_dir)
    cfg_loso = _base_eval_cfg(device=device, large=False, n_repeats=1, seeds=(42,))
    _save_manifest(out_dir, "loso_heart_4site", dict(
        tag="loso", dataset="heart_4site", use_eval_partition=True, dev_frac=0.20,
        alphas=[None], algorithms=FL_COMPACT_MODELS,
        run_parity=True, run_local_only=True, run_tabpfn=True, loso=True,
        config=json.loads(cfg_loso.to_json()), model_overrides=ov_heart,
    ))
    t0 = time.time()
    fb.run_experiment(
        tag="loso", datasets=["heart_4site"], cfg=cfg_loso, alphas=[None], algorithms=FL_COMPACT_MODELS,
        data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=True,
        n_jobs=n_jobs, run_parity=True, run_local_only=True,
        model_overrides=ov_heart, run_tabpfn=True, loso=True, use_eval_partition=True,
    )
    print(f"[loso:heart_4site] finished in {time.time() - t0:.1f}s", flush=True)

    # 2. Client count (K=10, 20), partial participation (K=10, f=0.5), and alpha skew (0.1, 1.0) on BOTH large cohorts
    for key in LARGE_KEYS:
        ov_l = td.load_best_params(key, out_dir)
        base_l = _base_eval_cfg(device=device, large=True, n_repeats=1, seeds=EVAL_SEEDS_15)
        realism_specs = [
            ("realism_K10", dataclasses.replace(base_l, num_clients=10, min_client_size=100), [0.5]),
            ("realism_K20", dataclasses.replace(base_l, num_clients=20, min_client_size=50), [0.5]),
            ("realism_K10_part0.5", dataclasses.replace(base_l, num_clients=10, client_fraction=0.5, min_client_size=100), [0.5]),
            ("realism_alpha0.1", base_l, [0.1]),
            ("realism_alpha1.0", base_l, [1.0]),
        ]
        for tag, rcfg, alphas in realism_specs:
            _save_manifest(out_dir, f"{tag}_{key}", dict(
                tag=tag, dataset=key, use_eval_partition=True, dev_frac=0.20,
                alphas=alphas, algorithms=FL_REALISM_MODELS, run_parity=True,
                config=json.loads(rcfg.to_json()), model_overrides=ov_l,
            ))
            t0 = time.time()
            fb.run_experiment(
                tag=tag, datasets=[key], cfg=rcfg, alphas=alphas, algorithms=FL_REALISM_MODELS,
                data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
                n_jobs=n_jobs, run_parity=True, run_local_only=False,
                model_overrides=ov_l, run_tabpfn=False, use_eval_partition=True,
            )
            print(f"[{tag}:{key}] finished in {time.time() - t0:.1f}s", flush=True)

    # 3. TOST negative control: intentionally under-trained 1-round FedAvg (must NOT be declared equivalent)
    for key, n_rep, seeds_nc in [("heart_4site", 2, EVAL_SEEDS_50), ("diabetes_130", 1, EVAL_SEEDS_25), ("cdc_diabetes", 1, EVAL_SEEDS_25)]:
        ov_nc = td.load_best_params(key, out_dir)
        cfg_nc = dataclasses.replace(
            _base_eval_cfg(device=device, large=(key in LARGE_KEYS), n_repeats=n_rep, seeds=seeds_nc),
            rounds=1, local_epochs=1, select_best_round=False,
        )
        alphas = _alphas_for(key)
        _save_manifest(out_dir, f"negctrl_1round_{key}", dict(
            tag="negctrl_1round", dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=alphas, algorithms=["FedAvg"], config=json.loads(cfg_nc.to_json()), model_overrides=ov_nc,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="negctrl_1round", datasets=[key], cfg=cfg_nc, alphas=alphas, algorithms=["FedAvg"],
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=False, run_local_only=False,
            model_overrides=ov_nc, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[negctrl_1round:{key}] finished in {time.time() - t0:.1f}s", flush=True)


PITFALL_CORE_PRESETS = [
    "p2_prep_all",
    "p3_prep_trainval",
    "p4_round_test",
    "p_all_leaky",
]
PITFALL_PARITY_MODELS = [
    "CentralizedMLP-Parity", "LogisticRegression-Parity",
    "RandomForest-Parity", "XGBoost-Parity",
]
PITFALL_ALL_MODELS = FL_COMPACT_MODELS + PITFALL_PARITY_MODELS
PITFALL_SPECS = [
    ("heart_4site", 2, EVAL_SEEDS_50),
    ("stroke", 2, EVAL_SEEDS_50),
    ("diabetes_130", 1, EVAL_SEEDS_25),
    ("cdc_diabetes", 1, EVAL_SEEDS_25),
]


def run_stage3_p1(out_dir: str) -> None:
    print("\n==================== STAGE 3A: Pitfall P1 (exact from main preds) + n_test scaling curve ====================", flush=True)
    t0 = time.time()
    cfg_p1 = fb.Config(threshold_objective="mcc")
    fb.run_p1_from_main([k for k, _, _ in PITFALL_SPECS], out_dir, models=PITFALL_ALL_MODELS, cfg=cfg_p1, verbose=True)
    df_sc = fb.run_p1_scaling_curve(["diabetes_130", "cdc_diabetes"], out_dir, models=PITFALL_ALL_MODELS,
                                    n_grid=(500, 1000, 5000, 20000), cfg=cfg_p1)
    print(f"[stage3_p1] scaling curve rows={len(df_sc)} finished in {time.time() - t0:.1f}s", flush=True)


def run_stage3_null(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 3B: Clean-vs-Clean Null Control (N1, train_seed_offset=100) ====================", flush=True)
    for key, n_rep, seeds_p in PITFALL_SPECS:
        overrides = td.load_best_params(key, out_dir)
        cfg_null = dataclasses.replace(
            _base_eval_cfg(device=device, large=(key in LARGE_KEYS), n_repeats=n_rep, seeds=seeds_p),
            train_seed_offset=100,
        )
        alphas = _alphas_for(key)
        _save_manifest(out_dir, f"clean_null_{key}", dict(
            tag="clean_null", train_seed_offset=100, dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=alphas, algorithms=FL_COMPACT_MODELS, run_parity=True,
            config=json.loads(cfg_null.to_json()), model_overrides=overrides,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="clean_null", datasets=[key], cfg=cfg_null, alphas=alphas, algorithms=FL_COMPACT_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=True, run_local_only=False,
            model_overrides=overrides, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[clean_null:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_stage3_pitfall_core(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 3C: Pitfall Core Reruns (P2, P3, P4, Combined; 50 small / 25 large) ====================", flush=True)
    for key, n_rep, seeds_p in PITFALL_SPECS:
        overrides = td.load_best_params(key, out_dir)
        base_cfg = _base_eval_cfg(device=device, large=(key in LARGE_KEYS), n_repeats=n_rep, seeds=seeds_p)
        alphas = _alphas_for(key)
        for preset in PITFALL_CORE_PRESETS:
            tag = f"pitfall_{preset}"
            pcfg = fb.pitfall_config(base_cfg, preset)
            _save_manifest(out_dir, f"{tag}_{key}", dict(
                tag=tag, preset=preset, dataset=key, use_eval_partition=True, dev_frac=0.20,
                alphas=alphas, algorithms=FL_COMPACT_MODELS, run_parity=True,
                config=json.loads(pcfg.to_json()), model_overrides=overrides,
            ))
            t0 = time.time()
            fb.run_experiment(
                tag=tag, datasets=[key], cfg=pcfg, alphas=alphas, algorithms=FL_COMPACT_MODELS,
                data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
                n_jobs=n_jobs, run_parity=True, run_local_only=False,
                model_overrides=overrides, run_tabpfn=False, use_eval_partition=True,
            )
            print(f"[{tag}:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_stage3_p5(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 3D: Pitfall P5 (No Patient Dedup on Diabetes-130, 25 splits) ====================", flush=True)
    key = "diabetes_130"
    overrides = td.load_best_params(key, out_dir)
    cfg = _base_eval_cfg(device=device, large=True, n_repeats=1, seeds=EVAL_SEEDS_25)
    _save_manifest(out_dir, "pitfall_p5_no_dedup_diabetes_130", dict(
        tag="pitfall_p5_no_dedup", dedup_patients=False, dataset=key, use_eval_partition=True, dev_frac=0.20,
        alphas=[0.5], algorithms=FL_COMPACT_MODELS, run_parity=True,
        config=json.loads(cfg.to_json()), model_overrides=overrides,
    ))
    t0 = time.time()
    fb.run_experiment(
        tag="pitfall_p5_no_dedup", datasets=[key], cfg=cfg, alphas=[0.5], algorithms=FL_COMPACT_MODELS,
        data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
        n_jobs=n_jobs, run_parity=True, run_local_only=False,
        model_overrides=overrides, run_tabpfn=False, use_eval_partition=True, dedup_patients=False,
    )
    print(f"[pitfall_p5_no_dedup:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_stage3_p6(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    print("\n==================== STAGE 3E: Pitfall P6 (Tuning on Eval Partition, 50 small / 25 large) ====================", flush=True)
    # Step 1: Run leaky tuning on the 80% evaluation partition (CPU parallel for speed; cached per model)
    tune_cfg = fb.Config(device="cpu", select_best_round=True, round_selection_metric="pr_auc", threshold_objective="mcc")
    tune_jobs = min(12, os.cpu_count() or 1)
    for key, _, _ in PITFALL_SPECS:
        p6_json = os.path.join(out_dir, "tuning_p6", f"best_params_{key}.json")
        if not os.path.exists(p6_json):
            print(f"  [P6 tune on 80%% eval] {key} (cpu, n_jobs={tune_jobs})", flush=True)
            td.tune_dataset(
                key, data_dir, out_dir, base_cfg=tune_cfg, models=PITFALL_ALL_MODELS,
                verbose=True, n_jobs=tune_jobs, use_dev_partition=False, out_subdir="tuning_p6",
            )
    # Step 2: Evaluate P6 hyperparameters on the exact same eval splits
    for key, n_rep, seeds_p in PITFALL_SPECS:
        ov_p6 = td.load_best_params(key, out_dir, out_subdir="tuning_p6")
        cfg = _base_eval_cfg(device=device, large=(key in LARGE_KEYS), n_repeats=n_rep, seeds=seeds_p)
        alphas = _alphas_for(key)
        _save_manifest(out_dir, f"pitfall_p6_tune_eval_{key}", dict(
            tag="pitfall_p6_tune_eval", dataset=key, use_eval_partition=True, dev_frac=0.20,
            alphas=alphas, algorithms=FL_COMPACT_MODELS, run_parity=True,
            config=json.loads(cfg.to_json()), model_overrides=ov_p6,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="pitfall_p6_tune_eval", datasets=[key], cfg=cfg, alphas=alphas, algorithms=FL_COMPACT_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=True, run_local_only=False,
            model_overrides=ov_p6, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[pitfall_p6_tune_eval:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_pitfall_ablation(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    run_stage3_p1(out_dir)
    run_stage3_null(data_dir, out_dir, device, n_jobs)
    run_stage3_pitfall_core(data_dir, out_dir, device, n_jobs)
    run_stage3_p5(data_dir, out_dir, device, n_jobs)
    run_stage3_p6(data_dir, out_dir, device, n_jobs)


def main():
    ap = argparse.ArgumentParser(description="Run all v2 IJCNN 2027 benchmark experiments on 80% eval partition")
    ap.add_argument(
        "--stage", default="stage2",
        choices=[
            "all", "stage2", "stage3", "main_small", "main_large", "cal_arms", "focal", "realism",
            "pitfall", "stage3_p1", "stage3_null", "stage3_pitfall_core", "stage3_p5", "stage3_p6",
        ],
    )
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2"))
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--n-jobs", type=int, default=8, help="Worker count when device=cpu")
    args = ap.parse_args()

    t_start = time.time()
    if args.stage in ("all", "stage2", "main_small"):
        run_main_small(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage2", "main_large"):
        run_main_large(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage2", "cal_arms"):
        run_calibration_arms(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage2", "focal"):
        run_focal_ablation(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage2", "realism"):
        run_realism_sweeps(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage3", "pitfall", "stage3_p1"):
        run_stage3_p1(args.out_dir)
    if args.stage in ("all", "stage3", "pitfall", "stage3_null"):
        run_stage3_null(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage3", "pitfall", "stage3_pitfall_core"):
        run_stage3_pitfall_core(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage3", "pitfall", "stage3_p5"):
        run_stage3_p5(args.data_dir, args.out_dir, args.device, args.n_jobs)
    if args.stage in ("all", "stage3", "pitfall", "stage3_p6"):
        run_stage3_p6(args.data_dir, args.out_dir, args.device, args.n_jobs)
    print(f"\nAll requested stages ({args.stage}) complete in {(time.time() - t_start) / 60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
