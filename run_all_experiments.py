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
import numpy as np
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


def run_t7_p5_same_cohort(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    """Task T7 (B2): Single-cohort paired P5 redesign on non-deduplicated Diabetes-130.

    Compares patient-grouped CV (0% patient overlap) vs record-level CV (~37% overlap)
    on the EXACT same evaluation cohort (excluding all 20% dedup dev patients).
    """
    print("\n==================== TASK T7 (B2): Single-Cohort Paired P5 (Grouped vs Record Split) ====================", flush=True)
    key = "diabetes_130"
    overrides = td.load_best_params(key, out_dir)
    ds_dedup = fb.load_raw(key, data_dir, dedup_patients=True)
    ds_nodedup = fb.load_raw(key, data_dir, dedup_patients=False)
    ds_eval, _, _ = fb.filter_eval_by_dedup_patients(ds_nodedup, ds_dedup, dev_frac=0.20)
    print(f"  [T7] Single evaluation cohort: N={len(ds_eval.y):,}, unique_patients={ds_eval.notes['unique_patients']:,}, "
          f"pos={int(ds_eval.y.sum()):,} ({100.0*float(ds_eval.y.mean()):.3f}%)", flush=True)

    for tag, grp_flag in [("p5_same_grouped", True), ("p5_same_record", False)]:
        cfg = dataclasses.replace(
            _base_eval_cfg(device=device, large=True, n_repeats=1, seeds=EVAL_SEEDS_25),
            group_by_patient=grp_flag,
        )
        _save_manifest(out_dir, f"{tag}_{key}", dict(
            tag=tag, task="T7_B2", single_cohort=True, group_by_patient=grp_flag,
            cohort_n=int(len(ds_eval.y)), cohort_unique_patients=int(ds_eval.notes["unique_patients"]),
            cohort_pos_rate=float(ds_eval.y.mean()), cohort_ids_sha256=ds_eval.notes["source_indices_sha256"],
            dataset=key, alphas=[0.5], algorithms=FL_COMPACT_MODELS, run_parity=True,
            config=json.loads(cfg.to_json()), model_overrides=overrides,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag=tag, datasets=[key], cfg=cfg, alphas=[0.5], algorithms=FL_COMPACT_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=True, run_local_only=False,
            model_overrides=overrides, run_tabpfn=False, use_eval_partition=False,
            ds_override=ds_eval,
        )
        print(f"[{tag}:{key}] finished in {time.time() - t0:.1f}s", flush=True)


def run_t8_matched_loss(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    """Task T8 (B3): Matched-loss paired contrasts for mismatched confirmatory pairs.

    Runs matched `bce` and `wbce` arms on Heart (J=50, with parity + local-only) and
    `FedAvg-SGD` under `bce` on BRFSS (J=25); Stroke/Diabetes-130/BRFSS other pairs
    are already covered by `cal_bce` / `cal_wbce` on identical outer splits.
    """
    print("\n==================== TASK T8 (B3): Matched-Loss Paired Contrasts ====================", flush=True)
    # 1. Heart (4-site), J=50: matched bce & wbce across all 6 compact FL + parity + local-only
    ov_h = td.load_best_params("heart_4site", out_dir)
    for arm_mode in ("bce", "wbce"):
        tag = f"matched_{arm_mode}"
        ov_arm = _force_loss_overrides(ov_h, arm_mode)
        cfg = _base_eval_cfg(device=device, large=False, n_repeats=2, seeds=EVAL_SEEDS_50, loss=arm_mode)
        _save_manifest(out_dir, f"{tag}_heart_4site", dict(
            tag=tag, task="T8_B3", arm_mode=arm_mode, dataset="heart_4site",
            use_eval_partition=True, dev_frac=0.20, alphas=[None],
            algorithms=FL_COMPACT_MODELS, run_parity=True, run_local_only=True,
            config=json.loads(cfg.to_json()), model_overrides=ov_arm,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag=tag, datasets=["heart_4site"], cfg=cfg, alphas=[None], algorithms=FL_COMPACT_MODELS,
            data_dir=data_dir, out_dir=out_dir, run_central=False, save_preds=False,
            n_jobs=n_jobs, run_parity=True, run_local_only=True,
            model_overrides=ov_arm, run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[{tag}:heart_4site] finished in {time.time() - t0:.1f}s", flush=True)

    # 2. CDC BRFSS, J=25: FedAvg-SGD under bce (matches SCAFFOLD's bce in main & cal_bce)
    ov_b = td.load_best_params("cdc_diabetes", out_dir)
    ov_b_bce = _force_loss_overrides(ov_b, "bce")
    cfg_b = _base_eval_cfg(device=device, large=True, n_repeats=1, seeds=EVAL_SEEDS_25, loss="bce")
    _save_manifest(out_dir, "matched_bce_cdc_diabetes", dict(
        tag="matched_bce", task="T8_B3", arm_mode="bce", dataset="cdc_diabetes",
        use_eval_partition=True, dev_frac=0.20, alphas=[0.5],
        algorithms=["FedAvg-SGD"], run_parity=False, run_local_only=False,
        config=json.loads(cfg_b.to_json()), model_overrides=ov_b_bce,
    ))
    t0 = time.time()
    fb.run_experiment(
        tag="matched_bce", datasets=["cdc_diabetes"], cfg=cfg_b, alphas=[0.5],
        algorithms=["FedAvg-SGD"], data_dir=data_dir, out_dir=out_dir,
        run_central=False, save_preds=False, n_jobs=n_jobs,
        run_parity=False, run_local_only=False, model_overrides=ov_b_bce,
        run_tabpfn=False, use_eval_partition=True,
    )
    print(f"[matched_bce:cdc_diabetes (FedAvg-SGD)] finished in {time.time() - t0:.1f}s", flush=True)


def run_t12_boundary_extension(data_dir: str, out_dir: str, device: str = "cuda") -> None:
    """Task T12 (B9): One-step dev-only anchor grid extension (lr=0.1, wd=0.03) on Heart, Stroke, Diabetes-130."""
    import pandas as pd
    print("\n==================== TASK T12 (B9): Dev-Only 1-Step Anchor Grid Extension ====================", flush=True)
    csv_dir = os.path.join(out_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    audit_rows = []
    dev = fb.resolve_device(device)

    for key in ["heart_4site", "stroke", "diabetes_130"]:
        ds_full = fb.load_raw(key, data_dir)
        ds_dev, _, dev_idx, eval_idx = fb.split_dev_eval(ds_full, dev_frac=0.20)
        assert len(np.intersect1d(dev_idx, eval_idx)) == 0
        # Match original tune_dev device (cpu for small tables, cuda for large tables) + deterministic runtime
        eff_dev_str = device if key in LARGE_KEYS else "cpu"
        dev_k = fb.resolve_device(eff_dev_str)
        cfg = td.dataset_tuning_config(key, fb.Config(device=eff_dev_str))
        fb.configure_runtime(dev_k, cfg.deterministic)
        eff_alpha = None if key == "heart_4site" else 0.5
        contexts = td._build_dev_contexts(ds_dev, cfg, td.DEV_SEEDS, eff_alpha, dev_k)

        bp_json = json.loads(open(os.path.join(out_dir, "tuning", f"best_params_{key}.json"), encoding="utf-8").read())
        trials_orig = pd.read_csv(os.path.join(out_dir, "tuning", f"tuning_trials_{key}.csv"))

        for model_name in ("CentralizedMLP-Parity", "FedAvg"):
            orig_best = dict(bp_json["best_params"][model_name])
            sub_o = trials_orig[trials_orig["Model"] == model_name]
            agg_o = sub_o.groupby("TrialID", as_index=False).agg(MeanPR=("ValPR_AUC", "mean"), Div=("Diverged", "sum"))
            orig_pr = float(agg_o[agg_o["Div"] == 0]["MeanPR"].max())
            loss_best = orig_best["loss"]

            # Evaluate original best (sanity verify) + 1-step extensions (lr=0.1, wd=0.03, both)
            candidates = [
                ("orig_verify", dict(orig_best)),
                ("ext_lr0.1", dict(lr=0.1, weight_decay=orig_best["weight_decay"], loss=loss_best)),
                ("ext_wd0.03", dict(lr=orig_best["lr"], weight_decay=0.03, loss=loss_best)),
                ("ext_lr0.1_wd0.03", dict(lr=0.1, weight_decay=0.03, loss=loss_best)),
            ]
            for tag_c, cand in candidates:
                prs = []
                divs = 0
                for ctx in contexts:
                    res = td._eval_trial(model_name, cand, ctx, cfg)
                    if res["Diverged"] or not np.isfinite(res["ValPR_AUC"]):
                        divs += 1
                    else:
                        prs.append(float(res["ValPR_AUC"]))
                mean_pr = float(np.mean(prs)) if (divs == 0 and len(prs) == len(contexts)) else float("nan")
                audit_rows.append(dict(
                    Dataset=key, Model=model_name, Label=tag_c,
                    Candidate=json.dumps(cand, sort_keys=True),
                    OrigBestParams=json.dumps(orig_best, sort_keys=True),
                    OrigValPR=orig_pr, ExtValPR=mean_pr,
                    DeltaValPR=(mean_pr - orig_pr) if np.isfinite(mean_pr) else np.nan,
                    DivergedSeeds=divs,
                    Improved=(bool(tag_c != "orig_verify" and np.isfinite(mean_pr) and mean_pr > orig_pr)),
                ))
    df_ext = pd.DataFrame(audit_rows)
    df_ext.to_csv(os.path.join(csv_dir, "boundary_extension_audit.csv"), index=False)
    print(df_ext[["Dataset", "Model", "Label", "OrigValPR", "ExtValPR", "DeltaValPR", "DivergedSeeds", "Improved"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

def run_t11_focal_tuned(data_dir: str, out_dir: str, device: str, n_jobs: int) -> None:
    """Task T11 (N2): Tune focal_gamma/lr/wd on 20% dev partition and rerun J=25 on Stroke & Diabetes-130."""
    print("\n==================== TASK T11 (N2): Dev-Tuned Focal Loss Ablation ====================", flush=True)
    for key in ["stroke", "diabetes_130"]:
        is_large = key in LARGE_KEYS
        tune_dev_str = device if is_large else "cpu"
        bp_foc, _ = td.tune_focal_dataset(
            key, data_dir, out_dir,
            base_cfg=fb.Config(device=tune_dev_str),
            models=["CentralizedMLP-Parity", "FedAvg", "FedProx"],
            verbose=True,
        )
        print(f"  [T11:{key}] selected focal params: {bp_foc}", flush=True)
        # Merge focal neural params with main classical params so run_parity runs cleanly
        ov = dict(td.load_best_params(key, out_dir))
        for m, p_m in bp_foc.items():
            ov[m] = dict(p_m)
        cfg = _base_eval_cfg(device=device, large=is_large, n_repeats=1, seeds=EVAL_SEEDS_25, loss="focal")
        _save_manifest(out_dir, f"loss_focal_tuned_{key}", dict(
            tag="loss_focal_tuned", task="T11_N2", dataset=key,
            use_eval_partition=True, dev_frac=0.20, alphas=[0.5],
            algorithms=["FedAvg", "FedProx"], run_parity=True, run_local_only=False,
            focal_best_params=bp_foc, config=json.loads(cfg.to_json()), model_overrides=ov,
        ))
        t0 = time.time()
        fb.run_experiment(
            tag="loss_focal_tuned", datasets=[key], cfg=cfg, alphas=[0.5],
            algorithms=["FedAvg", "FedProx"], data_dir=data_dir, out_dir=out_dir,
            run_central=False, save_preds=False, n_jobs=n_jobs,
            run_parity=True, run_local_only=False, model_overrides=ov,
            run_tabpfn=False, use_eval_partition=True,
        )
        print(f"[loss_focal_tuned:{key}] finished in {time.time() - t0:.1f}s", flush=True)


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
