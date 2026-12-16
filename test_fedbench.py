"""Verification tests for fedbench (run: python -m pytest -q -rs test_fedbench.py)."""
import sys, os, inspect, dataclasses, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import pytest
import torch
import fedbench as fb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


@pytest.fixture(scope="session", autouse=True)
def _ensure_datasets_present():
    """Auto-download public datasets on a fresh clone if data/ is missing."""
    required = list(fb.DATA_FILES.values()) + list(fb.HEART_SITE_FILES.values())
    if all(os.path.exists(os.path.join(DATA, fn)) for fn in required):
        return
    try:
        fb.ensure_data(DATA, include_large=True)
    except Exception:
        fb.ensure_data(DATA, include_large=False)
FAST = dataclasses.replace(fb.Config(), rounds=3, local_epochs=1, central_max_epochs=3)


# ----------------------------------------------------------------- helpers
def _clients(seed=0, sizes=(40, 80, 120), d=6, loss="bce"):
    rng = np.random.default_rng(seed)
    cl = []
    for n in sizes:
        X = rng.normal(size=(n, d)).astype(np.float32)
        y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.float32)
        cl.append(fb.Client(torch.tensor(X), torch.tensor(y), torch.tensor(X[:12]), torch.tensor(y[:12]),
                            fb.make_loss(loss, y)))
    return cl


def _init(d=6, s=0):
    torch.manual_seed(s)
    return fb._flat(fb.MLP(d)).clone()


def _manual_round(alg, clients, w, cfg, run_seed, r=1, corr_fn=None):
    """Replicates one round of local training exactly as run_federated does (same RNG streams)."""
    gens = [torch.Generator().manual_seed(fb.stable_seed("batches", run_seed, k)) for k in range(len(clients))]
    W, taus = [], []
    for k, cl in enumerate(clients):
        m = fb.MLP(w.numel() and clients[0].Xtr.shape[1]); fb._set_flat(m, w)
        torch.manual_seed(fb.stable_seed("dropout", run_seed, r, k))
        if alg in fb.SGD_ALGORITHMS:
            tau = fb.local_train_sgd(m, cl, cfg, gens[k], correction=corr_fn(k) if corr_fn else None)
        else:
            tau = fb.local_train(m, cl, w, cfg, gens[k], mu=0.0)
        W.append(fb._flat(m)); taus.append(tau)
    return torch.stack(W), taus


# ----------------------------------------------------------------- 1. no test access during training
def test_training_functions_take_no_test_data():
    for fn in (fb.run_federated, fb.run_federated_xgboost, fb.local_train, fb.local_train_sgd, fb.train_central_mlp):
        params = [p.lower() for p in inspect.signature(fn).parameters]
        assert not any("test" in p or p in ("xte", "yte") for p in params), (fn.__name__, params)


def _run_heart_split(ds, split, cfg=FAST):
    seed, rep, fold, tr, te = split
    return fb.run_split(ds, tr, te, seed, rep, fold, cfg, [0.5],
                        ["FedAvg", "FedAvg-SGD", "SCAFFOLD", "AdaptiveFedProx"], run_central=True, save_preds=True), te


def test_test_fold_cannot_influence_training_or_thresholds():
    """Flip all test labels and corrupt all test features: everything learned/selected must be identical."""
    ds = fb.load_raw("heart", DATA)
    split = next(fb.iter_splits(ds, FAST))
    out1, te = _run_heart_split(ds, split)
    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 3.0 + 7.0
    out2, _ = _run_heart_split(ds2, split)
    r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
    assert (r1.Threshold == r2.Threshold).all(), "thresholds depend on test data"
    pd.testing.assert_frame_equal(out1["history"], out2["history"])
    pd.testing.assert_frame_equal(out1["afp"], out2["afp"])
    pd.testing.assert_frame_equal(out1["partitions"], out2["partitions"])
    assert not np.allclose(r1.MCC.values, r2.MCC.values), "sanity: test metrics must change"


# ----------------------------------------------------------------- 2. preprocessing fitted on training subsets only
def test_preprocessing_fit_rows_exclude_validation_and_test(monkeypatch):
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    fits = []
    real = fb.fit_preprocessor
    monkeypatch.setattr(fb, "fit_preprocessor", lambda d, rows: (fits.append(np.array(rows)), real(d, rows))[1])
    fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"], run_central=True)
    assert len(fits) == 2
    y = ds.y.values.astype(int); ytr = y[tr]
    split_seed = fb.stable_seed("stroke", seed, rep, fold)
    from sklearn.model_selection import train_test_split
    _, pos_va = train_test_split(np.arange(len(tr)), test_size=FAST.inner_val_frac,
                                 random_state=split_seed % (2**31 - 1), stratify=ytr)
    central_val = tr[pos_va]
    parts, _ = fb.dirichlet_label_partition(ytr, 5, 0.5, fb.stable_seed(split_seed, 0.5), 5, 5, 20)
    client_val = np.concatenate([tr[fb.stratified_client_split(p, ytr, 0.2, fb.stable_seed(split_seed, 0.5, k))[1]]
                                 for k, p in enumerate(parts)])
    c_fit, f_fit = fits
    assert len(np.intersect1d(c_fit, te)) == 0 and len(np.intersect1d(f_fit, te)) == 0
    assert len(np.intersect1d(c_fit, central_val)) == 0
    assert len(np.intersect1d(f_fit, client_val)) == 0
    assert len(c_fit) + len(central_val) == len(tr) and len(f_fit) + len(client_val) == len(tr)


def test_fitted_statistics_equal_training_rows_statistics():
    ds = fb.load_raw("pima", DATA)
    rows = np.arange(0, 500)
    pre = fb.fit_preprocessor(ds, rows)
    imp = pre.named_transformers_["num"].named_steps["imp"]; sc = pre.named_transformers_["num"].named_steps["sc"]
    Xr = ds.X.iloc[rows]
    assert np.allclose(imp.statistics_, Xr.median().values)
    assert np.allclose(sc.mean_, Xr.fillna(Xr.median()).mean().values)


def test_encoding_dimension_fixed_by_data_dictionary():
    for key, d in [("kidney", 24), ("stroke", 17), ("heart", 20), ("heart_4site", 20), ("pima", 8), ("breast_cancer", 30)]:
        ds = fb.load_raw(key, DATA)
        assert fb.encoded_dim(ds) == d
        small = fb.fit_preprocessor(ds, np.arange(0, 60))
        assert small.transform(ds.X.iloc[:5]).shape[1] == d


# ----------------------------------------------------------------- 3. thresholds from validation only
def test_threshold_selection_toy():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.3, 0.35, 0.9])
    t = fb.select_threshold(y, p, np.round(np.arange(0.01, 1, 0.01), 2))
    assert 0.3 < t <= 0.35


# ----------------------------------------------------------------- 4. algorithms
def test_prox_term_is_squared_l2():
    m = fb.MLP(4); g = fb._flat(m).clone()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3)
    params = list(m.parameters()); sizes = [p.numel() for p in params]
    gch = [c.view_as(p) for c, p in zip(torch.split(g, sizes), params)]
    mu = 0.7
    prox = 0.5 * mu * sum(((p - q) ** 2).sum() for p, q in zip(params, gch)); prox.backward()
    grad = torch.cat([p.grad.reshape(-1) for p in params])
    assert torch.allclose(grad, mu * (fb._flat(m) - g), atol=1e-6)


def test_adaptive_fedprox_update_timing():
    """mu used in round r+1 = mu0 (1 + lambda * clip(D_r / Dbar_r)); round 1 uses mu0; D measured after training."""
    cfg = dataclasses.replace(FAST, rounds=4)
    cl = _clients(); w0 = _init()
    _, _, extra = fb.run_federated("AdaptiveFedProx", cl, 6, w0, cfg, 1)
    log = pd.DataFrame(extra["afp_log"]); K = len(cl)
    sizes = np.array([c.Xtr.shape[0] for c in cl], float); p = sizes / sizes.sum()
    assert np.allclose(log.loc[0, [f"mu_used_{k}" for k in range(K)]].values.astype(float), cfg.afp_mu0)
    for r in range(len(log) - 1):
        D = log.loc[r, [f"D_{k}" for k in range(K)]].values.astype(float)
        assert (D > 0).all()
        expect = cfg.afp_mu0 * (1 + cfg.afp_lambda * np.clip(D / (p * D).sum(), 0, cfg.afp_clip))
        got = log.loc[r + 1, [f"mu_used_{k}" for k in range(K)]].values.astype(float)
        assert np.allclose(got, expect)
    assert log[[f"mu_used_{k}" for k in range(K)]].values[1:].std() > 0


def test_fednova_normalization_matches_formula():
    cfg = dataclasses.replace(FAST, rounds=1)
    cl = _clients(sizes=(32, 160, 320)); w0 = _init(); rs = 5
    m_nova, _, _ = fb.run_federated("FedNova", cl, 6, w0, cfg, rs)
    W, taus = _manual_round("FedNova", cl, w0, cfg, rs)
    sizes = torch.tensor([c.Xtr.shape[0] for c in cl], dtype=torch.float32); p = sizes / sizes.sum()
    tau = torch.tensor(taus, dtype=torch.float32)
    expect = w0 - (p * tau).sum() * (p[:, None] * (w0 - W) / tau[:, None]).sum(0)
    assert torch.allclose(fb._flat(m_nova), expect, atol=1e-6)
    assert len(set(taus)) > 1
    m_avg, _, _ = fb.run_federated("FedAvg", cl, 6, w0, cfg, rs)
    assert not torch.allclose(fb._flat(m_avg), fb._flat(m_nova)), "FedNova must not reduce to FedAvg"


def test_scaffold_canonical_round_one_and_control_variates():
    cfg = dataclasses.replace(FAST, rounds=1)
    cl = _clients(); w0 = _init(); rs = 9
    m_s, _, ex = fb.run_federated("SCAFFOLD", cl, 6, w0, cfg, rs)
    m_a, _, _ = fb.run_federated("FedAvg-SGD", cl, 6, w0, cfg, rs)
    assert torch.equal(fb._flat(m_s), fb._flat(m_a))
    W, taus = _manual_round("SCAFFOLD", cl, w0, cfg, rs)
    assert torch.allclose(fb._flat(m_s), w0 + (W - w0).mean(0), atol=1e-7)
    ck = [(w0 - W[k]) / (taus[k] * cfg.sgd_lr) for k in range(len(cl))]
    c = torch.stack(ck).mean(0)
    assert abs(ex["scaffold_log"][0]["c_norm"] - float(torch.linalg.vector_norm(c))) < 1e-5


def test_scaffold_round_two_uses_correction_exactly():
    cfg = dataclasses.replace(FAST, rounds=2, select_best_round=False)
    cl = _clients(); w0 = _init(); rs = 11
    m_s, _, _ = fb.run_federated("SCAFFOLD", cl, 6, w0, cfg, rs)
    c1 = dataclasses.replace(cfg, rounds=1)
    W1, t1 = _manual_round("SCAFFOLD", cl, w0, c1, rs, r=1)
    w1 = w0 + (W1 - w0).mean(0)
    ck = [(w0 - W1[k]) / (t1[k] * cfg.sgd_lr) for k in range(len(cl))]
    c = torch.stack(ck).mean(0)
    gens = [torch.Generator().manual_seed(fb.stable_seed("batches", rs, k)) for k in range(len(cl))]
    W2 = []
    for k, client in enumerate(cl):
        m = fb.MLP(6); fb._set_flat(m, w0); torch.manual_seed(fb.stable_seed("dropout", rs, 1, k))
        fb.local_train_sgd(m, client, cfg, gens[k], correction=torch.zeros_like(w0))
    for k, client in enumerate(cl):
        m = fb.MLP(6); fb._set_flat(m, w1); torch.manual_seed(fb.stable_seed("dropout", rs, 2, k))
        fb.local_train_sgd(m, client, cfg, gens[k], correction=c - ck[k]); W2.append(fb._flat(m))
    w2 = w1 + (torch.stack(W2) - w1).mean(0)
    assert torch.allclose(fb._flat(m_s), w2, atol=1e-6)
    m_a, _, _ = fb.run_federated("FedAvg-SGD", cl, 6, w0, cfg, rs)
    assert not torch.allclose(fb._flat(m_s), fb._flat(m_a))


def test_communication_accounting():
    cfg = dataclasses.replace(FAST, rounds=2)
    cl = _clients(); w0 = _init(); P = w0.numel()
    for alg, factor in [("FedAvg", 1), ("FedAvg-SGD", 1), ("SCAFFOLD", 2), ("FedNova", 1)]:
        _, _, ex = fb.run_federated(alg, cl, 6, w0, cfg, 1)
        assert abs(ex["comm_MB"] - cfg.rounds * len(cl) * 2 * 4 * P * factor / 1e6) < 1e-9


def test_identical_conditions_across_algorithms():
    cfg = dataclasses.replace(FAST, rounds=2)
    cl = _clients(); w0 = _init()
    m1, _, _ = fb.run_federated("FedAvg", cl, 6, w0, cfg, 7)
    m2, _, _ = fb.run_federated("FedProx(0.0)", cl, 6, w0, cfg, 7)
    assert torch.equal(fb._flat(m1), fb._flat(m2))


def test_partition_is_label_skewed_and_valid():
    y = np.r_[np.ones(200), np.zeros(800)].astype(int)
    parts, _ = fb.dirichlet_label_partition(y, 5, 0.1, 3)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(np.unique(allidx)) == len(y)
    assert max(y[p].mean() for p in parts) - min(y[p].mean() for p in parts) > 0.2
    assert all((y[p] == 1).sum() >= 5 and (y[p] == 0).sum() >= 5 for p in parts)


def test_metrics_formulas():
    y = np.array([0, 0, 0, 1, 1]); p = np.array([0.1, 0.6, 0.2, 0.7, 0.4])
    m = fb.metrics_from_probs(y, p, 0.5)
    assert abs(m["BalancedAccuracy"] - 0.5 * (m["Recall"] + m["Specificity"])) < 1e-12
    from sklearn.metrics import matthews_corrcoef
    assert abs(m["MCC"] - matthews_corrcoef(y, (p >= 0.5).astype(int))) < 1e-12


def test_cv_splits_disjoint_and_complete():
    ds = fb.load_raw("heart", DATA)
    n = 0
    for seed, rep, fold, tr, te in fb.iter_splits(ds, dataclasses.replace(fb.Config(), seeds=(42,))):
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(ds.y); n += 1
    assert n == 10


# ----------------------------------------------------------------- 5. Task D2: GPU path & determinism
def test_device_flag_validation():
    assert fb.resolve_device("cpu").type == "cpu"
    assert fb.resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
    with pytest.raises(ValueError):
        fb.resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            fb.resolve_device("cuda")


def test_cpu_determinism_identical_runs():
    cfg = dataclasses.replace(FAST, rounds=3, device="cpu", deterministic=True)
    cl = _clients(loss="wbce"); w0 = _init()
    for alg in ["FedAvg", "FedProx(0.01)", "FedAdam", "FedYogi", "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx"]:
        m1, h1, _ = fb.run_federated(alg, cl, 6, w0, cfg, 13)
        m2, h2, _ = fb.run_federated(alg, cl, 6, w0, cfg, 13)
        assert torch.equal(fb._flat(m1), fb._flat(m2)), f"CPU non-determinism in {alg}"
        assert h1 == h2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_determinism_identical_runs():
    """Two independent CUDA runs must yield bitwise-identical weights, histories, and split outputs."""
    cfg = dataclasses.replace(FAST, rounds=3, device="cuda", deterministic=True)
    cl = _clients(loss="wbce"); w0 = _init()
    for alg in ["FedAvg", "FedProx(0.01)", "FedAdam", "FedYogi", "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx"]:
        m1, h1, ex1 = fb.run_federated(alg, cl, 6, w0, cfg, 17)
        m2, h2, ex2 = fb.run_federated(alg, cl, 6, w0, cfg, 17)
        assert ex1["device"].startswith("cuda")
        assert fb._flat(m1).dtype == torch.float32
        assert torch.equal(fb._flat(m1), fb._flat(m2)), f"CUDA non-determinism in {alg}"
        assert h1 == h2

    ds = fb.load_raw("heart", DATA)
    split = next(fb.iter_splits(ds, cfg))
    out1, _ = _run_heart_split(ds, split, cfg=cfg)
    out2, _ = _run_heart_split(ds, split, cfg=cfg)
    pd.testing.assert_frame_equal(
        out1["results"].drop(columns=["Runtime_s"]),
        out2["results"].drop(columns=["Runtime_s"]),
    )
    pd.testing.assert_frame_equal(out1["history"], out2["history"])
    pd.testing.assert_frame_equal(out1["preds"], out2["preds"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_matches_cpu_numerically_in_fp32(monkeypatch):
    """CUDA fp32 execution must closely track CPU execution without mutating CPU clients."""
    cfg_cpu = dataclasses.replace(FAST, rounds=3, device="cpu", deterministic=True)
    cfg_gpu = dataclasses.replace(FAST, rounds=3, device="cuda", deterministic=True)
    cl = _clients(loss="wbce"); w0 = _init()
    cl_gpu = [c.to(torch.device("cuda")) for c in cl]
    assert all(c.is_on(torch.device("cpu")) for c in cl), "Client.to(cuda) mutated source CPU client"
    assert all(c.Xtr.is_cuda and c.Xtr.dtype == torch.float32 for c in cl_gpu)
    # Bypass Dropout so CPU (MT19937) vs CUDA (Philox) dropout PRNGs do not confound fp32 parity
    monkeypatch.setattr(fb.nn, "Dropout", lambda p=0.2: torch.nn.Identity())
    for alg in ["FedAvg", "FedProx(0.01)", "FedAvg-SGD", "SCAFFOLD", "FedNova", "AdaptiveFedProx"]:
        mc, hc, _ = fb.run_federated(alg, cl, 6, w0, cfg_cpu, 21)
        mg, hg, _ = fb.run_federated(alg, cl_gpu, 6, w0, cfg_gpu, 21)
        assert torch.allclose(fb._flat(mc), fb._flat(mg).cpu(), atol=1e-4, rtol=1e-4), alg
        assert abs(hc[-1]["ValLoss"] - hg[-1]["ValLoss"]) < 1e-4, alg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_paired_conditions_and_test_invariance():
    """Paired batch order/dropout masks and test-fold invariance must hold on CUDA."""
    cfg = dataclasses.replace(FAST, rounds=2, device="cuda", deterministic=True)
    cl = _clients(); w0 = _init()
    m1, _, _ = fb.run_federated("FedAvg", cl, 6, w0, cfg, 7)
    m2, _, _ = fb.run_federated("FedProx(0.0)", cl, 6, w0, cfg, 7)
    assert torch.equal(fb._flat(m1), fb._flat(m2))

    ds = fb.load_raw("heart", DATA)
    split = next(fb.iter_splits(ds, cfg))
    out1, te = _run_heart_split(ds, split, cfg=cfg)
    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 3.0 + 7.0
    out2, _ = _run_heart_split(ds2, split, cfg=cfg)
    assert (out1["results"].set_index("Model").Threshold == out2["results"].set_index("Model").Threshold).all()
    pd.testing.assert_frame_equal(out1["history"], out2["history"])


# ----------------------------------------------------------------- 5b. Task E1 (B5 parity + B3 local-only)
def test_parity_central_record_sets_equal_union_of_client_sets(monkeypatch):
    """Centralized parity baseline must train/validate on the exact union of client train/val IDs."""
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    captured = {}
    real_central = fb.train_central_mlp
    real_fed = fb.run_federated

    def spy_central(Xtr, ytr, Xva, yva, *args, **kwargs):
        captured["c_Xtr"] = Xtr.detach().cpu().numpy().copy()
        captured["c_ytr"] = ytr.detach().cpu().numpy().copy()
        captured["c_Xva"] = Xva.detach().cpu().numpy().copy()
        captured["c_yva"] = yva.detach().cpu().numpy().copy()
        return real_central(Xtr, ytr, Xva, yva, *args, **kwargs)

    def spy_fed(alg, clients, *args, **kwargs):
        captured["f_Xtr"] = np.concatenate([c.Xtr.detach().cpu().numpy() for c in clients], axis=0)
        captured["f_ytr"] = np.concatenate([c.ytr.detach().cpu().numpy() for c in clients], axis=0)
        captured["f_Xva"] = np.concatenate([c.Xva.detach().cpu().numpy() for c in clients], axis=0)
        captured["f_yva"] = np.concatenate([c.yva.detach().cpu().numpy() for c in clients], axis=0)
        return real_fed(alg, clients, *args, **kwargs)

    monkeypatch.setattr(fb, "train_central_mlp", spy_central)
    monkeypatch.setattr(fb, "run_federated", spy_fed)

    out = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                       run_central=False, run_parity=True, run_local_only=False)

    # 1. Recorded ID digests and counts match identically between FL and Central-Parity
    prep = out["preprocessing"].set_index("Design")
    assert prep.loc["federated", "fit_rows"] == prep.loc["central_parity", "fit_rows"]
    assert prep.loc["federated", "val_rows"] == prep.loc["central_parity", "val_rows"]
    assert prep.loc["federated", "train_ids_sha256"] == prep.loc["central_parity", "train_ids_sha256"]
    assert prep.loc["federated", "val_ids_sha256"] == prep.loc["central_parity", "val_ids_sha256"]

    # 2. Exact row-set equality of preprocessed tensors (permutation-independent sort)
    def _sort_rows(X, y):
        mat = np.column_stack([X, y])
        order = np.lexsort(mat.T[::-1])
        return mat[order]

    assert np.array_equal(_sort_rows(captured["c_Xtr"], captured["c_ytr"]),
                          _sort_rows(captured["f_Xtr"], captured["f_ytr"]))
    assert np.array_equal(_sort_rows(captured["c_Xva"], captured["c_yva"]),
                          _sort_rows(captured["f_Xva"], captured["f_yva"]))

    # 3. Expected parity models exist in results
    models = set(out["results"]["Model"])
    assert {"CentralizedMLP-Parity", "LogisticRegression-Parity", "RandomForest-Parity", "XGBoost-Parity"}.issubset(models)


def test_local_only_isolation_and_aggregation(monkeypatch):
    """Each local-only client must fit its own preprocessor on its own training rows only."""
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    fits = []
    real_fit = fb.fit_preprocessor
    monkeypatch.setattr(fb, "fit_preprocessor", lambda d, rows: (fits.append(np.sort(np.array(rows))), real_fit(d, rows))[1])

    out = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                       run_central=False, run_parity=False, run_local_only=True)

    # 1 federated fit + K client-private fits
    assert len(fits) == 1 + FAST.num_clients
    fed_fit, client_fits = fits[0], fits[1:]
    # Client training sets are pairwise disjoint, excluded from test, and their union equals fed_fit
    for k, cf in enumerate(client_fits):
        assert len(np.intersect1d(cf, te)) == 0
        for j in range(k + 1, len(client_fits)):
            assert len(np.intersect1d(cf, client_fits[j])) == 0
    assert np.array_equal(np.sort(np.concatenate(client_fits)), fed_fit)

    # Per-client table completeness & exact confusion totals
    lo = out["local_only"]
    assert len(lo) == FAST.num_clients
    assert ((lo["TP"] + lo["FP"] + lo["TN"] + lo["FN"]) == len(te)).all()
    assert (lo["Comm_MB"] == 0.0).all()

    # Macro-mean and size-weighted aggregates in results match per-client table exactly
    res = out["results"].set_index("Model")
    w = lo["n_train"].values.astype(float); w = w / w.sum()
    for met in ["MCC", "PR_AUC", "ROC_AUC", "BalancedAccuracy"]:
        assert abs(res.loc["LocalOnly-Mean", met] - lo[met].mean()) < 1e-12
        assert abs(res.loc["LocalOnly-Weighted", met] - np.dot(w, lo[met].values)) < 1e-12
    assert res.loc["LocalOnly-Mean", "Comm_MB"] == 0.0
    assert res.loc["LocalOnly-Weighted", "Comm_MB"] == 0.0


def test_parity_and_local_only_test_fold_invariance():
    """Corrupting test features and flipping test labels must not alter parity or local-only thresholds."""
    cfg = dataclasses.replace(FAST, device="cuda" if torch.cuda.is_available() else "cpu")
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=True)
    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 3.0 + 7.0
    out2 = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=True)

    r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
    assert np.allclose(r1["Threshold"].values, r2["Threshold"].values)
    assert np.allclose(out1["local_only"]["Threshold"].values, out2["local_only"]["Threshold"].values)
    assert not np.allclose(r1["MCC"].values, r2["MCC"].values)


def test_preprocessor_preserves_width_with_all_nan_column():
    """A client with an all-missing column must still transform to exact encoded_dim(ds)."""
    ds = fb.load_raw("kidney", DATA)
    ds_nan = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds_nan.X.iloc[:50, ds_nan.X.columns.get_loc("age")] = np.nan
    pre = fb.fit_preprocessor(ds_nan, np.arange(50))
    Xt = pre.transform(ds_nan.X.iloc[50:60])
    assert Xt.shape == (10, fb.encoded_dim(ds_nan))
    assert np.all(np.isfinite(Xt))


# ----------------------------------------------------------------- 5c. Task E2 (B4 round selection + B6 unified threshold)
def test_validation_round_selection_picks_best_checkpoint(monkeypatch):
    """When an intermediate round has higher validation PR-AUC than the final round, select_best_round restores it."""
    cfg_sel = dataclasses.replace(FAST, rounds=4, select_best_round=True, round_selection_metric="pr_auc")
    cfg_fin = dataclasses.replace(FAST, rounds=4, select_best_round=False, round_selection_metric="pr_auc")
    cl = _clients(loss="wbce"); w0 = _init()

    # Controlled PR-AUC trajectory: peaks at round 2, degrades in rounds 3 and 4
    seq = iter([0.70, 0.92, 0.81, 0.65, 0.70, 0.92, 0.81, 0.65, 0.70, 0.92])
    monkeypatch.setattr(fb, "average_precision_score", lambda y, p: next(seq))

    m_sel, h_sel, ex_sel = fb.run_federated("FedAvg", cl, 6, w0, cfg_sel, 31)
    m_fin, h_fin, ex_fin = fb.run_federated("FedAvg", cl, 6, w0, cfg_fin, 31)

    assert ex_sel["selected_round"] == 2
    assert abs(ex_sel["selected_val_score"] - 0.92) < 1e-12
    assert ex_fin["selected_round"] == 4
    assert all("ValPR_AUC" in row for row in h_sel)
    assert not torch.equal(fb._flat(m_sel), fb._flat(m_fin))

    # Re-running exactly 2 rounds without selection must yield bitwise-identical weights to the round-2 checkpoint
    cfg_r2 = dataclasses.replace(FAST, rounds=2, select_best_round=False)
    m_r2, _, _ = fb.run_federated("FedAvg", cl, 6, w0, cfg_r2, 31)
    assert torch.equal(fb._flat(m_sel), fb._flat(m_r2))


def test_validation_checkpoint_invariance_under_corrupted_test_fold():
    """SelectedRound, validation PR-AUC curves, and unified thresholds must be invariant to test corruption."""
    cfg = dataclasses.replace(FAST, rounds=4, select_best_round=True, round_selection_metric="pr_auc",
                              threshold_objective="mcc",
                              device="cuda" if torch.cuda.is_available() else "cpu")
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg", "FedProx(0.01)"],
                        run_central=False, run_parity=True, run_local_only=False)

    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.5 - 4.0
    out2 = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg", "FedProx(0.01)"],
                        run_central=False, run_parity=True, run_local_only=False)

    r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
    assert (r1["Threshold"] == r2["Threshold"]).all()
    fl_models = ["FedAvg", "FedProx(0.01)"]
    assert (r1.loc[fl_models, "SelectedRound"] == r2.loc[fl_models, "SelectedRound"]).all()
    assert ((r1.loc[fl_models, "SelectedRound"] >= 1) & (r1.loc[fl_models, "SelectedRound"] <= cfg.rounds)).all()
    pd.testing.assert_frame_equal(out1["history"], out2["history"])
    assert "ValPR_AUC" in out1["history"].columns


def test_unified_threshold_rule_mcc_and_fixed_sensitivity():
    """Single MCC rule maximizes exact MCC (even on imbalanced/negative cases); fixed_sensitivity honors recall floor."""
    # Imbalanced toy validation set: default 0.5 misses positives, optimal MCC lies near 0.20
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    p = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.25, 0.22, 0.40])
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    t_mcc = fb.select_threshold(y, p, grid, objective="mcc")
    best_manual = max(fb.metrics_from_probs(y, p, float(t))["MCC"] for t in grid)
    assert abs(fb.metrics_from_probs(y, p, t_mcc)["MCC"] - best_manual) < 1e-12
    assert t_mcc <= 0.22

    # Fixed sensitivity >= 0.80 (here requires both positives -> recall 1.0, highest specificity at t=0.22)
    t_fs = fb.select_threshold(y, p, grid, objective="fixed_sensitivity", min_recall=0.80)
    m_fs = fb.metrics_from_probs(y, p, t_fs)
    assert m_fs["Recall"] >= 0.80
    assert abs(t_fs - 0.22) < 1e-12

    # Confirm no dataset-specific override remains in THRESHOLD_OBJECTIVE
    assert fb.THRESHOLD_OBJECTIVE == {}
    assert fb.Config().threshold_objective == "mcc"


def test_central_mlp_restores_best_val_pr_auc_checkpoint(monkeypatch):
    """Centralized MLP early stopping selects the best validation PR-AUC epoch, not the degraded final epoch."""
    cfg = dataclasses.replace(FAST, central_max_epochs=5, central_patience=5, round_selection_metric="pr_auc")
    cl = _clients(loss="wbce")
    c0 = cl[0]
    w0 = _init()
    # Peak at epoch 2, degrade at epochs 3..5
    seq = iter([0.60, 0.95, 0.80, 0.70, 0.65])
    monkeypatch.setattr(fb, "average_precision_score", lambda y, p: next(seq))
    m_best, ep = fb.train_central_mlp(c0.Xtr, c0.ytr, c0.Xva, c0.yva, 6, w0, cfg, 99)
    assert ep == 5

    # Compare against stopping after exactly 2 epochs with no early degradation
    cfg2 = dataclasses.replace(FAST, central_max_epochs=2, central_patience=5, round_selection_metric="pr_auc")
    seq2 = iter([0.60, 0.95])
    monkeypatch.setattr(fb, "average_precision_score", lambda y, p: next(seq2))
    m_ep2, _ = fb.train_central_mlp(c0.Xtr, c0.ytr, c0.Xva, c0.yva, 6, w0, cfg2, 99)
    assert torch.equal(fb._flat(m_best), fb._flat(m_ep2))


# ----------------------------------------------------------------- 5d. Task E5 (B7 Heart OHE fix + 4-site natural federation)
def test_heart_nominal_variables_one_hot_encoded():
    """cp, restecg, and thal must be one-hot encoded as orthogonal nominal indicators (not ordinal numbers)."""
    ds = fb.load_raw("heart", DATA)
    assert ds.categorical == ["cp", "restecg", "thal"]
    assert len(ds.numeric) == 10
    assert fb.encoded_dim(ds) == 20
    pre = fb.fit_preprocessor(ds, np.arange(len(ds.y)))
    oh = pre.named_transformers_["cat"].named_steps["oh"]
    assert [list(c) for c in oh.categories_] == [["1", "2", "3", "4"], ["0", "1", "2"], ["3", "6", "7"]]
    Xt = pre.transform(ds.X)
    assert Xt.shape == (303, 20)
    # Last 3 columns correspond to thal in {3, 6, 7}: each row must have a single active indicator
    thal_block = Xt[:, -3:]
    assert np.all((thal_block == 0.0) | (thal_block == 1.0))
    assert np.allclose(thal_block.sum(axis=1), 1.0)


def test_preprocessor_preserves_width_with_all_nan_categorical_column():
    """An all-NaN categorical column in training must impute '__MISSING__' and encode to all-zeros (no collision with '0')."""
    ds = fb.load_raw("heart", DATA)
    ds_nan = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds_nan.X.iloc[:60, ds_nan.X.columns.get_loc("restecg")] = np.nan
    ds_nan.X.iloc[:60, ds_nan.X.columns.get_loc("thal")] = np.nan
    pre = fb.fit_preprocessor(ds_nan, np.arange(60))
    Xt = pre.transform(ds_nan.X.iloc[:10])
    assert Xt.shape == (10, 20)
    assert np.all(np.isfinite(Xt))
    # restecg (cols 14:17) and thal (cols 17:20) were all-NaN -> must be all-zero, not category '0'
    assert np.all(Xt[:, 14:17] == 0.0)
    assert np.all(Xt[:, 17:20] == 0.0)


def test_heart_4site_loading_and_natural_partition():
    """All 4 UCI Heart sites load cleanly, stratify by (site, y), and map 1-to-1 to natural FL clients."""
    ds = fb.load_raw("heart_4site", DATA)
    assert len(ds.y) == 920
    assert ds.sites is not None
    assert set(ds.sites.unique()) == {"cleveland", "hungarian", "switzerland", "va"}
    assert fb.encoded_dim(ds) == 20
    # Physiologically impossible zeros in chol / trestbps recoded to NaN
    assert not (ds.X["chol"] == 0).any()
    assert not (ds.X["trestbps"] == 0).any()

    cfg = dataclasses.replace(FAST, rounds=2, local_epochs=1, central_max_epochs=3)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 920
    # Every site present in both train and test folds
    assert set(ds.sites.iloc[tr].unique()) == {"cleveland", "hungarian", "switzerland", "va"}
    assert set(ds.sites.iloc[te].unique()) == {"cleveland", "hungarian", "switzerland", "va"}

    out = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [None], ["FedAvg", "FedProx(0.01)"],
                       run_central=False, run_parity=True, run_local_only=True)
    parts = out["partitions"]
    assert len(parts) == 4
    assert (parts["Partition"] == "natural").all()
    assert set(parts["Site"]) == {"cleveland", "hungarian", "switzerland", "va"}
    # Client sizes equal exact per-site counts inside tr_idx
    expected_counts = ds.sites.iloc[tr].value_counts().to_dict()
    for _, row in parts.iterrows():
        assert int(row["n"]) == int(expected_counts[row["Site"]])
    # Parity and local-only (4 clients) ran cleanly
    prep = out["preprocessing"].set_index("Design")
    assert prep.loc["federated", "train_ids_sha256"] == prep.loc["central_parity", "train_ids_sha256"]
    assert prep.loc["federated", "val_ids_sha256"] == prep.loc["central_parity", "val_ids_sha256"]
    assert len(out["local_only"]) == 4
    assert set(out["local_only"]["Site"]) == {"cleveland", "hungarian", "switzerland", "va"}


def test_heart_4site_test_fold_invariance():
    """Corrupting test fold on natural 4-site Heart must leave thresholds, SelectedRound, and history unchanged."""
    cfg = dataclasses.replace(FAST, rounds=3, select_best_round=True,
                              device="cuda" if torch.cuda.is_available() else "cpu")
    ds = fb.load_raw("heart_4site", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [None], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=True)

    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes, sites=ds.sites.copy())
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.0 + 5.0
    out2 = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [None], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=True)

    r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
    assert np.allclose(r1["Threshold"].values, r2["Threshold"].values)
    assert r1.loc["FedAvg", "SelectedRound"] == r2.loc["FedAvg", "SelectedRound"]
    pd.testing.assert_frame_equal(out1["history"], out2["history"])


# ----------------------------------------------------------------- 5e. Task E6 (B1/B7 large datasets: diabetes_130 & cdc_diabetes)
def test_diabetes_130_loading_patient_dedup_and_fixed_vocab():
    """UCI Diabetes 130-US loads >50k unique patients, excludes hospice/expired, preserves 'None', and has fixed d=74."""
    p = os.path.join(DATA, fb.DATA_FILES["diabetes_130"])
    if not os.path.exists(p):
        pytest.skip("diabetic_data.csv not present")
    ds = fb.load_raw("diabetes_130", DATA)
    assert len(ds.y) > 50000
    assert ds.notes["excluded_expired_hospice"] > 0
    assert ds.notes["dropped_repeat_patient_encounters"] > 25000
    assert 0.05 < float(ds.y.mean()) < 0.15
    assert fb.encoded_dim(ds) == 74
    # Literal 'None' must be preserved as a valid category (not turned into NaN)
    assert (ds.X["A1Cresult"] == "None").sum() > 40000
    assert (ds.X["max_glu_serum"] == "None").sum() > 50000
    # Fixed data-dictionary width even on a tiny subset
    pre = fb.fit_preprocessor(ds, np.arange(100))
    Xt = pre.transform(ds.X.iloc[100:120])
    assert Xt.shape == (20, 74)
    assert np.all(np.isfinite(Xt))


def test_cdc_diabetes_loading_and_fixed_schema():
    """CDC BRFSS Diabetes loads ~253,680 rows, 21 numeric features (ID dropped), ~14% positive, zero NaNs."""
    p = os.path.join(DATA, fb.DATA_FILES["cdc_diabetes"])
    if not os.path.exists(p):
        pytest.skip("cdc_diabetes_health_indicators.csv not present")
    ds = fb.load_raw("cdc_diabetes", DATA)
    assert len(ds.y) == 253680
    assert ds.numeric == fb.CDC_DIABETES_FEATURES
    assert ds.categorical == []
    assert fb.encoded_dim(ds) == 21
    assert ds.notes["missing"] == 0
    assert 0.12 < float(ds.y.mean()) < 0.16
    pre = fb.fit_preprocessor(ds, np.arange(500))
    Xt = pre.transform(ds.X.iloc[500:520])
    assert Xt.shape == (20, 21)
    assert np.all(np.isfinite(Xt))


def test_large_datasets_gpu_smoke_and_test_fold_invariance():
    """Both large datasets run cleanly with parity/FL on GPU (or CPU) and maintain strict test-fold invariance."""
    cfg = dataclasses.replace(
        FAST, rounds=2, local_epochs=1, central_max_epochs=2, batch_size=512,
        min_client_size=200, select_best_round=True, threshold_objective="mcc",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    for key in ("diabetes_130", "cdc_diabetes"):
        if not os.path.exists(os.path.join(DATA, fb.DATA_FILES[key])):
            pytest.skip(f"{key} file not present")
        ds_full = fb.load_raw(key, DATA)
        # Deterministic 5,000-row stratified slice for fast unit testing of the full large-dataset schema
        from sklearn.model_selection import train_test_split
        idx_sub, _ = train_test_split(np.arange(len(ds_full.y)), train_size=5000,
                                      random_state=42, stratify=ds_full.y.values)
        idx_sub = np.sort(idx_sub)
        ds = fb.RawDataset(ds_full.key, ds_full.X.iloc[idx_sub].reset_index(drop=True),
                           ds_full.y.iloc[idx_sub].reset_index(drop=True),
                           ds_full.numeric, ds_full.categorical, ds_full.notes)
        seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
        out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                            run_central=False, run_parity=True, run_local_only=False)

        ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
        ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
        for c in ds2.numeric:
            ds2.X[c] = ds2.X[c].astype(float)
        ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.0 + 3.0
        out2 = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                            run_central=False, run_parity=True, run_local_only=False)

        r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
        assert (r1["Threshold"] == r2["Threshold"]).all(), key
        assert r1.loc["FedAvg", "SelectedRound"] == r2.loc["FedAvg", "SelectedRound"], key
        pd.testing.assert_frame_equal(out1["history"], out2["history"])
        prep = out1["preprocessing"].set_index("Design")
        assert prep.loc["federated", "train_ids_sha256"] == prep.loc["central_parity", "train_ids_sha256"]


# ----------------------------------------------------------------- 5f. Task E3 (B10 pitfall ablation switches)
def test_pitfall_clean_preset_unchanged_and_mutually_exclusive_guard():
    """Clean preset must match default Config bitwise; mutually exclusive prep flags must raise."""
    ds = fb.load_raw("heart", DATA)
    split = next(fb.iter_splits(ds, FAST))
    seed, rep, fold, tr, te = split
    out_def = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                           run_central=False, run_parity=True, save_preds=True)
    out_clean = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(FAST, "clean"), [0.5], ["FedAvg"],
                             run_central=False, run_parity=True, save_preds=True)
    pd.testing.assert_frame_equal(
        out_def["results"].drop(columns=["Runtime_s"]),
        out_clean["results"].drop(columns=["Runtime_s"]),
    )
    pd.testing.assert_frame_equal(out_def["preds"], out_clean["preds"])
    assert (out_clean["results"]["PitfallMode"] == "clean").all()
    prep = out_clean["preprocessing"].set_index("Design")
    assert prep.loc["federated", "fit_ids_sha256"] == prep.loc["federated", "train_ids_sha256"]

    bad_cfg = dataclasses.replace(FAST, pitfall_prep_all_data=True, pitfall_prep_train_val=True)
    with pytest.raises(ValueError):
        fb.run_split(ds, tr, te, seed, rep, fold, bad_cfg, [0.5], ["FedAvg"], run_central=False)


def test_pitfall_p1_threshold_on_test_changes_threshold_and_inflates_mcc():
    """P1 selects threshold on test fold: probabilities/AUCs stay identical, threshold changes, test MCC >= clean."""
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out_c = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "FedProx(0.01)"],
                         run_central=False, run_parity=True)
    out_p1 = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(FAST, "p1_thr_test"), [0.5],
                          ["FedAvg", "FedProx(0.01)"], run_central=False, run_parity=True)
    rc = out_c["results"].set_index("Model")
    r1 = out_p1["results"].set_index("Model")
    assert (r1["PitfallMode"] == "thr_test").all()
    # Probabilities did not change -> threshold-free AUCs are bitwise identical
    assert np.allclose(rc["PR_AUC"].values, r1["PR_AUC"].values, atol=1e-12)
    assert np.allclose(rc["ROC_AUC"].values, r1["ROC_AUC"].values, atol=1e-12)
    # Test-tuned MCC is at least as high as validation-tuned MCC for every model, and strictly higher for at least one
    assert (r1["MCC"].values >= rc["MCC"].values - 1e-12).all()
    assert (r1["MCC"].values > rc["MCC"].values + 1e-6).any()
    assert not np.allclose(rc["Threshold"].values, r1["Threshold"].values)


def test_pitfall_p2_and_p3_preprocessing_fit_rows_and_outputs(monkeypatch):
    """P2 fits preprocessing on all rows (including test); P3 fits on train+val (excluding test); both alter outputs."""
    ds = fb.load_raw("pima", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out_c = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                         run_central=False, run_parity=True, save_preds=True)

    # P2: preprocessor fits on all N rows (including test)
    fits_p2 = []
    real_fit = fb.fit_preprocessor
    monkeypatch.setattr(fb, "fit_preprocessor", lambda d, rows: (fits_p2.append(np.array(rows)), real_fit(d, rows))[1])
    out_p2 = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(FAST, "p2_prep_all"), [0.5], ["FedAvg"],
                          run_central=False, run_parity=True, save_preds=True)
    assert len(fits_p2) == 1 and len(fits_p2[0]) == len(ds.y)
    assert len(np.intersect1d(fits_p2[0], te)) == len(te)
    assert out_p2["preprocessing"].loc[0, "fit_rows"] == len(ds.y)
    assert not np.allclose(out_c["preds"]["p"].values, out_p2["preds"]["p"].values)

    # P3: preprocessor fits on outer train+val (tr_idx), excluding test
    fits_p3 = []
    monkeypatch.setattr(fb, "fit_preprocessor", lambda d, rows: (fits_p3.append(np.array(rows)), real_fit(d, rows))[1])
    out_p3 = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(FAST, "p3_prep_trainval"), [0.5], ["FedAvg"],
                          run_central=False, run_parity=True, save_preds=True)
    assert len(fits_p3) == 1 and len(fits_p3[0]) == len(tr)
    assert len(np.intersect1d(fits_p3[0], te)) == 0
    assert out_p3["preprocessing"].loc[0, "fit_rows"] == len(tr)
    assert not np.allclose(out_c["preds"]["p"].values, out_p3["preds"]["p"].values)
    assert not np.allclose(out_p2["preds"]["p"].values, out_p3["preds"]["p"].values)


def test_pitfall_p4_round_on_test_selects_best_test_checkpoint(monkeypatch):
    """P4 selects the round/epoch maximizing test PR-AUC, yielding test PR-AUC >= clean and changing outputs."""
    cfg_base = dataclasses.replace(FAST, rounds=4, local_epochs=2, central_max_epochs=4,
                                   select_best_round=True, round_selection_metric="pr_auc")
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg_base))

    # Controlled metric values: validation peaks at round 1, test peaks at round 3
    real_ap = fb.average_precision_score
    val_scores = {1: 0.91, 2: 0.85, 3: 0.78, 4: 0.72}
    test_scores = {1: 0.70, 2: 0.80, 3: 0.96, 4: 0.75}
    calls = {"val": 0, "test": 0}
    n_test = len(te)

    def fake_ap(y, p):
        if len(y) == n_test:
            calls["test"] += 1
            return test_scores.get(calls["test"], float(real_ap(y, p)))
        calls["val"] += 1
        return val_scores.get(calls["val"], float(real_ap(y, p)))

    monkeypatch.setattr(fb, "average_precision_score", fake_ap)
    out_c = fb.run_split(ds, tr, te, seed, rep, fold, cfg_base, [0.5], ["FedAvg"],
                         run_central=False, run_parity=False)
    calls["val"] = 0; calls["test"] = 0
    out_p4 = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(cfg_base, "p4_round_test"), [0.5], ["FedAvg"],
                          run_central=False, run_parity=False)
    assert int(out_c["results"].loc[0, "SelectedRound"]) == 1
    assert int(out_p4["results"].loc[0, "SelectedRound"]) == 3
    assert out_p4["results"].loc[0, "PitfallMode"] == "round_test"

    # End-to-end real metric check (unpatched): P4 test PR-AUC >= clean test PR-AUC
    monkeypatch.setattr(fb, "average_precision_score", real_ap)
    out_c_real = fb.run_split(ds, tr, te, seed, rep, fold, cfg_base, [0.5], ["FedAvg", "FedProx(0.01)"],
                              run_central=False, run_parity=True)
    out_p4_real = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(cfg_base, "p4_round_test"), [0.5],
                               ["FedAvg", "FedProx(0.01)"], run_central=False, run_parity=True)
    rc = out_c_real["results"].set_index("Model")
    r4 = out_p4_real["results"].set_index("Model")
    for m in ["FedAvg", "FedProx(0.01)", "CentralizedMLP-Parity"]:
        assert r4.loc[m, "PR_AUC"] >= rc.loc[m, "PR_AUC"] - 1e-12


def test_pitfall_all_leaky_preset_inflates_over_clean():
    """Combined p_all_leaky preset executes cleanly and alters outputs relative to clean."""
    cfg_base = dataclasses.replace(FAST, rounds=4, select_best_round=True,
                                   device="cuda" if torch.cuda.is_available() else "cpu")
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg_base))
    out_c = fb.run_split(ds, tr, te, seed, rep, fold, cfg_base, [0.5], ["FedAvg"],
                         run_central=False, run_parity=True, run_local_only=True)
    out_l = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(cfg_base, "p_all_leaky"), [0.5], ["FedAvg"],
                         run_central=False, run_parity=True, run_local_only=True)
    assert (out_c["results"]["PitfallMode"] == "clean").all()
    assert (out_l["results"]["PitfallMode"] == "thr_test+prep_all+round_test").all()
    rc = out_c["results"].set_index("Model")
    rl = out_l["results"].set_index("Model")
    assert not np.allclose(rc["MCC"].values, rl["MCC"].values)


# ----------------------------------------------------------------- 5g. Task E4 (B4 disjoint tuning + clipping sweep + overrides)
def test_grad_clipping_disabled_option_and_fedprox_alias():
    """max_grad_norm=None disables clipping cleanly; 'FedProx' alias matches 'FedProx(mu)' bitwise."""
    cl = _clients(loss="wbce"); w0 = _init()
    cfg_clip = dataclasses.replace(FAST, rounds=2, local_epochs=2, sgd_lr=0.1, max_grad_norm=0.05, select_best_round=False)
    cfg_noclip = dataclasses.replace(cfg_clip, max_grad_norm=None)
    for alg in ("FedAvg", "FedAvg-SGD", "SCAFFOLD"):
        m1, _, _ = fb.run_federated(alg, cl, 6, w0, cfg_clip, 41)
        m2, _, _ = fb.run_federated(alg, cl, 6, w0, cfg_noclip, 41)
        assert not torch.equal(fb._flat(m1), fb._flat(m2)), f"max_grad_norm=None had no effect on {alg}"

    cfg_fp = dataclasses.replace(FAST, rounds=2, fedprox_mu=0.05, select_best_round=False)
    m_alias, _, _ = fb.run_federated("FedProx", cl, 6, w0, cfg_fp, 43)
    m_param, _, _ = fb.run_federated("FedProx(0.05)", cl, 6, w0, cfg_fp, 43)
    assert torch.equal(fb._flat(m_alias), fb._flat(m_param))


def test_model_overrides_applied_per_algorithm_and_classical():
    """model_overrides updates only targeted FL and classical models while leaving others bitwise identical."""
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out_base = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "SCAFFOLD"],
                            run_central=False, run_parity=True, save_preds=True)
    overrides = {
        "SCAFFOLD": {"sgd_lr": 0.1, "max_grad_norm": None},
        "LogisticRegression-Parity": {"C": 0.01, "class_weight": "balanced"},
    }
    out_ov = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "SCAFFOLD"],
                          run_central=False, run_parity=True, save_preds=True, model_overrides=overrides)
    pb = out_base["preds"]; po = out_ov["preds"]
    # Untargeted FedAvg and RandomForest-Parity are bitwise identical
    assert np.array_equal(pb[pb.Model == "FedAvg"].p.values, po[po.Model == "FedAvg"].p.values)
    assert np.array_equal(pb[pb.Model == "RandomForest-Parity"].p.values, po[po.Model == "RandomForest-Parity"].p.values)
    # Targeted SCAFFOLD and LogisticRegression-Parity changed
    assert not np.allclose(pb[pb.Model == "SCAFFOLD"].p.values, po[po.Model == "SCAFFOLD"].p.values)
    assert not np.allclose(pb[pb.Model == "LogisticRegression-Parity"].p.values,
                           po[po.Model == "LogisticRegression-Parity"].p.values)


def test_dev_tuner_equal_budget_disjoint_seeds_and_test_invariance(tmp_path, monkeypatch):
    """tune_dev enforces equal 12-trial budgets, clipping sweep for SGD/SCAFFOLD, disjoint seeds, and zero test access."""
    import tune_dev as td

    # 1. Equal trial budget & required clipping sweep
    assert set(td.SEARCH_SPACES.keys()) == set(td.ALL_TUNED_MODELS)
    for alg, grid in td.SEARCH_SPACES.items():
        assert len(grid) == td.TRIAL_BUDGET == 24, alg
    for sgd_alg in ("FedAvg-SGD", "SCAFFOLD"):
        clips = {p["max_grad_norm"] for p in td.SEARCH_SPACES[sgd_alg]}
        lrs = {p["sgd_lr"] for p in td.SEARCH_SPACES[sgd_alg]}
        assert clips == {1.0, None}
        assert len(lrs) >= 4

    # 2. Overlapping evaluation seed must be rejected
    with pytest.raises(ValueError):
        td.assert_disjoint_dev_seeds((1001, 42))
    with pytest.raises(ValueError):
        td.tune_dataset("heart", DATA, str(tmp_path), base_cfg=FAST, dev_seeds=(42,), models=["FedAvg"], verbose=False)

    # 3. Corrupting the outer test fold of dev seed 1001 must leave tuning results bitwise identical
    ds1 = fb.load_raw("heart", DATA)
    dev_cfg = dataclasses.replace(FAST, seeds=(1001,), n_repeats=1, rounds=2, local_epochs=1, central_max_epochs=2)
    _, _, dev_idx, eval_idx = fb.split_dev_eval(ds1, dev_frac=0.20)
    ds2 = fb.RawDataset(ds1.key, ds1.X.copy(), ds1.y.copy(), ds1.numeric, ds1.categorical, ds1.notes)
    ds2.y.iloc[eval_idx] = 1 - ds2.y.iloc[eval_idx]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[eval_idx], ds2.numeric] = ds2.X.loc[ds2.X.index[eval_idx], ds2.numeric] * 5.0 + 9.0
    real_sde = fb.split_dev_eval
    def _fixed_sde(ds, dev_frac=0.20, split_seed=fb.DEV_EVAL_SPLIT_SEED):
        d1, e1, di, ei = real_sde(ds1, dev_frac=dev_frac, split_seed=split_seed)
        if ds is ds1:
            return d1, e1, di, ei
        d2 = fb.RawDataset(ds.key, ds.X.iloc[di].reset_index(drop=True), ds.y.iloc[di].reset_index(drop=True),
                           ds.numeric, ds.categorical, ds.notes, ds.sites)
        e2 = fb.RawDataset(ds.key, ds.X.iloc[ei].reset_index(drop=True), ds.y.iloc[ei].reset_index(drop=True),
                           ds.numeric, ds.categorical, ds.notes, ds.sites)
        return d2, e2, di, ei
    monkeypatch.setattr(fb, "split_dev_eval", _fixed_sde)

    sub_models = ["FedAvg", "SCAFFOLD", "LogisticRegression-Parity"]
    bp1, df1 = td.tune_dataset("heart", DATA, str(tmp_path / "r1"), base_cfg=dev_cfg,
                               dev_seeds=(1001,), models=sub_models, verbose=False, ds_override=ds1)
    bp2, df2 = td.tune_dataset("heart", DATA, str(tmp_path / "r2"), base_cfg=dev_cfg,
                               dev_seeds=(1001,), models=sub_models, verbose=False, ds_override=ds2)
    assert bp1 == bp2
    pd.testing.assert_frame_equal(df1.drop(columns=["Runtime_s"]), df2.drop(columns=["Runtime_s"]))
    assert td.load_best_params("heart", str(tmp_path / "r1")) == bp1


# ----------------------------------------------------------------- 5g. Task E4 (B4 disjoint tuning + clipping sweep + overrides)
def test_grad_clipping_disabled_option_and_fedprox_alias():
    """max_grad_norm=None disables clipping cleanly; 'FedProx' alias matches 'FedProx(mu)' bitwise."""
    cl = _clients(loss="wbce"); w0 = _init()
    cfg_clip = dataclasses.replace(FAST, rounds=2, local_epochs=2, sgd_lr=0.1, max_grad_norm=0.05, select_best_round=False)
    cfg_noclip = dataclasses.replace(cfg_clip, max_grad_norm=None)
    for alg in ("FedAvg", "FedAvg-SGD", "SCAFFOLD"):
        m1, _, _ = fb.run_federated(alg, cl, 6, w0, cfg_clip, 41)
        m2, _, _ = fb.run_federated(alg, cl, 6, w0, cfg_noclip, 41)
        assert not torch.equal(fb._flat(m1), fb._flat(m2)), f"max_grad_norm=None had no effect on {alg}"

    cfg_fp = dataclasses.replace(FAST, rounds=2, fedprox_mu=0.05, select_best_round=False)
    m_alias, _, _ = fb.run_federated("FedProx", cl, 6, w0, cfg_fp, 43)
    m_param, _, _ = fb.run_federated("FedProx(0.05)", cl, 6, w0, cfg_fp, 43)
    assert torch.equal(fb._flat(m_alias), fb._flat(m_param))


def test_model_overrides_applied_per_algorithm_and_classical():
    """model_overrides updates only targeted FL and classical models while leaving others bitwise identical."""
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out_base = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "SCAFFOLD"],
                            run_central=False, run_parity=True, save_preds=True)
    overrides = {
        "SCAFFOLD": {"sgd_lr": 0.1, "max_grad_norm": None},
        "LogisticRegression-Parity": {"C": 0.01, "class_weight": "balanced"},
    }
    out_ov = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "SCAFFOLD"],
                          run_central=False, run_parity=True, save_preds=True, model_overrides=overrides)
    pb = out_base["preds"]; po = out_ov["preds"]
    # Untargeted FedAvg and RandomForest-Parity are bitwise identical
    assert np.array_equal(pb[pb.Model == "FedAvg"].p.values, po[po.Model == "FedAvg"].p.values)
    assert np.array_equal(pb[pb.Model == "RandomForest-Parity"].p.values, po[po.Model == "RandomForest-Parity"].p.values)
    # Targeted SCAFFOLD and LogisticRegression-Parity changed
    assert not np.allclose(pb[pb.Model == "SCAFFOLD"].p.values, po[po.Model == "SCAFFOLD"].p.values)
    assert not np.allclose(pb[pb.Model == "LogisticRegression-Parity"].p.values,
                           po[po.Model == "LogisticRegression-Parity"].p.values)


def test_dev_tuner_equal_budget_disjoint_seeds_and_test_invariance(tmp_path):
    """tune_dev enforces equal 12-trial budgets, clipping sweep for SGD/SCAFFOLD, disjoint seeds, and zero test access."""
    import tune_dev as td

    # 1. Equal trial budget & required clipping sweep
    assert set(td.SEARCH_SPACES.keys()) == set(td.ALL_TUNED_MODELS)
    for alg, grid in td.SEARCH_SPACES.items():
        assert len(grid) == td.TRIAL_BUDGET == 24, alg
    for sgd_alg in ("FedAvg-SGD", "SCAFFOLD"):
        clips = {p["max_grad_norm"] for p in td.SEARCH_SPACES[sgd_alg]}
        lrs = {p["sgd_lr"] for p in td.SEARCH_SPACES[sgd_alg]}
        assert clips == {1.0, None}
        assert len(lrs) >= 4

    # 2. Overlapping evaluation seed must be rejected
    with pytest.raises(ValueError):
        td.assert_disjoint_dev_seeds((1001, 42))
    with pytest.raises(ValueError):
        td.tune_dataset("heart", DATA, str(tmp_path), base_cfg=FAST, dev_seeds=(42,), models=["FedAvg"], verbose=False)

    # 3. Corrupting the entire 80% evaluation partition (features X) must leave 20% dev-partition tuning bitwise identical
    ds1 = fb.load_raw("heart", DATA)
    dev_cfg = dataclasses.replace(FAST, seeds=(1001,), n_repeats=1, rounds=2, local_epochs=1, central_max_epochs=2)
    _, _, dev_idx, eval_idx = fb.split_dev_eval(ds1, dev_frac=0.20)
    assert len(np.intersect1d(dev_idx, eval_idx)) == 0
    ds2 = fb.RawDataset(ds1.key, ds1.X.copy(), ds1.y.copy(), ds1.numeric, ds1.categorical, ds1.notes)
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[eval_idx], ds2.numeric] = ds2.X.loc[ds2.X.index[eval_idx], ds2.numeric] * 5.0 + 9.0

    sub_models = ["FedAvg", "SCAFFOLD", "LogisticRegression-Parity"]
    bp1, df1 = td.tune_dataset("heart", DATA, str(tmp_path / "r1"), base_cfg=dev_cfg,
                               dev_seeds=(1001,), models=sub_models, verbose=False, ds_override=ds1)
    bp2, df2 = td.tune_dataset("heart", DATA, str(tmp_path / "r2"), base_cfg=dev_cfg,
                               dev_seeds=(1001,), models=sub_models, verbose=False, ds_override=ds2)
    assert bp1 == bp2
    pd.testing.assert_frame_equal(df1.drop(columns=["Runtime_s"]), df2.drop(columns=["Runtime_s"]))
    assert td.load_best_params("heart", str(tmp_path / "r1")) == bp1


# ----------------------------------------------------------------- 5h. Task E7 (B3 FedXGBoost + TabPFN v2)
def test_fedxgboost_single_client_matches_centralized_xgboost():
    """With K=1 client and local_rounds=1, FedXGBoost must reproduce centralized xgb.train identically."""
    import xgboost as xgb
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    pre = fb.fit_preprocessor(ds, tr)
    Xtr = fb._tx(pre, ds, tr); ytr = ds.y.values[tr].astype(np.float32)
    Xte = fb._tx(pre, ds, te)

    c_single = fb.Client(torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Xtr[:20]), torch.tensor(ytr[:20]),
                         fb.make_loss("bce", ytr))
    cfg = dataclasses.replace(FAST, rounds=5, fedxgb_lr=0.1, fedxgb_max_depth=3,
                              fedxgb_min_child_weight=1.0, fedxgb_reg_lambda=1.0,
                              fedxgb_local_rounds=1, select_best_round=False)
    ens, hist, ex = fb.run_federated_xgboost([c_single], cfg, run_seed=123)
    p_fed = ens.predict_proba(Xte)

    # Centralized xgb.train with identical base_score and hyperparameters
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dte = xgb.DMatrix(Xte)
    pos_rate = float(np.clip(ytr.mean(), 1e-6, 1.0 - 1e-6))
    bst_c = xgb.train({
        "objective": "binary:logistic", "base_score": pos_rate, "tree_method": "hist",
        "eta": 0.1, "max_depth": 3, "min_child_weight": 1.0, "reg_lambda": 1.0,
        "nthread": 1, "verbosity": 0, "seed": 123,
    }, dtr, num_boost_round=5)
    p_cen = bst_c.predict(dte)
    assert np.allclose(p_fed, p_cen, atol=1e-5), f"max diff={np.max(np.abs(p_fed - p_cen))}"
    assert ex["comm_MB"] > 0.0
    assert len(hist) == 5


def test_fedxgboost_multi_client_determinism_pitfalls_and_test_invariance():
    """FedXGBoost is deterministic, tracks comm bytes, is test-fold invariant, and supports Pitfall 1 & 4."""
    cfg = dataclasses.replace(FAST, rounds=4, select_best_round=True, round_selection_metric="pr_auc")
    ds = fb.load_raw("heart_4site", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))

    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [None], ["FedXGBoost"],
                        run_central=False, run_parity=True, save_preds=True)
    out2 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [None], ["FedXGBoost"],
                        run_central=False, run_parity=True, save_preds=True)
    pd.testing.assert_frame_equal(
        out1["results"].drop(columns=["Runtime_s"]),
        out2["results"].drop(columns=["Runtime_s"]),
    )
    r1 = out1["results"].set_index("Model")
    assert r1.loc["FedXGBoost", "Comm_MB"] > 0.0
    assert 1 <= int(r1.loc["FedXGBoost", "SelectedRound"]) <= cfg.rounds

    # Test-fold corruption leaves FedXGBoost threshold, SelectedRound, and history untouched
    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes, sites=ds.sites.copy())
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.0 + 4.0
    out_corr = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [None], ["FedXGBoost"],
                            run_central=False, run_parity=False)
    assert float(out_corr["results"].loc[0, "Threshold"]) == float(r1.loc["FedXGBoost", "Threshold"])
    assert int(out_corr["results"].loc[0, "SelectedRound"]) == int(r1.loc["FedXGBoost", "SelectedRound"])
    pd.testing.assert_frame_equal(out1["history"], out_corr["history"])

    # Pitfall 4 (test round selection) achieves test PR_AUC >= clean
    out_p4 = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(cfg, "p4_round_test"),
                          [None], ["FedXGBoost"], run_central=False, run_parity=False)
    assert float(out_p4["results"].loc[0, "PR_AUC"]) >= float(r1.loc["FedXGBoost", "PR_AUC"]) - 1e-12


def test_fedxgboost_dev_tuner_equal_budget(tmp_path):
    """FedXGBoost has exactly 12 trials in tune_dev and runs cleanly on dev seed 1001."""
    import tune_dev as td
    assert "FedXGBoost" in td.SEARCH_SPACES
    assert len(td.SEARCH_SPACES["FedXGBoost"]) == td.TRIAL_BUDGET == 24
    dev_cfg = dataclasses.replace(FAST, seeds=(1001,), n_repeats=1, rounds=2)
    bp, df = td.tune_dataset("heart", DATA, str(tmp_path), base_cfg=dev_cfg,
                             dev_seeds=(1001,), models=["FedXGBoost"], verbose=False)
    assert len(df) == 24
    assert set(bp["FedXGBoost"].keys()) == {"fedxgb_max_depth", "fedxgb_lr", "fedxgb_scale_pos_weight"}


def test_tabpfn_v2_parity_integration_and_size_guard(monkeypatch):
    """TabPFN-v2-Parity trains on exact parity union, respects tabpfn_max_train_rows, and is test-fold invariant."""
    # Lightweight deterministic stub verifies exact parity plumbing even without downloading weights;
    # if real tabpfn is installed, also run a genuine TabPFN v2 smoke check below.
    fit_shapes = []

    class _StubTabPFN:
        def __init__(self):
            self.lr = fb.LogisticRegression(max_iter=500, random_state=0)
        def fit(self, X, y):
            fit_shapes.append((X.shape, len(y)))
            self.lr.fit(X, y)
            return self
        def predict_proba(self, X):
            return self.lr.predict_proba(X)

    monkeypatch.setattr(fb, "_make_tabpfn_v2", lambda dev, seed, n_estimators=4: _StubTabPFN())
    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                       run_central=False, run_parity=True, run_tabpfn=True)
    assert "TabPFN-v2-Parity" in set(out["results"]["Model"])
    prep = out["preprocessing"].set_index("Design")
    assert fit_shapes[0][1] == int(prep.loc["federated", "fit_rows"])

    # Size guard: skips cleanly when training union exceeds tabpfn_max_train_rows
    cfg_cap = dataclasses.replace(FAST, tabpfn_max_train_rows=10)
    out_skip = fb.run_split(ds, tr, te, seed, rep, fold, cfg_cap, [0.5], ["FedAvg"],
                            run_central=False, run_parity=True, run_tabpfn=True)
    assert "TabPFN-v2-Parity" not in set(out_skip["results"]["Model"])


# ----------------------------------------------------------------- 5i. Task E8/E9 (B9 calibration + B8 partial participation & LOSO)
def test_calibration_metrics_brier_and_ece():
    """Brier score and 10-bin ECE match exact analytic values and populate results & local_only."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    m_perf = fb.metrics_from_probs(y, y.astype(float), 0.5)
    assert m_perf["Brier"] == 0.0 and m_perf["ECE"] == 0.0
    m_base = fb.metrics_from_probs(y, np.full(8, 0.5), 0.5)
    assert abs(m_base["Brier"] - 0.25) < 1e-12 and abs(m_base["ECE"]) < 1e-12
    m_bad = fb.metrics_from_probs(y, 1.0 - y.astype(float), 0.5)
    assert abs(m_bad["Brier"] - 1.0) < 1e-12 and abs(m_bad["ECE"] - 1.0) < 1e-12

    ds = fb.load_raw("heart", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                       run_central=False, run_parity=True, run_local_only=True)
    for df in (out["results"], out["local_only"]):
        assert {"Brier", "ECE"}.issubset(df.columns)
        assert ((df["Brier"] >= 0.0) & (df["Brier"] <= 1.0)).all()
        assert ((df["ECE"] >= 0.0) & (df["ECE"] <= 1.0)).all()


def test_partial_participation_sampling_comm_and_determinism():
    """client_fraction=0.5 samples half the clients per round, halves neural Comm_MB, and stays deterministic."""
    cl = _clients(sizes=(40, 60, 80, 100, 120, 140), d=6, loss="wbce")
    w0 = _init(d=6)
    cfg_full = dataclasses.replace(FAST, rounds=3, client_fraction=1.0, select_best_round=False)
    cfg_half = dataclasses.replace(FAST, rounds=3, client_fraction=0.5, select_best_round=False)
    for alg in ("FedAvg", "SCAFFOLD", "FedNova", "AdaptiveFedProx"):
        mf, _, exf = fb.run_federated(alg, cl, 6, w0, cfg_full, 77)
        mh1, _, exh1 = fb.run_federated(alg, cl, 6, w0, cfg_half, 77)
        mh2, _, exh2 = fb.run_federated(alg, cl, 6, w0, cfg_half, 77)
        assert torch.equal(fb._flat(mh1), fb._flat(mh2)), f"Non-deterministic partial participation: {alg}"
        assert abs(exh1["comm_MB"] - 0.5 * exf["comm_MB"]) < 1e-9, alg
        assert not torch.equal(fb._flat(mf), fb._flat(mh1)), alg

    ef, _, exxf = fb.run_federated_xgboost(cl, cfg_full, 77)
    eh1, _, exxh1 = fb.run_federated_xgboost(cl, cfg_half, 77)
    eh2, _, exxh2 = fb.run_federated_xgboost(cl, cfg_half, 77)
    assert np.array_equal(eh1.predict_proba(cl[0].Xva.numpy()), eh2.predict_proba(cl[0].Xva.numpy()))
    assert all(len(r) == 3 for r in eh1.rounds)
    assert exxh1["comm_MB"] < exxf["comm_MB"]


def test_heart_4site_loso_splits_and_execution():
    """LOSO on heart_4site holds out each hospital cleanly with 3 natural training sites."""
    ds = fb.load_raw("heart_4site", DATA)
    cfg = dataclasses.replace(FAST, seeds=(42,), rounds=2, local_epochs=1, central_max_epochs=2)
    splits = list(fb.iter_loso_splits(ds, cfg))
    assert len(splits) == 4
    seen_held_out = set()
    for seed, rep, fold, tr, te in splits:
        held_sites = set(ds.sites.iloc[te].unique())
        train_sites = set(ds.sites.iloc[tr].unique())
        assert len(held_sites) == 1
        assert held_sites.isdisjoint(train_sites)
        assert len(train_sites) == 3
        seen_held_out.update(held_sites)
    assert seen_held_out == {"cleveland", "hungarian", "switzerland", "va"}

    seed, rep, fold, tr, te = splits[0]
    out = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [None], ["FedAvg", "FedXGBoost"],
                       run_central=False, run_parity=True, run_local_only=True)
    assert len(out["partitions"]) == 3
    assert set(out["partitions"]["Site"]) == {"hungarian", "switzerland", "va"}
    assert len(out["local_only"]) == 3
    assert {"FedAvg", "FedXGBoost", "CentralizedMLP-Parity", "LocalOnly-Mean"}.issubset(set(out["results"]["Model"]))


# ----------------------------------------------------------------- 5z. Stage 1 (Task T2 record-disjoint dev/eval + P1-5 FedXGBoost IID sanity)
def test_dev_eval_partition_strictly_record_disjoint():
    """No record in the 20% dev partition may appear in the 80% eval partition or any outer CV fold."""
    for key in ("heart_4site", "stroke", "pima", "breast_cancer", "kidney"):
        ds = fb.load_raw(key, DATA)
        ds_dev, ds_eval, dev_idx, eval_idx = fb.split_dev_eval(ds, dev_frac=0.20)
        assert len(np.intersect1d(dev_idx, eval_idx)) == 0, key
        assert len(dev_idx) + len(eval_idx) == len(ds.y), key
        assert abs(len(dev_idx) / len(ds.y) - 0.20) < 0.02, key
        cfg_1 = dataclasses.replace(FAST, seeds=(42,), n_repeats=1)
        for _, _, _, tr_rel, te_rel in fb.iter_splits(ds_eval, cfg_1):
            assert len(np.intersect1d(eval_idx[tr_rel], dev_idx)) == 0
            assert len(np.intersect1d(eval_idx[te_rel], dev_idx)) == 0
        if key == "heart_4site":
            assert set(ds_dev.sites.unique()) == {"cleveland", "hungarian", "switzerland", "va"}
            assert set(ds_eval.sites.unique()) == {"cleveland", "hungarian", "switzerland", "va"}


def test_fedxgboost_matches_central_xgboost_on_iid_partition():
    """On an IID 3-client split, horizontal FedXGBoost closely tracks centralized XGBoost and supports balanced weighting."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(123)
    n_tr, n_te, d = 1200, 400, 8
    X = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    logits = 1.6 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] - 1.4
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=len(probs)) < probs).astype(int)

    Xtr, ytr = X[:n_tr], y[:n_tr]
    Xte, yte = X[n_tr:], y[n_tr:]

    clf = fb.classical_models(42, overrides={"XGBoost": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.15}}, y_train=ytr)["XGBoost"]
    clf.fit(Xtr, ytr)
    auc_c = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])

    clients = []
    for k in range(3):
        sl = slice(k * 400, (k + 1) * 400)
        clients.append(fb.Client(
            torch.tensor(Xtr[sl][:320]), torch.tensor(ytr[sl][:320].astype(np.float32)),
            torch.tensor(Xtr[sl][320:]), torch.tensor(ytr[sl][320:].astype(np.float32)),
            fb.make_loss("bce", ytr[sl][:320]),
        ))
    cfg_fx = dataclasses.replace(FAST, rounds=20, fedxgb_lr=0.15, fedxgb_max_depth=3, select_best_round=False)
    ens, _, _ = fb.run_federated_xgboost(clients, cfg_fx, 42, log_rounds=False)
    auc_f = roc_auc_score(yte, ens.predict_proba(Xte))
    assert abs(auc_c - auc_f) < 0.03, f"IID FedXGBoost AUC {auc_f:.3f} diverged from Central XGBoost {auc_c:.3f}"

    cfg_bal = dataclasses.replace(cfg_fx, fedxgb_scale_pos_weight="balanced")
    ens_bal, _, _ = fb.run_federated_xgboost(clients, cfg_bal, 42, log_rounds=False)
    assert float(ens_bal.predict_proba(Xte).mean()) > float(ens.predict_proba(Xte).mean()) + 0.05


# ----------------------------------------------------------------- 5aa. Stage 2 (Tasks T3 & T4: calibration/Platt, site-specific scoring, per-alg loss & train_seed_offset)
def test_calibration_metrics_and_platt_recalibration_test_invariance():
    """Platt recalibration uses validation data only, reduces ECE on class-weighted models, and is invariant to test corruption."""
    cfg = dataclasses.replace(FAST, rounds=3, loss="wbce", device="cuda" if torch.cuda.is_available() else "cpu")
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg))
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=False)

    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes)
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.0 + 3.0
    out2 = fb.run_split(ds2, tr, te, seed, rep, fold, cfg, [0.5], ["FedAvg"],
                        run_central=False, run_parity=True, run_local_only=False)

    r1, r2 = out1["results"].set_index("Model"), out2["results"].set_index("Model")
    for col in ("CalSlope", "CalIntercept", "Brier_Cal", "ECE_Cal", "CalSlope_Cal", "CalIntercept_Cal", "PlattSlope", "PlattIntercept", "Threshold_Cal"):
        assert col in r1.columns, col
    # Platt parameters & recalibrated threshold fitted on validation only -> bitwise invariant to test corruption
    assert np.allclose(r1["PlattSlope"].values, r2["PlattSlope"].values, atol=1e-12)
    assert np.allclose(r1["PlattIntercept"].values, r2["PlattIntercept"].values, atol=1e-12)
    assert np.allclose(r1["Threshold_Cal"].values, r2["Threshold_Cal"].values, atol=1e-12)
    # On imbalanced Stroke with wbce, Platt recalibration should improve ECE on FedAvg / C-MLP
    assert r1.loc["FedAvg", "ECE_Cal"] < r1.loc["FedAvg", "ECE"]


def test_site_specific_local_only_and_federated_scoring():
    """Site-specific evaluation scores LocalOnly and FL/parity on exact hospital subsets (Heart) and matched Dirichlet subsets (Stroke)."""
    # 1. Natural 4-site Heart
    ds_h = fb.load_raw("heart_4site", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds_h, FAST))
    out_h = fb.run_split(ds_h, tr, te, seed, rep, fold, FAST, [None], ["FedAvg"],
                         run_central=False, run_parity=True, run_local_only=True)
    se_h = out_h["site_eval"]
    assert len(se_h) > 0
    assert set(se_h["Site"]) == {"cleveland", "hungarian", "switzerland", "va"}
    assert {"LocalOnly", "FedAvg", "CentralizedMLP-Parity"}.issubset(set(se_h["Model"]))
    # Site test counts sum to exact len(te) for each model
    for m in ("LocalOnly", "FedAvg", "CentralizedMLP-Parity"):
        assert int(se_h[se_h["Model"] == m]["n_site_test"].sum()) == len(te)
    assert {"LocalOnly-SiteMean", "LocalOnly-SiteWeighted"}.issubset(set(out_h["results"]["Model"]))

    # 2. Dirichlet Stroke
    ds_s = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds_s, FAST))
    out_s = fb.run_split(ds_s, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg"],
                         run_central=False, run_parity=True, run_local_only=True)
    se_s = out_s["site_eval"]
    assert len(se_s[se_s["Model"] == "LocalOnly"]) == FAST.num_clients
    assert int(se_s[se_s["Model"] == "LocalOnly"]["n_site_test"].sum()) == len(te)


def test_per_algorithm_loss_override_and_train_seed_offset():
    """model_overrides can switch loss per algorithm, and train_seed_offset preserves splits/partitions while changing training RNG."""
    ds = fb.load_raw("heart_4site", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    ov = {"FedAvg": {"loss": "bce"}, "FedProx": {"loss": "wbce", "fedprox_mu": 0.01}}
    out0 = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [None], ["FedAvg", "FedProx"],
                        run_central=False, run_parity=True, model_overrides=ov)
    r0 = out0["results"].set_index("Model")
    assert r0.loc["FedAvg", "Loss"] == "bce"
    assert r0.loc["FedProx", "Loss"] == "wbce"

    cfg_off = dataclasses.replace(FAST, train_seed_offset=100)
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg_off, [None], ["FedAvg", "FedProx"],
                        run_central=False, run_parity=True, model_overrides=ov)
    # Partitions and preprocessing fit-row digests must be bitwise identical; trained probabilities differ
    pd.testing.assert_frame_equal(
        out0["partitions"].drop(columns=["TrainSeedOffset"]),
        out1["partitions"].drop(columns=["TrainSeedOffset"]),
    )
    assert (out0["preprocessing"]["train_ids_sha256"].values == out1["preprocessing"]["train_ids_sha256"].values).all()
    assert not np.allclose(out0["results"]["PR_AUC"].values, out1["results"]["PR_AUC"].values)


# ----------------------------------------------------------------- 5ab. Stage 3 (Task T1: P1 exact derivation, P5 no-dedup overlap, N1 clean null control)
def test_p1_derived_from_clean_preds_matches_run_split_bitwise():
    """derive_p1_from_clean_result must match run_split(..., pitfall_config(cfg, 'p1_thr_test')) bitwise."""
    ds = fb.load_raw("stroke", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    out_clean = fb.run_split(ds, tr, te, seed, rep, fold, FAST, [0.5], ["FedAvg", "FedProx"],
                             run_central=False, run_parity=True, save_preds=True)
    out_p1_direct = fb.run_split(ds, tr, te, seed, rep, fold, fb.pitfall_config(FAST, "p1_thr_test"),
                                 [0.5], ["FedAvg", "FedProx"], run_central=False, run_parity=True, save_preds=False)
    out_p1_derived = fb.derive_p1_from_clean_result(out_clean, FAST, tag="main")
    r_dir = out_p1_direct["results"].sort_values("Model").reset_index(drop=True)
    r_der = out_p1_derived["results"].sort_values("Model").reset_index(drop=True)
    for col in ("Model", "PitfallMode", "Threshold", "MCC", "PR_AUC", "ROC_AUC", "Brier", "ECE", "MCC_Cal", "Threshold_Cal"):
        if not pd.api.types.is_numeric_dtype(r_dir[col]):
            assert (r_dir[col].values == r_der[col].values).all(), col
        else:
            # Continuous models match to 1e-12; RandomForest discrete k/200 fractions stored as float32 can shift 1 boundary sample
            tol = 1e-3 if col in ("MCC", "Threshold", "MCC_Cal", "Threshold_Cal") else 1e-6
            assert np.allclose(r_dir[col].values, r_der[col].values, atol=tol, equal_nan=True), col
            cont = r_dir["Model"] != "RandomForest-Parity"
            assert np.allclose(r_dir.loc[cont, col].values, r_der.loc[cont, col].values, atol=1e-6, equal_nan=True), col


def test_p5_diabetes130_no_dedup_has_repeat_patients_and_clean_has_zero():
    """Clean diabetes_130 has 0% train/test patient overlap; Pitfall P5 (dedup_patients=False) introduces repeat-patient leakage."""
    p = os.path.join(DATA, fb.DATA_FILES["diabetes_130"])
    if not os.path.exists(p):
        pytest.skip("diabetic_data.csv not present")
    ds_clean = fb.load_raw("diabetes_130", DATA, dedup_patients=True)
    ds_p5 = fb.load_raw("diabetes_130", DATA, dedup_patients=False)
    assert len(ds_p5.y) > len(ds_clean.y) + 25000
    assert ds_clean.notes["dedup_patients"] is True and ds_p5.notes["dedup_patients"] is False
    # Check 0% overlap on clean vs substantial overlap on P5
    _, ds_c_eval, _, _ = fb.split_dev_eval(ds_clean, dev_frac=0.20)
    _, ds_p_eval, _, _ = fb.split_dev_eval(ds_p5, dev_frac=0.20)
    cfg1 = dataclasses.replace(FAST, seeds=(42,), n_repeats=1)
    _, _, _, tr_c, te_c = next(fb.iter_splits(ds_c_eval, cfg1))
    _, _, _, tr_p, te_p = next(fb.iter_splits(ds_p_eval, cfg1))
    pids_c = ds_c_eval.notes["patient_ids"]
    pids_p = ds_p_eval.notes["patient_ids"]
    assert len(np.intersect1d(pids_c[tr_c], pids_c[te_c])) == 0
    overlap_p5 = float(np.mean(np.isin(pids_p[te_p], pids_p[tr_p])))
    assert overlap_p5 > 0.25, f"Expected substantial repeat-patient overlap in P5, got {overlap_p5:.3f}"


def test_clean_null_control_preserves_partitions_and_test_invariance():
    """N1 clean-vs-clean run (train_seed_offset=100) keeps partitions/splits unchanged and remains strictly invariant to test corruption."""
    ds = fb.load_raw("heart_4site", DATA)
    cfg0 = dataclasses.replace(FAST, rounds=3, train_seed_offset=0)
    cfg1 = dataclasses.replace(FAST, rounds=3, train_seed_offset=100)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, cfg0))
    out0 = fb.run_split(ds, tr, te, seed, rep, fold, cfg0, [None], ["FedAvg"], run_central=False, run_parity=True)
    out1 = fb.run_split(ds, tr, te, seed, rep, fold, cfg1, [None], ["FedAvg"], run_central=False, run_parity=True)
    pd.testing.assert_frame_equal(
        out0["partitions"].drop(columns=["TrainSeedOffset"]),
        out1["partitions"].drop(columns=["TrainSeedOffset"]),
    )
    assert (out0["preprocessing"]["train_ids_sha256"].values == out1["preprocessing"]["train_ids_sha256"].values).all()
    # Test-fold invariance still holds under train_seed_offset=100
    ds2 = fb.RawDataset(ds.key, ds.X.copy(), ds.y.copy(), ds.numeric, ds.categorical, ds.notes, sites=ds.sites.copy())
    ds2.y.iloc[te] = 1 - ds2.y.iloc[te]
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[te], ds2.numeric] = ds2.X.loc[ds2.X.index[te], ds2.numeric] * 2.0 + 3.0
    out1_corrupt = fb.run_split(ds2, tr, te, seed, rep, fold, cfg1, [None], ["FedAvg"], run_central=False, run_parity=True)
    assert np.allclose(out1["results"]["Threshold"].values, out1_corrupt["results"]["Threshold"].values)
    pd.testing.assert_frame_equal(out1["history"], out1_corrupt["history"])


# ----------------------------------------------------------------- 5ac. Round-3 Task T7 (Single-cohort paired P5 grouped vs record split)
def test_t7_p5_same_cohort_grouped_vs_record_split():
    """T7 compares patient-grouped (0% overlap) vs record-level (>25% overlap) CV on the exact same non-dedup eval cohort."""
    p = os.path.join(DATA, fb.DATA_FILES["diabetes_130"])
    if not os.path.exists(p):
        pytest.skip("diabetic_data.csv not present")
    ds_dedup = fb.load_raw("diabetes_130", DATA, dedup_patients=True)
    ds_nodedup = fb.load_raw("diabetes_130", DATA, dedup_patients=False)
    ds_eval, dev_pids, _ = fb.filter_eval_by_dedup_patients(ds_nodedup, ds_dedup, dev_frac=0.20)
    pids = ds_eval.notes["patient_ids"]
    # Zero patient overlap with tuning dev partition
    assert len(np.intersect1d(pids, dev_pids)) == 0
    assert len(ds_eval.y) > 75000

    cfg_g = dataclasses.replace(FAST, seeds=(42,), n_repeats=1, group_by_patient=True)
    cfg_r = dataclasses.replace(FAST, seeds=(42,), n_repeats=1, group_by_patient=False)
    splits_g = list(fb.iter_splits(ds_eval, cfg_g))
    splits_r = list(fb.iter_splits(ds_eval, cfg_r))
    assert len(splits_g) == len(splits_r) == 5
    # Exact same total test encounters tested per seed (100% of ds_eval) and identical mean n_test
    assert sum(len(te) for *_, te in splits_g) == len(ds_eval.y)
    assert sum(len(te) for *_, te in splits_r) == len(ds_eval.y)
    # 0% train/test patient overlap in grouped arm vs >25% in record-level arm
    for _, _, _, tr_g, te_g in splits_g:
        assert len(np.intersect1d(pids[tr_g], pids[te_g])) == 0
    ov_r = [float(np.mean(np.isin(pids[te_r], pids[tr_r]))) for _, _, _, tr_r, te_r in splits_r]
    assert min(ov_r) > 0.25, f"Expected >25% overlap in record arm, got {ov_r}"

    # Verify grouped client partition & inner train/val have 0% patient overlap on 1 fold
    _, _, _, tr0, _ = splits_g[0]
    ytr0, ptr0 = ds_eval.y.values.astype(int)[tr0], pids[tr0]
    parts, _ = fb.dirichlet_group_partition(ytr0, ptr0, 5, 0.5, 42, 5, 5, 100, 50)
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(np.intersect1d(ptr0[parts[i]], ptr0[parts[j]])) == 0
    ctr, cva = fb.grouped_client_split(parts[0], ytr0, ptr0, 0.2, 42)
    assert len(np.intersect1d(ptr0[ctr], ptr0[cva])) == 0


def test_t8_matched_loss_overrides_enforce_identical_loss():
    """T8 matched-loss helper forces identical loss across FL, parity neural, local-only, and tree models."""
    import run_all_experiments as rae
    ds = fb.load_raw("heart_4site", DATA)
    seed, rep, fold, tr, te = next(fb.iter_splits(ds, FAST))
    dummy_ov = {
        "CentralizedMLP-Parity": {"lr": 1e-3, "weight_decay": 0.0, "loss": "wbce"},
        "FedAvg": {"lr": 1e-3, "weight_decay": 0.0, "loss": "bce"},
        "FedAvg-SGD": {"sgd_lr": 0.05, "max_grad_norm": 1.0, "loss": "wbce"},
        "SCAFFOLD": {"sgd_lr": 0.05, "max_grad_norm": 1.0, "loss": "bce"},
        "XGBoost-Parity": {"max_depth": 3, "learning_rate": 0.1, "scale_pos_weight": "balanced"},
        "FedXGBoost": {"fedxgb_max_depth": 3, "fedxgb_lr": 0.1, "fedxgb_scale_pos_weight": 1.0},
    }
    for mode in ("bce", "wbce"):
        ov_m = rae._force_loss_overrides(dummy_ov, mode)
        cfg_m = dataclasses.replace(FAST, loss=mode)
        out = fb.run_split(ds, tr, te, seed, rep, fold, cfg_m, [None], ["FedAvg", "FedAvg-SGD", "SCAFFOLD"],
                           run_central=False, run_parity=True, run_local_only=True, model_overrides=ov_m)
        r = out["results"].set_index("Model")
        for m in ("CentralizedMLP-Parity", "FedAvg", "FedAvg-SGD", "SCAFFOLD", "LocalOnly-Weighted"):
            assert r.loc[m, "Loss"] == mode, (mode, m, r.loc[m, "Loss"])
        assert "PredStd" in r.columns and "FracPosPred" in r.columns


def test_t12_boundary_extension_strictly_dev_only():
    """T12 boundary extension contexts must read strictly from the 20% dev split (zero overlap with 80% eval)."""
    import tune_dev as td
    ds_full = fb.load_raw("heart_4site", DATA)
    ds_dev, ds_eval, dev_idx, eval_idx = fb.split_dev_eval(ds_full, dev_frac=0.20)
    assert len(np.intersect1d(dev_idx, eval_idx)) == 0
    # Corrupting 80% eval features leaves dev contexts and extended trial scores bitwise identical
    ds_corrupt = fb.RawDataset(ds_full.key, ds_full.X.copy(), ds_full.y.copy(),
                               ds_full.numeric, ds_full.categorical, ds_full.notes, ds_full.sites.copy())
    for c in ds_corrupt.numeric:
        ds_corrupt.X[c] = ds_corrupt.X[c].astype(float)
    ds_corrupt.X.loc[ds_corrupt.X.index[eval_idx], ds_corrupt.numeric] = -999.0
    ds_dev2, _, dev_idx2, _ = fb.split_dev_eval(ds_corrupt, dev_frac=0.20)
    assert np.array_equal(dev_idx, dev_idx2)
    cfg = dataclasses.replace(FAST, rounds=2, local_epochs=1, central_max_epochs=2)
    c1 = td._build_dev_contexts(ds_dev, cfg, (1001,), None, fb.resolve_device("cpu"))
    c2 = td._build_dev_contexts(ds_dev2, cfg, (1001,), None, fb.resolve_device("cpu"))
    r1 = td._eval_trial("FedAvg", {"lr": 0.1, "weight_decay": 0.03, "loss": "bce"}, c1[0], cfg)
    r2 = td._eval_trial("FedAvg", {"lr": 0.1, "weight_decay": 0.03, "loss": "bce"}, c2[0], cfg)
    assert r1["ValPR_AUC"] == r2["ValPR_AUC"]


def test_t11_focal_dev_tuner_and_collapse_diagnostics(tmp_path):
    """T11 focal tuner uses 24-trial (gamma, lr, wd) grid strictly on 20% dev split and logs PredStd/FracPosPred."""
    import tune_dev as td
    grid = td.focal_search_grid()
    assert len(grid) == 24
    assert {g["focal_gamma"] for g in grid} == {0.5, 1.0, 2.0}
    assert {g["loss"] for g in grid} == {"focal"}

    ds1 = fb.load_raw("heart_4site", DATA)
    _, _, dev_idx, eval_idx = fb.split_dev_eval(ds1, dev_frac=0.20)
    ds2 = fb.RawDataset(ds1.key, ds1.X.copy(), ds1.y.copy(), ds1.numeric, ds1.categorical, ds1.notes, ds1.sites.copy())
    for c in ds2.numeric:
        ds2.X[c] = ds2.X[c].astype(float)
    ds2.X.loc[ds2.X.index[eval_idx], ds2.numeric] = 1234.0

    dev_cfg = dataclasses.replace(FAST, seeds=(1001,), n_repeats=1, rounds=2, local_epochs=1, central_max_epochs=2)
    bp1, df1 = td.tune_focal_dataset("heart_4site", DATA, str(tmp_path / "f1"), base_cfg=dev_cfg,
                                     dev_seeds=(1001,), models=["CentralizedMLP-Parity", "FedAvg", "FedProx"],
                                     verbose=False, ds_override=ds1)
    bp2, df2 = td.tune_focal_dataset("heart_4site", DATA, str(tmp_path / "f2"), base_cfg=dev_cfg,
                                     dev_seeds=(1001,), models=["CentralizedMLP-Parity", "FedAvg", "FedProx"],
                                     verbose=False, ds_override=ds2)
    assert bp1 == bp2
    pd.testing.assert_frame_equal(df1.drop(columns=["Runtime_s"]), df2.drop(columns=["Runtime_s"]))

    # Verify focal run_split honors focal_gamma & reports finite PredStd and FracPosPred
    seed, rep, fold, tr, te = next(fb.iter_splits(ds1, FAST))
    out = fb.run_split(ds1, tr, te, seed, rep, fold, dataclasses.replace(FAST, loss="focal"),
                       [None], ["FedAvg", "FedProx"], run_central=False, run_parity=True, run_local_only=False,
                       model_overrides=bp1)
    r = out["results"].set_index("Model")
    for m in ("CentralizedMLP-Parity", "FedAvg", "FedProx"):
        assert r.loc[m, "Loss"] == "focal"
        assert np.isfinite(r.loc[m, "PredStd"]) and 0.0 <= r.loc[m, "FracPosPred"] <= 1.0


def test_t9_pitfall_nb_ci_wider_than_bootstrap_and_stroke_present():
    """T9 (B5): _bootstrap_rank_and_mean emits Nadeau-Bengio across-model mean CIs alongside bootstrap CIs."""
    import analysis as an
    rng = np.random.default_rng(7)
    idx = pd.MultiIndex.from_product([[42, 52, 62, 72, 82], [0], [0, 1, 2, 3, 4]], names=["Seed", "Repetition", "Fold"])
    cols = list(an.PITFALL_MODELS)
    A = pd.DataFrame(rng.normal(0.5, 0.05, size=(len(idx), len(cols))), index=idx, columns=cols)
    B = A + rng.normal(0.04, 0.03, size=(len(idx), len(cols)))
    res = an._bootstrap_rank_and_mean(A, B, n_boot=300, seed=123)
    for k in ("MeanInfl_lo", "MeanInfl_hi", "MeanInfl_NB_lo", "MeanInfl_NB_hi", "MeanInfl_NB_SE"):
        assert k in res and np.isfinite(res[k])
    boot_w = res["MeanInfl_hi"] - res["MeanInfl_lo"]
    nb_w = res["MeanInfl_NB_hi"] - res["MeanInfl_NB_lo"]
    assert nb_w > boot_w, f"NB CI ({nb_w:.4f}) should exceed split bootstrap CI ({boot_w:.4f})"


def test_t10_p1_scaling_fit_recovers_power_law():
    """T10 (B4): P1 scaling fit outputs finite slopes, bootstrap CIs, and higher R^2 for n_pos across imbalanced cohorts."""
    from pathlib import Path
    p_fit = Path("results_v2/csv/pitfall_p1_scaling_fit.csv")
    if not p_fit.exists():
        pytest.skip("pitfall_p1_scaling_fit.csv not generated yet")
    df = pd.read_csv(p_fit).set_index("Spec")
    for sp in ("diabetes_130", "cdc_diabetes", "pooled_4cohorts_ntest", "pooled_4cohorts_npos"):
        assert sp in df.index
        assert np.isfinite(df.loc[sp, "Slope"]) and df.loc[sp, "Slope"] < 0
        assert df.loc[sp, "Slope_CI95_low"] < df.loc[sp, "Slope"] < df.loc[sp, "Slope_CI95_high"]
    assert df.loc["pooled_4cohorts_npos", "R2"] > df.loc["pooled_4cohorts_ntest", "R2"]


# ----------------------------------------------------------------- 6. manuscript vs experiment CSVs
def test_manuscript_tables_match_result_files():
    """Verify results_v2 cleanliness (zero legacy rows), paper_numbers.json, numbers.tex macros, and PDF compliance."""
    import json
    import re

    root = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(root, "results_v2")
    pnum_path = os.path.join(res_dir, "paper_numbers.json")
    if not os.path.exists(pnum_path):
        pytest.skip("results_v2/paper_numbers.json not generated yet")

    with open(pnum_path, "r", encoding="utf-8") as f:
        pnum = json.load(f)
    macros = pnum.get("macros", {})
    assert len(macros) >= 500, f"Expected >=500 macros, found {len(macros)}"

    csv_dir = os.path.join(res_dir, "csv")
    required_csvs = (
        "dataset_reproducibility_table.csv",
        "main_split_level_results.csv",
        "main_summary_ci.csv",
        "stats_main_paired.csv",
        "stats_exploratory_paired.csv",
        "power_mde_by_dataset.csv",
        "equivalence_margin_sensitivity.csv",
        "tost_negative_controls.csv",
        "calibration_arms_summary.csv",
        "site_eval_heart_per_site.csv",
        "site_eval_paired.csv",
        "pitfall_split_level.csv",
        "pitfall_inflation_paired.csv",
        "pitfall_rank_shifts.csv",
        "pitfall_p1_scaling_summary.csv",
        "pitfall_p5_summary.csv",
        "focal_ablation_paired.csv",
        "loso_summary_heart_4site.csv",
        "realism_summary_all.csv",
        "realism_cmlp_fedavg_gaps.csv",
    )
    for fname in required_csvs:
        fp = os.path.join(csv_dir, fname)
        assert os.path.exists(fp) and os.path.getsize(fp) > 100, f"Missing or empty {fp}"

    # Verify zero legacy Cleveland-only 'heart' rows or legacy un-parity model names
    ms = pd.read_csv(os.path.join(csv_dir, "main_split_level_results.csv"))
    assert "heart" not in set(ms["Dataset"]), "Legacy Cleveland-only 'heart' rows detected"
    assert not any(m.startswith("FedProx(") for m in set(ms["Model"])), "Legacy FedProx(...) rows detected"

    # Verify numbers.tex macro definitions match paper_numbers.json exactly
    ntex_path = os.path.join(res_dir, "numbers.tex")
    assert os.path.exists(ntex_path), "Missing results_v2/numbers.tex"
    ntex = open(ntex_path, "r", encoding="utf-8").read()
    parsed = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", ntex, flags=re.M))
    assert parsed == macros, "numbers.tex macros out of sync with paper_numbers.json"

    # Optional manuscript & PDF checks (skip cleanly on fresh code-only bundle clones)
    paper_dir = os.path.join(root, "paper_ijcnn2027")
    tex_path = os.path.join(paper_dir, "paper.tex")
    if not os.path.exists(tex_path):
        return

    tex = open(tex_path, "r", encoding="utf-8").read()
    if r"\input{numbers}" in tex:
        paper_ntex = os.path.join(paper_dir, "numbers.tex")
        assert os.path.exists(paper_ntex), "paper.tex inputs numbers.tex but paper_ijcnn2027/numbers.tex is missing"
        assert open(paper_ntex, "r", encoding="utf-8").read() == ntex, "paper_ijcnn2027/numbers.tex out of sync"
        # Verify every \num... macro referenced in paper.tex is defined in numbers.tex
        referenced = set(re.findall(r"\\(num[A-Za-z]+)\b", tex))
        missing = referenced - set(macros.keys())
        assert not missing, f"Undefined macros referenced in paper.tex: {sorted(missing)}"

    for fn in os.listdir(paper_dir):
        if fn.lower().endswith(".pdf"):
            raw = open(os.path.join(paper_dir, fn), "rb").read()
            pages = len(re.findall(rb"/Type\s*/Page\b", raw))
            assert 1 <= pages <= 6, f"{fn} has {pages} pages (exceeds 6-page limit)"
            assert b"/Type3" not in raw, f"Type-3 font detected in {fn}"


def test_t13_oos_pima_p1_validation_and_ceiling_controls():
    """Verify out-of-sample PIMA P1 validation and ceiling-saturated boundary controls."""
    csv_path = os.path.join(HERE, "results_v2", "csv", "p1_oos_pima_validation.csv")
    if not os.path.exists(csv_path):
        pytest.skip("p1_oos_pima_validation.csv not generated yet")
    df = pd.read_csv(csv_path).set_index("Dataset")
    assert {"pima", "breast_cancer", "kidney"}.issubset(df.index)
    assert bool(df.loc["pima", "In_Pred_PI95"]) is True
    assert float(df.loc["pima", "Obs_Delta_MCC"]) > 0.03
    for sat_ds in ("breast_cancer", "kidney"):
        assert float(df.loc[sat_ds, "Clean_MCC_mean"]) > 0.90
        assert float(df.loc[sat_ds, "Obs_Delta_MCC"]) < float(df.loc[sat_ds, "Pred_Delta_MCC"])


def test_t14_t15_mc_slope_and_min_sample_size_rule():
    """Verify Monte Carlo P1 threshold-optimism slope (~ -2/3) and min-N equivalence rule."""
    mc_path = os.path.join(HERE, "results_v2", "csv", "p1_mc_simulation_fit.csv")
    mn_path = os.path.join(HERE, "results_v2", "csv", "min_sample_size_rule.csv")
    if not (os.path.exists(mc_path) and os.path.exists(mn_path)):
        pytest.skip("Phase 2 T14/T15 CSVs not generated yet")
    mcf = pd.read_csv(mc_path)
    row = mcf[(mcf["Scope"] == "POOLED_ALL_5_REGIMES") & (mcf["Mode"] == "vs_val_tau")].iloc[0]
    assert -0.75 <= float(row["Slope"]) <= -0.60
    assert float(row["R2"]) >= 0.95
    mdf = pd.read_csv(mn_path)
    assert set(mdf["Dataset"]) == {"heart_4site", "pima", "cdc_diabetes", "diabetes_130", "stroke"}
    assert (mdf["Req_EvalRecords"] > 0).all()
    assert (mdf["Req_MinorEvents_PerFold"] > 0).all()
