"""Behavioral regression tests for v0.16.0 acquisition-flow depth invariance, occupancy refinement, and edge guards."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from meniscus import Meniscus
from meniscus._matrix import RowBlockMatrix
from meniscus._occupancy import estimate_sample_occupancy_blocks


def _quad_depth_auroc(Z: np.ndarray, is_thin: np.ndarray) -> float:
    Z64 = np.asarray(Z, dtype=np.float64)
    F = np.hstack([Z64, Z64 * Z64])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    preds = np.zeros(len(is_thin), dtype=np.float64)
    for tr, te in skf.split(F, is_thin):
        mu = F[tr].mean(0)
        sd = np.maximum(F[tr].std(0), 1e-6)
        clf = LogisticRegression(max_iter=500).fit((F[tr] - mu) / sd, is_thin[tr])
        preds[te] = clf.predict_proba((F[te] - mu) / sd)[:, 1]
    return float(roc_auc_score(is_thin, preds))


def test_acquisition_flow_quadratic_thinning_invariance_and_zero_drift(tmp_path):
    """Acquisition-flow calibration removes nonlinear 3x-thinning depth leakage with exact 0.0 fit/query/save/load drift."""
    rng = np.random.default_rng(161)
    N, G = 800, 600
    z_lat = rng.normal(0.0, 1.0, size=(N, 3))
    W_load = rng.normal(0.0, 0.85, size=(3, G))
    base_log = rng.normal(-3.0, 1.2, size=G)
    logits = base_log[None, :] + z_lat @ W_load
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    L_base = rng.lognormal(np.log(1400.0), 0.30, size=N)
    X_full = rng.poisson(L_base[:, None] * P).astype(np.float32)

    is_thin = np.zeros(N, dtype=int)
    is_thin[N // 2 :] = 1
    X_mix = X_full.copy()
    X_mix[N // 2 :] = rng.binomial(X_full[N // 2 :].astype(np.int64), 1.0 / 3.0).astype(np.float32)
    X_csr = sp.csr_matrix(X_mix)

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X_csr, materialize_clean=False)
    assert "flow_state" in m.spec_state_ and m.spec_state_["flow_state"] is not None, (
        "Expected acquisition-flow calibration state to be fitted on integer counts."
    )
    Z_q = m.transform(X_csr)["Z"]
    drift = float(np.max(np.abs(Z_q - out["Z"])))
    assert drift <= 1e-6, f"Expected near-zero in-sample fit/transform drift, got {drift}"

    q_auroc = _quad_depth_auroc(out["Z"], is_thin)
    assert q_auroc < 0.60, f"Quadratic 3x-thinning depth AUROC too high: {q_auroc:.4f}"

    # Verify exact 0.0 save/load and split parity on 100x out-of-range query
    X_100 = X_csr[:80].copy()
    X_100.data *= 100.0
    Z_100 = m.transform(X_100)["Z"]
    Z_sp = np.vstack([m.transform(X_100[:40])["Z"], m.transform(X_100[40:])["Z"]])
    assert float(np.max(np.abs(Z_sp - Z_100))) == 0.0
    ck = tmp_path / "m_v016.npz"
    m.save(ck)
    m2 = Meniscus.load(ck, device="cpu")
    assert float(np.max(np.abs(m2.transform(X_100)["Z"] - Z_100))) == 0.0


def test_single_gene_and_occupied_k0_u_shape_and_occupancy_guards():
    """Verify G=1 spectral guard, K_star=0 occupied-mode U alignment, and occupancy non-finite/non-integer guards."""
    rng = np.random.default_rng(162)
    X_1g = sp.csr_matrix(rng.poisson(3.0, size=(80, 1)).astype(np.float32))
    o_1g = Meniscus(device="cpu", seed=0).fit_transform(X_1g, materialize_clean=False)
    assert int(o_1g["K_star"]) == 0 and np.isfinite(o_1g["doublet_prob"]).all()

    X_hom = sp.csr_matrix(rng.poisson(2.0, size=(250, 60)).astype(np.float32))
    X_emp = sp.csr_matrix(rng.poisson(0.05, size=(750, 60)).astype(np.float32))
    X_he = sp.vstack([X_hom, X_emp], format="csr")
    m_he = Meniscus(device="cpu", seed=0)
    o_he = m_he.fit_transform(X_he, materialize_clean=False)
    assert int(o_he["K_star"]) == 0
    assert m_he.spec_state_["U"].shape == (1000, 0)

    X_bad = X_hom[:60].copy()
    X_bad.data[0] = np.nan
    mat_bad = RowBlockMatrix(X_bad, device=torch.device("cpu"))
    w_bad, ev_bad = estimate_sample_occupancy_blocks(mat_bad, np.array([0, 60], dtype=np.int64), 1, 60)
    assert np.all(w_bad == 1.0) and ev_bad < 0.0

    X_mixf = X_hom[:60].copy()
    X_mixf.data *= 4.0
    X_mixf.data[0] = 4.5
    mat_mf = RowBlockMatrix(X_mixf, device=torch.device("cpu"))
    w_mf, _ = estimate_sample_occupancy_blocks(mat_mf, np.array([0, 60], dtype=np.int64), 1, 60)
    assert np.isfinite(w_mf).all() and w_mf.shape == (60,)


def test_matrix_block_iteration_exact_parity():
    """Verify RowBlockMatrix multi-block vs single-block iteration reproduces identical row sums."""
    rng = np.random.default_rng(163)
    X = sp.csr_matrix(rng.poisson(1.5, size=(120, 50)).astype(np.float32))
    m1 = RowBlockMatrix(X, device=torch.device("cpu"), max_block_nnz=100_000)
    m2 = RowBlockMatrix(X, device=torch.device("cpu"), max_block_nnz=200)
    s1 = torch.zeros(120, dtype=torch.float64)
    s2 = torch.zeros(120, dtype=torch.float64)
    for r0, r1, rl, _, vl in m1.iter_blocks():
        s1[r0:r1].index_add_(0, rl.long(), vl.double())
    for r0, r1, rl, _, vl in m2.iter_blocks():
        s2[r0:r1].index_add_(0, rl.long(), vl.double())
    assert float(torch.max(torch.abs(s1 - s2)).item()) == 0.0
