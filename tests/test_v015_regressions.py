"""Behavioral regression tests for v0.15.0 unsupervised per-sample droplet occupancy and over-called empty robustness."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from meniscus import Meniscus


def test_overcalled_empty_droplet_doublet_recovery():
    """Over-called empty droplets mixed at 2:1 into a multi-lineage library preserve high doublet recovery with <= 1% empty FPs."""
    rng = np.random.default_rng(151)
    G = 400
    P = np.full((4, G), 0.1, dtype=np.float64)
    for k in range(4):
        P[k, k * 50 : (k + 1) * 50] = rng.uniform(8.0, 20.0, size=50)
    P /= P.sum(axis=1, keepdims=True)
    p_soup = P.mean(axis=0)

    n_sng, n_dbl, n_emp = 600, 60, 3000
    y_sng = rng.integers(0, 4, size=n_sng)
    L_sng = rng.lognormal(np.log(1800.0), 0.25, size=n_sng)
    X_sng = rng.poisson(L_sng[:, None] * P[y_sng]).astype(np.float32)

    d1 = rng.integers(0, 4, size=n_dbl)
    d2 = (d1 + rng.integers(1, 4, size=n_dbl)) % 4
    L1 = rng.lognormal(np.log(1800.0), 0.25, size=n_dbl)
    L2 = rng.lognormal(np.log(1800.0), 0.25, size=n_dbl)
    X_dbl = rng.poisson(L1[:, None] * P[d1] + L2[:, None] * P[d2]).astype(np.float32)

    L_emp = rng.lognormal(np.log(35.0), 0.45, size=n_emp).clip(5.0, 120.0)
    X_emp = rng.poisson(L_emp[:, None] * p_soup[None, :]).astype(np.float32)

    X_all = sp.csr_matrix(np.vstack([X_sng, X_dbl, X_emp]))
    out = Meniscus(device="cpu", seed=0).fit_transform(X_all, materialize_clean=False)
    pred = np.asarray(out["doublet_prob"]) >= 0.5
    tp = int(pred[n_sng : n_sng + n_dbl].sum())
    fp_sng = int(pred[:n_sng].sum())
    fp_emp = int(pred[n_sng + n_dbl :].sum())
    f1 = (2.0 * tp) / max(2 * tp + fp_sng + fp_emp + (n_dbl - tp), 1)
    assert tp >= int(0.70 * n_dbl) and f1 >= 0.70, (
        f"Over-called empty doublet recovery collapsed: tp={tp}/{n_dbl}, fp_sng={fp_sng}, fp_emp={fp_emp}, f1={f1:.4f}"
    )
    assert fp_emp <= max(5, int(0.01 * n_emp)), f"Too many false doublets on empty droplets: {fp_emp}/{n_emp}"


def test_pcr_40x_scale_invariance_and_clean_thinned_preservation():
    """Exact integer PCR scaling yields identical occupancy weights and genuinely thinned intact cells are preserved."""
    from meniscus._occupancy import estimate_sample_occupancy

    rng = np.random.default_rng(152)
    G = 250
    P = np.full((3, G), 0.1, dtype=np.float64)
    for k in range(3):
        P[k, k * 40 : (k + 1) * 40] = rng.uniform(10.0, 22.0, size=40)
    P /= P.sum(axis=1, keepdims=True)
    p_soup = P.mean(axis=0)

    n_c, n_e = 300, 600
    yc = rng.integers(0, 3, size=n_c)
    Xc = rng.poisson(rng.lognormal(np.log(1500.0), 0.25, n_c)[:, None] * P[yc]).astype(np.float32)
    Xe = rng.poisson(rng.lognormal(np.log(40.0), 0.35, n_e).clip(8.0, 120.0)[:, None] * p_soup[None, :]).astype(np.float32)
    X_1x = sp.csr_matrix(np.vstack([Xc, Xe]))
    X_40x = X_1x.copy()
    X_40x.data = X_40x.data * 40.0

    dev = torch.device("cpu")
    w_1x, ev_1x = estimate_sample_occupancy(X_1x, dev)
    w_40x, ev_40x = estimate_sample_occupancy(X_40x, dev)
    assert ev_1x > 0.0 and float(w_1x[:n_c].mean()) > 0.95 and float(w_1x[n_c:].mean()) < 0.05
    np.testing.assert_allclose(w_40x, w_1x, rtol=0.0, atol=1e-12)
    assert abs(ev_40x - ev_1x) < 1e-10

    X_half_thin = Xc.copy()
    X_half_thin[n_c // 2 :] = rng.binomial(X_half_thin[n_c // 2 :].astype(np.int64), 0.2).astype(np.float32)
    w_thin, _ = estimate_sample_occupancy(sp.csr_matrix(X_half_thin), dev)
    assert float((w_thin < 0.5).mean()) < 0.05, f"False rejection of thinned intact cells: {(w_thin < 0.5).mean():.3f}"


def test_multibatch_per_sample_occupancy_and_hostile_edge_cases():
    """Per-sample occupancy isolates empties in one batch without touching clean batches and handles hostile inputs cleanly."""
    from meniscus._occupancy import estimate_sample_occupancy

    rng = np.random.default_rng(153)
    G = 200
    P = np.full((3, G), 0.1, dtype=np.float64)
    for k in range(3):
        P[k, k * 35 : (k + 1) * 35] = rng.uniform(10.0, 22.0, size=35)
    P /= P.sum(axis=1, keepdims=True)
    p_soup = P.mean(axis=0)

    Xb0 = rng.poisson(rng.lognormal(np.log(1500.0), 0.25, 200)[:, None] * P[rng.integers(0, 3, 200)]).astype(np.float32)
    Xb1_c = rng.poisson(rng.lognormal(np.log(1500.0), 0.25, 200)[:, None] * P[rng.integers(0, 3, 200)]).astype(np.float32)
    Xb1_e = rng.poisson(rng.lognormal(np.log(40.0), 0.35, 500).clip(8.0, 120.0)[:, None] * p_soup[None, :]).astype(np.float32)
    X2 = sp.csr_matrix(np.vstack([Xb0, Xb1_c, Xb1_e]))
    batches = np.array(["B0"] * 200 + ["B1"] * 700)
    dev = torch.device("cpu")
    w2, _ = estimate_sample_occupancy(X2, dev, sample_idx=batches)
    assert float(w2[:200].min()) > 0.99, f"Clean batch B0 altered: min={w2[:200].min():.4f}"
    assert float(w2[200:400].mean()) > 0.95 and float(w2[400:].mean()) < 0.05

    a2 = ad.AnnData(X=X2, obs=pd.DataFrame({"batch": batches}, index=[f"c{i}" for i in range(X2.shape[0])]))
    o2 = Meniscus(device="cpu", seed=0).fit_transform(a2, batch_key="batch", materialize_clean=False)
    assert np.all(np.isfinite(o2.obsm["X_meniscus"]))
    assert int((np.asarray(o2.obs["meniscus_doublet_prob"])[400:] >= 0.5).sum()) <= 3

    for X_edge in [
        sp.csr_matrix((0, 50), dtype=np.float32),
        sp.csr_matrix((60, 50), dtype=np.float32),
        sp.csr_matrix((60, 0), dtype=np.float32),
        sp.csr_matrix(np.eye(50, dtype=np.float32) * 100.0),
        sp.csr_matrix(rng.uniform(0.1, 2.5, (60, 50)).astype(np.float32)),
        sp.csr_matrix((rng.random((80, 60)) < 0.15).astype(np.float32)),
    ]:
        we, _ = estimate_sample_occupancy(X_edge, dev)
        assert len(we) == X_edge.shape[0] and np.all(np.isfinite(we))
