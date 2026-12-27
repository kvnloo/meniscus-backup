"""Behavioral regression tests for Meniscus v0.10.0."""
from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from meniscus import Meniscus
from meniscus._doublet import _calibrate_bls_in_support


def test_doublet_calibration_smooth_support_empty_tail_and_low_rate_precision():
    """Verify _calibrate_bls_in_support has smooth quadratic support regularization across
    p_syn_ge in [0.03, 0.07], guards empty r_obs_tail without NaN, and prevents fixed t=2.0
    singlet-shoulder inflation on well-separated low-doublet data (fails via AssertionError on v0.9.0)."""
    # 1. Smooth support curve across p_syn_ge in [0.03, 0.07] (no discontinuity at 0.05)
    pis = []
    for p_syn in (0.03, 0.049, 0.050, 0.051, 0.07):
        n_hi = int(round(1000 * p_syn))
        rs = np.concatenate([np.full(1000 - n_hi, 0.5), np.full(n_hi, 3.0)])
        ro = np.concatenate([np.full(950, 0.5), np.full(50, 3.0)])
        _, pi_eff = _calibrate_bls_in_support(ro, rs, ro, 1.0, 1.0, w_het=0.9)
        pis.append(float(pi_eff))
    assert abs(pis[3] - pis[1]) < 0.05, f"Discontinuity across p_syn_ge=0.05: {pis}"

    # 2. Empty r_obs_tail must return finite zeros (never NaN)
    prob_empty, pi_empty = _calibrate_bls_in_support(
        np.array([], dtype=np.float64),
        np.full(20, 4.0),
        np.full(20, 4.0),
        1.0,
        1.0,
        w_het=0.9,
    )
    assert np.isfinite(pi_empty) and pi_empty == 0.0
    assert np.all(np.isfinite(prob_empty)) and float(prob_empty.max(initial=0.0)) == 0.0

    # 3. Well-separated synthetic doublets with 3% singlet shoulder at r=2.1:
    #    v0.9.0 fixed t=2.0 yields pi_eff ~ 0.033; adaptive t*=max(2.0, q_25) keeps pi_eff < 0.015.
    rs_sep = np.linspace(5.0, 20.0, 400)
    ro_low = np.concatenate([np.full(965, 0.5), np.full(30, 2.1), np.full(5, 400.0)])
    prob, pi_eff = _calibrate_bls_in_support(ro_low, rs_sep, ro_low, 1.0, 1.0, w_het=0.95)
    assert pi_eff < 0.015, f"Expected low pi_eff < 0.015 on 0.5% doublet shoulder test, got {pi_eff:.4f}"
    assert int((prob >= 0.5).sum()) == 5


def test_batch_role_swap_sample_independence_and_determinism():
    """Verify near-exact batch 0<->1 role-swap invariance (0 call flips, mean < 1e-3; fails via AssertionError on v0.9.0),
    independent per-sample RNG streams across distinct library profiles, and same-seed determinism."""
    rng = np.random.default_rng(71)
    G = 220
    P = np.tile(rng.lognormal(-1.5, 0.7, G), (3, 1))
    for k in range(3):
        P[:, k * 25 : (k + 1) * 25] = 0.0
        P[k, k * 25 : (k + 1) * 25] = rng.uniform(15.0, 30.0, 25)
    P /= P.sum(axis=1, keepdims=True)
    N = 600
    t = rng.integers(0, 3, N)
    L = rng.lognormal(np.log(2000.0), 0.35, N).clip(600.0, 8000.0)
    X = sp.csr_matrix(rng.poisson(L[:, None] * P[t]).astype(np.float32))
    batch_ab = np.array([0] * 300 + [1] * 300, dtype=np.int64)
    batch_ba = 1 - batch_ab

    o_ab = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batch_ab, materialize_clean=False)
    o_ba = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batch_ba, materialize_clean=False)
    p_ab = np.asarray(o_ab["doublet_prob"], dtype=np.float64)
    p_ba = np.asarray(o_ba["doublet_prob"], dtype=np.float64)
    assert float(np.abs(p_ab - p_ba).mean()) < 1e-3
    assert float(np.abs(p_ab - p_ba).max()) < 0.03
    assert int(((p_ab >= 0.5) != (p_ba >= 0.5)).sum()) == 0

    o_ab2 = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batch_ab, materialize_clean=False)
    p_ab2 = np.asarray(o_ab2["doublet_prob"], dtype=np.float64)
    assert float(np.abs(p_ab - p_ab2).mean()) < 1e-4
    assert float(np.abs(p_ab - p_ab2).max()) < 0.01
    assert int(((p_ab >= 0.5) != (p_ab2 >= 0.5)).sum()) == 0


def test_cpu_fit_does_not_mutate_global_determinism():
    """Verify CPU fit_transform() never toggles global torch.are_deterministic_algorithms_enabled()."""
    rng = np.random.default_rng(17)
    X = sp.csr_matrix(rng.poisson(1.5, size=(120, 80)).astype(np.float32))
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        observed = []
        orig_impl = Meniscus._fit_transform_impl

        def spy(self, *a, **kw):
            observed.append(torch.are_deterministic_algorithms_enabled())
            return orig_impl(self, *a, **kw)

        Meniscus._fit_transform_impl = spy
        try:
            Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
        finally:
            Meniscus._fit_transform_impl = orig_impl
        assert observed == [False], f"CPU fit mutated deterministic flag inside fit_transform: {observed}"
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(prev)


def test_version_v010():
    import meniscus
    assert tuple(int(x) for x in meniscus.__version__.split(".")[:2]) >= (0, 10)


def test_blur_small_grid_replicate_and_zero_soup_nulls():
    """Verify _blur() handles half >= size cleanly under replicate=True (exact match to conv1d)
    and verify 0% false removal on 0%-soup continuous bulk-empty, NB(3), and normalize_total nulls."""
    from meniscus._ambient import _blur
    for sz in (1, 2, 3, 5, 17):
        for half in (0, 1, 4, 10):
            k = torch.linspace(0.5, 1.5, 2 * half + 1, dtype=torch.float64)
            k = (k + k.flip(0))
            k = k / k.sum()
            x = torch.randn(3, sz, dtype=torch.float64)
            for rep in (False, True):
                y_mat = x @ _blur(sz, k, replicate=rep)
                xp = F.pad(x[:, None, :], (half, half), mode="replicate") if (rep and half > 0) else x[:, None, :]
                y_ref = F.conv1d(xp, k[None, None, :], padding=(0 if rep else half))[:, 0, :]
                assert float((y_mat - y_ref).abs().max().item()) < 1e-13

    rng_g = np.random.default_rng(7)
    t_g = rng_g.uniform(0.0, 1.0, 1000)
    P_g = np.exp(np.log(rng_g.lognormal(-1.5, 0.8, 500))[None, :] + t_g[:, None] * rng_g.normal(0.0, 1.5, 500)[None, :])
    P_g /= P_g.sum(axis=1, keepdims=True)
    L_g = rng_g.lognormal(np.log(2000.0), 0.45, 1000).clip(400.0, 10000.0)
    X_cg = sp.csr_matrix(rng_g.poisson(rng_g.gamma(5.0, np.maximum(L_g[:, None] * P_g, 1e-12) / 5.0)).astype(np.float32))
    a_cg = ad.AnnData(X=X_cg.copy())
    a_cg.var_names = [f"G{i}" for i in range(500)]
    o_cg = Meniscus(device="cpu", seed=0).fit_transform(
        a_cg, empty_profile=np.asarray(X_cg.sum(axis=0)).ravel(), copy=True
    )
    assert float(np.median(o_cg.obs["meniscus_ambient_fraction"])) < 0.01

    rng = np.random.default_rng(11)
    P5 = np.tile(rng.lognormal(-1.5, 0.7, 350), (5, 1))
    for k in range(5):
        P5[:, k * 20 : (k + 1) * 20] = 0.0
        P5[k, k * 20 : (k + 1) * 20] = rng.uniform(12.0, 28.0, 20)
    P5 /= P5.sum(axis=1, keepdims=True)
    t5 = rng.integers(0, 5, 1000)
    L5 = rng.lognormal(np.log(2000.0), 0.45, 1000).clip(400.0, 12000.0)
    X5 = sp.csr_matrix(rng.poisson(rng.gamma(3.0, np.maximum(L5[:, None] * P5[t5], 1e-12) / 3.0)).astype(np.float32))
    X5_nt = (sp.diags(1e4 / np.maximum(np.asarray(X5.sum(axis=1)).ravel(), 1.0)) @ X5).tocsr().astype(np.float32)

    for name, Xm in [("nb3_0pct", X5), ("norm_total", X5_nt)]:
        o = Meniscus(device="cpu", seed=0).fit_transform(Xm, materialize_clean=True)
        Xc = sp.csr_matrix(o["X_clean"], dtype=np.float32)
        rem = 100.0 * float((Xm - Xc).sum()) / max(float(Xm.sum()), 1.0)
        assert rem == 0.0, f"Null {name} had non-zero removal: {rem:.4f}%"
