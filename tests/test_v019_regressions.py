"""Behavioral regressions for Meniscus v0.19.0 depth-growth ambient inference."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from meniscus import Meniscus


def _sim_multitype_counts(M: int = 6, G: int = 400, fc: float = 10.0, soup_mol: float = 300.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.0, 1.0, G)
    base /= base.sum()
    P = []
    for k in range(M):
        pk = base.copy()
        s = k * (G // M)
        e = s + min(30, G // M)
        pk[s:e] *= fc
        pk /= pk.sum()
        P.append(pk)
    P = np.asarray(P)
    p_soup = P.mean(0)
    p_soup /= p_soup.sum()
    rows = []
    for k in range(M):
        d = rng.lognormal(np.log(2000.0), 0.35, max(120, 1200 // M))
        mu_own = d[:, None] * P[k][None, :]
        c = rng.poisson(mu_own * rng.gamma(15.0, 1.0 / 15.0, mu_own.shape))
        if soup_mol > 0.0:
            c = c + rng.poisson(np.broadcast_to(soup_mol * p_soup[None, :], mu_own.shape))
        rows.append(sp.csr_matrix(c.astype(np.float32)))
    return sp.vstack(rows, format="csr"), p_soup


def test_format_nulls_binary_and_log1p_zero_false_ambient_removal():
    """Strictly binary 0/1 and normalize_total+log1p float32 inputs must remove 0.0% ambient counts."""
    X, _ = _sim_multitype_counts(M=6, G=400, fc=10.0, soup_mol=300.0, seed=0)

    X_bin = X.copy()
    X_bin.data[:] = 1.0
    r_bin = Meniscus(device="cpu", seed=0).fit_transform(X_bin, materialize_clean=True)
    rem_bin = 1.0 - float(r_bin["X_clean"].sum()) / float(X_bin.sum())
    assert rem_bin == 0.0, f"Binary 0/1 format null falsely removed {100.0 * rem_bin:.3f}% of entries"

    X_log = X.copy()
    inv_l = (1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1.0)).astype(np.float32)
    X_log = sp.diags(inv_l) @ X_log
    X_log.data = np.log1p(X_log.data).astype(np.float32)
    r_log = Meniscus(device="cpu", seed=0).fit_transform(X_log, materialize_clean=True)
    rem_log = 1.0 - float(r_log["X_clean"].data.astype(np.float64).sum()) / float(X_log.data.astype(np.float64).sum())
    assert float(r_log["ambient_fraction"].max()) == 0.0 and abs(rem_log) < 1e-6, f"log1p float32 format null falsely removed {100.0 * rem_log:.3f}% of mass"


def test_heavy_noise_depth_gradient_null_and_multitype_soup_accuracy():
    """Accurate ~14% recovery on genuine 2D-Poisson 6-type soup and zero false claims on heavy-noise soup-free null."""
    rng = np.random.default_rng(1008)
    G, K, N = 400, 6, 480
    g_base = rng.lognormal(-1.0, 1.8, G)
    g_base /= g_base.sum()
    w = G // (4 * K)
    P = np.tile(g_base, (K, 1))
    for k in range(K):
        P[k, k * w : (k + 1) * w] *= 15.0
    P /= P.sum(axis=1, keepdims=True)
    types = rng.integers(0, K, size=N)
    depths = rng.lognormal(np.log(1400.0), 1.43, size=N)
    mu = depths[:, None] * P[types]
    X_fog = sp.csr_matrix(rng.poisson(mu * rng.gamma(1.0 / 1.2, 1.2, size=mu.shape)).astype(np.float32))
    r_fog = Meniscus(device="cpu", seed=0).fit_transform(X_fog, materialize_clean=True)
    rem_fog = 1.0 - float(r_fog["X_clean"].sum()) / float(X_fog.sum())
    assert rem_fog == 0.0, f"Heavy-noise soup-free null falsely removed {100.0 * rem_fog:.3f}%"

    X, p_soup = _sim_multitype_counts(M=6, G=400, fc=10.0, soup_mol=300.0, seed=0)
    r_ep = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p_soup, materialize_clean=True)
    amb_em = float(r_ep["ambient_fraction"].mean())
    assert 0.08 < amb_em < 0.22, f"Expected accurate 2D-Poisson 6-type soup recovery with empties, got {amb_em:.4f}"


def test_low_count_and_identity_with_empty_profile_do_not_crash():
    """Valid sparse integer count matrices with empty_profile must never crash when outside masks all genes."""
    ep = np.full(20, 1.0 / 20.0, dtype=np.float64)

    X_id = sp.eye(20, format="csr", dtype=np.float32)
    r_id = Meniscus(device="cpu", seed=0).fit_transform(X_id, empty_profile=ep, materialize_clean=True)
    assert float(r_id["ambient_fraction"].mean()) == 0.0

    rng = np.random.default_rng(3)
    X_nb = sp.csr_matrix(rng.integers(0, 3, size=(20, 20)).astype(np.float32))
    r_nb = Meniscus(device="cpu", seed=0).fit_transform(X_nb, empty_profile=ep, materialize_clean=True)
    assert float(r_nb["ambient_fraction"].mean()) == 0.0
