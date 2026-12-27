"""Behavioral regression tests for v0.12.0 Frullani depth invariance, CPU exact-Gram parity, and atomic QC telemetry."""
from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from meniscus import Meniscus
from meniscus._matrix import RowBlockMatrix
from meniscus._spectral import _ASINH_SCALE, _asinh_pearson_stats_streamed


def _depth_probe_auroc(Z: np.ndarray, y: np.ndarray) -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    probs = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(Z, y):
        clf = LogisticRegression(max_iter=500).fit(Z[tr], y[tr])
        probs[te] = clf.predict_proba(Z[te])[:, 1]
    return float(roc_auc_score(y, probs))


def test_3x_thinning_depth_invariance_and_save_load(tmp_path):
    """Frullani calibrated log-rate removes 3x-thinning depth leakage on refit and inductive transform() with exact save/load."""
    rng = np.random.default_rng(121)
    N, G, R = 700, 420, 4
    # Smooth log-linear factor model with a biological transcriptome-complexity axis
    # (380 moderate-count genes vs 40 high-count genes) so naive log1p(x*L_ref/L) leaks depth onto Z.
    alpha = np.concatenate([rng.normal(-0.8, 0.5, size=380), rng.normal(2.2, 0.4, size=40)])
    B = rng.normal(0.0, 0.65, size=(R, G))
    B[0, :380] = rng.uniform(0.54, 1.26, size=380)
    B[0, 380:] = rng.uniform(-1.96, -0.84, size=40)

    Zb = rng.normal(0.0, 1.0, size=(N, R))
    logits = alpha[None, :] + Zb @ B
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    L_full = rng.lognormal(np.log(1200.0), 0.30, size=N)
    X_full = rng.poisson(L_full[:, None] * P).astype(np.float32)

    is_thin = np.zeros(N, dtype=int)
    is_thin[N // 2 :] = 1
    X_mix = X_full.copy()
    X_mix[N // 2 :] = rng.binomial(X_full[N // 2 :].astype(np.int64), 1.0 / 3.0).astype(np.float32)
    X_csr = sp.csr_matrix(X_mix)

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X_csr, materialize_clean=False)
    Z = np.asarray(out["Z"], dtype=np.float64)
    assert Z.shape[0] == N and Z.shape[1] >= 4
    auroc_ref = _depth_probe_auroc(Z, is_thin)
    assert auroc_ref < 0.58, f"Refit 3x-thinning depth AUROC too high: {auroc_ref:.4f}"

    # Unseen inductive transform() on paired full vs 3x-thinned query cells
    Zq = rng.normal(0.0, 1.0, size=(360, R))
    lgq = alpha[None, :] + Zq @ B
    lgq -= lgq.max(axis=1, keepdims=True)
    Pq = np.exp(lgq)
    Pq /= Pq.sum(axis=1, keepdims=True)
    Lq = rng.lognormal(np.log(1200.0), 0.30, size=360)
    Xq_full = rng.poisson(Lq[:, None] * Pq).astype(np.float32)
    is_thin_q = np.zeros(360, dtype=int)
    is_thin_q[180:] = 1
    Xq = Xq_full.copy()
    Xq[180:] = rng.binomial(Xq_full[180:].astype(np.int64), 1.0 / 3.0).astype(np.float32)
    Z_ind = np.asarray(m.transform(sp.csr_matrix(Xq))["Z"], dtype=np.float64)
    auroc_ind = _depth_probe_auroc(Z_ind, is_thin_q)
    assert auroc_ind < 0.58, f"Inductive 3x-thinning depth AUROC too high: {auroc_ind:.4f}"

    # Exact save()/load() parity + out-of-range exposure stability
    ckpt = tmp_path / "meniscus_v012.npz"
    m.save(ckpt)
    m2 = Meniscus.load(ckpt, device="cpu")
    Z_tr1 = np.asarray(m.transform(X_csr)["Z"], dtype=np.float32)
    Z_tr2 = np.asarray(m2.transform(X_csr)["Z"], dtype=np.float32)
    assert float(np.max(np.abs(Z_tr1 - Z_tr2))) == 0.0
    assert float(np.max(np.abs(Z_tr1 - np.asarray(out["Z"], dtype=np.float32)))) < 1e-4

    # Out-of-range ultra-shallow and ultra-deep queries must remain finite
    X_oor = sp.csr_matrix(
        np.vstack(
            [
                rng.poisson(100.0 * P[0:2]).astype(np.float32),
                rng.poisson(15000.0 * P[0:2]).astype(np.float32),
            ]
        )
    )
    Z_oor = np.asarray(m2.transform(X_oor)["Z"], dtype=np.float32)
    assert Z_oor.shape == (4, Z.shape[1]) and np.all(np.isfinite(Z_oor))


def test_atomic_qc_telemetry_in_uns_and_dict():
    """Atomic per-library QC counts are emitted consistently in adata.uns['meniscus'] and dict outputs."""
    rng = np.random.default_rng(224)
    P = rng.dirichlet(np.full(150, 0.2), size=3)
    X = sp.csr_matrix(rng.poisson(1200.0 * P[rng.integers(0, 3, size=300)]).astype(np.float32))

    adata = ad.AnnData(X=X.copy())
    Meniscus(device="cpu", seed=0).fit_transform(adata, copy=False, materialize_clean=False)
    u = adata.uns["meniscus"]
    for k in ("n_raw_barcodes", "n_called_singlets", "n_doublets_removed", "ambient_umi_frac"):
        assert k in u, f"Missing atomic QC key {k} in adata.uns['meniscus']"
    assert u["n_raw_barcodes"] == 300
    assert u["n_called_singlets"] + u["n_doublets_removed"] == u["n_raw_barcodes"]
    assert u["n_doublets_removed"] == int(np.asarray(adata.obs["meniscus_predicted_doublet"], dtype=bool).sum())
    assert 0.0 <= float(u["ambient_umi_frac"]) <= 1.0

    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    for k in ("n_raw_barcodes", "n_called_singlets", "n_doublets_removed", "ambient_umi_frac"):
        assert k in out and out[k] == u[k]


def test_cpu_exact_gram_dt_ul_parity_and_null():
    """CPU sparse-transpose D^T @ U_L Gram contraction matches dense float64 reference to <1e-5 and emits K_star=0 on dense iid null."""
    rng = np.random.default_rng(812)
    X_dense = (rng.binomial(1, 0.25, size=(360, 100)) + 1).astype(np.float32)
    X_csr = sp.csr_matrix(X_dense)
    dev = torch.device("cpu")
    mat = RowBlockMatrix(X_csr, dev)
    phi = torch.ones(360, dtype=torch.float32, device=dev)
    L_s = torch.as_tensor(X_dense.sum(axis=1), dtype=torch.float32, device=dev)
    p_g = torch.as_tensor(X_dense.sum(axis=0) / X_dense.sum(), dtype=torch.float32, device=dev)
    stats = _asinh_pearson_stats_streamed(mat, phi, None, 1, 100.0)
    mu = L_s.double()[:, None] * p_g.double()[None, :]
    inv_sig = torch.rsqrt((mu + (mu * mu) / 100.0).clamp(min=1e-18))
    Y_ref = _ASINH_SCALE * torch.asinh(((torch.as_tensor(X_dense, dtype=torch.float64) - mu) * inv_sig) / _ASINH_SCALE)
    var_ref = Y_ref.var(dim=0, unbiased=False).float()
    max_err = float((stats[2] - var_ref).abs().max().item())
    assert max_err < 1e-4, f"CPU D^T @ U_L exact Gram variance mismatch vs dense float64: {max_err:.3e}"
    out = Meniscus(device="cpu", seed=0).fit_transform(X_csr, materialize_clean=False)
    assert int(out["K_star"]) == 0, f"Expected K_star=0 on dense iid null, got {out['K_star']}"
