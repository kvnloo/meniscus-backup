"""Behavioral regression tests for Meniscus v0.17.0 (PCR-invariant acquisition flow, occupancy UX, provenance, bounded storage)."""
from __future__ import annotations

import warnings
import numpy as np
import scipy.sparse as sp
import anndata as ad
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from meniscus import Meniscus
from meniscus._flow import fit_acquisition_flow
from meniscus._matrix import RowBlockMatrix


def test_flow_pcr_integer_scale_invariance_and_quad_auroc():
    """Exact integer PCR count scaling (40x) preserves acquisition-flow rates and quadratic 3x-thinning depth invariance."""
    rng = np.random.default_rng(170)
    P = rng.dirichlet(np.full(160, 0.25), size=4)
    y = rng.integers(0, 4, size=480)
    L = rng.lognormal(np.log(900.0), 0.3, size=480)
    X_raw = rng.poisson(L[:, None] * P[y]).astype(np.int64)
    is_thin = np.zeros(480, dtype=int)
    is_thin[:240] = 1
    X_raw[:240] = rng.binomial(X_raw[:240], 1.0 / 3.0)
    X_1x = sp.csr_matrix(X_raw.astype(np.float32))
    X_40x = X_1x.copy()
    X_40x.data = X_40x.data * 40.0

    m1 = Meniscus(device="cpu", seed=0)
    o1 = m1.fit_transform(X_1x, materialize_clean=False)
    # Exact mathematical invariance of fit_acquisition_flow under (X, phi) -> (40*X, 40*phi)
    plan = m1.spec_state_["dm_plan"]
    V = m1.spec_state_["V"]
    act = m1.active_genes_
    phi_1 = torch.full((480,), float(m1.phi_s_[0]), dtype=torch.float32)
    z1_f, st1 = fit_acquisition_flow(RowBlockMatrix(X_1x, torch.device("cpu"), active_genes=act), phi_1, plan, V)
    z40_f, st40 = fit_acquisition_flow(RowBlockMatrix(X_40x, torch.device("cpu"), active_genes=act), phi_1 * 40.0, plan, V)
    r1 = st1["rate"].detach().cpu().numpy()
    r40 = st40["rate"].detach().cpu().numpy()
    max_dr = float(np.max(np.abs(r1 - r40)))
    assert max_dr < 1e-5, f"Expected 40x integer-PCR acquisition-flow rates to match 1x within 1e-5, got {max_dr:.4e}"
    np.testing.assert_allclose(z40_f.detach().cpu().numpy(), z1_f.detach().cpu().numpy(), rtol=1e-4, atol=1e-4)

    # End-to-end 40x Meniscus fit preserves quadratic 3x-thinning depth invariance
    m40 = Meniscus(device="cpu", seed=0)
    o40 = m40.fit_transform(X_40x, materialize_clean=False)

    def _quad_auroc(Z: np.ndarray) -> float:
        F = np.hstack([Z, Z * Z])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        pr = np.zeros(len(is_thin))
        for tr, te in skf.split(F, is_thin):
            pr[te] = LogisticRegression(max_iter=500).fit(F[tr], is_thin[tr]).predict_proba(F[te])[:, 1]
        return float(roc_auc_score(is_thin, pr))

    q1 = _quad_auroc(o1["Z"])
    q40 = _quad_auroc(o40["Z"])
    assert abs(q40 - q1) < 0.08 and q40 <= 0.62, f"Expected 40x quadratic thinning AUROC ({q40:.4f}) to match 1x ({q1:.4f})"


def test_occupancy_obs_warning_and_reactive_provenance_h5ad(tmp_path):
    """Exposes obs['meniscus_occupancy'], warns once on >=5% empty droplets (silent on clean data), and chains HDF5-safe provenance."""
    rng = np.random.default_rng(171)
    P = rng.dirichlet(np.full(140, 0.2), size=3)
    y = rng.integers(0, 3, size=240)
    X_cells = sp.csr_matrix(rng.poisson(1200.0 * P[y]).astype(np.float32))

    a_clean = ad.AnnData(X=X_cells.copy())
    a_clean.uns["vernier"] = {"provenance_sha256": "a1b2c3d4e5f6upstream"}
    with warnings.catch_warnings(record=True) as rec_c:
        warnings.simplefilter("always")
        out_c = Meniscus(device="cpu", seed=0).fit_transform(a_clean, copy=True, materialize_clean=False)
    assert "meniscus_occupancy" in out_c.obs.columns
    assert float(out_c.obs["meniscus_occupancy"].min()) == 1.0
    assert len([w for w in rec_c if "empty barcodes" in str(w.message)]) == 0
    u_c = out_c.uns["meniscus"]
    assert u_c["upstream_provenance_sha256"] == "a1b2c3d4e5f6upstream"
    assert isinstance(u_c["meniscus_provenance_sha256"], str) and len(u_c["meniscus_provenance_sha256"]) == 64
    assert u_c["n_occupied_barcodes"] == 240

    fp = tmp_path / "meniscus_prov.h5ad"
    out_c.write_h5ad(fp)
    rd = ad.read_h5ad(fp)
    assert rd.uns["meniscus"]["upstream_provenance_sha256"] == "a1b2c3d4e5f6upstream"
    assert rd.uns["meniscus"]["meniscus_provenance_sha256"] == u_c["meniscus_provenance_sha256"]

    p_soup = P.mean(axis=0)
    X_emp = sp.csr_matrix(rng.poisson(25.0 * p_soup[None, :], size=(960, 140)).astype(np.float32))
    a_mix = ad.AnnData(X=sp.vstack([X_cells, X_emp], format="csr"))
    a_mix.uns["provenance_sha256"] = "top_level_upstream_sha"
    with warnings.catch_warnings(record=True) as rec_m:
        warnings.simplefilter("always")
        out_m = Meniscus(device="cpu", seed=0).fit_transform(a_mix, copy=True, materialize_clean=False)
    emp_warns = [w for w in rec_m if "empty barcodes" in str(w.message)]
    assert len(emp_warns) == 1, f"Expected 1 empty-barcode UserWarning, got {len(emp_warns)}"
    occ_m = out_m.obs["meniscus_occupancy"].to_numpy()
    assert float(occ_m[:240].mean()) > 0.95 and float(occ_m[240:].mean()) < 0.05
    assert out_m.uns["meniscus"]["upstream_provenance_sha256"] == "top_level_upstream_sha"
    assert out_m.uns["meniscus"]["n_occupied_barcodes"] < 300


def test_bounded_sparse_storage_multi_block_and_edge_parity():
    """Bounded sparse doublet/ambient/spectral accumulators match across row-block sizes and handle empty/1-gene edge cases."""
    rng = np.random.default_rng(172)
    P = rng.dirichlet(np.full(100, 0.25), size=3)
    y = rng.integers(0, 3, size=240)
    X = sp.csr_matrix(rng.poisson(700.0 * P[y]).astype(np.float32))

    orig_init = RowBlockMatrix.__init__
    o_single = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=True)

    def _small_blocks(self, *args, **kwargs):
        kwargs["max_block_nnz"] = 4_000
        return orig_init(self, *args, **kwargs)

    RowBlockMatrix.__init__ = _small_blocks
    try:
        o_multi = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=True)
    finally:
        RowBlockMatrix.__init__ = orig_init

    np.testing.assert_allclose(o_multi["Z"], o_single["Z"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(o_multi["doublet_prob"], o_single["doublet_prob"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(o_multi["ambient_fraction"], o_single["ambient_fraction"], rtol=1e-5, atol=1e-5)

    X_1g = sp.csr_matrix(rng.poisson(5.0, size=(80, 1)).astype(np.float32))
    o_1g = Meniscus(device="cpu", seed=0).fit_transform(X_1g, materialize_clean=False)
    assert o_1g["K_star"] == 0 and np.all(np.isfinite(o_1g["doublet_prob"]))
