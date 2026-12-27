"""Behavioral regression tests for v0.14.0 lazy compressed OOR exposure projection and ordered sparse accumulation."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._directmark import directmark_rate_svd
from meniscus._matrix import RowBlockMatrix


def test_lazy_oor_compressed_basis_and_exact_split_save_load_parity(tmp_path):
    """Out-of-range exposure basis compiles lazily only on first OOR query and preserves exact split/singleton/save-load parity."""
    rng = np.random.default_rng(140)
    P = rng.dirichlet(np.full(160, 0.25), size=4)
    y = rng.integers(0, 4, size=240)
    L = rng.lognormal(np.log(800.0), 0.3, size=240)
    X = sp.csr_matrix(rng.poisson(L[:, None] * P[y]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out_fit = m.fit_transform(X, materialize_clean=False)
    Z_ref_before = m.Z_ref_.detach().cpu().numpy().copy()

    # Lazy contract: fit() and in-range transform() must NOT compile the OOR response eagerly
    assert hasattr(m, "_query_response_") and m._query_response_ is None, (
        "Expected lazy _query_response_ attribute initialized to None after fit()"
    )
    Z_in = m.transform(X)["Z"]
    if "flow_state" not in m.spec_state_:
        assert m._query_response_ is None, "In-range transform() should not trigger OOR basis compilation"
    np.testing.assert_allclose(Z_in, out_fit["Z"], rtol=1e-5, atol=1e-5)

    # First out-of-range query (100x and 0.01x exposures) compiles and caches the compressed OOR basis
    X_hi = X.copy()
    X_hi.data = X_hi.data * 100.0
    X_lo = X.copy()
    X_lo.data = X_lo.data * 0.01
    Z_hi = m.transform(X_hi)["Z"]
    assert m._query_response_ is not None, "Expected lazy compressed OOR basis to populate on first OOR query"
    Z_lo = m.transform(X_lo)["Z"]

    # Zero reference drift
    np.testing.assert_array_equal(m.Z_ref_.detach().cpu().numpy(), Z_ref_before)

    # Exact singleton and split-query row independence on both 100x and 0.01x OOR exposures
    for X_q, Z_q in ((X_hi, Z_hi), (X_lo, Z_lo)):
        assert np.all(np.isfinite(Z_q))
        Z_one = m.transform(X_q[:1])["Z"]
        np.testing.assert_allclose(Z_one, Z_q[:1], rtol=1e-5, atol=1e-5)
        Z_split = np.vstack([m.transform(X_q[:80])["Z"], m.transform(X_q[80:])["Z"]])
        np.testing.assert_allclose(Z_split, Z_q, rtol=1e-5, atol=1e-5)

    # Exact save()/load() parity (load keeps lazy None until OOR query, then matches exactly)
    ck = tmp_path / "m_v014.npz"
    m.save(ck)
    m_ld = Meniscus.load(ck, device="cpu")
    assert getattr(m_ld, "_query_response_", "missing") is None
    np.testing.assert_allclose(m_ld.transform(X)["Z"], Z_in, rtol=1e-5, atol=1e-5)
    if "flow_state" not in m_ld.spec_state_:
        assert m_ld._query_response_ is None
    np.testing.assert_allclose(m_ld.transform(X_hi)["Z"], Z_hi, rtol=1e-5, atol=1e-5)
    assert m_ld._query_response_ is not None
    np.testing.assert_allclose(m_ld.transform(X_lo)["Z"], Z_lo, rtol=1e-5, atol=1e-5)


def test_compressed_oor_basis_matches_direct_frullani_quadrature():
    """Compressed OOR exposure basis matches direct pointwise Frullani quadrature to < 1e-5 across extreme exposures."""
    from meniscus._directmark import _compile_frozen_query, _dm_law_pure, _dm_quad_rule, _all_depth_coordinates

    rng = np.random.default_rng(141)
    P = rng.dirichlet(np.full(80, 0.3), size=3)
    X = sp.csr_matrix(rng.poisson(rng.lognormal(np.log(600.0), 0.3, 180)[:, None] * P[rng.integers(0, 3, 180)]).astype(np.float32))
    dev = torch.device("cpu")
    mat = RowBlockMatrix(X, dev)
    phi = torch.ones(180, dtype=torch.float32)
    L = torch.as_tensor(np.asarray(X.sum(1)).ravel(), dtype=torch.float32)
    w = torch.ones(80, dtype=torch.float32)
    res = directmark_rate_svd(mat, phi, L, float(L.median().item()), w, 3, dev, seed=0)
    plan = res["dm_plan"]
    V = res["V"]

    scale, W_u, axes, B_u = _compile_frozen_query(plan, V)
    d_test = torch.tensor([0.5, 5.0, 50_000.0, 500_000.0], dtype=torch.float64)
    U, H_w = _dm_quad_rule(plan["m"], plan["v"], plan["R"], min(float(np.exp(plan["lo"])), 1.0))
    gn_ref, bn_ref = _dm_law_pure(d_test, plan["m"], plan["v"], plan["A"], U, H_w)

    H_u = _all_depth_coordinates(d_test, scale, B_u.shape[0])
    # Compare bias projection H_u @ B_u against exact (bn_ref * m * w_e) @ V
    bias_exact = (bn_ref * (plan["m"] * plan["w_e"])[None, :]) @ V.double()
    bias_comp = H_u @ B_u
    rel_err = float((bias_comp - bias_exact).abs().max().item() / max(float(bias_exact.abs().max().item()), 1.0))
    assert rel_err < 1e-5, f"Compressed OOR bias projection relative error too large: {rel_err:.3e}"
    # Verify compressed gain basis (W_u, axes) matches exact pointwise Frullani gain gn_ref across extreme exposures
    H_g = (H_u @ axes) if axes is not None else H_u
    a0, a1, a2 = plan["A"]
    a_test = a2[None, :] / (a0[None, :] + d_test[:, None] * a1[None, :]).clamp(min=1e-30)
    gain_comp = (H_g @ W_u.T) * (1.0 + a_test)
    gain_err = float((gain_comp - gn_ref).abs().max().item() / max(float(gn_ref.abs().max().item()), 1.0))
    assert gain_err < 1e-5, f"Compressed OOR gain basis relative error too large: {gain_err:.3e}"


def test_ordered_operator_multiblock_and_empty_row_parity():
    """Ordered-run sparse accumulation matches single-block output and handles empty rows cleanly."""
    rng = np.random.default_rng(142)
    P = rng.dirichlet(np.full(100, 0.25), size=3)
    X = rng.poisson(rng.lognormal(np.log(700.0), 0.3, 210)[:, None] * P[rng.integers(0, 3, 210)]).astype(np.float32)
    X[0] = 0.0
    X[105] = 0.0
    X[-1] = 0.0
    X_csr = sp.csr_matrix(X)
    dev = torch.device("cpu")
    phi = torch.ones(210, dtype=torch.float32)
    L = torch.as_tensor(np.maximum(np.asarray(X_csr.sum(1)).ravel(), 1.0), dtype=torch.float32)
    w = torch.ones(100, dtype=torch.float32)

    m1 = RowBlockMatrix(X_csr, dev, max_block_nnz=10_000_000)
    m2 = RowBlockMatrix(X_csr, dev, max_block_nnz=3_000)
    assert len(m1._blocks) == 1 and len(m2._blocks) > 1
    o1 = directmark_rate_svd(m1, phi, L, float(L.median().item()), w, 3, dev, seed=0)
    o2 = directmark_rate_svd(m2, phi, L, float(L.median().item()), w, 3, dev, seed=0)
    err = float(((o1["Z"] @ o1["Z"].T) - (o2["Z"] @ o2["Z"].T)).abs().max().item())
    assert err < 1e-4, f"Ordered multi-block mismatch: {err:.3e}"
