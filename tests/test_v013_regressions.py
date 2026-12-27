"""Behavioral regression tests for v0.13.0 singular-Hessian hardening, multi-block rate-SVD caching, reproducible CSR products, and CPU scoring."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

import meniscus._ambient as amb
from meniscus import Meniscus
from meniscus._directmark import directmark_rate_svd
from meniscus._matrix import RowBlockMatrix
from meniscus._spectral import _build_int32_csr_forward


def test_ambient_singular_hessian_hardening():
    """Ambient EM pace update recovers cleanly without LinAlgError when the Newton Hessian is singular or non-finite."""
    dev = torch.device("cpu")
    levels = amb._Levels(reach=4.0, device=dev)
    B, G, E = 3, 4, levels.E
    t_tab = amb._Tables(
        level=torch.zeros((B, G, E), dtype=torch.float32, device=dev),
        where=torch.zeros((B, G, E), dtype=torch.float32, device=dev),
        slope=torch.zeros((B, G, E), dtype=torch.float32, device=dev),
        exponent=torch.zeros((B, G, 1), dtype=torch.float32, device=dev),
        error=torch.full((B, G, 1), 1.0, dtype=torch.float32, device=dev),
        together=torch.ones(B, dtype=torch.float32, device=dev),
        stray=0.3,
        grows=False,
    )
    orig_og = levels.own_growth

    def _singular_own_growth(*args, **kwargs):
        matrix, vector, squares, weight = orig_og(*args, **kwargs)
        # Force matrix + eye == 0 (exact singular Newton system)
        neg_eye = -torch.eye(B, dtype=torch.float64, device=dev) / (amb.PACE_SPREAD ** 2)
        return neg_eye, vector, squares, weight

    levels.own_growth = _singular_own_growth
    rates = torch.full((B, G, levels.J), 1e-2, dtype=torch.float32, device=dev)
    kind = torch.zeros((B, G), dtype=torch.long, device=dev)
    state = amb._State(
        silent=torch.full((B, 3), 0.3, dtype=torch.float32, device=dev),
        own=torch.full((B, 3, levels.pieces.shape[1]), 1.0 / float(levels.pieces.shape[1]), dtype=torch.float32, device=dev),
        nobody=0.2,
        load=torch.full((E,), 1.0 / float(E), dtype=torch.float32, device=dev),
        agree=torch.tensor([0.5], dtype=torch.float32, device=dev),
        pace=torch.ones(B, dtype=torch.float32, device=dev),
        spread=torch.full((B,), 0.25, dtype=torch.float32, device=dev),
        common=torch.tensor(0.25, dtype=torch.float32, device=dev),
        deviation=torch.zeros((G, E), dtype=torch.float32, device=dev),
    )

    crashed_linalg = False
    out = None
    try:
        out = levels.fit(rates, t_tab, kind, spectra=None, rounds=1, state=state, learn=False)
    except torch.linalg.LinAlgError:
        crashed_linalg = True

    assert not crashed_linalg, "Ambient EM pace update crashed with torch.linalg.LinAlgError on singular Hessian"
    assert out is not None and bool(torch.isfinite(out["state"].pace).all().item())

def test_directmark_multiblock_cache_and_zero_gene_guard():
    """Multi-block Frullani rate SVD matches single-block output and cleanly handles G=0."""
    dev = torch.device("cpu")
    mat0 = RowBlockMatrix(sp.csr_matrix((10, 0), dtype=np.float32), dev)
    r0 = directmark_rate_svd(
        mat0,
        torch.ones(10, dtype=torch.float32),
        torch.ones(10, dtype=torch.float32),
        1.0,
        torch.empty(0, dtype=torch.float32),
        2,
        dev,
        seed=0,
    )
    assert r0["Z"].shape == (10, 0)

    rng = np.random.default_rng(13)
    P = rng.dirichlet(np.full(120, 0.25), size=4)
    y = rng.integers(0, 4, size=240)
    L = rng.lognormal(np.log(600.0), 0.3, size=240)
    X = sp.csr_matrix(rng.poisson(L[:, None] * P[y]).astype(np.float32))
    phi = torch.ones(240, dtype=torch.float32)
    L_t = torch.as_tensor(np.asarray(X.sum(1)).ravel(), dtype=torch.float32)
    w = torch.ones(120, dtype=torch.float32)

    m1 = RowBlockMatrix(X, dev, max_block_nnz=10_000_000)
    m2 = RowBlockMatrix(X, dev, max_block_nnz=5_000)
    assert len(m1._blocks) == 1 and len(m2._blocks) > 1
    out1 = directmark_rate_svd(m1, phi, L_t, float(L_t.median().item()), w, 3, dev, seed=0)
    out2 = directmark_rate_svd(m2, phi, L_t, float(L_t.median().item()), w, 3, dev, seed=0)
    g1 = out1["Z"] @ out1["Z"].T
    g2 = out2["Z"] @ out2["Z"].T
    max_err = float((g1 - g2).abs().max().item())
    assert max_err < 1e-4, f"Multi-block cached directmark mismatch vs single-block: {max_err:.3e}"


def test_csr_mm_parity_and_edge_cases():
    """_csr_mm matches dense matrix multiplication across normal, empty-row, zero-nnz, and zero-row matrices."""
    from meniscus._spectral import _csr_mm
    rng = np.random.default_rng(7)
    rows = torch.tensor([0, 0, 2, 2], dtype=torch.int32)
    cols = torch.tensor([0, 3, 1, 2], dtype=torch.int32)
    vals = torch.tensor([1.5, -2.0, 0.75, 4.25], dtype=torch.float64)
    A_csr = _build_int32_csr_forward(rows, cols, vals, 4, 5)
    rhs = torch.as_tensor(rng.normal(size=(5, 3)), dtype=torch.float64)
    A_dense = A_csr.to_dense()
    np.testing.assert_allclose(_csr_mm(A_csr, rhs).numpy(), (A_dense @ rhs).numpy(), rtol=1e-12, atol=1e-12)

    A_zero = _build_int32_csr_forward(
        torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.float64), 3, 5
    )
    np.testing.assert_allclose(_csr_mm(A_zero, rhs).numpy(), np.zeros((3, 3)))

    A_empty = _build_int32_csr_forward(
        torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.float64), 0, 5
    )
    assert _csr_mm(A_empty, rhs).shape == (0, 3)


def test_cpu_whole_fit_deterministic_repeatability():
    """CPU compressed scoring & shared-index fit produces bit-exact deterministic outputs across repeats."""
    rng = np.random.default_rng(130)
    P = rng.dirichlet(np.full(140, 0.2), size=3)
    X = sp.csr_matrix(rng.poisson(1000.0 * P[rng.integers(0, 3, size=240)]).astype(np.float32))
    o1 = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    o2 = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    np.testing.assert_array_equal(o1["Z"], o2["Z"])
    np.testing.assert_array_equal(o1["doublet_prob"], o2["doublet_prob"])
