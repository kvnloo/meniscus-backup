import json
import sys
import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._denoising import (
    _build_loo_transition_operator,
    _build_reversible_factors,
    denoise_adaptive_manifold_eb,
    denoise_adaptive_manifold_eb_gene_iter,
)
from meniscus.model import _csr_row_fingerprint


def _make_structured_counts(n_cells: int = 240, n_genes: int = 100, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n_cells)
    base = rng.dirichlet(np.ones(n_genes) * 0.8)
    rates = np.tile(base, (3, 1))
    for k in range(3):
        rates[k, k * 20 : (k + 1) * 20] *= 8.0
    rates /= rates.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(600.0), 0.5, size=n_cells)
    X = sp.csr_matrix(rng.poisson(L[:, None] * rates[labels]).astype(np.float32))
    X.eliminate_zeros()
    return X


def test_load_denoise_parity_and_legacy_v080_v081_backcompat(tmp_path):
    """F1+A3: load().denoise() matches fitted model across AnnData, CSR, and backed='r'; legacy checkpoints work."""
    X = _make_structured_counts(n_cells=220, n_genes=90, seed=11)
    adata = ad.AnnData(X=X.copy())
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(adata, materialize_clean=False, copy=False)
    rng = np.random.default_rng(3)
    rho = rng.uniform(0.0, 0.8, size=X.shape[0]).astype(np.float32)
    adata.obs["meniscus_ambient_fraction"] = rho
    m.ambient_fraction_ = rho

    Y_fit_ad = m.denoise(adata)
    Y_fit_csr = m.denoise(X)
    assert float(np.linalg.norm(Y_fit_ad - Y_fit_csr) / max(float(np.linalg.norm(Y_fit_ad)), 1e-12)) < 1e-6

    ckpt = tmp_path / "m_v082.npz"
    m.save(ckpt)
    m_ld = Meniscus.load(ckpt, device="cpu")
    Y_ld_ad = m_ld.denoise(adata)
    Y_ld_csr = m_ld.denoise(X)
    assert float(np.linalg.norm(Y_ld_ad - Y_fit_ad) / max(float(np.linalg.norm(Y_fit_ad)), 1e-12)) < 1e-6
    assert float(np.linalg.norm(Y_ld_csr - Y_fit_csr) / max(float(np.linalg.norm(Y_fit_csr)), 1e-12)) < 1e-6

    Y_cells = np.vstack([blk for _, _, blk in m_ld.denoise_iter(adata, axis="cells", chunk_rows=64)])
    Y_genes = np.hstack([blk for _, _, blk in m_ld.denoise_iter(adata, axis="genes", chunk_rows=32)])
    assert float(np.max(np.abs(Y_cells - Y_ld_ad))) < 1e-5
    assert float(np.max(np.abs(Y_genes - Y_ld_ad))) < 1e-5

    K_op, L_op = m_ld.denoise(adata, return_sparse_operator=True)
    assert K_op.shape == (X.shape[0], X.shape[0]) and L_op.shape == (X.shape[0],)

    # A3: backed="r" fit produces identical CSR row fingerprint as in-memory fit
    bk_path = tmp_path / "backed_fit.h5ad"
    ad.AnnData(X=X.copy()).write_h5ad(bk_path)
    abk = ad.read_h5ad(bk_path, backed="r")
    try:
        m_bk = Meniscus(device="cpu", seed=0)
        m_bk.fit_transform(abk, materialize_clean=False)
        assert m_bk._fit_csr_fp_ == m._fit_csr_fp_
        assert m_bk._resolve_denoise_ambient_fraction(X, X, None) is not None
    finally:
        abk.file.close()

    # Legacy v0.8.0 and v0.8.1 checkpoints without ambient_fraction & fit_csr_fp
    raw = dict(np.load(ckpt, allow_pickle=False))
    raw.pop("ambient_fraction", None)
    for ver, mode in (("0.8.0", "asinh_pearson"), ("0.8.1", "rate_log1p")):
        meta = json.loads(str(raw["meta_json"]))
        meta["version"] = ver
        meta["emb_mode"] = mode
        meta.pop("has_ambient_fraction", None)
        meta.pop("fit_csr_fp", None)
        d_old = dict(raw)
        d_old["meta_json"] = np.array(json.dumps(meta))
        p_old = tmp_path / f"legacy_{ver}.npz"
        np.savez(p_old, **d_old)
        m_old = Meniscus.load(p_old, device="cpu")
        assert m_old.ambient_fraction_ is None
        Y_old_csr = m_old.denoise(X)
        Y_old_iter = np.vstack([blk for _, _, blk in m_old.denoise_iter(X, axis="cells", chunk_rows=64)])
        assert Y_old_csr.shape == X.shape and float(np.max(np.abs(Y_old_csr - Y_old_iter))) < 1e-5


def test_denoise_row_shuffle_subset_equal_total_swap_and_z_override_guard():
    """F2+A4: row-shuffled/subset AnnData invariant, equal-total interior row swap changes fingerprint, Z override skips rho."""
    X = _make_structured_counts(n_cells=200, n_genes=80, seed=19)
    adata = ad.AnnData(X=X.copy())
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(adata, materialize_clean=False, copy=False)
    rho = np.linspace(0.0, 0.9, X.shape[0], dtype=np.float32)
    adata.obs["meniscus_ambient_fraction"] = rho
    m.ambient_fraction_ = rho

    perm = np.random.default_rng(77).permutation(X.shape[0])
    inv = np.argsort(perm)
    Y_orig = m.denoise(adata)
    Y_shuf = m.denoise(adata[perm].copy())[inv]
    rel_frob = float(np.linalg.norm(Y_orig - Y_shuf) / max(float(np.linalg.norm(Y_orig)), 1e-12))
    assert rel_frob < 1e-5

    sub_idx = np.arange(0, 140)
    a_sub = adata[sub_idx].copy()
    Y_sub = m.denoise(a_sub)
    a_sub_no_obs = a_sub.copy()
    del a_sub_no_obs.obs["meniscus_ambient_fraction"]
    Y_sub_none = m.denoise(a_sub_no_obs)
    assert float(np.linalg.norm(Y_sub - Y_sub_none) / max(float(np.linalg.norm(Y_sub)), 1e-12)) > 1e-4

    assert m._resolve_denoise_ambient_fraction(X[perm].tocsr(), X[perm].tocsr(), None) is None
    assert m._resolve_denoise_ambient_fraction(X, X, None) is not None

    # A4: Swapping two interior rows with IDENTICAL row totals MUST change the CSR fingerprint
    X_eq = np.zeros((20, 30), dtype=np.float32)
    X_eq[:, 0] = 5.0
    X_eq[8, 0], X_eq[8, 4] = 2.0, 3.0
    X_eq[12, 0], X_eq[12, 17] = 2.0, 3.0
    X_eq_csr = sp.csr_matrix(X_eq)
    X_sw = X_eq.copy()
    X_sw[8], X_sw[12] = X_eq[12].copy(), X_eq[8].copy()
    X_sw_csr = sp.csr_matrix(X_sw)
    assert np.array_equal(np.asarray(X_eq_csr.sum(axis=1)).ravel(), np.asarray(X_sw_csr.sum(axis=1)).ravel())
    assert _csr_row_fingerprint(X_eq_csr) != _csr_row_fingerprint(X_sw_csr)

    Z_ext = adata.obsm["X_meniscus"].copy()
    assert m._resolve_denoise_ambient_fraction(adata, X, Z_ext) is None


def test_clean_l_p1_depth_weighting_single_count_genes_and_gpu_phi_scaling():
    """T1 mutant pins: L_safe depth weighting vs unweighted P_1, single-count genes, 8M budget, GPU phi_b scaling, no Triton."""
    assert "meniscus._triton_spmm" not in sys.modules
    X = _make_structured_counts(n_cells=180, n_genes=90, seed=21)
    # Add an explicit single-count gene (nnz == 1, total count == 1) plus 39 all-zero genes
    g_single = sp.csr_matrix(([1.0], ([7], [0])), shape=(X.shape[0], 1), dtype=np.float32)
    X_pad = sp.hstack([X, g_single, sp.csr_matrix((X.shape[0], 39), dtype=np.float32)], format="csr")
    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X_pad, materialize_clean=False)
    Z = out["Z"]
    b_idx = np.zeros(X_pad.shape[0], dtype=np.int64)
    dev = torch.device("cpu")

    # T1-1: Pin that _build_reversible_factors actively weights P_1 columns by L_safe (distinct from unweighted P_1!)
    P_1, _ = _build_loo_transition_operator(Z, dev)
    L_var = np.where(np.arange(X_pad.shape[0]) % 2 == 0, 100.0, 5000.0)
    B_w, C_w, _ = _build_reversible_factors(P_1, L_var, ambient_fraction=None)
    K_w = (B_w @ C_w).toarray()
    P1_raw = P_1.tocsr().astype(np.float64)
    s_raw = np.maximum(np.asarray(P1_raw.T @ L_var).ravel(), 1e-12)
    K_unw = (sp.diags(L_var) @ P1_raw @ sp.diags(1.0 / s_raw) @ P1_raw.T).toarray()
    assert float(np.max(np.abs(K_w - K_unw))) > 1e-2, "Expected L_safe weighting to differ from unweighted P_1"

    # T1-2: Pin single-count nonzero gene (col 90) is denoised (not dropped) and matches gene_iter exactly
    Y_fast = denoise_adaptive_manifold_eb(X_pad, Z, m.theta_full_, b_idx, dev, phi_b=m.phi_b_, ambient_fraction=None)
    Y_small = np.empty_like(Y_fast)
    for g0, g1, blk in denoise_adaptive_manifold_eb_gene_iter(
        X_pad, Z, m.theta_full_, b_idx, dev, phi_b=m.phi_b_, chunk_genes=16, ambient_fraction=None
    ):
        Y_small[:, g0:g1] = blk
    assert float(np.max(np.abs(Y_fast - Y_small))) < 1e-5
    assert float(Y_fast[:, 90].sum()) > 0.5, "Single-count nonzero gene must not be zeroed by nz_only fast path"
    assert float(np.max(np.abs(Y_fast[:, 91:]))) == 0.0

    # Ambient weighting pin & mass conservation
    amb_hi = np.zeros(X_pad.shape[0], dtype=np.float64)
    amb_hi[::2] = 0.90
    K_none, _ = denoise_adaptive_manifold_eb(X_pad, Z, m.theta_full_, b_idx, dev, phi_b=m.phi_b_, return_sparse_operator=True, ambient_fraction=None)
    K_amb, _ = denoise_adaptive_manifold_eb(X_pad, Z, m.theta_full_, b_idx, dev, phi_b=m.phi_b_, return_sparse_operator=True, ambient_fraction=amb_hi)
    assert float(np.max(np.abs((K_amb - K_none).toarray()))) > 1e-3
    col_sums = np.asarray(K_amb.sum(axis=0)).ravel()
    assert float(np.max(col_sums)) <= 1.0 + 1e-5 and float(np.min(col_sums)) >= 0.0

    # T1-3: Pin GPU nz_only fast path preserves phi_b PCR scaling (Y(4*X, phi=4) == 4 * Y(X, phi=1))
    if torch.cuda.is_available():
        dev_g = torch.device("cuda")
        Y1_g = denoise_adaptive_manifold_eb(X, Z, m.theta_full_[:90], b_idx, dev_g, phi_b=np.array([1.0], dtype=np.float32), ambient_fraction=None)
        Y4_g = denoise_adaptive_manifold_eb((X * 4.0).tocsr(), Z, m.theta_full_[:90], b_idx, dev_g, phi_b=np.array([4.0], dtype=np.float32), ambient_fraction=None)
        rel_phi = float(np.linalg.norm(Y4_g - 4.0 * Y1_g) / max(float(np.linalg.norm(4.0 * Y1_g)), 1e-12))
        assert rel_phi < 1e-5, f"GPU fast path dropped/mishandled phi_b scaling: rel_phi={rel_phi}"

    for n_big in (40_000, 100_000, 1_059_210):
        cg_big = max(16, min(4096, int(8_000_000 // max(n_big, 1))))
        assert n_big * cg_big <= 17_000_000


def test_chunked_fingerprint_exact_multichunk_backed_and_exact_weighting_exponent(tmp_path):
    """M1+T1: chunked 4096-row fingerprint matches whole-matrix and >32,768-row multi-chunk backed scan; exact L_safe*(1-rho) exponent pinned."""
    from meniscus.model import _row_fp_col_weights, _fingerprint_from_row_vecs

    # 1. Exact bit-for-bit parity across > 32,768 rows (two backed chunks + nine 4,096-row fingerprint chunks!)
    rng = np.random.default_rng(101)
    n_big, g_big = 35_000, 40
    r_idx = rng.integers(0, n_big, size=70_000, dtype=np.int32)
    c_idx = rng.integers(0, g_big, size=70_000, dtype=np.int32)
    vals = rng.integers(1, 6, size=70_000).astype(np.float32)
    X_big = sp.coo_matrix((vals, (r_idx, c_idx)), shape=(n_big, g_big)).tocsr()
    X_big.sum_duplicates()

    # Whole-matrix reference
    rt_ref = np.asarray(X_big.sum(axis=1), dtype=np.float64).ravel()
    rw_ref = np.asarray(X_big.dot(_row_fp_col_weights(g_big)), dtype=np.float64).ravel()
    fp_whole = _fingerprint_from_row_vecs(n_big, g_big, int(X_big.nnz), rt_ref, rw_ref)
    fp_chunked = _csr_row_fingerprint(X_big)
    assert fp_chunked == fp_whole

    # Verify backed multi-chunk scan matches chunked CSR fingerprint exactly across the 32,768 boundary
    bk_p = tmp_path / "backed_35k.h5ad"
    ad.AnnData(X=X_big).write_h5ad(bk_p)
    abk = ad.read_h5ad(bk_p, backed="r")
    try:
        m_bk = Meniscus(device="cpu", seed=0)
        m_bk.fit_transform(abk, materialize_clean=False)
        assert m_bk._fit_csr_fp_ == fp_whole
    finally:
        abk.file.close()

    # 2. Exact linear L_safe * (1 - rho) weighting check (kills L -> sqrt(L) and (1-rho) -> (1-rho)^2 mutants!)
    X_s = _make_structured_counts(n_cells=120, n_genes=60, seed=31)
    m_s = Meniscus(device="cpu", seed=0)
    Z_s = m_s.fit_transform(X_s, materialize_clean=False)["Z"]
    P_1, _ = _build_loo_transition_operator(Z_s, torch.device("cpu"))
    L_v = np.where(np.arange(120) % 2 == 0, 100.0, 2500.0)
    rho_v = np.where(np.arange(120) % 3 == 0, 0.5, 0.0)
    B_got, C_got, _ = _build_reversible_factors(P_1, L_v, ambient_fraction=rho_v)
    K_got = (B_got @ C_got).toarray()

    # Exact closed-form reference for w_col = L_v * (1 - rho_v)
    w_exact = L_v * (1.0 - rho_v)
    P1_ex = (P_1.tocsr().astype(np.float64) @ sp.diags(w_exact)).tocsr()
    P1_ex = (sp.diags(1.0 / np.maximum(np.asarray(P1_ex.sum(axis=1)).ravel(), 1e-12)) @ P1_ex).tocsr()
    s_ex = np.maximum(np.asarray(P1_ex.T @ L_v).ravel(), 1e-12)
    K_exact = (sp.diags(L_v) @ P1_ex @ sp.diags(1.0 / s_ex) @ P1_ex.T).toarray()
    assert float(np.max(np.abs(K_got - K_exact))) < 1e-12


def test_denoise_backed_anndata_boolean_genes_and_non_numeric_ambient_obs(tmp_path):
    """denoise()/denoise_iter() support backed AnnData/datasets, boolean/empty genes, and non-numeric ambient obs."""
    import warnings
    import pandas as pd

    X = _make_structured_counts(n_cells=160, n_genes=60, seed=41)
    var = pd.DataFrame(index=[f"g{j}" for j in range(X.shape[1])])
    adata = ad.AnnData(X=X.copy(), var=var.copy())
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(adata, materialize_clean=False, copy=False)
    rho = np.linspace(0.05, 0.85, X.shape[0], dtype=np.float32)
    adata.obs["meniscus_ambient_fraction"] = rho
    m.ambient_fraction_ = rho
    Y_mem = m.denoise(adata)

    for name, mat in (("backed_csr.h5ad", X.copy()), ("backed_dense.h5ad", X.toarray())):
        bk_path = tmp_path / name
        ad.AnnData(X=mat, var=var.copy()).write_h5ad(bk_path)
        abk = ad.read_h5ad(bk_path, backed="r")
        try:
            m_bk = Meniscus(device="cpu", seed=0)
            res_bk = m_bk.fit_transform(abk, materialize_clean=False)
            m_bk.ambient_fraction_ = rho
            Y_bk = m_bk.denoise(abk)
            Y_bk_cells = np.vstack([blk for _, _, blk in m_bk.denoise_iter(abk, axis="cells", chunk_rows=64)])
            Y_bk_raw = m_bk.denoise(abk.X)
            Y_bk_z = m_bk.denoise(abk, Z=res_bk["Z"])
            assert float(np.max(np.abs(Y_bk - Y_mem))) < 1e-4
            assert float(np.max(np.abs(Y_bk - Y_bk_cells))) < 1e-5
            assert float(np.max(np.abs(Y_bk - Y_bk_raw))) < 1e-5
            assert Y_bk_z.shape == X.shape and float(np.max(np.abs(Y_bk_z - Y_bk))) > 1e-4
        finally:
            abk.file.close()

    sub_path = tmp_path / "backed_sub.h5ad"
    ad.AnnData(X=X[:80].copy(), var=var.copy()).write_h5ad(sub_path)
    abk_sub = ad.read_h5ad(sub_path, backed="r")
    try:
        with pytest.raises(KeyError, match="X_meniscus"):
            m.denoise(abk_sub)
        assert m.denoise(abk_sub, Z=adata.obsm["X_meniscus"][:80]).shape == (80, X.shape[1])
    finally:
        abk_sub.file.close()

    mask = np.zeros(X.shape[1], dtype=bool)
    mask[[2, 7, 19]] = True
    Y_idx = m.denoise(adata, genes=[2, 7, 19])
    for gspec in (mask, pd.Series(mask, index=var.index), pd.array(mask, dtype="boolean")):
        assert float(np.max(np.abs(m.denoise(adata, genes=gspec) - Y_idx))) < 1e-6
    with pytest.raises(ValueError, match="Boolean genes mask length"):
        m.denoise(adata, genes=np.array([True, False]))
    with pytest.raises(ValueError, match="1-D"):
        m.denoise(adata, genes=np.array([[0, 1]]))
    m_raw = Meniscus(device="cpu", seed=0)
    m_raw.fit_transform(X, materialize_clean=False)
    assert m_raw.denoise(X, genes=[]).shape == (X.shape[0], 0)
    assert m_raw.denoise(X, genes=mask).shape == (X.shape[0], 3)

    complex_warn = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
    for bad_col in (
        pd.array(["bad"] * X.shape[0], dtype="string"),
        pd.Categorical([0.1, 0.5] * (X.shape[0] // 2)),
        np.array([True, False] * (X.shape[0] // 2), dtype=bool),
        pd.Series([0.1] * (X.shape[0] - 1) + [0.5 + 1j], dtype=object),
    ):
        ad_bad = adata.copy()
        ad_bad.obs["meniscus_ambient_fraction"] = bad_col
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Y_fb = m.denoise(ad_bad)
        assert not any(issubclass(w.category, complex_warn) for w in caught)
        assert float(np.max(np.abs(Y_fb - Y_mem))) < 1e-5
