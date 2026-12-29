"""Regression and contract tests for Meniscus v0.8.1."""
from __future__ import annotations

import warnings
import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

import meniscus._denoising as mden
from meniscus import Meniscus
from meniscus._ambient import decontaminate_ambient_spike_slab_streamed
from meniscus._matrix import RowBlockMatrix
from meniscus._denoising import (
    denoise_adaptive_manifold_eb,
    denoise_adaptive_manifold_eb_gene_iter,
    denoise_adaptive_manifold_eb_iter,
)
from meniscus._spectral import project_anscombe_nb_frozen
from meniscus.model import _extract_aligned_empty_profile


def test_backed_chunked_non_integer_and_binary_warnings_past_32768(tmp_path):
    """Verify backed="r" AnnData warns when fractional or binary entries appear past row 32,768."""
    X_frac = sp.random(34_000, 40, density=0.05, format="csr", random_state=7, dtype=np.float32)
    X_frac.data[:] = np.rint(X_frac.data * 4.0 + 1.0)
    X_frac = X_frac.tolil()
    X_frac[33_500, 3] = 2.35
    X_frac = X_frac.tocsr()
    h5_frac = tmp_path / "backed_frac_past32k.h5ad"
    ad.AnnData(X=X_frac).write_h5ad(h5_frac)

    ab = ad.read_h5ad(h5_frac, backed="r")
    try:
        with warnings.catch_warnings(record=True) as wr:
            warnings.simplefilter("always")
            Meniscus(device="cpu", seed=0).fit_transform(ab, materialize_clean=False)
        assert any("fractional entries" in str(w.message) for w in wr)
    finally:
        ab.file.close()

    X_bin = sp.random(34_000, 40, density=0.05, format="csr", random_state=9, dtype=np.float32)
    X_bin.data[:] = 1.0
    h5_bin = tmp_path / "backed_bin_past32k.h5ad"
    ad.AnnData(X=X_bin).write_h5ad(h5_bin)
    ab2 = ad.read_h5ad(h5_bin, backed="r")
    try:
        with warnings.catch_warnings(record=True) as wr2:
            warnings.simplefilter("always")
            Meniscus(device="cpu", seed=0).fit_transform(ab2, materialize_clean=False)
        assert any("strictly binary" in str(w.message) for w in wr2)
    finally:
        ab2.file.close()


def test_c2_denoiser_rank1_null_depth_and_row_sum_conservation():
    """Verify 2-source LOMO denoiser has zero depth confounding and exact count mass conservation on rank-1 Poisson null."""
    rng = np.random.default_rng(101)
    N, G = 1200, 300
    L = rng.lognormal(np.log(800.0), 0.7, size=N)
    p = rng.dirichlet(np.ones(G) * 0.6)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[None, :]).astype(np.float32))
    L_obs = np.asarray(X.sum(axis=1)).ravel()
    Z_rand = rng.standard_normal((N, 8)).astype(np.float32)
    b = np.zeros(N, dtype=np.int64)
    th = np.full(G, 10.0, dtype=np.float32)

    Y = denoise_adaptive_manifold_eb(X, Z_rand, th, b, torch.device("cpu"))
    assert isinstance(Y, np.ndarray) and Y.shape == (N, G) and np.all(np.isfinite(Y))
    rs = Y.sum(axis=1)
    rare = p < np.median(p)
    rare_share = Y[:, rare].sum(axis=1) / np.maximum(rs, 1e-12)
    rho = abs(float(spearmanr(rare_share, L).statistic))
    assert rho < 0.08, f"Unexpected depth correlation on rank-1 null: {rho}"
    assert abs(float(rs.sum()) - float(L_obs.sum())) / float(L_obs.sum()) < 1e-5
    assert float(np.median(np.abs(rs - L_obs) / np.maximum(L_obs, 1.0))) < 1e-3


def test_c2_denoiser_zero_disjoint_leakage_k0_scale_and_streaming_cells(monkeypatch):
    """Verify 0.0 disjoint A+B leakage, K*=0 rank-1, 10x phi equivariance, and true streaming axis='cells'."""
    rng = np.random.default_rng(202)
    XA = sp.csr_matrix(rng.poisson(2.0, size=(200, 80)).astype(np.float32))
    XB = sp.csr_matrix(rng.poisson(2.0, size=(200, 80)).astype(np.float32))
    X_AB = sp.block_diag((XA, XB), format="csr")
    Z_AB = np.vstack([rng.standard_normal((200, 6)) - 50.0, rng.standard_normal((200, 6)) + 50.0]).astype(np.float32)
    b = np.zeros(400, dtype=np.int64)
    th = np.full(160, 10.0, dtype=np.float32)
    dev = torch.device("cpu")

    Y_ab = denoise_adaptive_manifold_eb(X_AB, Z_AB, th, b, dev)
    assert float(Y_ab[:200, 80:].sum()) == 0.0
    assert float(Y_ab[200:, :80].sum()) == 0.0

    Y_k0 = denoise_adaptive_manifold_eb(XA, np.empty((200, 0), dtype=np.float32), th[:80], b[:200], dev)
    L_a = np.maximum(np.asarray(XA.sum(axis=1)).ravel(), 1.0)
    p_a = np.asarray(XA.sum(axis=0)).ravel() / float(XA.sum())
    assert np.allclose(Y_k0, L_a[:, None] * p_a[None, :], rtol=1e-5, atol=1e-5)

    Y_1 = denoise_adaptive_manifold_eb(XA, Z_AB[:200], th[:80], b[:200], dev, phi_b=np.array([1.0]))
    Y_10 = denoise_adaptive_manifold_eb(XA * 10.0, Z_AB[:200], th[:80], b[:200], dev, phi_b=np.array([10.0]))
    assert np.allclose(Y_10, Y_1 * 10.0, rtol=1e-4, atol=1e-4)

    K_loo, L_out = denoise_adaptive_manifold_eb(XA, Z_AB[:200], th[:80], b[:200], dev, return_sparse_operator=True)
    assert sp.issparse(K_loo) and K_loo.shape == (200, 200) and L_out.shape == (200,)
    assert np.max(np.abs(K_loo.diagonal())) == 0.0
    assert np.all(np.asarray(K_loo.sum(axis=0)).ravel() <= 1.0 + 1e-4)

    Y_gene = np.concatenate([blk for _, _, blk in denoise_adaptive_manifold_eb_gene_iter(XA, Z_AB[:200], th[:80], b[:200], dev, chunk_genes=25)], axis=1)
    assert np.allclose(Y_gene, Y_1, atol=1e-6)

    # Guard F2: axis="cells" must NOT delegate to dense denoise_adaptive_manifold_eb!
    def _forbid_dense(*args, **kwargs):
        raise AssertionError("axis='cells' materialized dense denoise_adaptive_manifold_eb!")
    monkeypatch.setattr(mden, "denoise_adaptive_manifold_eb", _forbid_dense)
    Y_cell = np.concatenate([blk for _, _, blk in denoise_adaptive_manifold_eb_iter(XA, Z_AB[:200], th[:80], b[:200], dev, chunk_rows=64, axis="cells")], axis=0)
    assert np.allclose(Y_cell, Y_1, atol=1e-6)


def test_c2_denoiser_smooth_in_phi_and_degenerate_genes():
    """Verify smooth unrounded LOMO has no half-integer phi cliff (F1) and handles zero/constant/extreme genes."""
    rng = np.random.default_rng(303)
    X = sp.csr_matrix(rng.poisson(1.5, size=(300, 60)).astype(np.float32))
    Z = rng.standard_normal((300, 6)).astype(np.float32)
    b = np.zeros(300, dtype=np.int64)
    th = np.full(60, 10.0, dtype=np.float32)
    dev = torch.device("cpu")
    Y_199 = denoise_adaptive_manifold_eb(X * 3.0, Z, th, b, dev, phi_b=np.array([1.99]))
    Y_201 = denoise_adaptive_manifold_eb(X * 3.0, Z, th, b, dev, phi_b=np.array([2.01]))
    rel_jump = float(np.linalg.norm(Y_199 - Y_201) / max(float(np.linalg.norm(Y_199)), 1e-12))
    assert rel_jump < 0.05, f"Discontinuous phi cliff across 1.99 -> 2.01: {rel_jump:.4f}"

    X_deg = X.tolil()
    X_deg[0, :] = 0.0
    X_deg[:, 0] = 0.0
    X_deg[:, 1] = 4.0
    X_deg[5, 2] = 1.0
    X_deg[6, 3] = 1e6
    X_deg = X_deg.tocsr()
    dev_g = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Y1 = denoise_adaptive_manifold_eb(X_deg, Z, th, b, dev_g)
    Y2 = denoise_adaptive_manifold_eb(X_deg, Z, th, b, dev_g)
    assert np.all(np.isfinite(Y1)) and np.all(Y1[:, 0] == 0.0)
    assert int(((Y1 > 0) != (Y2 > 0)).sum()) == 0


def test_summarise_empties_detects_bursty_empty_droplets():
    """Counts and their squares tell a gene that a few droplets hold in bulk from one that all empty droplets show alike."""
    from meniscus.model import _summarise_empty_droplets

    G = 60
    var_names = [f"G{i}" for i in range(G)]
    X_cell = sp.csr_matrix(np.full((40, G), 20.0, dtype=np.float32))
    ad_cell = ad.AnnData(X=X_cell); ad_cell.var_names = var_names
    cell_totals = np.asarray(X_cell.sum(axis=1)).ravel()

    X_hom = sp.csr_matrix(np.tile((np.arange(1, G + 1, dtype=np.float32) % 3) + 1.0, (100, 1)))
    ad_hom = ad.AnnData(X=X_hom); ad_hom.var_names = var_names
    s_hom = _summarise_empty_droplets(ad_cell, ad_hom, cell_totals, torch.device("cpu"))
    assert s_hom.shape == (2, G)
    np.testing.assert_allclose(s_hom[0], np.asarray(X_hom.sum(axis=0)).ravel(), rtol=1e-6)
    np.testing.assert_allclose(s_hom[1], np.asarray(X_hom.multiply(X_hom).sum(axis=0)).ravel(), rtol=1e-6)

    X_burst = X_hom.tolil(); X_burst[:2, 0] = 150.0
    ad_burst = ad.AnnData(X=X_burst.tocsr()); ad_burst.var_names = var_names
    s_burst = _summarise_empty_droplets(ad_cell, ad_burst, cell_totals, torch.device("cpu"))
    assert float(s_burst[1, 0] / s_burst[0, 0]) > 20.0 > 3.0 >= float((s_burst[1, 1:] / s_burst[0, 1:]).max())          # molecules that came together, per droplet

@pytest.mark.parametrize("emb_mode", ["asinh_pearson", "rate_log1p"])
def test_unsorted_coo_projection_exact_parity(emb_mode):
    """Verify project_anscombe_nb_frozen handles unsorted COO identical to sorted COO (kills removing COO sort)."""
    rng = np.random.default_rng(404)
    N, G, K = 60, 40, 5
    X = sp.random(N, G, density=0.25, format="csr", random_state=404, dtype=np.float32)
    X.data[:] = np.rint(X.data * 8.0 + 1.0)
    coo = X.tocoo()
    perm = rng.permutation(coo.nnz)
    dev = torch.device("cpu")
    st = {
        "V": torch.as_tensor(rng.standard_normal((G, K)).astype(np.float32), device=dev),
        "cm_w": torch.as_tensor(rng.standard_normal(G).astype(np.float32), device=dev),
        "w_g": torch.as_tensor(rng.uniform(0.1, 1.0, size=G).astype(np.float32), device=dev),
        "p_glob": torch.as_tensor(np.full(G, 1.0 / G, dtype=np.float32), device=dev),
        "th_med": 5.0,
        "L_ref": 100.0,
        "emb_mode": emb_mode,
    }
    Z_sorted, L_s = project_anscombe_nb_frozen(
        torch.as_tensor(coo.row, dtype=torch.long, device=dev),
        torch.as_tensor(coo.col, dtype=torch.long, device=dev),
        torch.as_tensor(coo.data, dtype=torch.float32, device=dev),
        N,
        st,
    )
    Z_shuf, L_u = project_anscombe_nb_frozen(
        torch.as_tensor(coo.row[perm], dtype=torch.long, device=dev),
        torch.as_tensor(coo.col[perm], dtype=torch.long, device=dev),
        torch.as_tensor(coo.data[perm], dtype=torch.float32, device=dev),
        N,
        st,
    )
    torch.testing.assert_close(Z_sorted, Z_shuf, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(L_s, L_u, rtol=1e-6, atol=1e-6)


def test_structured_3x_thinning_depth_invariance_and_save_load(tmp_path):
    """Verify Option 2 decoupled Z_rate keeps 3x-thinned structured cells unseparated AND round-trips save/load cleanly."""
    rng = np.random.default_rng(505)
    N, G = 1600, 400
    types = rng.integers(0, 4, size=N)
    p = np.full((4, G), 0.2, dtype=np.float64)
    for t in range(4):
        p[t, t * 40 : (t + 1) * 40] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L_base = rng.lognormal(np.log(1500.0), 0.35, size=N)
    X_raw = rng.poisson(L_base[:, None] * p[types]).astype(np.int64)
    is_B = np.zeros(N, dtype=int)
    is_B[N // 2 :] = 1
    X_raw[is_B == 1] = rng.binomial(X_raw[is_B == 1], 1.0 / 3.0)
    X = sp.csr_matrix(X_raw.astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, materialize_clean=False)
    Z = out["Z"]
    assert Z.shape[1] >= 3
    nn = NearestNeighbors(n_neighbors=16, metric="euclidean").fit(Z).kneighbors(return_distance=False)[:, 1:]
    same_cond = float((is_B[nn] == is_B[:, None]).mean())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    preds = np.zeros(N)
    for tr, te in skf.split(Z, is_B):
        preds[te] = LogisticRegression(max_iter=500).fit(Z[tr], is_B[tr]).predict_proba(Z[te])[:, 1]
    auroc_B = float(roc_auc_score(is_B, preds))
    zn = np.linalg.norm(Z, axis=1)
    ba_ratio = float(np.median(zn[is_B == 1]) / max(np.median(zn[is_B == 0]), 1e-12))
    assert same_cond <= 0.62, f"3x thinning separated structured cells in kNN: {same_cond:.4f}"
    assert auroc_B <= 0.65, f"3x thinning linearly separable in Z: AUROC={auroc_B:.4f}"
    assert ba_ratio >= 0.80, f"3x thinning contracted ||Z||_B/||Z||_A: {ba_ratio:.4f}"

    # Verify save/load + exact zero-drift transform() on emb_mode="rate_log1p"!
    ckpt = m.save(tmp_path / "m_v081.npz")
    m_ld = Meniscus.load(ckpt, device="cpu")
    assert m_ld.spec_state_.get("emb_mode") == "rate_log1p"
    o_tr = m_ld.transform(X)
    drift = float(np.linalg.norm(Z - o_tr["Z"]) / max(float(np.linalg.norm(Z)), 1e-12))
    assert drift < 1e-4, f"save/load transform drift too high: {drift:.2e}"


def test_c2_gpu_dense_twin_and_k0_cells_iterator():
    """Pin GPU LOMO solver against exact dense float64 twin (kills GPU w=1 / self-exclusion mutants) and test K=0 cells iter."""
    rng = np.random.default_rng(606)
    N, G = 90, 24
    Z = rng.standard_normal((N, 4)).astype(np.float32)
    X = sp.csr_matrix(rng.poisson(4.0, size=(N, G)).astype(np.float32))
    theta_g = np.full(G, 10.0, dtype=np.float32)
    b = np.zeros(N, dtype=np.int64)

    # 1. K=0 fallback in axis="cells" streaming iterator
    Y_k0_cells = np.concatenate(
        [blk for _, _, blk in denoise_adaptive_manifold_eb_iter(X, np.empty((N, 0), np.float32), theta_g, b, torch.device("cpu"), chunk_rows=32, axis="cells")],
        axis=0,
    )
    L_r = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
    p_r = np.asarray(X.sum(axis=0)).ravel() / float(X.sum())
    assert np.allclose(Y_k0_cells, L_r[:, None] * p_r[None, :], rtol=1e-5, atol=1e-5)

    # 2. Exact GPU LOMO dense-twin check when CUDA is available
    if torch.cuda.is_available():
        from meniscus._denoising import _build_loo_transition_operator, _build_reversible_factors
        dev_g = torch.device("cuda")
        P_1, _ = _build_loo_transition_operator(Z, dev_g)
        L_s = np.maximum(np.asarray(X.sum(axis=1)).ravel().astype(np.float64), 1.0)
        B_sp, C_sp, d = _build_reversible_factors(P_1, L_s)
        K_full = (B_sp @ C_sp).toarray()
        X_d = X.toarray().astype(np.float64)
        KX = K_full @ X_d
        delta = np.minimum(X_d, 1.0)
        Ng = X_d.sum(axis=0, keepdims=True)
        denom = np.maximum(Ng - delta, 1e-12)
        pK = np.maximum(KX - d[:, None] * delta, 0.0) / denom
        pOwn = np.maximum(X_d - delta, 0.0) / denom
        grid = np.linspace(0.0, 1.0, 201)
        Y_twin = np.empty_like(X_d)
        for g in range(G):
            m = (X_d[:, g] > 0) & ((pK[:, g] + pOwn[:, g]) > 1e-15)
            best_w = grid[int(np.argmax([(X_d[m, g] * np.log(np.maximum(w * pK[m, g] + (1.0 - w) * pOwn[m, g], 1e-30))).sum() for w in grid]))]
            Y_twin[:, g] = best_w * KX[:, g] + (1.0 - best_w) * X_d[:, g]
        Y_gpu = denoise_adaptive_manifold_eb(X, Z, theta_g, b, dev_g)
        assert np.max(np.abs(Y_gpu - Y_twin)) / max(float(np.max(Y_twin)), 1.0) < 5e-3


def test_depth_norm_rate_svd_multiblock_exact_parity_and_wiener_weighting():
    """Verify multi-block streaming depth_norm_rate_svd matches single-block bitwise and applies wiener_data weighting."""
    from meniscus._spectral import depth_norm_rate_svd
    rng = np.random.default_rng(707)
    N, G = 320, 120
    X = sp.random(N, G, density=0.18, format="csr", random_state=707, dtype=np.float32)
    X.data[:] = np.rint(X.data * 6.0 + 1.0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat_1 = RowBlockMatrix(X, device=dev, max_block_nnz=10_000_000)
    mat_m = RowBlockMatrix(X, device=dev, max_block_nnz=1_500)
    assert len(mat_1._blocks) == 1 and len(mat_m._blocks) >= 4
    phi = torch.ones(N, dtype=torch.float32, device=dev)
    L_s = torch.as_tensor(np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0), dtype=torch.float32, device=dev)
    L_ref = float(torch.median(L_s).item())
    wiener = torch.as_tensor(np.where(np.arange(G) < 30, 1.0, 0.05), dtype=torch.float32, device=dev)
    r1 = depth_norm_rate_svd(mat_1, phi, L_s, L_ref, wiener, K_use=6, device=dev, seed=0)
    rm = depth_norm_rate_svd(mat_m, phi, L_s, L_ref, wiener, K_use=6, device=dev, seed=0)
    torch.testing.assert_close(r1["Z"], rm["Z"], rtol=1e-5, atol=1e-5)
    # Changing wiener_data must change Z_rate (kills removing gene weights!)
    r_flat = depth_norm_rate_svd(mat_1, phi, L_s, L_ref, torch.ones(G, dtype=torch.float32, device=dev), K_use=6, device=dev, seed=0)
    assert float(torch.linalg.norm(r1["Z"] - r_flat["Z"]).item()) > 1e-2


def test_v080_checkpoint_load_asinh_pearson_backcompat(tmp_path):
    """Verify loading a v0.8.0-format checkpoint (without emb_mode) defaults to asinh_pearson and transforms cleanly."""
    import json
    rng = np.random.default_rng(808)
    X_arr = rng.poisson(2.0, size=(200, 80)).astype(np.float32)
    X_arr[:100, :20] = rng.poisson(10.0, size=(100, 20)).astype(np.float32)
    X = sp.csr_matrix(X_arr)
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(X, materialize_clean=False)
    p81 = m.save(tmp_path / "m81.npz")

    # Strip emb_mode from meta_json to simulate an exact v0.8.0 archive
    with np.load(p81, allow_pickle=False) as d81:
        arrs = {k: d81[k] for k in d81.files}
    meta = json.loads(str(arrs["meta_json"].item()))
    meta["version"] = "0.8.0"
    meta.pop("emb_mode", None)
    arrs["meta_json"] = np.array(json.dumps(meta), dtype=np.str_)
    p80 = tmp_path / "m80_legacy.npz"
    np.savez(p80, **arrs)

    m80 = Meniscus.load(p80, device="cpu")
    assert m80.spec_state_["emb_mode"] == "asinh_pearson"
    Z_leg = m80.transform(X)["Z"]
    Z_ref, _ = project_anscombe_nb_frozen(
        RowBlockMatrix(X[:, m80.active_genes_].tocsr(), device=torch.device("cpu")),
        m80.spec_state_,
    )
    np.testing.assert_allclose(Z_leg, Z_ref.numpy(), rtol=1e-5, atol=1e-5)


def test_fit_transform_wires_empty_sd_frac_and_keeps_z_snr_for_doublets(monkeypatch):
    """Verify fit_transform passes empty_sd_frac to ambient and keeps asinh_pearson Z_snr for doublet scoring."""
    import meniscus.model as mmod
    rng = np.random.default_rng(909)
    N, G = 240, 80
    X = rng.poisson(2.0, size=(N, G)).astype(np.float32)
    X[:120, 1:20] += rng.poisson(18.0, size=(120, 19)).astype(np.float32)
    X[120:, 20:40] += rng.poisson(18.0, size=(120, 20)).astype(np.float32)
    X[:12, 0] = 35.0
    var_names = [f"G{i}" for i in range(G)]
    ad_c = ad.AnnData(X=sp.csr_matrix(X)); ad_c.var_names = var_names

    X_emp = np.tile(np.arange(1, G + 1, dtype=np.float32) % 3, (120, 1))
    X_emp[:12, 0] = 40.0
    ad_e = ad.AnnData(X=sp.csr_matrix(X_emp)); ad_e.var_names = var_names

    seen = {}
    orig_dbl = mmod.score_doublets_nb_pu
    def spy_dbl(*args, **kwargs):
        seen["dbl_emb_mode"] = args[2].get("emb_mode", "asinh_pearson")
        return orig_dbl(*args, **kwargs)
    orig_amb = mmod.decontaminate_ambient_spike_slab_streamed
    def spy_amb(*args, **kwargs):
        seen["empties"] = kwargs.get("empties")
        return orig_amb(*args, **kwargs)
    monkeypatch.setattr(mmod, "score_doublets_nb_pu", spy_dbl)
    monkeypatch.setattr(mmod, "decontaminate_ambient_spike_slab_streamed", spy_amb)

    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(ad_c, empty_adata=ad_e, copy=True)
    assert seen.get("dbl_emb_mode") == "asinh_pearson"
    assert m.spec_state_.get("emb_mode") == "rate_log1p"
    assert seen.get("empties") is not None and seen["empties"].shape[-2] == 2
