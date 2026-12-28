"""Regression tests for multi-batch transform() space alignment and ambient guards."""
from types import SimpleNamespace
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.neighbors import KNeighborsClassifier
import torch

from meniscus import Meniscus
from meniscus._ambient import decontaminate_ambient_spike_slab
from meniscus.model import _extract_aligned_empty_profile


def test_multibatch_transform_ood_and_label_transfer_parity():
    """transform() must score OOD and align queries consistently with B>1 reference space."""
    rng = np.random.default_rng(7)
    N, G = 400, 120
    types = np.array([0] * 100 + [1] * 100 + [2] * 100 + [0] * 50 + [1] * 50)
    batches = np.array([0] * 300 + [1] * 100)
    p = np.full((3, G), 0.01)
    p[0, 0:40] = 5.0
    p[1, 40:80] = 5.0
    p[2, 80:120] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    b_mult = np.ones((2, G))
    b_mult[1] = np.exp(rng.normal(0.0, 0.8, size=G))
    X = sp.csr_matrix(rng.poisson(1000.0 * p[types] * b_mult[batches]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, batch_idx=batches)
    assert not hasattr(m, "Z_raw_ref_")
    q_b0 = m.transform(X[batches == 0])
    q_b1 = m.transform(X[batches == 1])

    ood_b0 = float(q_b0["ood_distance"].mean())
    ood_b1 = float(q_b1["ood_distance"].mean())
    assert ood_b1 < 1.5 and abs(ood_b1 - ood_b0) < 0.35, (
        f"Batch-1 locally-normalized OOD mismatched Batch-0: b0={ood_b0:.3f}, b1={ood_b1:.3f}"
    )

    from meniscus._doublet import gpu_batched_knn
    d_aligned, _ = gpu_batched_knn(torch.tensor(q_b1["Z"]), m.Z_ref_, k=15)
    assert float(d_aligned.mean().item()) < 0.15

    knn = KNeighborsClassifier(n_neighbors=15).fit(out["Z"], types)
    acc_b1 = float((knn.predict(q_b1["Z"]) == types[batches == 1]).mean())
    assert acc_b1 >= 0.95, f"Batch-1 label transfer accuracy dropped to {acc_b1:.3f}"

    # Verify multi-slab (>2048 query rows) transport executes cleanly and matches batch-1 subset
    X_large_q = sp.vstack([X[batches == 1]] * 21, format="csr")
    q_large = m.transform(X_large_q)
    assert q_large["Z"].shape[0] == 2100
    np.testing.assert_allclose(q_large["Z"][:100], q_b1["Z"], atol=1e-5)


def test_zero_umi_row_and_batch_absent_lineage_ambient_guards():
    """0-UMI cells must get ambient_fraction == 0.0 and single-lineage batches must not run 2-lineage lysis EM."""
    rng = np.random.default_rng(17)
    N, G = 400, 120
    types = np.array([0] * 150 + [1] * 150 + [0] * 100)
    batches = np.array([0] * 300 + [1] * 100)
    p = np.zeros((2, G))
    p[0, 0:60] = 1.0 / 60.0
    p[1, 60:120] = 1.0 / 60.0
    p_emp = 0.5 * p[0] + 0.5 * p[1]
    X = sp.csr_matrix(rng.poisson(800.0 * p[types] + 80.0 * p_emp[None, :]).astype(np.float32))

    # Batch 1 has only Type 0 (M_present == 1); with empty_profile, p_amb[1] must stay anchored to p_emp
    coo = X.tocoo()
    amb = decontaminate_ambient_spike_slab(
        torch.tensor(coo.row, dtype=torch.int32),
        torch.tensor(coo.col, dtype=torch.int32),
        torch.tensor(coo.data, dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
        torch.ones(N, dtype=torch.float32),
        torch.tensor(batches, dtype=torch.long),
        torch.tensor(np.asarray(X.sum(axis=1)).ravel(), dtype=torch.float32),
        torch.full((G,), 20.0),
        M=2,
        B=2,
        G=G,
        empty_profile=p_emp * 10000.0,
    )
    assert float(amb["p_amb"][1, 60:120].sum()) >= 0.45

    # 0-UMI row must have exact zero ambient_fraction
    X_z = X[:200].tolil()
    X_z[0, :] = 0.0
    X_z = X_z.tocsr()
    X_z.eliminate_zeros()
    out_z = Meniscus(device="cpu", seed=0).fit_transform(X_z)
    assert float(out_z["ambient_fraction"][0]) == 0.0
    assert out_z["X_clean"][0].nnz == 0


def test_lazy_empty_adata_slicing_coo_and_sanitization():
    """_extract_aligned_empty_profile must slice 1<=UMI<=100 lazily, support coo_matrix, and reject NaN/negative entries before row sums."""
    rng = np.random.default_rng(9)
    G = 40
    genes = [f"G{i}" for i in range(G)]
    X_rows = np.vstack([
        rng.poisson(1.5, size=(20, G)),
        rng.poisson(20.0, size=(5, G)),
        np.zeros((10, G)),
    ]).astype(np.float32)
    X_emp_csr = sp.hstack([sp.csr_matrix(X_rows[:, ::-1]), sp.csr_matrix((35, 5), dtype=np.float32)], format="csr")

    class GuardedCSR(sp.csr_matrix):
        def tocsr(self, copy=False):
            if self.shape[0] >= 35:
                raise AssertionError("Copied/converted full empty_adata matrix before filtering 1<=UMI<=100 rows")
            return sp.csr_matrix(self).tocsr(copy=copy)

    ad_ref = SimpleNamespace(var_names=np.array(genes))
    emp_names = np.array(list(reversed(genes)) + [f"EXTRA_{i}" for i in range(5)])
    ad_emp = SimpleNamespace(X=GuardedCSR(X_emp_csr), var_names=emp_names)
    prof = _extract_aligned_empty_profile(ad_ref, ad_emp)
    expected = X_rows[:20].sum(axis=0).astype(np.float64)
    np.testing.assert_allclose(prof, expected, atol=1e-5)

    # Non-subscriptable sparse format (coo_matrix) must work without TypeError
    ad_emp_coo = SimpleNamespace(X=X_emp_csr.tocoo(), var_names=emp_names)
    np.testing.assert_allclose(_extract_aligned_empty_profile(ad_ref, ad_emp_coo), expected, atol=1e-5)

    # Negative/NaN entries in high-UMI rows (>100) must raise BEFORE row-sum filtering
    X_neg = X_rows.copy()
    X_neg[21, 0] = 500.0
    X_neg[21, 1] = -450.0  # raw sum would look like ~50 (<= 100) if not sanitized first
    with pytest.raises(ValueError, match="negative"):
        _extract_aligned_empty_profile(ad_ref, SimpleNamespace(X=sp.csr_matrix(X_neg[:, ::-1]), var_names=emp_names[:G]))

    X_nan = X_rows.copy()
    X_nan[21, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _extract_aligned_empty_profile(ad_ref, SimpleNamespace(X=sp.csr_matrix(X_nan[:, ::-1]), var_names=emp_names[:G]))



def test_row_block_matrix_subset_row_order_csr_and_backed(tmp_path):
    """RowBlockMatrix handles strict subset and empty row_order on CSR/backed HDF5, and rejects boolean masks."""
    anndata = pytest.importorskip("anndata")
    from meniscus._matrix import RowBlockMatrix

    X = sp.csr_matrix(np.random.default_rng(17).poisson(1.5, size=(40, 16)).astype(np.float32))
    subset, empty = np.array([3, 7, 12, 25, 39], dtype=np.int64), np.array([], dtype=np.int64)
    expected = X[subset].toarray()

    def _collect(mat: RowBlockMatrix) -> np.ndarray:
        out = np.zeros((mat.n_obs, mat.n_vars), dtype=np.float32)
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            assert r1 <= mat.n_obs
            out[rl.numpy() + r0, cl.numpy()] = vl.numpy()
        return out

    with pytest.raises(ValueError, match="boolean"):
        RowBlockMatrix(X, device=torch.device("cpu"), row_order=np.zeros(40, dtype=bool))
    for src in (X, None):
        if src is None:
            h5_path = tmp_path / "subset_backed.h5ad"
            anndata.AnnData(X=X).write_h5ad(h5_path)
            ad_bk = anndata.read_h5ad(h5_path, backed="r")
            src = ad_bk.X
        else:
            ad_bk = None
        try:
            m_sub = RowBlockMatrix(src, device=torch.device("cpu"), row_order=subset)
            assert m_sub.n_obs == len(subset)
            np.testing.assert_allclose(_collect(m_sub), expected)
            m_emp = RowBlockMatrix(src, device=torch.device("cpu"), row_order=empty)
            assert m_emp.n_obs == 0 and list(m_emp.iter_blocks()) == []
        finally:
            if ad_bk is not None:
                ad_bk.file.close()


def test_transform_mixed_seen_unseen_multi_unseen_and_multiplexed_batch_labels(tmp_path):
    """transform() handles interleaved/missing unseen labels, truly multiplexed batches, and edge queries."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd

    rng = np.random.default_rng(23)
    N_s, G_act, G_zero = 120, 90, 10
    p = np.full((3, G_act), 1.0 / G_act)
    for t in range(3):
        p[t, t * 30 : (t + 1) * 30] *= 6.0
    p /= p.sum(axis=1, keepdims=True)
    types = np.repeat(np.arange(3), N_s // 3)
    def _counts(n, scale=1.0):
        return sp.hstack([sp.csr_matrix((rng.poisson(600.0 * p[types[:n]]) * scale).astype(np.float32)), sp.csr_matrix((n, G_zero), dtype=np.float32)], format="csr")

    # Multiplexed B0 holds S0a (1x) + S0b (10x) so phi_b_[0] differs from both phi_s_[S0a] and phi_s_[S0b].
    X_s0a, X_s0b, X_s1 = _counts(N_s, 1.0), _counts(N_s, 10.0), _counts(N_s, 1.0)
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(sp.vstack([X_s0a, X_s0b, X_s1], format="csr"), batch_idx=np.array(["B0"] * (2 * N_s) + ["B1"] * N_s), sample_idx=np.array(["S0a"] * N_s + ["S0b"] * N_s + ["S1"] * N_s))
    assert m.K_star_ > 0 and not np.isclose(m.phi_b_[0], m.phi_s_[0], rtol=0.05) and not np.isclose(m.phi_b_[0], m.phi_s_[1], rtol=0.05)

    X_na, X_nb = _counts(30, 1.0), _counts(30, 12.0)
    # Default v0.8.1 rate_log1p normalizes out phi_q directly; legacy asinh_pearson depends directly on phi_q.
    m.spec_state_["emb_mode"] = "asinh_pearson"
    X_cat = sp.vstack([X_s0a[:20], X_na, X_nb], format="csr")
    lbl_cat = np.array(["S0a"] * 20 + ["NEW_A"] * 30 + ["NEW_B"] * 30)
    z_ref = np.vstack([m.transform(X_s0a[:20], sample_idx=np.array(["S0a"] * 20))["Z"], m.transform(X_na, sample_idx=np.array(["NEW_A"] * 30))["Z"], m.transform(X_nb, sample_idx=np.array(["NEW_B"] * 30))["Z"]])
    perm = rng.permutation(len(lbl_cat))
    np.testing.assert_allclose(m.transform(X_cat[perm], sample_idx=lbl_cat[perm])["Z"], z_ref[perm], atol=1e-5)

    # Missing labels (None / NaN / pd.NA) fall back to per-cell phi_q (matching unlabeled query), never pooling together.
    X_miss = sp.vstack([X_na[:10], X_nb[:10], X_na[10:20]], format="csr")
    z_miss = m.transform(X_miss, sample_idx=np.array([None] * 10 + [np.nan] * 10 + [pd.NA] * 10, dtype=object))["Z"]
    np.testing.assert_allclose(z_miss, m.transform(X_miss)["Z"], atol=1e-5)
    assert not np.allclose(z_miss, m.transform(X_miss, sample_idx=np.array(["POOLED"] * 30))["Z"], atol=1e-2)

    # Multiplexed batch_idx/batch_key resolves phi_b_[0], distinct from both phi_s_[S0a] and phi_s_[S0b].
    z_b0 = m.transform(X_s0a[:20], batch_idx=np.array(["B0"] * 20))["Z"]
    assert not np.allclose(z_b0, m.transform(X_s0a[:20], sample_idx=np.array(["S0a"] * 20))["Z"], atol=1e-3)
    ad_q = anndata.AnnData(X=sp.vstack([X_s0a[:20], X_nb[:20]], format="csr"), obs=pd.DataFrame({"batch": ["B0"] * 20 + ["B1"] * 20, "sample": ["S0a"] * 20 + ["NEW_B"] * 20}, index=[f"c{i}" for i in range(40)]))
    np.testing.assert_allclose(m.transform(ad_q, batch_key="batch", copy=True).obsm["X_meniscus"][:20], z_b0, atol=1e-5)
    z_ad_mix = m.transform(ad_q, sample_key="sample", copy=True).obsm["X_meniscus"]
    h5_q = tmp_path / "query_mix.h5ad"
    ad_q.write_h5ad(h5_q)
    ad_bk_q = anndata.read_h5ad(h5_q, backed="r")
    try:
        np.testing.assert_allclose(m.transform(ad_bk_q, sample_key="sample")["Z"], z_ad_mix, atol=1e-5)
    finally:
        ad_bk_q.file.close()

    # Single-cell and all-zero unseen queries produce finite output; unseen_batch=True ignores label checks.
    z_one = m.transform(X_na[:1], sample_idx=np.array(["SOLO"]))["Z"]
    z_zero = m.transform(sp.csr_matrix((3, G_act + G_zero), dtype=np.float32), sample_idx=np.array(["ZERO"] * 3))["Z"]
    assert np.isfinite(z_one).all() and np.isfinite(z_zero).all()
    assert m.transform(ad_q, sample_key="missing_sample", unseen_batch=True, copy=True).obsm["X_meniscus"].shape == (40, m.K_star_)
    assert m.transform(X_na[:5], sample_idx=np.array(["S0a"]), unseen_batch=True)["Z"].shape == (5, m.K_star_)

    with pytest.raises(KeyError, match="missing_sample"):
        m.transform(ad_q, sample_key="missing_sample")
    with pytest.raises(KeyError, match="missing_batch"):
        m.transform(ad_q, batch_key="missing_batch")
    with pytest.raises(ValueError, match="length 40"):
        m.transform(ad_q.X, sample_idx=np.array(["S0a"] * 5))
