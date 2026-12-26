"""Regression tests for Meniscus v0.9.0 droplet count-physics ambient decontamination and chunked doublet builder."""
from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

import meniscus
from meniscus import Meniscus
from meniscus._doublet import _build_synthetic_doublet_coo_from_sample
from meniscus._matrix import RowBlockMatrix


def test_version_v090():
    assert tuple(int(x) for x in meniscus.__version__.split(".")[:2]) >= (0, 9)


def test_v090_equal_depth_and_normalize_total_nulls_zero_false_removal():
    """Near-equal depth (L = 2000 +- 1), <3-cell gene filter, and unlogged normalize_total must remove <= 0.05%."""
    rng = np.random.default_rng(19)
    N, G = 1000, 600
    P = np.zeros((4, G), dtype=np.float64)
    P[:, 200:] = 0.5
    for c in range(4):
        P[c, c * 50 : (c + 1) * 50] = 15.0
    P /= P.sum(axis=1, keepdims=True)
    cl = np.repeat(np.arange(4), N // 4)
    L_ne = rng.integers(1999, 2002, size=N)
    X_ne = sp.csr_matrix(np.vstack([rng.multinomial(int(l), P[c]) for l, c in zip(L_ne, cl)]).astype(np.float32))

    o_ne = Meniscus(device="cpu", seed=0).fit_transform(X_ne)
    rem_ne = 1.0 - float(o_ne["X_clean"].sum()) / max(float(X_ne.sum()), 1.0)
    assert rem_ne <= 5e-4, f"Near-equal depth null removed {100*rem_ne:.4f}%"

    X_flt = X_ne[:, np.asarray((X_ne > 0).sum(axis=0)).ravel() >= 3].tocsr()
    o_flt = Meniscus(device="cpu", seed=0).fit_transform(X_flt)
    rem_flt = 1.0 - float(o_flt["X_clean"].sum()) / max(float(X_flt.sum()), 1.0)
    assert rem_flt <= 5e-4, f"Post-filter equal-depth null removed {100*rem_flt:.4f}%"

    L_var = rng.lognormal(np.log(2000.0), 0.4, size=N)
    X_raw = sp.csr_matrix(rng.poisson(L_var[:, None] * P[cl]).astype(np.float32))
    L_obs = np.maximum(np.asarray(X_raw.sum(axis=1)).ravel(), 1.0)
    X_nt = (sp.diags(1e4 / L_obs) @ X_raw).astype(np.float32).tocsr()
    o_nt = Meniscus(device="cpu", seed=0).fit_transform(X_nt)
    rem_nt = 1.0 - float(o_nt["X_clean"].sum()) / max(float(X_nt.sum()), 1.0)
    assert rem_nt <= 5e-4, f"Unlogged normalize_total null removed {100*rem_nt:.4f}%"


def test_v090_nb3_mixed_size_ramp_and_mito_enriched_zero_soup():
    """1-type & 5-type NB(3), mixed-size x depth-ramp, and mito-enriched 0%-soup empties keep native RNA."""
    rng = np.random.default_rng(44)
    N, G = 1000, 600
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    L = rng.lognormal(np.log(2000.0), 0.4, size=N)

    mu1 = L[:, None] * p0[None, :]
    X_nb1 = sp.csr_matrix(rng.poisson(rng.gamma(3.0, scale=np.maximum(mu1, 1e-12) / 3.0)).astype(np.float32))
    o1 = Meniscus(device="cpu", seed=0).fit_transform(X_nb1)
    assert 1.0 - float(o1["X_clean"].sum()) / float(X_nb1.sum()) <= 5e-4

    Ps = np.tile(p0, (5, 1))
    nd = int(0.10 * G)
    for c in range(5):
        gd = rng.choice(G, nd, replace=False)
        Ps[c, gd] *= np.exp(rng.choice([-1.0, 1.0], nd) * 1.5)
    Ps /= Ps.sum(axis=1, keepdims=True)
    c5 = np.repeat(np.arange(5), N // 5)
    mu5 = L[:, None] * Ps[c5]
    X_nb5 = sp.csr_matrix(rng.poisson(rng.gamma(3.0, scale=np.maximum(mu5, 1e-12) / 3.0)).astype(np.float32))
    o5 = Meniscus(device="cpu", seed=0).fit_transform(X_nb5)
    assert 1.0 - float(o5["X_clean"].sum()) / float(X_nb5.sum()) <= 5e-4

    # Mito-enriched 0%-soup empties (30 genes at 0.3% native RNA and 30% of empties -> 0% native mito loss!)
    rgm = np.random.default_rng(77); Nm, Gm = 1200, 800
    tm = np.r_[np.zeros(600, int), np.ones(600, int)]
    Pm = np.zeros((2, Gm)); Pm[0, 30:415] = 1.0; Pm[1, 415:] = 1.0; Pm /= Pm.sum(1, keepdims=True)
    Pm *= 0.997; Pm[:, :30] = 0.003 / 30.0
    Lm = rgm.lognormal(np.log(3000.0), 0.4, Nm)
    Xm = sp.csr_matrix(rgm.poisson(Lm[:, None] * Pm[tm]).astype(np.float32))
    pe_m = 0.7 * Pm.mean(0); pe_m[:30] = 0.3 / 30.0
    om = Meniscus(device="cpu", seed=0).fit_transform(Xm, empty_profile=pe_m)
    mt_loss = 1.0 - float(om["X_clean"][:, :30].sum()) / max(float(Xm[:, :30].sum()), 1.0)
    assert mt_loss <= 0.01, f"Mito-enriched 0%-soup empties lost {100*mt_loss:.2f}% native mito RNA"


def test_v090_edge_guards_int32_all_zero_binary_and_absent_gene_empties():
    """Verify int32 indices, all-zero rows, binary 0/1 empties, absent-gene empties, and clean singlet removal."""
    rng = np.random.default_rng(77)
    N, G = 600, 240
    P = np.zeros((2, G), dtype=np.float64)
    P[0, :120] = 1.0 / 120.0
    P[1, 120:] = 1.0 / 120.0
    p_soup = 0.5 * P[0] + 0.5 * P[1]
    cl = np.repeat(np.arange(2), N // 2)
    L = rng.lognormal(np.log(1500.0), 0.45, size=N)
    X_nat = rng.poisson(L[:, None] * P[cl])
    X_amb = rng.poisson(120.0 * p_soup[None, :] * np.ones((N, 1)))
    X = sp.csr_matrix((X_nat + X_amb).astype(np.float32))
    X = sp.vstack([sp.csr_matrix((1, G), dtype=np.float32), X], format="csr")
    X.indices = X.indices.astype(np.int32)
    X.indptr = X.indptr.astype(np.int32)

    Xe_bin = sp.csr_matrix((rng.poisson(40.0 * p_soup[None, :], size=(300, G)) > 0).astype(np.float32))
    ad_c = ad.AnnData(X=X.copy()); ad_c.var_names = [f"g{i}" for i in range(G)]
    ad_e = ad.AnnData(X=Xe_bin); ad_e.var_names = ad_c.var_names
    out = Meniscus(device="cpu", seed=0).fit_transform(ad_c, empty_adata=ad_e, copy=True)
    Xc = sp.csr_matrix(out.layers["meniscus_clean"])
    assert float(out.obs["meniscus_ambient_fraction"].iloc[0]) == 0.0
    assert Xc[0].nnz == 0
    off_raw = float(X[1:301, 120:].sum() + X[301:, :120].sum())
    off_cl = float(Xc[1:301, 120:].sum() + Xc[301:, :120].sum())
    assert (1.0 - off_cl / off_raw) >= 0.75

    # Empties whose only expressed genes are absent from active cells must run cleanly without IndexError
    X_ab = sp.hstack([sp.csr_matrix(rng.poisson(5.0, (200, 100)).astype(np.float32)), sp.csr_matrix((200, 5), dtype=np.float32)], format="csr")
    E_ab = sp.hstack([sp.csr_matrix((100, 100), dtype=np.float32), sp.csr_matrix(np.ones((100, 5), dtype=np.float32))], format="csr")
    gn = [f"g{i}" for i in range(105)]
    a_ab = ad.AnnData(X_ab); a_ab.var_names = gn; e_ab = ad.AnnData(E_ab); e_ab.var_names = gn
    o_ab = Meniscus(device="cpu", seed=0).fit_transform(a_ab, empty_adata=e_ab, copy=True)
    assert o_ab.shape == (200, 105)


def test_v090_chunked_synthetic_doublet_coo_exact_dedup():
    """Verify 4096-row multi-chunk synthetic doublet builder matches dense parent sum bit-for-bit."""
    rng = np.random.default_rng(9)
    N, G, n_syn = 40, 80, 4500
    X = sp.csr_matrix(rng.poisson(0.6, size=(N, G)).astype(np.float32))
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    p1 = torch.as_tensor(rng.integers(0, N, size=n_syn), dtype=torch.long)
    p2 = torch.as_tensor(rng.integers(0, N, size=n_syn), dtype=torch.long)
    r, c, v = _build_synthetic_doublet_coo_from_sample(mat, 1.0, 0, N, p1, p2, n_syn, G)
    got = sp.csr_matrix((v.numpy(), (r.numpy(), c.numpy())), shape=(n_syn, G)).toarray()
    expected = (X[p1.numpy()] + X[p2.numpy()]).toarray()
    np.testing.assert_allclose(got, expected, atol=1e-5)


def _fit(X, **k):
    X = sp.csr_matrix(np.asarray(X, np.float32))
    return X, sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, **k)["X_clean"])


def _five_types(n_types=5, G=1500):
    k = G // 2 // n_types
    P = np.zeros((n_types, G)); P[:, n_types * k:] = 1.0
    for c in range(n_types): P[c, c * k:(c + 1) * k] = 3.0
    return P / P.sum(1, keepdims=True)


def test_equal_depth_null_with_five_types_keeps_native_rna():
    """No soup, every cell sampled at the same expected depth."""
    P = _five_types(); X = np.random.default_rng(0).poisson(2000 * P[np.repeat(np.arange(5), 300)])
    X, C = _fit(X); assert 1 - C.sum() / X.sum() <= 5e-4


def test_log1p_normalised_null_with_eight_types_keeps_native_rna():
    rng = np.random.default_rng(5000); P = _five_types(8); t = np.repeat(np.arange(8), 187)
    X = rng.poisson(rng.lognormal(np.log(2000), .4, len(t))[:, None] * P[t]); X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    X, C = _fit(X); assert 1 - C.sum() / X.sum() <= 5e-4


def _two_types(rng, N, sigma, soup, L=1000.0, G=400):
    P = np.zeros((2, G)); P[0, :200] = P[1, 200:] = 1 / 200; t = np.arange(N) % 2; ps = P.mean(0)
    d = L * rng.lognormal(0, sigma, N); return rng.poisson(d[:, None] * P[t]) + rng.poisson(np.broadcast_to(soup * ps, (N, G))), t, ps


def test_one_small_lane_does_not_stop_the_run():
    """600 cells in one lane, 12 in another, one set of empty droplets."""
    rng = np.random.default_rng(1); X, _, ps = _two_types(rng, 612, .4, 60.); E = rng.poisson(60 * ps, (500, 400)); lane = np.r_[np.zeros(600, int), np.ones(12, int)]
    n = [f"g{i}" for i in range(400)]; a = ad.AnnData(sp.csr_matrix(X.astype(np.float32))); a.var_names = n; e = ad.AnnData(sp.csr_matrix(E.astype(np.float32))); e.var_names = n
    Meniscus(device="cpu", seed=0).fit_transform(a, empty_adata=e, sample_idx=lane, batch_idx=lane)


def test_empty_profile_is_a_profile_whatever_its_units():
    rng = np.random.default_rng(2); X, _, ps = _two_types(rng, 800, .4, 60.); r = []
    for k in (1.0, 1.0000021, 100.0):
        Y, C = _fit(X, empty_profile=ps * k); r.append(1 - C.sum() / Y.sum())
    assert max(r) - min(r) <= 2e-3, r


def test_five_fold_skewed_empties_with_realistic_depths():
    """The unmodified 0.8.4 test, with cell depths spread by 30 % instead of all equal."""
    rng = np.random.default_rng(71); X, t, ps = _two_types(rng, 800, .3, 60.); pe = ps.copy(); pe[200:] *= .2; X, C = _fit(X, empty_profile=pe * 5e4)
    off = lambda M: M[t == 0][:, 200:].sum() + M[t == 1][:, :200].sum()
    assert 1 - off(C) / off(X) >= 0.55


def _swap(share):
    """Two types, 1 % of every droplet swapped in from the cells' bulk; the smaller or larger second type also makes 80 % of the first type's genes weakly itself."""
    rng = np.random.default_rng(700); N, G = 1600, 900; nA = int(share * N); t = np.r_[np.zeros(nA, int), np.ones(N - nA, int)]; m = rng.gamma(2., .5, 300); P = np.zeros((2, G))
    P[0, :300] = m; P[1, 300:600] = rng.gamma(2., .5, 300); P[:, 600:] = rng.gamma(2., .5, 300); P /= P.sum(1, keepdims=True); own = P.copy(); b = P.mean(0); k = rng.choice(300, 240, replace=False); own[1, k] = .03 * b[k] * np.exp(rng.exponential(1., 240))
    L = rng.lognormal(np.log(4000), .4, N); nat = rng.poisson(L[:, None] * own[t]); X = nat + rng.poisson(.01 * L[:, None] * (nat.sum(0) / nat.sum())[None]); X, C = _fit(X)
    return 1 - C[t == 0][:, 300:600].sum() / X[t == 0][:, 300:600].sum()


def test_swapped_rna_removal_is_continuous_in_cell_composition():
    a, b = _swap(.48), _swap(.52); assert abs(a - b) <= .10, (a, b)


def test_r3_no_jump_when_empties_change_by_tenth_percent():
    """Foreign RNA removal varies smoothly across 0.1% empty-profile skew steps without discontinuous jumps."""
    rng = np.random.default_rng(72)
    N, G = 400, 400
    P = np.zeros((2, G))
    P[0, :200] = P[1, 200:] = 1.0 / 200.0
    t = np.arange(N) % 2
    ps = P.mean(0)
    L = 1000.0 * np.exp(0.3 * rng.standard_normal(N))
    X = sp.csr_matrix((rng.poisson(L[:, None] * P[t]) + rng.poisson(np.broadcast_to(60.0 * ps, (N, G)))).astype(np.float32))
    off = lambda M: float(M[t == 0][:, 200:].sum() + M[t == 1][:, :200].sum())
    vals = []
    for i in (0, 3, 5, 6, 8, 12):
        pe = ps.copy()
        pe[200:] /= 1.337 + 0.001 * i
        C = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=pe / pe.sum())["X_clean"])
        vals.append(100.0 * (1.0 - off(C) / off(X)))
    assert float(np.abs(np.diff(vals)).max()) <= 1.0, vals


def test_r3_ten_percent_soup_preserves_native_mitochondrial_rna():
    """Genes at 1% native expression and 30% of a 10% soup keep their native mitochondrial RNA with matching empties."""
    rng = np.random.default_rng(300)
    N, G, f, share = 1500, 800, 0.01, 0.30
    t = np.repeat(np.arange(3), N // 3)
    P = np.zeros((3, G))
    P[:, 330:] = rng.dirichlet(np.ones(G - 330) * 0.7) * 100.0
    for c in range(3):
        P[c, 30 + c * 100:30 + (c + 1) * 100] = rng.gamma(1.0, 1.0, 100) * 0.6
    P /= P.sum(1, keepdims=True)
    mt = rng.dirichlet(np.ones(30) * 2.0)
    cells = P.mean(0)
    P = (1.0 - f) * P
    P[:, :30] = f * mt
    ps = (1.0 - share) * cells
    ps[:30] = share * mt
    ps /= ps.sum()
    L = rng.lognormal(np.log(3000.0), 0.4, N)
    nat = rng.poisson(L[:, None] * P[t])
    s = rng.poisson(np.broadcast_to(300.0 * ps[None], (N, G)))
    X = sp.csr_matrix((nat + s).astype(np.float32))
    C = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=ps)["X_clean"])
    lost = max(float((X - C)[:, :30].sum()) - float(s[:, :30].sum()), 0.0) / float(nat[:, :30].sum())
    assert lost <= 0.10, f"{100.0 * lost:.1f}% native mito RNA deleted"


def test_r3_zero_soup_single_type_empties_null_tight():
    """Zero-soup 5-type Negative Binomial data with single-type empty profile removes at most 0.05% of counts."""
    rng = np.random.default_rng(100)
    p0 = rng.dirichlet(np.ones(1500) * 0.5)
    P = np.tile(p0, (5, 1))
    for c in range(5):
        g = rng.choice(1500, 150, replace=False)
        P[c, g] *= np.exp(rng.choice([-1.0, 1.0], 150) * 1.5)
    P /= P.sum(1, keepdims=True)
    t = np.repeat(np.arange(5), 400)
    L = rng.lognormal(np.log(2000.0), 0.4, 2000)
    mu = L[:, None] * P[t]
    X = sp.csr_matrix(rng.poisson(rng.gamma(3.0, np.maximum(mu, 1e-12) / 3.0)).astype(np.float32))
    C = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=P[0])["X_clean"])
    assert 100.0 * (1.0 - float(C.sum()) / float(X.sum())) <= 0.05


def test_r3_small_lane_emits_explicit_warning():
    """A lane without enough cells per lineage to form depth bins emits a UserWarning instead of silently skipping."""
    import warnings
    rng = np.random.default_rng(2001)
    G = 200
    P = np.zeros((2, G))
    P[0, :90] = 1.0 / 90.0
    P[1, 90:180] = 1.0 / 90.0
    P[:, 180:] = 1.0 / 90.0
    P /= P.sum(1, keepdims=True)
    t = np.r_[np.arange(300) % 2, np.arange(10) % 2]
    lane = np.r_[np.zeros(300, dtype=int), np.ones(10, dtype=int)]
    X = sp.csr_matrix(rng.poisson(1500.0 * P[t]).astype(np.float32))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        Meniscus(device="cpu", seed=0).fit_transform(X, sample_idx=lane, batch_idx=lane, empty_profile=P.mean(0))
    assert any("no cell type with 20" in str(w.message) for w in wrec), [str(w.message) for w in wrec]


def test_v090_uneven_gene_depth_exponent_zero_soup_null():
    """Zero-soup cells whose genes vary in depth-scaling exponent (Laplace scale 0.15) keep 100% of native RNA."""
    rng = np.random.default_rng(1)
    N, G = 1000, 800
    P = np.tile(rng.dirichlet(np.ones(G) * 0.5), (5, 1))
    for c in range(5):
        g = rng.choice(G, 80, replace=False)
        P[c, g] *= np.exp(rng.choice([-1.0, 1.0], 80) * 1.5)
    P /= P.sum(1, keepdims=True)
    t = np.repeat(np.arange(5), N // 5)
    L = rng.lognormal(np.log(2000.0), 0.4, N)
    alpha = rng.laplace(0.0, 0.15, G).clip(-0.6, 0.6)
    W = np.power((L / np.median(L))[:, None], 1.0 + alpha[None, :]) * P[t]
    W *= L[:, None] / np.maximum(W.sum(1, keepdims=True), 1e-12)
    X = sp.csr_matrix(rng.poisson(W).astype(np.float32))
    for ep in (None, P.mean(0)):
        C = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=ep)["X_clean"])
        assert 100.0 * (1.0 - float(C.sum()) / float(X.sum())) <= 0.05


def test_v090_binary_01_with_single_type_empties_zero_false_removal():
    """Binary 0/1 matrix with single-type empty profile removes at most 0.05% of entries."""
    rng = np.random.default_rng(42)
    N, G = 1000, 800
    P = np.tile(rng.dirichlet(np.ones(G) * 0.5), (5, 1))
    for c in range(5):
        g = rng.choice(G, 80, replace=False)
        P[c, g] *= np.exp(rng.choice([-1.0, 1.0], 80) * 1.5)
    P /= P.sum(1, keepdims=True)
    t = np.repeat(np.arange(5), N // 5)
    L = rng.lognormal(np.log(1200.0), 0.4, N)
    X = sp.csr_matrix((rng.poisson(L[:, None] * P[t]) > 0).astype(np.float32))
    ep_bin = np.asarray(X[t == 0].sum(0)).ravel()
    C = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=ep_bin)["X_clean"])
    assert 100.0 * (1.0 - float(C.sum()) / float(X.sum())) <= 0.05


def test_r5_single_population_matching_empties_no_fft_crash():
    """A single homogeneous population with matching empty profile (zero witness rows) runs cleanly across PyTorch >= 2.1 and removes ~0%."""
    rng = np.random.default_rng(11)
    N, G = 500, 400
    p = rng.dirichlet(np.ones(G) * 0.5)
    L = rng.lognormal(np.log(1500.0), 0.35, N)
    X = sp.csr_matrix(rng.poisson(rng.gamma(3.0, np.maximum(L[:, None] * p[None], 1e-12) / 3.0)).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p)
    C = sp.csr_matrix(out["X_clean"])
    assert 100.0 * (1.0 - float(C.sum()) / float(X.sum())) <= 0.1


def test_r5_single_population_with_multi_type_empties_recovers_soup():
    """A single-population lane carrying 10% multi-type soup with matching multi-type empties removes >=50% of planted soup."""
    rng = np.random.default_rng(29)
    N, G = 600, 600
    P = np.zeros((4, G), dtype=np.float64)
    for c in range(4):
        P[c, c * 100:(c + 1) * 100] = rng.gamma(1.5, 1.0, 100)
    P[:, 400:] = rng.gamma(1.0, 1.0, 200)[None, :] * 0.4
    P /= P.sum(1, keepdims=True)
    p_soup = P.mean(0)
    L = rng.lognormal(np.log(2000.0), 0.35, N)
    nat = rng.poisson(L[:, None] * P[0][None])
    soup = rng.poisson(np.broadcast_to(220.0 * p_soup[None], (N, G)))
    X = sp.csr_matrix((nat + soup).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X, empty_profile=p_soup)
    C = sp.csr_matrix(out["X_clean"])
    removed_frac = float(X.sum() - C.sum()) / max(float(soup.sum()), 1.0)
    assert 0.50 <= removed_frac <= 1.25, f"Expected 50%-125% planted soup recovery on 1-pop lane, got {100*removed_frac:.1f}%"


def test_r6_sorted_99pct_pure_lane_no_over_removal():
    """A 99%-pure sorted lane (dominant population plus 1% stray cells) with multi-type empties neither strips native RNA under 3% soup nor removes >1% at 0% soup."""
    rng = np.random.default_rng(73)
    N_dom, N_stray, G = 800, 12, 600
    P = np.zeros((4, G), dtype=np.float64)
    for c in range(4):
        P[c, c * 100:(c + 1) * 100] = rng.gamma(1.5, 1.0, 100)
    P[:, 400:] = rng.gamma(1.0, 1.0, 200)[None, :] * 0.4
    P /= P.sum(1, keepdims=True)
    p_soup = P.mean(0)
    t = np.r_[np.zeros(N_dom, dtype=int), rng.integers(1, 4, size=N_stray)]
    L = rng.lognormal(np.log(2000.0), 0.35, len(t))
    nat = rng.poisson(L[:, None] * P[t])
    # (a) 0% soup
    X0 = sp.csr_matrix(nat.astype(np.float32))
    C0 = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X0, empty_profile=p_soup)["X_clean"])[:N_dom]
    lost0 = 100.0 * float((X0[:N_dom] - C0).maximum(0).sum()) / float(X0[:N_dom].sum())
    assert lost0 <= 1.0, f"99%-pure zero-soup lane lost {lost0:.2f}% native RNA"
    # (b) 3% planted soup
    soup = rng.poisson(np.broadcast_to(62.0 * p_soup[None], (len(t), G)))
    X3 = sp.csr_matrix((nat + soup).astype(np.float32))
    C3 = sp.csr_matrix(Meniscus(device="cpu", seed=0).fit_transform(X3, empty_profile=p_soup)["X_clean"])[:N_dom]
    rem_mult = float(X3[:N_dom].sum() - C3.sum()) / max(float(soup[:N_dom].sum()), 1.0)
    own_lost = 100.0 * float((X0[:N_dom] - C3).maximum(0).sum()) / float(X0[:N_dom].sum())
    assert rem_mult <= 2.0, f"99%-pure 3%-soup lane removed {rem_mult:.2f}x planted soup"
    assert own_lost <= 5.0, f"99%-pure 3%-soup lane lost {own_lost:.2f}% native RNA"
