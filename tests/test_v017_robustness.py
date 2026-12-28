import warnings
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from meniscus import Meniscus


def _sim_nb(rng, n, p, depths, theta=15.0):
    mu = depths[:, None] * p[None, :]
    gam = rng.gamma(shape=theta, scale=1.0 / theta, size=mu.shape)
    return sp.csr_matrix(rng.poisson(np.maximum(mu * gam, 0.0)).astype(np.float32))


def test_k1_two_type_doublet_detection_and_continuum_null():
    """When K_star == 1, interior two-type doublets are detected with high AUC while 1D continua stay quiet."""
    rng = np.random.default_rng(101)
    G = 240
    p1 = np.full(G, 0.25); p1[:90] = 6.0; p1 /= p1.sum()
    p2 = np.full(G, 0.25); p2[90:180] = 6.0; p2 /= p2.sum()
    X1 = _sim_nb(rng, 450, p1, rng.lognormal(np.log(1500), 0.25, 450))
    X2 = _sim_nb(rng, 450, p2, rng.lognormal(np.log(1500), 0.25, 450))
    Xd = sp.csr_matrix(X1[:90].toarray() + X2[:90].toarray())
    X = sp.vstack([X1, X2, Xd], format="csr")
    y = np.array([0] * 900 + [1] * 90)
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    assert out["K_star"] == 1
    auc = float(roc_auc_score(y, out["doublet_prob"]))
    assert auc >= 0.95, f"K==1 doublet prob AUC collapsed: {auc:.4f}"
    assert int((out["doublet_prob"][y == 1] >= 0.5).sum()) >= 45

    t = rng.uniform(0.0, 1.0, 500)
    P_c = (1.0 - t)[:, None] * p1[None, :] + t[:, None] * p2[None, :]
    X_c = sp.csr_matrix(rng.poisson(1500.0 * P_c).astype(np.float32))
    oc = Meniscus(device="cpu", seed=0).fit_transform(X_c, materialize_clean=False)
    assert float((oc["doublet_prob"] >= 0.5).mean()) < 0.03


def test_imbalanced_three_type_doublet_recovery():
    """Rare-minority heterotypic doublets (96/2/2) are recovered without homotypic dilution or false empty warnings."""
    rng = np.random.default_rng(104)
    G = 300
    base = np.full(G, 0.2)
    p1 = base.copy(); p1[0:60] = 8.0; p1 /= p1.sum()
    p2 = base.copy(); p2[60:120] = 8.0; p2 /= p2.sum()
    p3 = base.copy(); p3[120:180] = 8.0; p3 /= p3.sum()
    X1 = _sim_nb(rng, 1920, p1, rng.lognormal(np.log(2000), 0.2, 1920))
    X2 = _sim_nb(rng, 40, p2, rng.lognormal(np.log(2000), 0.2, 40))
    X3 = _sim_nb(rng, 40, p3, rng.lognormal(np.log(2000), 0.2, 40))
    Xd12 = sp.csr_matrix(X1[:30].toarray() + X2[:30].toarray())
    Xd13 = sp.csr_matrix(X1[30:60].toarray() + X3[:30].toarray())
    X = sp.vstack([X1, X2, X3, Xd12, Xd13], format="csr")
    y = np.array([0] * 2000 + [1] * 60)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    emp_w = [w for w in rec if "empty" in str(w.message).lower()]
    assert len(emp_w) == 0, f"Unexpected empty warning on clean 96/2/2 matrix: {emp_w}"
    auc = float(roc_auc_score(y, out["doublet_prob"]))
    rec_d = float((out["doublet_prob"][y == 1] >= 0.5).mean())
    assert auc >= 0.95 and rec_d >= 0.80, f"Imbalanced 96/2/2 doublets failed: auc={auc:.4f}, rec={rec_d:.4f}"


def test_transform_rare_id_phi_stability_and_local_orthogonal_ood(tmp_path):
    """transform() keeps rare ID cells drift-free, scores heteroscedastic + orthogonal OOD cleanly, and scales across 1x-40x unseen queries."""
    rng = np.random.default_rng(102)
    G = 600
    b = rng.gamma(1.0, 1.0, G); b /= b.sum()
    pA = b.copy(); pA[0:50] *= 15.0; pA /= pA.sum()
    pB = b.copy(); pB[50:100] *= 15.0; pB /= pB.sum()
    pR = b.copy(); pR[100:150] *= 25.0; pR /= pR.sum()
    pO_orth = b.copy(); pO_orth[450:550] *= 25.0; pO_orth /= pO_orth.sum()
    pO_nearA = 0.82 * pA + 0.18 * pB; pO_nearA /= pO_nearA.sum()

    XA = _sim_nb(rng, 500, pA, rng.lognormal(np.log(3000), 0.10, 500), theta=60.0)
    XB = _sim_nb(rng, 500, pB, rng.lognormal(np.log(3000), 0.20, 500), theta=1.5)
    XR = _sim_nb(rng, 16, pR, rng.lognormal(np.log(3000), 0.15, 16), theta=20.0)
    X_ref = sp.vstack([XA, XB, XR], format="csr")
    m = Meniscus(device="cpu", seed=0)
    out_ref = m.fit_transform(X_ref, materialize_clean=False)

    q_r_unseen = m.transform(XR, unseen_batch=True)
    ref_norm = float(np.linalg.norm(out_ref["Z"][1000:], axis=1).mean())
    rel_drift = float(np.linalg.norm(q_r_unseen["Z"] - out_ref["Z"][1000:], axis=1).mean()) / max(ref_norm, 1e-6)
    assert rel_drift < 0.05, f"Rare ID unseen_batch=True rel drift too high: {rel_drift:.4f}"

    q_B = m.transform(_sim_nb(rng, 100, pB, rng.lognormal(np.log(3000), 0.20, 100), theta=1.5))
    q_nearA = m.transform(_sim_nb(rng, 100, pO_nearA, rng.lognormal(np.log(3000), 0.10, 100), theta=60.0))
    q_orth = m.transform(_sim_nb(rng, 100, pO_orth, rng.lognormal(np.log(3000), 0.15, 100), theta=20.0))

    auc_het = float(roc_auc_score([0] * 100 + [1] * 100, np.concatenate([q_B["ood_distance"], q_nearA["ood_distance"]])))
    auc_orth = float(roc_auc_score([0] * 100 + [1] * 100, np.concatenate([q_B["ood_distance"], q_orth["ood_distance"]])))
    auc_rare = float(roc_auc_score([0] * 16 + [1] * 100, np.concatenate([q_r_unseen["ood_distance"], q_orth["ood_distance"]])))
    assert auc_het >= 0.90 and auc_orth >= 0.95 and auc_rare >= 0.98, (auc_het, auc_orth, auc_rare)

    XA_sub = XA[:40]
    ood_1x = float(np.median(m.transform(XA_sub, unseen_batch=True)["ood_distance"]))
    for c in (4.0, 10.0, 40.0):
        X_amp = XA_sub.copy()
        X_amp.data = X_amp.data * float(c) * rng.uniform(0.95, 1.05, size=X_amp.data.shape).astype(np.float32)
        ood_c = float(np.median(m.transform(X_amp, unseen_batch=True)["ood_distance"]))
        assert ood_c < max(1.6, 1.5 * ood_1x), f"Amplified {c}x unseen query inflated OOD: {ood_c:.3f} vs 1x={ood_1x:.3f}"

    ckpt = tmp_path / "m_ood.pt"
    m.save(ckpt)
    m_ld = Meniscus.load(ckpt, device="cpu")
    q_ld = m_ld.transform(XR, unseen_batch=True)
    np.testing.assert_allclose(q_ld["Z"], q_r_unseen["Z"], atol=1e-6)
    np.testing.assert_allclose(q_ld["ood_distance"], q_r_unseen["ood_distance"], atol=1e-6)
    q_s0 = m.transform(XR[:8], unseen_batch=True)
    np.testing.assert_allclose(q_s0["ood_distance"], q_r_unseen["ood_distance"][:8], atol=1e-6)


def test_per_gene_dispersion_prevents_bursty_gene_weight_inversion():
    """Gene-specific dispersion prevents bursty housekeeping genes from outranking clean DE markers."""
    rng = np.random.default_rng(600)
    G = 600
    b = rng.gamma(1.0, 1.0, G); b /= b.sum()
    theta = np.full(G, 2.0); theta[:180] = 100.0
    P = [b.copy() for _ in range(3)]
    for k in range(3):
        P[k][k * 40 : (k + 1) * 40] *= 2.0
        P[k] /= P[k].sum()
    is_de = np.zeros(G, dtype=bool); is_de[:120] = True
    X = sp.vstack([
        sp.csr_matrix(
            rng.poisson(
                np.maximum(
                    rng.lognormal(np.log(3000), 0.25, 250)[:, None] * P[k][None, :]
                    * rng.gamma(theta[None, :], 1.0 / theta[None, :], size=(250, G)),
                    0.0,
                )
            ).astype(np.float32)
        )
        for k in range(3)
    ], format="csr")
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    auc_gw = float(roc_auc_score(is_de, out["gene_weight"]))
    auc_gs = float(roc_auc_score(is_de, out["gene_significance"]))
    assert auc_gw >= 0.88 and auc_gs >= 0.88, f"gene_weight/sig inverted: {auc_gw:.4f}, {auc_gs:.4f}"

    depths0 = rng.lognormal(np.log(3000), 0.25, 600)
    mu0 = depths0[:, None] * b[None, :]
    X0 = sp.csr_matrix(rng.poisson(mu0 * rng.gamma(theta[None, :], 1.0 / theta[None, :], mu0.shape)).astype(np.float32))
    o0 = Meniscus(device="cpu", seed=0).fit_transform(X0, materialize_clean=False)
    assert o0["K_star"] == 0 and float(o0["gene_significance"][~is_de].mean()) < 0.10


def test_multitype_ambient_detection_monotonicity_and_hk_conservation():
    """Moderate-FC multitype soup is detected monotonically across FC=10..12 while zero-ambient HK keeps 100% counts."""
    K, G = 6, 300
    est_by_fc = {}
    for fc in (10.0, 12.0):
        rng = np.random.default_rng(106)
        P = np.full((K, G), 1.0)
        for k in range(K):
            P[k, k * 50 : (k + 1) * 50] = fc
        P /= P.sum(axis=1, keepdims=True)
        y = np.repeat(np.arange(K), 300)
        d = rng.lognormal(np.log(3000), 0.35, len(y))
        soup = P.mean(axis=0)
        X_s = sp.csr_matrix((rng.poisson(d[:, None] * P[y]) + rng.poisson(450.0 * np.broadcast_to(soup[None, :], (len(y), G)))).astype(np.float32))
        o_s = Meniscus(device="cpu", seed=0).fit_transform(X_s, empty_profile=soup * 1e5, materialize_clean=False)
        est_by_fc[fc] = float(o_s["ambient_fraction"].mean())
        assert est_by_fc[fc] > 0.08, f"Multitype soup missed at FC={fc}: {est_by_fc[fc]:.4f}"
    assert abs(est_by_fc[12.0] - est_by_fc[10.0]) < 0.025, f"Non-monotone FC=10->12 jump: {est_by_fc}"

    rng0 = np.random.default_rng(107)
    P0 = np.zeros((3, 240))
    P0[:, :60] = 5.0
    for k in range(3):
        P0[k, 60 + k * 60 : 60 + (k + 1) * 60] = 10.0
    P0 /= P0.sum(axis=1, keepdims=True)
    y0 = rng0.integers(0, 3, 600)
    d0 = rng0.lognormal(np.log(2000), 0.35, 600)
    X0 = sp.csr_matrix(rng0.poisson(d0[:, None] * P0[y0]).astype(np.float32))
    o0 = Meniscus(device="cpu", seed=0).fit_transform(X0, materialize_clean=True)
    hk_raw = float(X0[:, :60].sum())
    hk_cln = float(o0["X_clean"][:, :60].sum())
    assert hk_cln / hk_raw > 0.999, f"Zero-ambient HK erased: {1.0 - hk_cln / hk_raw:.4f}"


def test_imbalanced_batch_alignment_preserves_minority_unique_state():
    """98/2 imbalanced alignment preserves a minority-batch-unique subtype without merging it into a shared state."""
    rng = np.random.default_rng(335)
    G = 600
    b = rng.gamma(1.0, 1.0, G); b /= b.sum()
    pM = b.copy(); pM[:60] *= 15.0; pM /= pM.sum()
    pN = b.copy(); pN[60:110] *= 15.0; pN[110:130] *= 8.0; pN /= pN.sum()
    pE = b.copy(); pE[60:110] *= 15.0; pE[130:155] *= 10.0; pE /= pE.sum()
    sh = np.exp(rng.normal(0.0, 0.4, G))
    X = sp.vstack([
        _sim_nb(rng, 1470, pM, rng.lognormal(np.log(2000), 0.25, 1470)),
        _sim_nb(rng, 1470, pN, rng.lognormal(np.log(2000), 0.25, 1470)),
        _sim_nb(rng, 30, (pN * sh) / (pN * sh).sum(), rng.lognormal(np.log(2000), 0.25, 30)),
        _sim_nb(rng, 30, (pE * sh) / (pE * sh).sum(), rng.lognormal(np.log(2000), 0.25, 30)),
    ], format="csr")
    batch = np.array([0] * 2940 + [1] * 60)
    y = np.array(["M"] * 1470 + ["N"] * 1470 + ["N"] * 30 + ["E"] * 30)
    out = Meniscus(device="cpu", seed=2).fit_transform(X, batch_idx=batch, materialize_clean=False)
    Z = out["Z"]
    nbr = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z[y == "E"], return_distance=False)[:, 1:]
    pur = float((y[nbr] == "E").mean())
    assert pur >= 0.80, f"Minority-batch unique state merged: purity={pur:.3f}"


def test_clean_shallow_cell_types_not_flagged_empty_and_deep_umi_phi_and_n1_contract():
    """Clean shallow biological cell types stay occupied (0% empty, 0 warnings); deep UMI keeps phi_s ~ 1; N=1 returns K_star=0."""
    rng = np.random.default_rng(112)
    G = 300
    base = np.full(G, 0.1)
    P = np.tile(base, (5, 1))
    for k in range(5):
        P[k, k * 50 : (k + 1) * 50] = 6.0
    P /= P.sum(axis=1, keepdims=True)

    X_deep = sp.vstack([_sim_nb(rng, 150, P[k], np.full(150, 30000.0), theta=5.0) for k in range(3)], format="csr")
    m_d = Meniscus(device="cpu", seed=0)
    m_d.fit_transform(X_deep, materialize_clean=False)
    assert float(m_d.phi_b_[0]) <= 1.25, f"Deep UMI phi_s inflated: {float(m_d.phi_b_[0]):.3f}"

    X1 = sp.csr_matrix(rng.poisson(2.0, size=(1, 50)).astype(np.float32))
    o1 = Meniscus(device="cpu", seed=0).fit_transform(X1, materialize_clean=False)
    assert o1["K_star"] == 0 and o1["has_latent_structure"] is False and o1["Z"].shape == (1, 0)

    for X_clean in (
        sp.vstack([_sim_nb(rng, 300, P[0], rng.lognormal(np.log(800), 0.2, 300)), _sim_nb(rng, 300, P[1], rng.lognormal(np.log(2400), 0.2, 300))], format="csr"),
        sp.vstack([_sim_nb(rng, 100, P[0], rng.lognormal(np.log(500), 0.2, 100))] + [_sim_nb(rng, 225, P[k], rng.lognormal(np.log(2500), 0.2, 225)) for k in range(1, 5)], format="csr"),
    ):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            oc = Meniscus(device="cpu", seed=0).fit_transform(X_clean, materialize_clean=False)
        emp_w = [w for w in rec if "empty" in str(w.message).lower()]
        assert len(emp_w) == 0, f"False empty warning on clean biological-depth tissue: {emp_w}"
        assert float((oc["occupancy_weights"] < 0.5).mean()) == 0.0


def test_smooth_pcr_intercept_no_low_mean_cliff():
    """Conditional PCR factor refinement transitions smoothly across low-mean gene counts without discontinuities."""
    import torch
    from meniscus._matrix import RowBlockMatrix
    from meniscus._spectral import refine_conditional_sample_pcr_factor

    phis = []
    for n_low in (8, 9, 10, 11):
        rng = np.random.default_rng(200)
        N, G = 400, 180
        mu_mol = np.concatenate([np.full(n_low, 0.25), np.linspace(3.0, 10.0, G - n_low)])
        mu = np.broadcast_to(mu_mol[None, :], (N, G))
        Y = rng.poisson(mu * rng.gamma(5.0, 1.0 / 5.0, size=(N, G))).astype(np.float32)
        jit = rng.uniform(0.95, 1.05, size=(N, G)).astype(np.float32)
        X = sp.csr_matrix(Y * 10.0 * jit)
        mat = RowBlockMatrix(X, device=torch.device("cpu"))
        st = torch.zeros(N, dtype=torch.long)
        phi = float(refine_conditional_sample_pcr_factor(mat, st, np.array([0, N], dtype=np.int64), 1, 1, G)[0].item())
        phis.append(phi)
    assert min(phis) >= 6.5 and max(phis) / min(phis) < 1.25, f"Discontinuous PCR factor across n_low=8..11: {phis}"
