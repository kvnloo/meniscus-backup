"""Public-API regression, invariant, and mutant-killing tests for Meniscus v0.8.4."""
import warnings
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

import meniscus
from meniscus import Meniscus
from meniscus._alignment import batch_unique_safe_align, fast_kmeans_anchors
from meniscus._matrix import safe_multinomial


def test_version_v084():
    assert tuple(int(x) for x in meniscus.__version__.split(".")) >= (0, 8, 4)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_safe_multinomial_validation_right_bound_and_determinism(device):
    dev = torch.device(device)
    for bad in ([0.5, float("nan"), 0.5], [0.5, float("inf"), 0.5], [-0.1, 0.5, 0.6]):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="finite non-negative"):
                safe_multinomial(torch.tensor(bad, dtype=torch.float32, device=dev), 10)
        assert not any(issubclass(w.category, RuntimeWarning) for w in ws)

    with pytest.raises(ValueError, match="empty"):
        safe_multinomial(torch.empty((0,), dtype=torch.float32, device=dev), 5)
    em = safe_multinomial(torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev), 0)
    assert em.numel() == 0 and em.dtype == torch.long

    # Leading zero-probability bin must NEVER be sampled even at exact u == 0.0 (pins searchsorted right=True!)
    p_lead0 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    orig_rand = torch.rand
    torch.rand = lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float64), device=kw.get("device", dev))
    try:
        s_zero_u = safe_multinomial(p_lead0, 32)
    finally:
        torch.rand = orig_rand
    assert bool((s_zero_u == 1).all()), f"Leading zero-prob bin sampled at u=0.0: {s_zero_u.tolist()}"

    p_two = torch.tensor([0.8, 0.2], dtype=torch.float32, device=dev)
    g1 = torch.Generator(device=dev).manual_seed(19)
    g2 = torch.Generator(device=dev).manual_seed(19)
    s1 = safe_multinomial(p_two, 4000, generator=g1)
    s2 = safe_multinomial(p_two, 4000, generator=g2)
    assert torch.equal(s1, s2)
    assert 0.76 <= float((s1 == 0).float().mean().item()) <= 0.84


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_fast_kmeans_exact_ties_and_multichunk_parity(device):
    dev = torch.device(device)
    rng = np.random.default_rng(31)
    c0 = rng.normal([1.0, 0.0, 0.0, 0.0], 0.02, size=(4096, 4)).astype(np.float32)
    c1 = rng.normal([-1.0, 0.0, 0.0, 0.0], 0.02, size=(4096, 4)).astype(np.float32)
    tail = rng.normal([0.2, 0.98, 0.0, 0.0], 0.02, size=(3000, 4)).astype(np.float32)
    probe = np.tile(np.array([[-0.15, 0.99, 0.0, 0.0]], dtype=np.float32), (50, 1))
    Z = torch.as_tensor(np.vstack([c0, c1, tail, probe]), dtype=torch.float32, device=dev)
    a0 = fast_kmeans_anchors(Z, 2, seed=0, n_lloyd=15)
    c0_id = int(torch.mode(a0[:4096]).values.item())
    c1_id = int(torch.mode(a0[4096:8192]).values.item())
    probe_id = int(torch.mode(a0[11192:]).values.item())
    assert c0_id != c1_id and probe_id == c0_id
    for _ in range(4):
        assert torch.equal(a0, fast_kmeans_anchors(Z, 2, seed=0, n_lloyd=15))


def _make_multibatch_counts(seed=43, n_per=120):
    rng = np.random.default_rng(seed)
    G = 150
    p = np.full((3, G), 0.01)
    p[0, :50] = 6.0
    p[1, 50:100] = 6.0
    p[2, 100:] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    bm = np.ones((2, G))
    bm[1] = np.exp(rng.normal(0.0, 0.75, size=G))
    types = np.concatenate([np.repeat([0, 1], n_per), np.repeat([0, 1], n_per)])
    batches = np.array(["B0"] * (2 * n_per) + ["B1"] * (2 * n_per))
    b_int = (batches == "B1").astype(int)
    X = sp.csr_matrix(rng.poisson(1000.0 * p[types] * bm[b_int]).astype(np.float32))
    # Novel cell type 2 NEVER seen in reference!
    X_nov = sp.csr_matrix(rng.poisson(1000.0 * p[np.full(80, 2)] * bm[1]).astype(np.float32))
    return X, batches, types, X_nov


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_known_batch_routing_row_independence_unseen_ood_and_validation(device, tmp_path):
    X, batches, types, X_nov = _make_multibatch_counts(seed=43, n_per=120)
    a_ref = ad.AnnData(X=X.copy(), obs=pd.DataFrame({"batch": batches, "sample": ["S0"] * 240 + ["S1"] * 240}, index=[f"c{i}" for i in range(X.shape[0])]))

    m = Meniscus(device=device, seed=0)
    m.fit_transform(a_ref, batch_key="batch", copy=False, materialize_clean=False)
    assert getattr(m, "align_state_", None) is not None
    assert getattr(m, "batch_key_", None) == "batch"

    # 1. Plain transform(adata_q) MUST automatically route via saved batch_key_=="batch" and beat k-NN drift!
    z_auto = m.transform(a_ref, copy=True).obsm["X_meniscus"]
    z_expl = m.transform(a_ref, batch_key="batch", copy=True).obsm["X_meniscus"]
    np.testing.assert_allclose(z_auto, z_expl, atol=1e-6)
    a_swap = a_ref[:40].copy()
    a_swap.obs["batch"] = "B1"
    z_sw_auto = m.transform(a_swap, copy=True).obsm["X_meniscus"]
    z_sw_expl = m.transform(a_swap, batch_key="batch", copy=True).obsm["X_meniscus"]
    np.testing.assert_allclose(z_sw_auto, z_sw_expl, atol=1e-6)
    assert float(np.max(np.abs(z_sw_auto - m.transform(X[:40])["Z"]))) > 1e-2
    z_fit = a_ref.obsm["X_meniscus"]
    rel_drift = float(np.linalg.norm(z_auto - z_fit) / max(float(np.linalg.norm(z_fit)), 1e-6))
    assert rel_drift < 0.03, f"Known-batch canonical ridge drift too large: {rel_drift:.5f}"

    # 2. Exact row-wise independence: 1-cell query == 480-cell query to <= 1e-6 (kills global Frobenius stopping!)
    z_one = m.transform(X[:1], batch_idx=batches[:1])["Z"]
    np.testing.assert_allclose(z_one[0], z_auto[0], atol=1e-6)

    # 3. Explicit unseen_batch=True stays in unshifted raw rate space (zero novel-CT collapse!),
    #    while unseen batch labels with unseen_batch=False keep v0.8.3 local 15-NN alignment!
    q_nov_flag = m.transform(X_nov, unseen_batch=True)
    q_h_un = m.transform(X[:80], unseen_batch=True)
    assert float(q_nov_flag["ood_distance"].mean()) > 1.8 * float(q_h_un["ood_distance"].mean()), (
        f"Unseen novel cell type collapsed onto reference: nov={q_nov_flag['ood_distance'].mean():.3f}, h={q_h_un['ood_distance'].mean():.3f}"
    )
    # Unseen batch label string with unseen_batch=False must match dropping the batch column from query .obs (0.0 diff when sample_idx matches!)
    a_unseen_lbl = ad.AnnData(X=X[:40].copy(), obs=pd.DataFrame({"batch": ["UNSEEN_LAB"] * 40, "sample": ["S0"] * 40}, index=[f"u{i}" for i in range(40)]))
    a_unseen_drop = ad.AnnData(X=X[:40].copy(), obs=pd.DataFrame({"sample": ["S0"] * 40}, index=[f"u{i}" for i in range(40)]))
    q_ul = m.transform(a_unseen_lbl, sample_key="sample", copy=True)
    q_ud = m.transform(a_unseen_drop, sample_key="sample", copy=True)
    np.testing.assert_allclose(q_ul.obsm["X_meniscus"], q_ud.obsm["X_meniscus"], atol=1e-6)
    np.testing.assert_allclose(q_ul.obs["meniscus_ood_distance"].to_numpy(), q_ud.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)
    assert float(np.max(np.abs(q_ul.obsm["X_meniscus"] - m.transform(X[:40], unseen_batch=True)["Z"]))) > 1e-2

    # 4. Strict validation: missing batch_key raises KeyError (even with sample_key!), wrong-length batch_idx raises ValueError!
    with pytest.raises(KeyError, match="no_such_batch"):
        m.transform(a_ref[:20], batch_key="no_such_batch", sample_key="sample", copy=True)
    with pytest.raises(ValueError, match="batch_idx"):
        m.transform(X[:20], sample_idx=np.array(["S0"] * 20), batch_idx=np.array(["B0"] * 5))

    # 5. K_star == 0 model must initialize align_state_ = None cleanly (no AttributeError!)
    rng0 = np.random.default_rng(9)
    p0 = rng0.dirichlet(np.ones(120) * 0.8)
    X_null = sp.csr_matrix(rng0.poisson(np.broadcast_to(500.0 * p0[None, :], (200, 120))).astype(np.float32))
    m0 = Meniscus(device="cpu", seed=0)
    m0.fit_transform(X_null, batch_idx=np.array(["B0"] * 100 + ["B1"] * 100), materialize_clean=False)
    assert m0.K_star_ == 0 and m0.align_state_ is None

    # 6. save/load round-trip preserves batch_key_ & align_state_ AND loads pre-v0.8.4 checkpoints cleanly!
    p_ckpt = tmp_path / f"m_v084_{device}.npz"
    m.save(p_ckpt)
    m2 = Meniscus.load(p_ckpt, device=device)
    assert m2.align_state_ is not None and m2.batch_key_ == "batch"
    np.testing.assert_allclose(m2.transform(a_ref[:40], copy=True).obsm["X_meniscus"], z_auto[:40], atol=1e-5)

    raw = dict(np.load(p_ckpt, allow_pickle=False))
    raw_leg = {k: v for k, v in raw.items() if not k.startswith("align_")}
    p_leg = tmp_path / f"m_legacy_{device}.npz"
    np.savez(p_leg, **raw_leg)
    m_leg = Meniscus.load(p_leg, device=device)
    assert m_leg.align_state_ is None
    z_leg = m_leg.transform(X[:40], batch_idx=batches[:40])["Z"]
    assert z_leg.shape == (40, m.K_star_) and np.isfinite(z_leg).all()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_overlapping_batches_and_div_pen_direct(device):
    import meniscus._alignment as _al_mod
    project_align_known_batches = getattr(_al_mod, 'project_align_known_batches', None)
    assert project_align_known_batches is not None, 'project_align_known_batches missing'

    dev = torch.device(device)
    rng = np.random.default_rng(7)
    Y_ex = torch.tensor([[-1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    beta_ex = torch.zeros((2, 2, 4), dtype=torch.float32, device=dev)
    beta_ex[0, :, 0] = 2.0
    beta_ex[1, :, 0] = -2.0
    st_ex = {
        "Y_blk": Y_ex,
        "beta_bm": beta_ex,
        "beta_bar_b": torch.tensor([[2.0, 0, 0, 0], [-2.0, 0, 0, 0]], dtype=torch.float32, device=dev),
        "div_pen": torch.zeros((2, 2), dtype=torch.float32, device=dev),
        "sigma": 0.1,
        "M_al": 2,
    }
    Q_ov = torch.as_tensor(rng.normal(0.0, 0.3, (200, 4)), dtype=torch.float32, device=dev)
    Z_ov = project_align_known_batches(Q_ov, st_ex, torch.as_tensor([0] * 100 + [1] * 100, dtype=torch.long, device=dev))
    acc_ex = float((((Z_ov[:, 0] > 0.0).long().cpu().numpy()) == np.array([0] * 100 + [1] * 100)).mean())
    assert acc_ex >= 0.99

    # Pin div_pen[b] & beta_bar_b[b] init directly!
    st_dp = dict(st_ex)
    st_dp["beta_bm"] = torch.tensor([[[0.0, 1.0, 0, 0], [0.0, -1.0, 0, 0]], [[0.0, 1.0, 0, 0], [0.0, -1.0, 0, 0]]], dtype=torch.float32, device=dev)
    st_dp["beta_bar_b"] = torch.zeros((2, 4), dtype=torch.float32, device=dev)
    st_dp["div_pen"] = torch.tensor([[5.0, -5.0], [-5.0, 5.0]], dtype=torch.float32, device=dev)
    Q_eq = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    Z_dp = project_align_known_batches(Q_eq, st_dp, torch.tensor([0, 1], dtype=torch.long, device=dev))
    assert float((Z_dp[1, 1] - Z_dp[0, 1]).item()) > 1.5

    # Pin beta_bar_b[b] init on 100%-overlapping raw-space anchor basins!
    st_init = {
        "Y_blk": Y_ex,
        "beta_bm": torch.tensor([[[2.0, 0, 0, 0], [-2.0, 0, 0, 0]], [[2.0, 0, 0, 0], [-2.0, 0, 0, 0]]], dtype=torch.float32, device=dev),
        "beta_bar_b": torch.tensor([[2.0, 0, 0, 0], [-2.0, 0, 0, 0]], dtype=torch.float32, device=dev),
        "div_pen": torch.zeros((2, 2), dtype=torch.float32, device=dev),
        "sigma": 0.1,
        "M_al": 2,
    }
    Q_zero = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    Z_init = project_align_known_batches(Q_zero, st_init, torch.tensor([0, 1], dtype=torch.long, device=dev))
    assert float(Z_init[0, 0].item()) < -1.0 and float(Z_init[1, 0].item()) > 1.0


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_rc3_empty_query_float_nan_batch_mixed_ood_and_mutants(device, tmp_path):
    X, batches, types, X_nov = _make_multibatch_counts(seed=47, n_per=120)
    int_b = (batches == "B1").astype(np.int64)
    a_int = ad.AnnData(
        X=X.copy(),
        obs=pd.DataFrame(
            {"batch_num": int_b, "sample": ["S0"] * 120 + ["S1"] * 120 + ["S2"] * 120 + ["S3"] * 120},
            index=[f"c{i}" for i in range(X.shape[0])],
        ),
    )
    m = Meniscus(device=device, seed=0)
    m.fit_transform(a_int, batch_key="batch_num", sample_key="sample", copy=False, materialize_clean=False)

    # 1. N_q == 0 empty query must succeed cleanly (plain, labelled, AnnData, AND legacy checkpoint!)
    q0_plain = m.transform(X[:0])
    q0_lbl = m.transform(X[:0], batch_idx=np.array([], dtype=np.int64))
    q0_ad = m.transform(a_int[:0], copy=True)
    assert q0_plain["Z"].shape == (0, m.K_star_) and q0_plain["ood_distance"].shape == (0,)
    assert q0_lbl["Z"].shape == (0, m.K_star_) and q0_ad.obsm["X_meniscus"].shape == (0, m.K_star_)

    # 2. Float-upcast integer batch labels with NaN ([0.0, 1.0, nan]) MUST resolve 0.0->0 & 1.0->1 (NOT unseen!)
    f_b = int_b[:80].astype(np.float64)
    f_b[-1] = np.nan
    a_f = ad.AnnData(X=X[:80].copy(), obs=pd.DataFrame({"batch_num": f_b}, index=[f"q{i}" for i in range(80)]))
    z_clean = m.transform(X[:79], batch_idx=int_b[:79])["Z"]
    z_f_auto = m.transform(a_f, copy=True).obsm["X_meniscus"]
    z_f_expl = m.transform(X[:80], batch_idx=f_b)["Z"]
    np.testing.assert_allclose(z_f_auto[:79], z_clean, atol=1e-5)
    np.testing.assert_allclose(z_f_expl[:79], z_clean, atol=1e-5)
    # NaN row and unseen batch label (unseen_batch=False) BOTH use v0.8.3 local k-NN alignment (distinct from unseen_batch=True raw space!)
    z_unlbl_last = m.transform(X[79:80])["Z"]
    z_raw_flag_last = m.transform(X[79:80], unseen_batch=True)["Z"]
    np.testing.assert_allclose(z_f_expl[79:80], z_unlbl_last, atol=1e-5)
    assert float(np.max(np.abs(z_unlbl_last - z_raw_flag_last))) > 1e-2, "Local k-NN alignment did not shift vs unseen_batch=True!"

    # 3. Mixed known + unseen-label + NaN query MUST have EXACT 0.0 row-independent ood_distance & Z!
    q_unlbl_solo = m.transform(X[20:60])
    mix_lbl = np.array([0] * 20 + [np.nan] * 40, dtype=object)
    q_mix = m.transform(X[:60], batch_idx=mix_lbl)
    np.testing.assert_allclose(q_mix["ood_distance"][20:], q_unlbl_solo["ood_distance"], atol=1e-6)
    np.testing.assert_allclose(q_mix["Z"][20:], q_unlbl_solo["Z"], atol=1e-6)
    # Mixed known + unseen batch label (with known sample_idx so phi matches) must also match unlabelled solo exactly!
    q_mix_u = m.transform(X[:60], sample_idx=np.array(["S0"] * 60), batch_idx=np.array([0] * 20 + ["UNSEEN_LAB"] * 40, dtype=object))
    q_solo_u = m.transform(X[20:60], sample_idx=np.array(["S0"] * 40))
    np.testing.assert_allclose(q_mix_u["ood_distance"][20:], q_solo_u["ood_distance"], atol=1e-6)
    np.testing.assert_allclose(q_mix_u["Z"][20:], q_solo_u["Z"], atol=1e-6)

    # 4. distinct sample_key != batch_key auto-detect + div_pen round-trip across save/load!
    a_only_b = ad.AnnData(X=X[:40].copy(), obs=pd.DataFrame({"batch_num": int_b[:40]}, index=[f"b{i}" for i in range(40)]))
    z_auto_distinct = m.transform(a_only_b, copy=True).obsm["X_meniscus"]
    np.testing.assert_allclose(z_auto_distinct, m.transform(X[:40], batch_idx=int_b[:40])["Z"], atol=1e-6)
    p_ck = tmp_path / f"m_rc3_{device}.npz"
    m.save(p_ck)
    m_ld = Meniscus.load(p_ck, device=device)
    torch.testing.assert_close(m_ld.align_state_["div_pen"], m.align_state_["div_pen"], atol=1e-6, rtol=1e-6)
    # Legacy checkpoint (no align_*) with N_q == 0!
    raw = dict(np.load(p_ck, allow_pickle=False))
    p_leg = tmp_path / f"m_leg_rc3_{device}.npz"
    np.savez(p_leg, **{k: v for k, v in raw.items() if not k.startswith("align_")})
    m_leg = Meniscus.load(p_leg, device=device)
    assert m_leg.transform(X[:0])["Z"].shape == (0, m.K_star_)

    # 5. K_star == 0 still validates explicit batch_key / batch_idx cleanly!
    rng0 = np.random.default_rng(11)
    p0 = rng0.dirichlet(np.ones(120) * 0.8)
    X_null = sp.csr_matrix(rng0.poisson(np.broadcast_to(500.0 * p0[None, :], (200, 120))).astype(np.float32))
    m0 = Meniscus(device="cpu", seed=0)
    m0.fit_transform(X_null, batch_idx=np.array(["B0"] * 100 + ["B1"] * 100), materialize_clean=False)
    assert m0.K_star_ == 0 and m0.align_state_ is None
    with pytest.raises(ValueError, match="batch_idx"):
        m0.transform(X_null[:10], sample_idx=np.array(["B0"] * 10), batch_idx=np.array(["B0"] * 3))
    a_n0 = ad.AnnData(X=X_null[:10].copy(), obs=pd.DataFrame({"ok": ["B0"] * 10}, index=[f"n{i}" for i in range(10)]))
    with pytest.raises(KeyError, match="missing_bk"):
        m0.transform(a_n0, sample_key="ok", batch_key="missing_bk", copy=True)

    # 6. Exact per-row active-masking test (kills global Frobenius stopping!):
    #    Row 0 converges in 1 step (zero beta); Row 1 oscillates slowly across steps -> Row 0 must be identical alone vs paired!
    import meniscus._alignment as _al_mod
    proj = getattr(_al_mod, "project_align_known_batches", None)
    assert proj is not None
    dev = torch.device(device)
    st_osc = {
        "Y_blk": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
        "beta_bm": torch.tensor([[[0.00001, 0.0, 0.0], [0.0, 0.5, 0.0]]], dtype=torch.float32, device=dev),
        "beta_bar_b": torch.zeros((1, 3), dtype=torch.float32, device=dev),
        "div_pen": torch.zeros((1, 2), dtype=torch.float32, device=dev),
        "sigma": 0.1,
        "M_al": 2,
    }
    q_conv = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    q_pair = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.6, 0.0]], dtype=torch.float32, device=dev)
    z_solo = proj(q_conv, st_osc, torch.tensor([0], dtype=torch.long, device=dev))
    z_pair = proj(q_pair, st_osc, torch.tensor([0, 0], dtype=torch.long, device=dev))
    torch.testing.assert_close(z_pair[:1], z_solo, atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_v084_multiplexed_transform_preserves_known_batch_routing_and_fit_keys(device, tmp_path):
    X, batches, _, X_nov = _make_multibatch_counts(seed=43, n_per=120)
    samples = np.array(["S0a"] * 120 + ["S0b"] * 120 + ["S1a"] * 120 + ["S1b"] * 120)
    a_ref = ad.AnnData(
        X=X.copy(),
        obs=pd.DataFrame({"batch": batches, "sample": samples}, index=[f"c{i}" for i in range(X.shape[0])]),
    )

    m = Meniscus(device=device, seed=0)
    m.fit_transform(a_ref, batch_key="batch", sample_key="sample", copy=False, materialize_clean=False)
    assert m.batch_key_ == "batch" and m.sample_key_ == "sample"

    # 1. Multiplexed transform(..., sample_key=...) and transform(..., sample_idx=...) MUST keep known-batch alignment.
    a_nov = ad.AnnData(
        X=X_nov.copy(),
        obs=pd.DataFrame(
            {"batch": ["B1"] * X_nov.shape[0], "alt_batch": ["B0"] * X_nov.shape[0], "sample": ["S1a"] * X_nov.shape[0]},
            index=[f"n{i}" for i in range(X_nov.shape[0])],
        ),
    )
    a_nov_nob = ad.AnnData(X=X_nov.copy(), obs=pd.DataFrame({"sample": ["S1a"] * X_nov.shape[0]}, index=a_nov.obs_names))
    q_both = m.transform(a_nov, batch_key="batch", sample_key="sample", copy=True)
    q_auto = m.transform(a_nov, copy=True)
    q_skey = m.transform(a_nov, sample_key="sample", copy=True)
    q_sidx = m.transform(a_nov, sample_idx=a_nov.obs["sample"].to_numpy(), copy=True)
    q_nob = m.transform(a_nov_nob, sample_key="sample", copy=True)
    for q_cur in (q_auto, q_skey, q_sidx):
        np.testing.assert_allclose(q_cur.obsm["X_meniscus"], q_both.obsm["X_meniscus"], atol=1e-6)
        np.testing.assert_allclose(q_cur.obs["meniscus_ood_distance"].to_numpy(), q_both.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)
    assert float(np.max(np.abs(q_skey.obsm["X_meniscus"] - q_nob.obsm["X_meniscus"]))) > 0.1

    # Explicit batch_key / batch_idx still override saved batch_key_ alongside sample_key.
    q_alt_k = m.transform(a_nov, batch_key="alt_batch", sample_key="sample", copy=True)
    q_alt_i = m.transform(a_nov, batch_idx=np.array(["B0"] * X_nov.shape[0]), sample_key="sample", copy=True)
    np.testing.assert_allclose(q_alt_k.obsm["X_meniscus"], q_alt_i.obsm["X_meniscus"], atol=1e-6)
    assert float(np.max(np.abs(q_alt_k.obsm["X_meniscus"] - q_skey.obsm["X_meniscus"]))) > 0.1

    # Swapped batch + backed AnnData + save/load round-trip preserve known-batch routing.
    a_sw = ad.AnnData(
        X=X[:40].copy(),
        obs=pd.DataFrame({"batch": ["B1"] * 40, "sample": ["S1a"] * 40}, index=[f"sw{i}" for i in range(40)]),
    )
    q_sw_both = m.transform(a_sw, batch_key="batch", sample_key="sample", copy=True)
    q_sw_skey = m.transform(a_sw, sample_key="sample", copy=True)
    np.testing.assert_allclose(q_sw_skey.obsm["X_meniscus"], q_sw_both.obsm["X_meniscus"], atol=1e-6)
    np.testing.assert_allclose(q_sw_skey.obs["meniscus_ood_distance"].to_numpy(), q_sw_both.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)

    h5_nov = tmp_path / f"nov_mux_{device}.h5ad"
    a_nov.write_h5ad(h5_nov)
    a_bk = ad.read_h5ad(h5_nov, backed="r")
    try:
        q_bk = m.transform(a_bk, sample_key="sample")
        np.testing.assert_allclose(q_bk["Z"], q_both.obsm["X_meniscus"], atol=1e-6)
        np.testing.assert_allclose(q_bk["ood_distance"], q_both.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)
    finally:
        a_bk.file.close()

    ckpt = tmp_path / f"mux_{device}.npz"
    m.save(ckpt)
    m_ld = Meniscus.load(ckpt, device=device)
    assert m_ld.batch_key_ == "batch" and m_ld.sample_key_ == "sample"
    np.testing.assert_allclose(m_ld.transform(a_nov, sample_key="sample", copy=True).obsm["X_meniscus"], q_both.obsm["X_meniscus"], atol=1e-5)

    # 2. Mixed fit_transform(adata, batch_key="batch", sample_idx=samples) MUST record sample_key_=None (not "batch"),
    #    avoid unseen-sample pooling of obs["batch"] under asinh_pearson, and retain batch_key_ alignment with sample_idx.
    m_mix = Meniscus(device=device, seed=0)
    m_mix.fit_transform(a_ref, batch_key="batch", sample_idx=samples, copy=False, materialize_clean=False)
    assert m_mix.batch_key_ == "batch" and m_mix.sample_key_ is None
    q_mix_auto = m_mix.transform(a_nov, sample_idx=a_nov.obs["sample"].to_numpy(), copy=True)
    q_mix_expl = m_mix.transform(a_nov, batch_key="batch", sample_idx=a_nov.obs["sample"].to_numpy(), copy=True)
    np.testing.assert_allclose(q_mix_auto.obsm["X_meniscus"], q_mix_expl.obsm["X_meniscus"], atol=1e-6)
    np.testing.assert_allclose(q_mix_auto.obs["meniscus_ood_distance"].to_numpy(), q_mix_expl.obs["meniscus_ood_distance"].to_numpy(), atol=1e-6)

    ckpt_mix = tmp_path / f"mix_{device}.npz"
    m_mix.save(ckpt_mix)
    m_mix_ld = Meniscus.load(ckpt_mix, device=device)
    assert m_mix_ld.batch_key_ == "batch" and m_mix_ld.sample_key_ is None

    m_mix_ld.spec_state_["emb_mode"] = "asinh_pearson"
    X_het = sp.vstack([X[:10], (X[10:20] * 10.0).tocsr()], format="csr")
    a_het = ad.AnnData(X=X_het, obs=pd.DataFrame({"batch": ["B0"] * 20}, index=[f"h{i}" for i in range(20)]))
    z_het_all = m_mix_ld.transform(a_het, copy=True).obsm["X_meniscus"]
    z_het_one = m_mix_ld.transform(a_het[:1], copy=True).obsm["X_meniscus"]
    np.testing.assert_allclose(z_het_all[:1], z_het_one, rtol=1e-5, atol=5e-4)

    # 3. Ignored batch_key (when batch_idx is given or input is non-AnnData) MUST NOT be stored,
    #    and single-level sample_key override MUST still override obs["batch"].
    m_arr = Meniscus(device=device, seed=0)
    m_arr.fit_transform(a_ref, batch_key="batch", batch_idx=batches, copy=False, materialize_clean=False)
    assert m_arr.batch_key_ is None and m_arr.sample_key_ is None
    m_mat = Meniscus(device=device, seed=0)
    m_mat.fit_transform(X, batch_key="batch", batch_idx=batches, materialize_clean=False)
    assert m_mat.batch_key_ is None and m_mat.sample_key_ is None

    m_single = Meniscus(device=device, seed=0)
    m_single.fit_transform(a_ref, batch_key="batch", copy=False, materialize_clean=False)
    q_s_ovr = m_single.transform(a_nov, sample_key="alt_batch", copy=True).obsm["X_meniscus"]
    q_s_b0 = m_single.transform(a_nov, batch_key="alt_batch", copy=True).obsm["X_meniscus"]
    np.testing.assert_allclose(q_s_ovr, q_s_b0, atol=1e-6)
    assert float(np.max(np.abs(q_s_ovr - m_single.transform(a_nov, copy=True).obsm["X_meniscus"]))) > 0.1
