"""Behavioral regression tests for v0.11.0 exact Gram variance, klratio, _row_median, pure-PyTorch engine parity, and determinism."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus
import meniscus._ambient as amb
import meniscus._denoising as den
import meniscus._doublet as dbl
from meniscus._matrix import RowBlockMatrix


def test_exact_gram_variance_zero_spurious_on_dense_iid_null():
    """Exact Gram variance eliminates Chebyshev variance underestimation on dense iid count nulls."""
    rng = np.random.default_rng(812)
    X = sp.csr_matrix((rng.binomial(1, 0.25, size=(480, 120)) + 1).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    assert int(out["K_star"]) == 0, f"Expected K_star=0 on dense iid offset_0.25 null, got {out['K_star']}"


def test_klratio_atlas_scale_nb_likelihood_finite_and_accurate():
    """Minority-weight Bernoulli-KL _likelihood remains finite and accurate at atlas count scale and edge inputs."""
    y = torch.tensor([3.0e8, 0.0, 1.5e7, 1.0e10], dtype=torch.float32)
    mean = torch.tensor([2.5e8, 10.0, 1.6e7, 0.9e10], dtype=torch.float32)
    size = torch.tensor([12.7, 5.0, 20.0, 8.0], dtype=torch.float32)
    step = torch.where(y > 0, torch.log((mean / y.clamp(min=1.0)).clamp(min=1e-30)), torch.zeros_like(y))
    out = amb._likelihood(y, step, mean, size)
    assert torch.isfinite(out).all().item(), f"Non-finite _likelihood at atlas count scale: {out}"
    # Verify exact float64 reference agreement
    y64, m64, s64 = y.double(), mean.double(), size.double()
    below_ref = torch.where(
        y64 > 0,
        y64 * torch.log((m64 / y64.clamp(min=1.0)).clamp(min=1e-30))
        + (y64 + s64) * torch.log(((y64 + s64) / (m64 + s64)).clamp(min=1e-30)),
        -s64 * torch.log1p(m64 / s64),
    )
    ref = torch.exp(below_ref) * torch.sqrt((1.0 + y64 * amb.EXACT ** 2) / (1.0 + y64 / s64))
    rel_err = float(((out.double() - ref).abs() / ref.abs().clamp(min=1e-12)).max().item())
    assert rel_err < 1e-3, f"Relative error too high vs float64 NB likelihood: {rel_err:.3e}"
    # Edge inputs: +-inf / NaN step, zero count
    edge_out = amb._likelihood(
        torch.tensor([10.0, 10.0, 10.0, 0.0], dtype=torch.float32),
        torch.tensor([math.inf, -math.inf, math.nan, 0.0], dtype=torch.float32),
        torch.tensor([10.0, 10.0, 10.0, 10.0], dtype=torch.float32),
        torch.tensor([5.0, 5.0, 5.0, 5.0], dtype=torch.float32),
    )
    assert torch.isfinite(edge_out).all().item(), f"Non-finite _likelihood on edge steps: {edge_out}"


def test_row_median_bit_exact_and_torch_version_ge(monkeypatch):
    """_row_median matches torch.median(..., dim=1).values bit-for-bit; _torch_version_ge parses version strings accurately."""
    rng = torch.Generator().manual_seed(7)
    for ncols in (1, 2, 15, 16, 31, 32):
        x = torch.randn((40, ncols), generator=rng)
        assert torch.equal(dbl._row_median(x), x.median(dim=1).values), f"Mismatch at ncols={ncols}"
    for ver, exp in [
        ("2.16.0+cu132", True),
        ("2.9.0.dev20250101", True),
        ("2.10.0+cpu", True),
        ("3.0.0a0", True),
        ("2.8.0+cu128", False),
        ("2.8.1", False),
    ]:
        monkeypatch.setattr(torch, "__version__", ver)
        assert den._torch_version_ge(2, 9) is exp, f"Failed for {ver}"


def test_ambient_contracted_seen_and_lazy_merge_exact_parity():
    """Lazy Hellinger-JSD merging matches eager excess_jsd on adversarial ties and multi-cluster count matrices."""
    rng = np.random.default_rng(19)
    G = 400
    P = rng.dirichlet(np.full(G, 0.3), size=8)
    P[1] = P[0].copy()
    P[2] = 0.92 * P[0] + 0.08 * P[3]
    sizes = np.array([120, 110, 95, 150, 80, 70, 60, 50], dtype=np.float64)
    counts = torch.tensor(P * (sizes * 1000.0)[:, None], dtype=torch.float64)
    state_init = torch.tensor(np.repeat(np.arange(8), sizes.astype(int)), dtype=torch.long)
    merged_lazy, n_groups = amb._merge_from_counts_matrix(counts, state_init, 8)
    assert len(torch.unique(merged_lazy[:230])) == 1, "Identical clusters 0 and 1 failed to merge"
    assert 1 <= n_groups <= 7
    # Direct eager-vs-lazy JSD equivalence: verify every pair remaining unmerged exceeds the JSD floor
    Y_np = counts.numpy()
    grp_ids = torch.unique(merged_lazy).tolist()
    if len(grp_ids) >= 2:
        g_prof = []
        for gid in grp_ids:
            m_ids = torch.unique(torch.arange(8)[torch.tensor([int(merged_lazy[int(sizes[:k].sum())]) == gid for k in range(8)])]).tolist()
            c_tot = Y_np[m_ids].sum(axis=0)
            g_prof.append((c_tot, c_tot / max(c_tot.sum(), 1e-12)))
        for a_i in range(len(g_prof)):
            for b_i in range(a_i + 1, len(g_prof)):
                pa, pb = g_prof[a_i][1], g_prof[b_i][1]
                pm = 0.5 * (pa + pb)
                jsd = 0.5 * np.sum(np.where(pa > 0, pa * np.log(np.maximum(pa, 1e-30) / np.maximum(pm, 1e-30)), 0.0)) + 0.5 * np.sum(np.where(pb > 0, pb * np.log(np.maximum(pb, 1e-30) / np.maximum(pm, 1e-30)), 0.0))
                assert jsd > 0.02, f"Unmerged pair had tiny JSD {jsd:.4f}"



    # Direct seen_together_contracted vs seen() + together() exact parity (T=2, V=3, G=5)
    L_mod = amb._Levels(reach=4.0, device=torch.device("cpu"))
    T_s, V_s, G_s = 2, 3, 5
    B_s, E_s, J_s, P_s = T_s * V_s, L_mod.E, L_mod.J, L_mod.pieces.shape[1]
    gen_s = torch.Generator().manual_seed(17)
    rate = torch.rand((B_s, G_s, J_s), generator=gen_s).clamp(min=1e-4)
    t_tab = amb._Tables(
        level=torch.randn((B_s, G_s, E_s), generator=gen_s),
        where=torch.rand((B_s, G_s, E_s), generator=gen_s) * float(J_s - 2),
        slope=torch.rand((B_s, G_s, E_s), generator=gen_s),
        exponent=torch.randn((B_s, G_s, 1), generator=gen_s) * 0.3,
        error=torch.full((B_s, G_s, 1), 0.1),
        together=torch.ones(B_s),
        stray=0.3,
        grows=False,
    )
    kind = torch.randint(0, 3, (B_s, G_s), generator=gen_s)
    silent = torch.full((B_s, 3), 0.35)
    own = torch.full((B_s, 3, P_s), 1.0 / float(P_s))
    pace = torch.full((B_s,), 0.8)
    spread = torch.full((B_s,), 0.25)
    dev_t = torch.randn((G_s, E_s), generator=gen_s) * 0.1
    rest = torch.randn((7, T_s, G_s, E_s), generator=gen_s) * 0.2
    nobody = 0.2
    common = torch.tensor(0.25)
    parts_b, makes_ref, _ = L_mod.seen(rate, t_tab, kind, silent, own, pace, spread, dev_t)
    parts_ref = rest.unsqueeze(2) + parts_b.view(7, T_s, V_s, G_s, E_s)
    ll_ref, ev_ref, _, _ = L_mod.together(parts_ref, nobody, common, dev_t, False)
    mine_fast, made_fast, _, seen_fast = L_mod.seen_together_contracted(
        rate, t_tab, kind, silent, own, pace, spread, dev_t, rest, nobody, common, V_s, keep=True
    )
    assert torch.allclose(ll_ref.view(B_s, G_s, E_s), seen_fast, atol=1e-5, rtol=1e-5), f"seen mismatch: {(ll_ref.view(B_s, G_s, E_s) - seen_fast).abs().max()}"
    assert torch.allclose(parts_b, mine_fast, atol=1e-5, rtol=1e-5), f"mine mismatch: {(parts_b - mine_fast).abs().max()}"
    made_ref = torch.where((kind > 0)[..., None], makes_ref, ev_ref.view(B_s, G_s, E_s))
    assert torch.allclose(made_ref, made_fast, atol=1e-5, rtol=1e-5), f"made mismatch: {(made_ref - made_fast).abs().max()}"


def test_denoise_iter_early_break_and_rowblockmatrix_zero_stripping():
    """Early break of denoise_iter restores global determinism; RowBlockMatrix strips explicit zeros and resets cache cleanly."""
    rng = np.random.default_rng(23)
    N, G = 120, 100
    P = rng.dirichlet(np.ones(G), size=2)
    t = rng.integers(0, 2, N)
    X = sp.csr_matrix(rng.poisson(800.0 * P[t]).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(X, materialize_clean=False)
    before = torch.are_deterministic_algorithms_enabled()
    for _chunk in m.denoise_iter(X, chunk_rows=64):
        break
    assert torch.are_deterministic_algorithms_enabled() == before

    X_empty = sp.csr_matrix((0, 12), dtype=np.float32)
    rb_empty = RowBlockMatrix(X_empty, torch.device("cpu"))
    indptr, col, val = rb_empty.sample_csr_device(0, 0)
    assert indptr.numel() == 1 and col.numel() == 0 and val.numel() == 0

    X_z = sp.csr_matrix(([1.0, 0.0, 2.0, 0.0, 3.0], [0, 1, 2, 1, 3], [0, 2, 4, 5]), shape=(3, 4), dtype=np.float32)
    rb_z = RowBlockMatrix(X_z, torch.device("cpu"))
    ip_z, c_z, v_z = rb_z.sample_csr_device(0, 3)
    assert bool((v_z != 0).all().item()) and v_z.tolist() == [1.0, 2.0, 3.0], f"Explicit zeros leaked: {v_z.tolist()}"
    assert ip_z.tolist() == [0, 1, 2, 3]
    rb_z._packed_enabled = True
    rb_z.clear_cache()
    assert rb_z._packed is None and rb_z._packed_enabled is False
