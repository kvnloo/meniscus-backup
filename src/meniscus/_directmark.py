"""Pure-PyTorch Frullani-calibrated exposure-invariant rate SVD (zero NVRTC, exact CPU/CUDA parity, exact inductive transform)."""
from __future__ import annotations
import math, warnings
import torch
from ._matrix import RowBlockMatrix
from ._spectral import _converged_power_svd, _csr_mm


def _logratio(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > 0.0, torch.log1p(t) / t.clamp(min=1e-30), torch.ones_like(t))


def _decay(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > 0.0, -torch.expm1(-t) / t.clamp(min=1e-30), torch.ones_like(t))


def _dm_weights(m: torch.Tensor, v: torch.Tensor, R: float, mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mode == "observed":
        return torch.zeros_like(m), torch.ones_like(m), torch.full_like(m, float(R))
    if mode == "bayes":
        return float(R) * m + 1.0, v, float(R) * v
    raise ValueError(f"Unknown directmark mode: {mode}")


def _dm_quad_rule(m: torch.Tensor, v: torch.Tensor, R: float, d_min: float) -> tuple[torch.Tensor, torch.Tensor]:
    goal = math.sqrt(torch.finfo(torch.float64).eps) / (1.0 + float(R) / max(d_min, 1e-12) + float(R) * float((m + v).max().item()))
    h = (math.pi ** 2) / (2.0 * math.log1p(6.0 * math.sqrt(2.0) / max(goal, 1e-15)))
    p = math.ceil(math.log(3.0 / max(goal, 1e-15)) / h)
    s = math.ceil(math.log(max(math.log(3.0 / max(goal, 1e-15)), 1.0001)) / h)
    u = torch.exp(torch.arange(-p, s + 1, device=m.device, dtype=torch.float64) * h)
    w = h * u * torch.exp(-u)
    return u, w


def _dm_law_pure(
    d_nodes: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    A: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    U: torch.Tensor,
    H_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact Frullani integrals I0, I1 at (S, G) in pure PyTorch float64 -> (gain=1/I1, bias=I0/I1)."""
    S, G = int(d_nodes.numel()), int(m.numel())
    gain = torch.empty((S, G), dtype=torch.float64, device=m.device)
    bias = torch.empty((S, G), dtype=torch.float64, device=m.device)
    a0, a1, a2 = A
    K_u = max(int(U.numel()), 1)
    # Fast exact path when a(D) = a2 / D is gene-independent (observed mode): precompute (y, h, b) on (S, K_u)!
    if bool((a0 == 0.0).all().item()) and bool((a1 == 1.0).all().item()) and G > 0 and bool((a2 == a2[0]).all().item()):
        a_s = a2[0] / d_nodes.clamp(min=1e-30)         # (S,)
        y_s = a_s[:, None] * U[None, :]                # (S, K_u)
        h_s = _decay(y_s)                              # (S, K_u)
        b_s = (d_nodes[:, None] * y_s) * h_s           # (S, K_u)
        hw_s = h_s * H_w[None, :]                      # (S, K_u)
        g_chunk = max(1, (1 << 22) // K_u)
        for s_i in range(S):
            b_row = b_s[s_i]                           # (K_u,)
            hw_row = hw_s[s_i]                         # (K_u,)
            for g0 in range(0, G, g_chunk):
                g1 = min(g0 + g_chunk, G)
                M = m[g0:g1, None]
                V = v[g0:g1, None]
                vb = V * b_row[None, :]
                l = _logratio(vb)
                t = M * (b_row[None, :] * l)
                i0 = (l * _decay(t)) @ hw_row
                i1 = (torch.exp(-t) / (1.0 + vb)) @ hw_row
                gain[s_i, g0:g1] = 1.0 / i1.clamp(min=1e-30)
                bias[s_i, g0:g1] = i0 / i1.clamp(min=1e-30)
        return gain, bias
    n_tot = S * G
    chunk = max(1, (1 << 22) // K_u)
    g_flat = gain.view(-1)
    b_flat = bias.view(-1)
    for k0 in range(0, n_tot, chunk):
        k1 = min(k0 + chunk, n_tot)
        idx = torch.arange(k0, k1, device=m.device, dtype=torch.long)
        J = idx % G
        D = d_nodes[idx // G]
        a = a2[J] / (a0[J] + D * a1[J]).clamp(min=1e-30)
        M = m[J, None]
        V = v[J, None]
        y = a[:, None] * U[None, :]
        h = _decay(y)
        b = (D[:, None] * y) * h
        l = _logratio(V * b)
        t = M * (b * l)
        i0 = (h * l * _decay(t)) @ H_w
        i1 = (h * torch.exp(-t) / (1.0 + V * b)) @ H_w
        g_flat[k0:k1] = 1.0 / i1.clamp(min=1e-30)
        b_flat[k0:k1] = i0 / i1.clamp(min=1e-30)
    return gain, bias


def _dm_schedule(d: torch.Tensor, m: torch.Tensor, v: torch.Tensor, R: float, mode: str) -> dict:
    A = _dm_weights(m, v, R, mode)
    d_min = float(d.min().item())
    U, H_w = _dm_quad_rule(m, v, R, d_min)
    t_log = d.log()
    lo = float(t_log.min().item())
    hi = float(t_log.max().item())
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    if half <= 1e-12:
        g1, b1 = _dm_law_pure(d[:1], m, v, A, U, H_w)
        W_cheb = g1.T.contiguous()       # (G, 1)
        B_cheb = (m[None, :] * b1).contiguous()  # (1, G)
        n_nodes = 1
    else:
        old_C = None
        n_nodes = 2
        tol = math.sqrt(torch.finfo(torch.float64).eps)
        while n_nodes <= 128:
            j = torch.arange(n_nodes, device=d.device, dtype=torch.float64)
            phase = math.pi * (j + 0.5) / n_nodes
            T = torch.cos(phase[:, None] * j[None, :])
            nodes = torch.exp(mid + half * torch.cos(phase))
            gn, bn = _dm_law_pure(nodes, m, v, A, U, H_w)
            y = torch.cat((gn, bn), dim=1)
            C = (2.0 / n_nodes) * (T.T @ y)
            C[0] *= 0.5
            if old_C is not None:
                err = float(((T[:, : n_nodes // 2] @ old_C - y).abs() / y.clamp(min=1e-30)).max().item())
                if math.isfinite(err) and err <= tol:
                    break
            old_C = C
            n_nodes *= 2
        G = int(m.numel())
        c_row_max = C.abs().max(dim=1).values
        c_peak = float(c_row_max.max().item())
        if c_peak > 0.0:
            nz_m = torch.nonzero(c_row_max > 1e-9 * c_peak, as_tuple=False).squeeze(-1)
            k_keep = int(nz_m[-1].item()) + 1 if nz_m.numel() > 0 else 1
            C = C[:k_keep].contiguous()
        W_cheb = C[:, :G].T.contiguous()             # (G, k_keep)
        B_cheb = (C[:, G:] * m[None, :]).contiguous()  # (k_keep, G)
    return {
        "mode": mode, "R": float(R), "m": m, "v": v, "A": A, "lo": lo, "hi": hi,
        "W_cheb": W_cheb, "B_cheb": B_cheb, "n_nodes": int(W_cheb.shape[1]),
    }


def _eval_cheb_H(d: torch.Tensor, lo: float, hi: float, n_nodes: int) -> torch.Tensor:
    if n_nodes == 1 or hi <= lo + 1e-12:
        return torch.ones((int(d.numel()), 1), dtype=torch.float64, device=d.device)
    p = ((2.0 * d.log() - (lo + hi)) / (hi - lo)).clamp(-1.0, 1.0)
    J = torch.arange(n_nodes, device=d.device, dtype=torch.float64)
    return torch.cos(torch.acos(p)[:, None] * J[None, :])


def _dm_oor_law_row_independent(d_oor: torch.Tensor, plan: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-independent exact Frullani (gain, m*bias) at out-of-range query exposures d_oor.

    Uses a frozen quadrature grid parameterized strictly by the training model (d_min_floor = min(exp(lo), 1.0))
    so every query row's projection depends ONLY on its own counts and exposure, never on co-queried cells.
    """
    m, v, A, R = plan["m"], plan["v"], plan["A"], plan["R"]
    d_min_fixed = min(math.exp(plan["lo"]), 1.0)
    U, H_w = _dm_quad_rule(m, v, R, d_min_fixed)
    # Deduplicate exposures if many cells share the exact same d (e.g. all-zero or low-UMI queries)
    d_uniq, inv = torch.unique(d_oor, sorted=True, return_inverse=True)
    # Bound node batch size to keep peak scratch modest even if thousands of cells are out-of-range
    n_u = int(d_uniq.numel())
    G = int(m.numel())
    g_u = torch.empty((n_u, G), dtype=torch.float64, device=m.device)
    b_u = torch.empty((n_u, G), dtype=torch.float64, device=m.device)
    for s0 in range(0, n_u, 16):
        s1 = min(s0 + 16, n_u)
        gn, bn = _dm_law_pure(d_uniq[s0:s1], m, v, A, U, H_w)
        g_u[s0:s1] = gn
        b_u[s0:s1] = bn * m[None, :]
    return g_u, b_u, inv


def directmark_rate_svd(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    L_safe: torch.Tensor,
    L_ref: float,
    wiener_data: torch.Tensor,
    K_use: int,
    device: torch.device,
    seed: int = 0,
    mode: str = "observed",
) -> dict:
    N, G = mat.n_obs, mat.n_vars
    if K_use <= 0 or N <= 1 or G <= 0:
        return {
            "Z": torch.empty((N, 0), dtype=torch.float32, device=device),
            "U": torch.empty((N, 0), dtype=torch.float32, device=device),
            "S": torch.empty((0,), dtype=torch.float32, device=device),
            "V": torch.empty((G, 0), dtype=torch.float32, device=device),
            "cm_w": torch.zeros(G, dtype=torch.float32, device=device),
            "w_g": torch.zeros(G, dtype=torch.float32, device=device),
            "emb_mode": "rate_log1p",
            "dm_plan": None,
        }

    d_eff = L_safe.double().clamp(min=1e-6)
    # 1. Exact unbiased marginal gamma-Poisson moments (m, v) in one streamed O(nnz) pass
    s_r = torch.zeros(G, dtype=torch.float64, device=device)
    s_r2 = torch.zeros(G, dtype=torch.float64, device=device)
    s_e = torch.zeros(G, dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0: continue
        rg = rl.long() + r0; cs = cl.long()
        xe = vl.double() / phi_cell[rg].double()
        dr = d_eff[rg]
        r0_v = xe / dr
        s_r.index_add_(0, cs, r0_v)
        s_r2.index_add_(0, cs, r0_v * r0_v)
        s_e.index_add_(0, cs, r0_v * ((xe - 1.0) / dr))
    m = s_r / float(N)
    b_unb = m.square() - (s_r2 / float(N) - m.square()) / float(max(N - 1, 1))
    e_m = s_e / float(N)
    raw_v = torch.where(m > 0.0, (e_m - b_unb) / m.clamp(min=1e-30), torch.zeros_like(m))
    v = torch.minimum(raw_v, (1.0 - m).clamp(min=0.0)).clamp(min=0.0)

    # 2. Pure-PyTorch Frullani quadrature + Chebyshev log-exposure table on active genes (wiener_data > 0)
    act_mask = wiener_data > 0
    act_idx = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
    if act_idx.numel() == 0:
        act_idx = torch.arange(G, device=device, dtype=torch.long)
        act_mask = torch.ones(G, dtype=torch.bool, device=device)
    plan_act = _dm_schedule(d_eff, m[act_idx], v[act_idx], float(L_ref), mode)
    n_nodes = int(plan_act["n_nodes"])
    W_cheb = torch.zeros((G, n_nodes), dtype=torch.float64, device=device)
    B_cheb = torch.zeros((n_nodes, G), dtype=torch.float64, device=device)
    W_cheb[act_idx] = plan_act["W_cheb"]
    B_cheb[:, act_idx] = plan_act["B_cheb"]
    A_full = _dm_weights(m, v, float(L_ref), mode)
    a0, a1, a2 = A_full
    plan = {
        "mode": mode, "R": float(L_ref), "m": m, "v": v, "A": A_full,
        "lo": plan_act["lo"], "hi": plan_act["hi"],
        "W_cheb": W_cheb, "B_cheb": B_cheb, "n_nodes": n_nodes,
    }
    H = _eval_cheb_H(d_eff, plan["lo"], plan["hi"], n_nodes)
    H_mean = H.mean(dim=0)
    H_c = H - H_mean[None, :]

    # 3. Streamed exact column mean & Gram variance via sparse-transpose _csr_mm(U_blk_T, H_c)
    sum_u = torch.zeros(G, dtype=torch.float64, device=device)
    sum_u2 = torch.zeros(G, dtype=torch.float64, device=device)
    cross = torch.zeros((G, n_nodes), dtype=torch.float64, device=device)

    def _u_vals(rg: torch.Tensor, cs: torch.Tensor, vl: torch.Tensor) -> torch.Tensor:
        xe = vl.double() / phi_cell[rg].double()
        dr = d_eff[rg]
        a_v = a2[cs] / (a0[cs] + dr * a1[cs]).clamp(min=1e-30)
        n_e = int(rg.numel())
        g_e = torch.empty(n_e, dtype=torch.float64, device=device)
        step = max(1, (1 << 22) // max(n_nodes, 1))
        for q0 in range(0, n_e, step):
            q1 = min(q0 + step, n_e)
            g_e[q0:q1] = (H[rg[q0:q1]] * W_cheb[cs[q0:q1]]).sum(dim=1)
        return (xe / dr) * _logratio(xe * a_v) * g_e

    def _build_col_csr(rl_loc: torch.Tensor, cs_loc: torch.Tensor, uv_loc: torch.Tensor, n_b: int):
        if device.type == "cpu":
            import scipy.sparse as _sp
            sh_c = _sp.coo_matrix((uv_loc.numpy(), (cs_loc.numpy(), rl_loc.numpy())), shape=(G, n_b)).tocsr()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                return torch.sparse_csr_tensor(
                    torch.from_numpy(sh_c.indptr), torch.from_numpy(sh_c.indices), torch.from_numpy(sh_c.data), size=(G, n_b)
                ), None, None
        col_ord = torch.argsort(cs_loc * n_b + rl_loc)
        col_s = cs_loc[col_ord]; row_s = rl_loc[col_ord].to(torch.int32); val_s = uv_loc[col_ord]
        ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
        ccol[1:] = torch.cumsum(torch.bincount(col_s, minlength=G).to(torch.int32), dim=0, dtype=torch.int32)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            U_T = torch.sparse_csr_tensor(ccol, row_s, val_s, size=(G, n_b), device=device)
        return U_T, col_s, (ccol, row_s)

    # Check bounded VRAM budget for caching single- or multi-block marked CSRs (eliminates 16x mark recompute on SC3!)
    _can_cache_blks = True
    _raw_blks = []
    _tot_cached_nnz = 0
    _max_cache_nnz = 120_000_000
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0:
            if _can_cache_blks:
                _raw_blks.append((r0, r1, None))
            continue
        n_b = int(r1 - r0)
        cs0 = cl.long()
        m_e = act_mask[cs0]
        if not bool(m_e.any().item()):
            if _can_cache_blks:
                _raw_blks.append((r0, r1, None))
            continue
        rl_m = rl[m_e].long(); rg = rl_m + r0; cs = cs0[m_e]; v_e = vl[m_e]
        uv = _u_vals(rg, cs, v_e)
        sum_u.index_add_(0, cs, uv)
        sum_u2.index_add_(0, cs, uv * uv)
        U_blk_T, col_s_b, meta_t = _build_col_csr(rl_m, cs, uv, n_b)
        cross += _csr_mm(U_blk_T, H_c[r0:r1])
        _tot_cached_nnz += int(rl_m.numel())
        if _can_cache_blks and _tot_cached_nnz <= _max_cache_nnz:
            if device.type == "cuda" and _tot_cached_nnz > 45_000_000:
                _free_b, _ = torch.cuda.mem_get_info(device)
                if _free_b < _tot_cached_nnz * 32:
                    _can_cache_blks = False
                    _raw_blks.clear()
            if _can_cache_blks:
                # Keep compact int32 indices + float32/float64 marks per block (multi-block safe!)
                _dt_keep = torch.float32 if (_tot_cached_nnz > 45_000_000 or len(mat._blocks) > 1) else torch.float64
                if device.type == "cpu":
                    _raw_blks.append((r0, r1, (rl_m.to(torch.int32), cs.to(torch.int32), uv.to(_dt_keep), None, None, None)))
                    del U_blk_T
                else:
                    ccol_b, row_s_b = meta_t
                    _raw_blks.append((r0, r1, (rl_m.to(torch.int32), cs.to(torch.int32), uv.to(_dt_keep), U_blk_T.values().to(_dt_keep), col_s_b.to(torch.int32), (ccol_b, row_s_b))))
                    del U_blk_T
        else:
            _can_cache_blks = False
            _raw_blks.clear()
            del U_blk_T, col_s_b, meta_t, uv

    inv_N = 1.0 / float(N)
    mu = sum_u * inv_N
    std2 = sum_u2 * inv_N - mu.square()
    cross_m = cross * inv_N
    lap = (H_c.T @ H_c) * inv_N
    var = std2 + ((lap @ B_cheb) * B_cheb).sum(dim=0) - 2.0 * (cross_m.T * B_cheb).sum(dim=0)
    w_e = torch.where(var > 1e-12, wiener_data.double() * var.clamp(min=1e-12).rsqrt(), torch.zeros_like(var))
    del sum_u, sum_u2, cross, cross_m, lap, std2, var, s_r, s_r2, s_e, b_unb, e_m, raw_v

    cached_blks = None
    if _can_cache_blks and len(_raw_blks) > 0:
        cached_blks = []
        for r0_b, r1_b, payload in _raw_blks:
            if payload is None:
                cached_blks.append((r0_b, r1_b, None, None))
                continue
            nb_b = int(r1_b - r0_b)
            rl_32, cs_32, uv_b, rev_uv_b, col_s_32, meta_t = payload
            rl_l = rl_32.long(); cs_l = cs_32.long()
            _dt_c = uv_b.dtype
            if device.type == "cpu":
                vals_w = (uv_b.double() * w_e[cs_l]).to(_dt_c)
                import scipy.sparse as _sp
                crow = torch.searchsorted(rl_32.contiguous(), torch.arange(nb_b + 1, dtype=torch.int32), out_int32=True)
                sh_c = _sp.csr_matrix((vals_w.numpy(), cs_32.numpy(), crow.numpy()), shape=(nb_b, G), copy=False)
                rev_c = sh_c.tocsc()
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    fwd = torch.sparse_csr_tensor(crow, cs_32, vals_w, size=(nb_b, G))
                    rev = torch.sparse_csr_tensor(torch.from_numpy(rev_c.indptr), torch.from_numpy(rev_c.indices), torch.from_numpy(rev_c.data), size=(G, nb_b))
                cached_blks.append((r0_b, r1_b, fwd, rev))
            else:
                ccol_b, row_s_b = meta_t
                val_rev_w = (rev_uv_b.double() * w_e[col_s_32.long()]).to(_dt_c)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    rev = torch.sparse_csr_tensor(ccol_b, row_s_b, val_rev_w, size=(G, nb_b), device=device)
                key_r = rl_l * G + cs_l
                if int(rl_l.numel()) > 1 and bool((key_r[1:] <= key_r[:-1]).any().item()):
                    ord_r = torch.argsort(key_r); rl_l = rl_l[ord_r]; cs_l = cs_l[ord_r]; uv_b = uv_b[ord_r]
                vals_w = (uv_b.double() * w_e[cs_l]).to(_dt_c)
                crow = torch.zeros(nb_b + 1, dtype=torch.int32, device=device)
                crow[1:] = torch.cumsum(torch.bincount(rl_l, minlength=nb_b).to(torch.int32), dim=0, dtype=torch.int32)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    fwd = torch.sparse_csr_tensor(crow, cs_l.to(torch.int32), vals_w, size=(nb_b, G), device=device)
                cached_blks.append((r0_b, r1_b, fwd, rev))
        _raw_blks.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mu_w = mu * w_e
    B_w = B_cheb * w_e[None, :]  # (n_nodes, G)

    def mv(V_in: torch.Tensor) -> torch.Tensor:
        Vd = V_in.double()
        s_const = (mu_w @ Vd)[None, :]
        s_cheb = H_c @ (B_w @ Vd)
        if cached_blks is not None:
            if len(cached_blks) == 1 and cached_blks[0][2] is not None:
                fwd0 = cached_blks[0][2]
                return (_csr_mm(fwd0, Vd.to(fwd0.dtype)).double() - s_const - s_cheb).float()
            out_m = torch.empty((N, Vd.shape[1]), dtype=torch.float64, device=device)
            for r0_b, r1_b, fwd_b, _ in cached_blks:
                base_b = -s_const - s_cheb[r0_b:r1_b]
                out_m[r0_b:r1_b] = base_b if fwd_b is None else (_csr_mm(fwd_b, Vd.to(fwd_b.dtype)).double() + base_b)
            return out_m.float()
        out_m = torch.empty((N, Vd.shape[1]), dtype=torch.float64, device=device)
        WV = w_e[:, None] * Vd
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            acc = -s_const - s_cheb[r0:r1]
            n_e = int(rl.numel())
            if n_e > 0:
                step = max(1, (1 << 22) // max(int(Vd.shape[1]), n_nodes, 1))
                for q0 in range(0, n_e, step):
                    q1 = min(q0 + step, n_e)
                    cs_q0 = cl[q0:q1].long(); mq = act_mask[cs_q0]
                    if not bool(mq.any().item()): continue
                    rl_q = rl[q0:q1][mq].long(); cs_q = cs_q0[mq]
                    uv = _u_vals(rl_q + r0, cs_q, vl[q0:q1][mq])
                    acc.index_add_(0, rl_q, uv[:, None] * WV[cs_q])
            out_m[r0:r1] = acc
        return out_m.float()

    def mvt(U_in: torch.Tensor) -> torch.Tensor:
        Ud = U_in.double()
        out_t = -(mu_w[:, None] * Ud.sum(dim=0, keepdim=True)) - B_w.T @ (H_c.T @ Ud)
        if cached_blks is not None:
            for r0_b, r1_b, _, rev_b in cached_blks:
                if rev_b is not None:
                    out_t = out_t + _csr_mm(rev_b, Ud[r0_b:r1_b].to(rev_b.dtype)).double()
            return out_t.float()
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            n_e = int(rl.numel())
            if n_e > 0:
                step = max(1, (1 << 22) // max(int(Ud.shape[1]), n_nodes, 1))
                for q0 in range(0, n_e, step):
                    q1 = min(q0 + step, n_e)
                    cs_q0 = cl[q0:q1].long(); mq = act_mask[cs_q0]
                    if not bool(mq.any().item()): continue
                    rl_q = rl[q0:q1][mq].long(); cs_q = cs_q0[mq]
                    uv = _u_vals(rl_q + r0, cs_q, vl[q0:q1][mq]) * w_e[cs_q]
                    out_t.index_add_(0, cs_q, uv[:, None] * Ud[r0 + rl_q])
        return out_t.float()
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 17)
    r_sub = min(K_use + 12, min(N, G) - 1) if min(N, G) > 2 else 1
    _, S_e, V_e = _converged_power_svd(
        mv, mvt, G, r_sub, device, gen, min_iter=3, max_iter=6, tol=2e-3, col_priority=wiener_data.double() + 1e-6
    )
    K_out = min(K_use, int(S_e.shape[0]))
    V_k = V_e[:, :K_out].float()
    Z_k = mv(V_k)
    S_k = torch.linalg.norm(Z_k.double(), dim=0).clamp(min=1e-12).float()
    U_k = Z_k / S_k[None, :]
    del cached_blks
    plan["H_mean"] = H_mean
    plan["mu_w"] = mu_w
    plan["w_e"] = w_e
    plan["B_w"] = B_w
    return {
        "Z": Z_k, "U": U_k, "S": S_k, "V": V_k,
        "cm_w": mu_w.float(), "w_g": w_e.float(),
        "emb_mode": "rate_log1p", "dm_plan": plan,
    }


def project_directmark_frozen(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    L_safe: torch.Tensor,
    plan: dict,
    V_k: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Exact zero-drift inductive transform() for ANY unseen query exposure d (even 3x-10x out-of-range!)."""
    N, G = mat.n_obs, mat.n_vars
    K = int(V_k.shape[1])
    if K == 0 or N == 0:
        return torch.empty((N, K), dtype=torch.float32, device=device)
    d_eff = L_safe.double().clamp(min=1e-6)
    lo, hi = plan["lo"], plan["hi"]
    t_log = d_eff.log()
    in_range = (t_log >= lo - 1e-9) & (t_log <= hi + 1e-9)
    w_e = plan["w_e"]
    a0, a1, a2 = plan["A"]
    Vd = V_k.double()
    WV = w_e[:, None] * Vd  # (G, K)
    W_cheb = plan["W_cheb"]
    n_nodes = int(W_cheb.shape[1])

    H_q = _eval_cheb_H(d_eff, lo, hi, n_nodes)
    H_c_q = H_q - plan["H_mean"][None, :]
    shift_q = (plan["mu_w"] @ Vd)[None, :] + H_c_q @ (plan["B_w"] @ Vd)

    has_oor = not bool(in_range.all().item())
    oor_slot = None
    g_oor_u = None
    if has_oor:
        oor_rows = torch.nonzero(~in_range, as_tuple=False).squeeze(-1)
        g_oor_u, b_oor_u, inv_oor = _dm_oor_law_row_independent(d_eff[oor_rows], plan)
        train_offset = (plan["mu_w"] - plan["H_mean"] @ plan["B_w"]) @ Vd
        shift_oor = train_offset[None, :] + (b_oor_u @ WV)[inv_oor]
        shift_q[oor_rows] = shift_oor
        oor_slot = torch.full((N,), -1, dtype=torch.long, device=device)
        oor_slot[oor_rows] = inv_oor
        del b_oor_u, inv_oor

    out = torch.empty((N, K), dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        acc = -shift_q[r0:r1].clone()
        if rl.numel() > 0:
            rg = rl.long() + r0; cs = cl.long()
            xe = vl.double() / phi_cell[rg].double()
            dr = d_eff[rg]
            a_v = a2[cs] / (a0[cs] + dr * a1[cs]).clamp(min=1e-30)
            n_e = int(rg.numel())
            step = max(1, (1 << 22) // max(n_nodes, K, 1))
            for q0 in range(0, n_e, step):
                q1 = min(q0 + step, n_e)
                rg_q = rg[q0:q1]; cs_q = cs[q0:q1]
                g_e = (H_q[rg_q] * W_cheb[cs_q]).sum(dim=1)
                if has_oor and oor_slot is not None and g_oor_u is not None:
                    sl_q = oor_slot[rg_q]
                    m_o = sl_q >= 0
                    if bool(m_o.any().item()):
                        g_e[m_o] = g_oor_u[sl_q[m_o], cs_q[m_o]]
                uv = (xe[q0:q1] / dr[q0:q1]) * _logratio(xe[q0:q1] * a_v[q0:q1]) * g_e
                acc.index_add_(0, rl[q0:q1].long(), uv[:, None] * WV[cs_q])
        out[r0:r1] = acc
    return out.float()
