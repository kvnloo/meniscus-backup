"""Closed-form acquisition-flow nonlinear depth-invariance calibration (zero tuning knobs)."""
from __future__ import annotations

import math
import torch

from ._directmark import _all_depth_coordinates, _compile_frozen_query
from ._matrix import RowBlockMatrix
from ._spectral import _csr_mm


def _linear_fixed(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((len(x), W.shape[1]))
    step = max(1, (1 << 22) // max(int(W.numel()), 1))
    for a in range(0, len(x), step):
        b = min(a + step, len(x))
        out[a:b] = (x[a:b, :, None] * W[None, :, :]).sum(1)
    return out


def _clock(n: torch.Tensor, F: torch.Tensor, R: float) -> torch.Tensor:
    val = n / F.clamp_min(1e-6)
    pos = val > 0.0
    safe = torch.where(pos, val, torch.ones_like(val))
    return torch.where(pos, (val / R) * torch.log1p(R / safe), torch.zeros_like(val))


def _event_gain(bank, amp, h, row, col):
    if bank is None:
        return (amp[col] * h[row]).sum(1)
    table, ids = bank
    return table[ids[row], col]


def _gain_bank(mat, amp, *inputs):
    """Dot products once per distinct depth response, never per rounded depth.

    The entire coefficient row is the key. This includes any scalar-tail
    differences in the two exposure transforms. Keep no more entries than
    the original sparse traversal, bounded by one column-sort workspace.
    Every stored value uses the same contiguous dot product as an event.
    """
    fallback = (None,) * len(inputs)
    if mat.device.type != "cpu" or mat.total_nnz <= 0:
        return fallback
    import numpy as np
    n, rank = inputs[0].shape
    g, count = len(amp), n * len(inputs)
    # Keep the keys (plus a row id each) within one input shard. Unknown
    # sizes, singleton projections and very sparse tables stay eventwise.
    work = len(inputs) * mat.total_nnz
    if not n or not rank or not g or count * (rank + 1) > mat.max_block_nnz or g > work:
        return fallback
    rows = torch.cat(inputs) if len(inputs) > 1 else inputs[0].contiguous()
    key = np.dtype(("V", rank * rows.element_size()))
    address = rows.numpy().view(key).reshape(-1)
    _, index, inverse = np.unique(address, return_index=True, return_inverse=True)
    size = len(index) * g
    if size > work or size * amp.element_size() + inverse.nbytes > 48 * mat.max_block_nnz:
        return fallback
    profile = rows[torch.from_numpy(index)]
    ids = torch.from_numpy(inverse.reshape(-1)).split(n)
    del rows, address, index
    gain = amp.new_empty((len(profile), g))
    genes = max(1, min(g, (1 << 22) // rank))
    extent = max(1, (1 << 22) // (rank * genes))
    amp = amp.contiguous()
    for i in range(0, len(profile), extent):
        part = slice(i, i + extent)
        for j in range(0, g, genes):
            col = slice(j, j + genes)
            product = amp[None, col, :] * profile[part, None, :]
            gain[part, col] = product.reshape(-1, rank).sum(1).view(len(profile[part]), -1)
            del product
    return tuple((gain, key) for key in ids)


def fit_acquisition_flow(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    plan: dict,
    V: torch.Tensor,
    compiled: tuple | None = None,
) -> tuple[torch.Tensor, dict | None]:
    """Fit exact global Lyapunov acquisition-flow law (m, b, rate, U) directly on RowBlockMatrix.

    Streams in bounded-VRAM row slabs so peak scratch stays <= ~128 MB on 100k+ atlases.
    Returns (Z_flow_float32, flow_state_dict) or falls back cleanly to None on non-integer/degenerate inputs.
    """
    N, G = mat.n_obs, mat.n_vars
    K = int(V.shape[1])
    device = V.device
    if N < 4 or K == 0 or plan.get("mode") != "observed":
        return torch.empty((N, K), dtype=torch.float32, device=device), None

    if compiled is None:
        compiled = _compile_frozen_query(plan, V)
    scale, amp, axes, B_u = compiled
    R = float(plan["R"])
    W = plan["w_e"][:, None] * V.double()
    offset = (plan["mu_w"] - plan["H_mean"] @ plan["B_w"]) @ V.double()
    F_all = phi_cell.double().clamp_min(1e-6)

    import numpy as np
    n_t = torch.zeros(N, dtype=torch.float64, device=device)
    g_gcd = 0
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if vl.numel() == 0:
            continue
        if not bool(torch.isfinite(vl).all().item()) or float(vl.min().item()) < 0.0:
            return torch.empty((N, K), dtype=torch.float32, device=device), None
        if int((vl != vl.round()).sum().item()) > 0:
            return torch.empty((N, K), dtype=torch.float32, device=device), None
        if g_gcd != 1:
            vi_np = vl.detach().round().to(torch.int64).cpu().numpy()
            pos = vi_np[vi_np > 0]
            if pos.size > 0:
                g_cur = int(np.gcd.reduce(pos))
                g_gcd = g_cur if g_gcd == 0 else math.gcd(g_gcd, g_cur)
        n_t[r0:r1].index_add_(0, rl.long(), vl.double())
    inv_g = (1.0 / float(g_gcd)) if g_gcd > 1 else 1.0
    if inv_g != 1.0:
        n_t = (n_t * inv_g).round()
        F_all = (F_all * inv_g).clamp_min(1e-6)
    if not bool((n_t > 1.0).any().item()):
        return torch.empty((N, K), dtype=torch.float32, device=device), None

    def _factors(nv: torch.Tensor):
        d = (nv / F_all).clamp_min(1.0)
        H = _all_depth_coordinates(d, scale, len(B_u))
        h = _linear_fixed(H, axes) if axes is not None else H
        return offset + _linear_fixed(H, B_u), h, d

    ref, h_now, d_now = _factors(n_t)
    other, h_past, d_past = _factors((n_t - 1.0).clamp_min(0.0))
    now, past = _gain_bank(mat, amp, h_now, h_past)

    z_acc = torch.zeros((N, K), dtype=torch.float64, device=device)
    a_acc = torch.zeros((N, K), dtype=torch.float64, device=device)
    b_acc = torch.zeros((N, K), dtype=torch.float64, device=device)
    mass_g = torch.zeros(G, dtype=torch.float64, device=device)

    slab_nnz = 4_000_000
    step = max(1, (1 << 22) // max(int(h_now.shape[1]), 1))
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        m_nnz = int(vl.numel())
        if m_nnz == 0:
            continue
        nb = r1 - r0
        counts_r = torch.bincount(rl.long(), minlength=nb)
        ptr_full = torch.zeros(nb + 1, dtype=torch.int64, device=device)
        ptr_full[1:] = torch.cumsum(counts_r, 0)
        ptr_cpu = ptr_full.cpu().tolist()
        ra = 0
        while ra < nb:
            p0 = ptr_cpu[ra]
            rb = ra + 1
            while rb < nb and (ptr_cpu[rb] - p0) < slab_nnz:
                rb += 1
            p1 = ptr_cpu[rb]
            sn = p1 - p0
            if sn > 0:
                rl_s = rl[p0:p1].long() - ra
                cl_s = cl[p0:p1]
                vl_s = vl[p0:p1]
                raw_v = torch.empty(sn, dtype=torch.float64, device=device)
                diff_v = torch.empty(sn, dtype=torch.float64, device=device)
                first_v = torch.empty(sn, dtype=torch.float64, device=device)
                sec_v = torch.empty(sn, dtype=torch.float64, device=device)
                for s0 in range(0, sn, step):
                    s1 = min(s0 + step, sn)
                    r_g = r0 + ra + rl_s[s0:s1]
                    c_g = cl_s[s0:s1].long()
                    u = vl_s[s0:s1].double() * inv_g
                    Fg = F_all[r_g]
                    dn = d_now[r_g]
                    dp = d_past[r_g]
                    rn = R / (Fg * dn)
                    rp = R / (Fg * dp)
                    gn = _event_gain(now, amp, h_now, r_g, c_g) * (1.0 + R / dn) / R
                    gp = _event_gain(past, amp, h_past, r_g, c_g) * (1.0 + R / dp) / R
                    val = gn * torch.log1p(u * rn)
                    raw_v[s0:s1] = val
                    diff_v[s0:s1] = val - gp * torch.log1p(u * rp)
                    ht = torch.where(
                        n_t[r_g] > 1.0,
                        gp * torch.log1p(rp / (1.0 + rp * (u - 1.0)).clamp_min(1e-30)),
                        torch.zeros_like(u),
                    )
                    f1 = u * ht
                    first_v[s0:s1] = f1
                    sec_v[s0:s1] = f1 * ht
                ns = rb - ra
                ptr_s = (ptr_full[ra : rb + 1] - p0).to(torch.int32)
                c32 = cl_s.to(torch.int32)
                z_acc[r0 + ra : r0 + rb] = _csr_mm(torch.sparse_csr_tensor(ptr_s, c32, raw_v, size=(ns, G), device=device), W)
                a_acc[r0 + ra : r0 + rb] = _csr_mm(torch.sparse_csr_tensor(ptr_s, c32, diff_v, size=(ns, G), device=device), W)
                b_acc[r0 + ra : r0 + rb] = _csr_mm(torch.sparse_csr_tensor(ptr_s, c32, first_v, size=(ns, G), device=device), W)
                mass_g.index_add_(0, cl_s.long(), sec_v)
                del raw_v, diff_v, first_v, sec_v
            ra = rb

    pos_n = n_t > 0.0
    ok = n_t > 1.0
    z = (z_acc - ref) * pos_n[:, None]
    t = _clock(n_t, F_all, R) - math.log(2.0)
    a_term = (a_acc + other - ref) * ok[:, None]
    g_flow = n_t[:, None] * a_term + b_acc
    var_noise = W.T @ (W * mass_g[:, None]) - b_acc.T @ (b_acc / n_t.clamp_min(1.0)[:, None])
    var_noise = 0.5 * (var_noise + var_noise.T)
    w_t = n_t * (_clock(n_t, F_all, R) - _clock((n_t - 1.0).clamp_min(0.0), F_all, R)) * ok

    den_w = float(w_t.sum().item())
    if den_w <= 0.0:
        return z.float(), None
    b_vec = g_flow.sum(0) / den_w
    x_c = z - t[:, None] * b_vec[None, :]
    m_vec = x_c.mean(0)
    y = x_c - m_vec[None, :]
    h_res = g_flow - w_t[:, None] * b_vec[None, :]

    P = y.T @ (y * w_t[:, None])
    Q = y.T @ h_res + h_res.T @ y - var_noise - h_res.T @ (h_res / n_t.clamp_min(1.0)[:, None])
    Q = 0.5 * (Q + Q.T)
    ev, V_p = torch.linalg.eigh(0.5 * (P + P.T))
    den_m = ev[:, None] + ev[None, :]
    eps = torch.finfo(torch.float64).eps
    keep = den_m > ev.max().clamp_min(1e-30) * float(len(ev)) * eps
    G_lyap = V_p @ torch.where(keep, (V_p.T @ Q @ V_p) / torch.where(keep, den_m, torch.ones_like(den_m)), torch.zeros_like(den_m)) @ V_p.T
    G_lyap = 0.5 * (G_lyap + G_lyap.T)
    rate, U = torch.linalg.eigh(G_lyap)
    m_u = m_vec @ U
    b_u = b_vec @ U
    flow_state = {"m_u": m_u, "b_u": b_u, "rate": rate, "U": U, "R": R}
    z_out = apply_acquisition_flow_coords(z, t, pos_n, flow_state)
    return z_out, flow_state


def apply_acquisition_flow_coords(
    z: torch.Tensor,
    t: torch.Tensor,
    pos_n: torch.Tensor,
    flow_state: dict,
) -> torch.Tensor:
    """Apply exact S=1 global acquisition flow in closed form (0.0 split/singleton drift)."""
    m_u = flow_state["m_u"]
    b_u = flow_state["b_u"]
    rate = flow_state["rate"]
    U = flow_state["U"]
    ell = 1.0 - math.log(2.0)
    z_u = _linear_fixed(z.double(), U)
    exp_fac = torch.exp(((ell - t)[:, None] * rate[None, :]).clamp(-30.0, 30.0))
    out_u = m_u[None, :] + exp_fac * (z_u - m_u[None, :] - t[:, None] * b_u[None, :])
    res = _linear_fixed(out_u, U.T) * pos_n[:, None]
    return res.float()


def project_acquisition_flow_frozen(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    plan: dict,
    V: torch.Tensor,
    flow_state: dict,
    compiled: tuple | None = None,
) -> torch.Tensor:
    """Row-independent frozen query projection through compiled Frullani chart + acquisition flow."""
    N, G = mat.n_obs, mat.n_vars
    K = int(V.shape[1])
    device = V.device
    if N == 0 or K == 0:
        return torch.empty((N, K), dtype=torch.float32, device=device)
    if compiled is None:
        compiled = _compile_frozen_query(plan, V)
    scale, amp, axes, B_u = compiled
    R = float(plan["R"])
    W = plan["w_e"][:, None] * V.double()
    offset = (plan["mu_w"] - plan["H_mean"] @ plan["B_w"]) @ V.double()
    F_all = phi_cell.double().clamp_min(1e-6)

    n_t = torch.zeros(N, dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if vl.numel() > 0:
            n_t[r0:r1].index_add_(0, rl.long(), vl.double())
    d = (n_t / F_all).clamp_min(1.0)
    H = _all_depth_coordinates(d, scale, len(B_u))
    h_now = _linear_fixed(H, axes) if axes is not None else H
    ref = offset + _linear_fixed(H, B_u)
    del H
    now, = _gain_bank(mat, amp, h_now)

    z_acc = torch.zeros((N, K), dtype=torch.float64, device=device)
    slab_nnz = 4_000_000
    step = max(1, (1 << 22) // max(int(h_now.shape[1]), 1))
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        m_nnz = int(vl.numel())
        if m_nnz == 0:
            continue
        nb = r1 - r0
        counts_r = torch.bincount(rl.long(), minlength=nb)
        ptr_full = torch.zeros(nb + 1, dtype=torch.int64, device=device)
        ptr_full[1:] = torch.cumsum(counts_r, 0)
        ptr_cpu = ptr_full.cpu().tolist()
        ra = 0
        while ra < nb:
            p0 = ptr_cpu[ra]
            rb = ra + 1
            while rb < nb and (ptr_cpu[rb] - p0) < slab_nnz:
                rb += 1
            p1 = ptr_cpu[rb]
            sn = p1 - p0
            if sn > 0:
                rl_s = rl[p0:p1].long() - ra
                cl_s = cl[p0:p1]
                vl_s = vl[p0:p1]
                raw_v = torch.empty(sn, dtype=torch.float64, device=device)
                for s0 in range(0, sn, step):
                    s1 = min(s0 + step, sn)
                    r_g = r0 + ra + rl_s[s0:s1]
                    c_g = cl_s[s0:s1].long()
                    u = vl_s[s0:s1].double()
                    dn = d[r_g]
                    rn = R / (F_all[r_g] * dn)
                    gn = _event_gain(now, amp, h_now, r_g, c_g) * (1.0 + R / dn) / R
                    raw_v[s0:s1] = gn * torch.log1p(u * rn)
                ns = rb - ra
                ptr_s = (ptr_full[ra : rb + 1] - p0).to(torch.int32)
                z_acc[r0 + ra : r0 + rb] = _csr_mm(torch.sparse_csr_tensor(ptr_s, cl_s.to(torch.int32), raw_v, size=(ns, G), device=device), W)
                del raw_v
            ra = rb

    pos_n = n_t > 0.0
    z = (z_acc - ref) * pos_n[:, None]
    t = _clock(n_t, F_all, R) - math.log(2.0)
    return apply_acquisition_flow_coords(z, t, pos_n, flow_state)
