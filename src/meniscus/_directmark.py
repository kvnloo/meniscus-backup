"""Pure PyTorch exposure-calibrated rate SVD and frozen projection."""
from __future__ import annotations
import math
import torch
from ._matrix import RowBlockMatrix
from ._spectral import (
    _build_int32_csr_forward, _build_int32_csr_pair, _converged_power_svd,
    _csr_mm, _operator_fits,
)


def _logratio(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > 0.0, torch.log1p(t) / torch.where(t > 0.0, t, 1.0), torch.ones_like(t))


def _decay(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > 0.0, -torch.expm1(-t) / torch.where(t > 0.0, t, 1.0), torch.ones_like(t))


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
        W_cheb = C[:, :G].T.contiguous()             # (G, n_nodes)
        B_cheb = (C[:, G:] * m[None, :]).contiguous()  # (n_nodes, G)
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


def _shared_frullani_response(m, v, R, U, W):
    """Factor the common-exposure quadrature into a small dense product.

    b=R u h, h=(1-exp(-R u/d))/(R u/d), is independent of g. Both
    remaining gene responses are in (0,1], at least exp(-M R u) with
    M=max(m+v). The normalized integral is therefore at least `floor`:
    h and this bound are both decreasing in u. Test new nodes against
    the previous degree at the corresponding absolute tolerance.
    """
    M = (m + v).max()
    limit = R * U.max()
    interval = torch.log1p(M * limit)
    eps = torch.finfo(m.dtype).eps
    floor = (W * torch.exp((-M * R) * U)).sum() / W.sum()
    G = m.numel()

    def response(t):
        b = torch.expm1(t[:, None]) / M
        vb = v * b
        ell = _logratio(vb)
        z = m * b * ell
        return torch.cat((ell * _decay(z), torch.exp(-z) / (1. + vb)), dim=1)

    if float(interval.item()) == 0.:
        # Constant integrand, including a zero rate for every gene.
        return (torch.ones((), device=m.device, dtype=m.dtype),
                torch.ones((), device=m.device, dtype=m.dtype), m.new_ones((1, 2 * G)))
    n = 1
    values = response(torch.stack((interval, interval.new_zeros(()))))
    while True:
        j = torch.arange(n + 1, device=m.device, dtype=m.dtype)
        transform = torch.cos((math.pi / n * j[:, None]) * j[None, :]) * (2. / n)
        transform[:, 0] *= .5
        transform[:, -1] *= .5
        transform[0] *= .5
        transform[-1] *= .5
        coefficients = transform @ values
        phase = (math.pi / n) * (j[:-1] + .5)
        fresh = response((.5 * interval) * (1. + torch.cos(phase)))
        old = torch.cos(phase[:, None] * j[None, :]) @ coefficients
        gamma = (n + 1) * eps / (1. - (n + 1) * eps)
        allowed = math.sqrt(eps) * floor + gamma * coefficients.abs().sum(0)
        if bool(((old - fresh).abs().amax(dim=0) <= allowed).all().item()):
            return M, interval, coefficients
        del old, coefficients
        more = values.new_empty((2 * n + 1, 2 * G))
        more[::2], more[1::2] = values, fresh
        values = more
        del more, fresh
        n *= 2


def _shared_frullani(d, R, U, W, response):
    M, interval, coefficients = response
    k = coefficients.shape[0]
    j = torch.arange(k, device=d.device, dtype=d.dtype)
    kernel = d.new_empty((d.numel(), k))
    step = max(1, (1 << 22) // (k * U.numel()))
    for start in range(0, d.numel(), step):
        stop = min(start + step, d.numel())
        y = (R / d[start:stop, None]) * U
        h = _decay(y)
        b = R * U * h
        x = (torch.log1p(M * b) * (2. / interval) - 1.).clamp(-1., 1.)
        T = torch.cos(torch.acos(x)[..., None] * j)
        # A fixed balanced tree prevents CUDA block alignment from changing
        # the sum when the input depth rows are reordered.
        products = (W * h)[..., None] * T
        while products.shape[1] > 1:
            split = products.shape[1] // 2
            pair = products[:, :split] + products[:, split:2*split]
            if 2*split != products.shape[1]:
                pair = torch.cat((pair, products[:, -1:]), dim=1)
            products = pair
        kernel[start:stop] = products[:, 0]
    i0, i1 = (kernel @ coefficients).chunk(2, dim=1)
    gain = i1.clamp_min(1.e-30).reciprocal()
    return gain, i0 * gain


def _all_depth_basis(plan: dict) -> tuple:
    """Compress the frozen, out-of-range Frullani law on its full domain.

    A finite coordinate t=log(1+L/d) covers every supported query exposure.
    For a large logarithmic rate a the gain grows as a/log(1+a); divide
    by 1+a before interpolation. Check the previous polynomial on a fresh
    interleaved grid and endpoints, to the training table's tolerance.
    """
    m, v, A, R = plan["m"], plan["v"], plan["A"], plan["R"]
    a0, a1, a2 = A
    U, H_w = _dm_quad_rule(m, v, R, min(math.exp(plan["lo"]), 1.0))
    # Factor the quadrature wherever the exposure is common to every gene.
    common = bool(((a0 == 0.) & (a1 == 1.) & (a2 == R)).all().item())
    shared = _shared_frullani_response(m, v, R, U, H_w) if common else None
    # A0 + d A1 has offset A0/A1. Keep every finite pole away
    # from the infinite-depth endpoint, including weak dispersions.
    offset = torch.where(a1 > 0., a0 / a1, 0.)
    L = max(float(R), float(offset.max().item()))
    upper = math.log1p(L / 1e-6)
    eps = torch.finfo(m.dtype).eps
    # At the infinite-depth endpoint a*u <= eps for every quadrature node.
    right = torch.expm1(torch.tensor(upper, device=m.device, dtype=m.dtype))
    inv_depth = eps / U.max()
    n = 2
    old = None
    while True:
        j = torch.arange(n, device=m.device, dtype=m.dtype)
        phi = math.pi * (j + 0.5) / n
        grid = torch.cat((phi, phi.new_tensor([0., math.pi])))
        T = torch.cos(grid[:, None] * j[None, :])
        t = (0.5 * upper) * (1.0 + torch.cos(grid))
        scaled = torch.expm1(t)
        scaled[-1] = inv_depth
        scaled[-2] = right
        d = L / scaled
        if shared is None:
            gn, bn = _dm_law_pure(d, m, v, A, U, H_w)
        else:
            gn, bn = _shared_frullani(d, R, U, H_w, shared)
        a = a2[None, :] / (a0[None, :] + d[:, None] * a1[None, :]).clamp(min=1e-30)
        y = torch.cat((gn / (1.0 + a), bn), dim=1)
        del gn, bn, a
        C = (2.0 / n) * (T[:n].T @ y[:n])
        C[0] *= 0.5
        if old is not None:
            residual = (T[:, :old.shape[0]] @ old - y).abs_()
            gamma = n * eps / (1.0 - n * eps)
            # |T_j| <= 1, so the column 1-norm bounds dot roundoff.
            allowance = math.sqrt(eps) * y.abs() + gamma * old.abs().sum(dim=0)
            if bool((residual <= allowance).all().item()):
                break
            del residual, allowance
        old = C
        n *= 2
    g = int(m.numel())
    return (L, upper), C[:, :g].T.contiguous(), (C[:, g:] * m[None, :]).contiguous()


def _all_depth_coordinates(d, scale, degree):
    L, upper = scale
    t = torch.log1p(L / d)
    x = ((2.0 / upper) * t - 1.0).clamp(-1., 1.)
    j = torch.arange(degree, device=d.device, dtype=d.dtype)
    return torch.cos(torch.acos(x)[:, None] * j[None, :])




def _compress_gain(W):
    """Write each polynomial as a combination of shared coefficient rows.

    Every Chebyshev polynomial is bounded by one on [-1, 1]. With J
    coefficients a row of residual norm eta contributes at most sqrt(J)
    times eta to any interpolated value, by Cauchy-Schwarz. Stop when
    that norm is below the round-off scale of a length-J dot product.
    """
    G, J = W.shape
    eps = torch.finfo(W.dtype).eps
    gamma = J * eps / (1. - J * eps)
    residual, amplitudes, axes = W.clone(), [], []
    norms = torch.linalg.vector_norm(residual, dim=1)
    goal = norms.max() * gamma
    for _ in range(min(G, J)):
        index = torch.argmax(norms)
        if bool((norms[index] <= goal).item()):
            break
        direction = residual[index] / norms[index]
        column = residual @ direction
        residual.addr_(column, direction, alpha=-1.)
        amplitudes.append(column)
        axes.append(direction)
        norms = torch.linalg.vector_norm(residual, dim=1)
    if not amplitudes or len(axes) * (G + J) >= G * J:
        # The original rectangular array takes no more space.
        return W, None
    return torch.stack(amplitudes, dim=1), torch.stack(axes, dim=1)


def _compile_frozen_query(plan, V):
    """Response tables for any query, determined solely by the fitted model."""
    scale, W, B = _all_depth_basis(plan)
    Bv = B @ (plan["w_e"][:, None] * V.double().contiguous())
    del B
    amplitude, axes = _compress_gain(W)
    return scale, amplitude, axes, Bv


def _marked_blocks(mat, phi_cell, depth, H, plan, *, transpose, slots=None, gains=None, replay=None):
    """Stream U (and optionally U.T), without expanding sparse values by rank.

    Entries in each row block are canonical by construction. The marked
    counts do not depend on column normalization or on any SVD iterate.
    The scratch tile has at most 2**22 double elements per basis gather.
    """
    W = plan["W_cheb"]
    a0, a1, a2 = plan["A"]
    width = W.shape[1] if gains is None else max(W.shape[1], gains[1].shape[1])
    step = max(1, (1 << 22) // width)
    for start, stop, row, col, values in mat.iter_blocks():
        nnz = int(row.numel())
        if not nnz:
            yield start, stop, None, None
            continue
        if replay and start in replay:
            marks = replay[start]
        else:
            marks = torch.empty(nnz, dtype=torch.float64, device=depth.device)
            for begin in range(0, nnz, step):
                end = min(begin + step, nnz)
                r = row[begin:end].long() + start
                c = col[begin:end].long()
                x = values[begin:end].double() / phi_cell[r].double()
                d = depth[r]
                a = a2[c] / (a0[c] + d * a1[c]).clamp(min=1e-30)
                gain = (H[r] * W[c]).sum(dim=1)
                if slots is not None:
                    s = slots[r]
                    outside = s >= 0
                    Hg, Wg = gains
                    adjusted = (Hg[s.clamp_min(0)] * Wg[c]).sum(dim=1) * (1.0 + a)
                    gain = torch.where(outside, adjusted, gain)
                marks[begin:end] = (x / d) * _logratio(x * a) * gain
        if transpose:
            fwd, rev = _build_int32_csr_pair(row, col, marks, stop - start, mat.n_vars, assume_row_sorted=True)
        else:
            fwd, rev = _build_int32_csr_forward(row, col, marks, stop - start, mat.n_vars), None
        yield start, stop, fwd, rev
        del fwd, rev, marks


def _add_moment(target, terms, columns=None, offsets=None):
    """Accumulate one sparse statistic per column, in fixed within-column order."""
    if offsets is None:
        target.index_add_(0, columns, terms)
    else:
        target.add_(torch.segment_reduce(terms, "sum", offsets=offsets))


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
        if vl.is_cuda:
            # Stable grouping uses one ordering for every marginal moment.
            order = torch.argsort(cl, stable=True)
            ptr = torch.searchsorted(cl[order], torch.arange(G + 1, device=device, dtype=cl.dtype))
            rg, xe = rl[order].long() + r0, vl[order].double()
            cs = None
            del order
        else:
            rg, cs, xe, ptr = rl.long() + r0, cl.long(), vl.double(), None
        xe = xe / phi_cell[rg].double()
        dr = d_eff[rg]
        r0_v = xe / dr
        _add_moment(s_r, r0_v, cs, ptr)
        _add_moment(s_r2, r0_v * r0_v, cs, ptr)
        _add_moment(s_e, r0_v * ((xe - 1.0) / dr), cs, ptr)
        del rg, cs, xe, dr, r0_v, ptr
    m = s_r / float(N)
    b_unb = m.square() - (s_r2 / float(N) - m.square()) / float(max(N - 1, 1))
    e_m = s_e / float(N)
    raw_v = torch.where(m > 0.0, (e_m - b_unb) / m.clamp(min=1e-30), torch.zeros_like(m))
    v = torch.minimum(raw_v, (1.0 - m).clamp(min=0.0)).clamp(min=0.0)

    # 2. Pure-PyTorch Frullani quadrature + Chebyshev log-exposure table
    plan = _dm_schedule(d_eff, m, v, float(L_ref), mode)
    B_cheb = plan["B_cheb"]  # (n_nodes, G)
    H = _eval_cheb_H(d_eff, plan["lo"], plan["hi"], plan["n_nodes"])  # (N, n_nodes)
    H_mean = H.mean(dim=0)
    H_c = H - H_mean[None, :]  # centered Chebyshev basis (N, n_nodes)

    # 3. Streamed exact column mean & Gram variance of (U_sparse - 1*mu - H_c @ B_cheb)
    sum_u = torch.zeros(G, dtype=torch.float64, device=device)
    sum_u2 = torch.zeros(G, dtype=torch.float64, device=device)
    cross = torch.zeros((G, plan["n_nodes"]), dtype=torch.float64, device=device)  # (U^T @ H_c)

    # M = (U - 1 mu.T - H_c B) diag(w). The sparse term U is independent
    # of w; its transposed layout is needed for both the Gram term and SVD.
    cache = [] if _operator_fits(mat) else None
    # Where the two sparse layouts would exceed a column sort's workspace,
    # the CPU can still retain just the ordered marks. Shard boundaries and
    # coordinates come from the same immutable, in-memory matrix on every pass.
    replay = {}
    room = 48 * mat.max_block_nnz if device.type == "cpu" and mat.total_nnz >= 0 else 0
    for r0, r1, fwd, rev in _marked_blocks(mat, phi_cell, d_eff, H, plan, transpose=True):
        if cache is not None:
            cache.append((r0, r1, fwd, rev))
        elif room and fwd is not None and fwd.values().nbytes <= room:
            replay[r0] = fwd.values().detach()
            room -= replay[r0].nbytes
        if fwd is not None:
            # The transposed operator already groups marks by gene.
            if rev.is_cuda:
                cs, ptr, uv = None, rev.crow_indices(), rev.values()
            else:
                cs, ptr, uv = fwd.col_indices().long(), None, fwd.values()
            _add_moment(sum_u, uv, cs, ptr)
            _add_moment(sum_u2, uv * uv, cs, ptr)
            cross += _csr_mm(rev, H_c[r0:r1])
            del cs, uv, ptr
        del fwd, rev

    inv_N = 1.0 / float(N)
    mu = sum_u * inv_N
    std2 = sum_u2 * inv_N - mu.square()
    cross_m = cross * inv_N
    lap = (H_c.T @ H_c) * inv_N
    var = std2 + ((lap @ B_cheb) * B_cheb).sum(dim=0) - 2.0 * (cross_m.T * B_cheb).sum(dim=0)
    w_e = torch.where(var > 1e-12, wiener_data.double() * var.clamp(min=1e-12).rsqrt(), torch.zeros_like(var))
    del sum_u, sum_u2, cross, cross_m, lap, std2, var, s_r, s_r2, s_e, b_unb, e_m, raw_v
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    mu_w = mu * w_e
    B_w = B_cheb * w_e[None, :]

    def blocks(transpose):
        if cache is not None:
            return cache
        return _marked_blocks(mat, phi_cell, d_eff, H, plan, transpose=transpose, replay=replay)

    def mv(V_in: torch.Tensor) -> torch.Tensor:
        Vd = V_in.double()
        WV = w_e[:, None] * Vd
        out = -((mu_w @ Vd)[None, :] + H_c @ (B_w @ Vd))
        for r0, r1, fwd, rev in blocks(False):
            if fwd is not None:
                out[r0:r1] += _csr_mm(fwd, WV)
            del fwd, rev
        return out.float()

    def mvt(U_in: torch.Tensor) -> torch.Tensor:
        Ud = U_in.double()
        out = -(mu_w[:, None] * Ud.sum(dim=0, keepdim=True)) - B_w.T @ (H_c.T @ Ud)
        for r0, r1, fwd, rev in blocks(True):
            if rev is not None:
                out += w_e[:, None] * _csr_mm(rev, Ud[r0:r1])
            del fwd, rev
        return out.float()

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
    del cache, replay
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
    *,
    compiled=None,
) -> torch.Tensor:
    """Project at the training or extrapolated exposure without fitting query rows."""
    N, G = mat.n_obs, mat.n_vars
    K = int(V_k.shape[1])
    if K == 0 or N == 0:
        return torch.empty((N, K), dtype=torch.float32, device=device)
    d_eff = L_safe.double().clamp(min=1e-6)
    lo, hi = plan["lo"], plan["hi"]
    t_log = d_eff.log()
    in_range = (t_log >= lo - 1e-9) & (t_log <= hi + 1e-9)
    w_e = plan["w_e"]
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
        if compiled is None:
            compiled = _compile_frozen_query(plan, V_k)
        scale, W_u, axes, B_u = compiled
        H_u = _all_depth_coordinates(d_eff[oor_rows], scale, B_u.shape[0])
        train_offset = (plan["mu_w"] - plan["H_mean"] @ plan["B_w"]) @ Vd
        shift_q[oor_rows] = train_offset[None, :] + H_u @ B_u
        if axes is not None:
            H_u = H_u @ axes
        oor_slot = torch.full((N,), -1, dtype=torch.long, device=device)
        oor_slot[oor_rows] = torch.arange(len(oor_rows), device=device)
        g_oor_u = H_u, W_u
        del B_u

    out = -shift_q
    for r0, r1, fwd, _ in _marked_blocks(
        mat, phi_cell, d_eff, H_q, plan, transpose=False, slots=oor_slot, gains=g_oor_u,
    ):
        if fwd is not None:
            out[r0:r1] += _csr_mm(fwd, WV)
        del fwd
    return out.float()
