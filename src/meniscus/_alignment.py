"""Outlier-proof Q98 k-means++ micro-states & Entropy-Normalized GPU Block-Coordinate Z_orig Ridge-Intercept alignment."""
from __future__ import annotations

import math
import torch

from ._matrix import safe_quantile, safe_multinomial


def fast_kmeans_anchors(Z: torch.Tensor, M_target: int, seed: int = 0, n_tries: int = 1, n_lloyd: int = 20) -> torch.Tensor:
    """Deterministic medoid-Gonzalez k-means on Q98 norm-clipped Z with float64 Lloyd refinement.

    Invariant to row order, column order, orthogonal rotations of Z, and random seed (zero RNG).
    """
    device = Z.device
    N = Z.shape[0]
    M = max(1, min(M_target, max(1, N // 25)))
    if M == 1:
        return torch.zeros(N, dtype=torch.long, device=device)
    _zsum = torch.zeros((1, Z.shape[1]), dtype=torch.float64, device=device)
    for _s0 in range(0, N, 8192):
        _zsum += Z[_s0 : min(_s0 + 8192, N)].double().sum(dim=0, keepdim=True)
    Zc = Z.double() - (_zsum / float(N))
    norms = Zc.norm(dim=1).clamp(min=1e-12)
    q98 = float(safe_quantile(norms.float(), 0.98))
    Zr = Zc * (q98 / norms).clamp(max=1.0)[:, None]
    z_norm2 = (Zr * Zr).sum(dim=1)

    c_idx = torch.empty(M, dtype=torch.long, device=device)
    c_idx[0] = torch.nonzero(z_norm2 == z_norm2.min(), as_tuple=False)[0, 0]
    # Reuse the complete row-major difference table for all farthest-point
    # steps. Compute the same subtract, square, sum and tie rule on all rows.
    delta = torch.empty_like(Zr) if device.type == "cpu" else None

    def squared(index):
        diff = torch.sub(Zr, Zr[index], out=delta)
        return diff.square_().sum(dim=1).clamp_(min=0.0)

    min_d2 = squared(c_idx[0])
    for m in range(1, M):
        c_idx[m] = torch.nonzero(min_d2 == min_d2.max(), as_tuple=False)[0, 0]
        min_d2 = torch.minimum(min_d2, squared(c_idx[m]))
    del delta

    C = Zr[c_idx].clone()
    assign = torch.empty(N, dtype=torch.long, device=device)
    prev_assign: torch.Tensor | None = None
    # Preserve every matrix and reduction shape: even moving the last
    # partial rows to another multiplication can change subsequent choices.
    if device.type == "cpu":
        cross = C.new_empty((min(N, 65536), M))
        square = torch.empty_like(cross)
        mask = C.new_empty((min(N, 8192), M))
    for _ in range(n_lloyd):
        c_norm2 = (C * C).sum(dim=1)[None, :]
        for s0 in range(0, N, 65536):
            e0 = min(N, s0 + 65536)
            if device.type == "cpu":
                dot = torch.mm(Zr[s0:e0], C.T, out=cross[:e0 - s0])
                d2 = torch.add(z_norm2[s0:e0, None], c_norm2, out=square[:e0 - s0])
                d2.sub_(dot.mul_(2.)).clamp_(min=0.)
            else:
                d2 = (z_norm2[s0:e0, None] + c_norm2 - 2.0 * (Zr[s0:e0] @ C.T)).clamp(min=0.0)
            assign[s0:e0] = torch.argmin(d2, dim=1)
        if prev_assign is not None and torch.equal(assign, prev_assign):
            break
        prev_assign = assign.clone()
        new_C = torch.zeros_like(C)
        cnts = torch.zeros(M, dtype=torch.float64, device=device)
        _m_ids = torch.arange(M, device=device)
        for _s0 in range(0, N, 8192):
            _e0 = min(_s0 + 8192, N)
            if device.type == "cpu":
                _I = torch.eq(assign[_s0:_e0, None], _m_ids[None, :], out=mask[:_e0 - _s0])
            else:
                _I = (assign[_s0:_e0, None] == _m_ids[None, :]).double()
            new_C += _I.T @ Zr[_s0:_e0]
            cnts += _I.sum(dim=0)
        ne = cnts > 0
        C[ne] = new_C[ne] / cnts[ne, None]
    return assign

def _to_unit_sphere(Z: torch.Tensor, scale_1d: float | None = None) -> tuple[torch.Tensor, float]:
    """Project Z onto the unit sphere; for K == 1 use exact conformal stereographic lift R^1 -> S^1."""
    Zd = Z.double()
    if Zd.shape[1] == 1:
        sc = float(scale_1d) if (scale_1d is not None and scale_1d > 0.0) else max(float(Zd.square().mean().sqrt().item()), 1e-6)
        u = Zd[:, 0] / sc
        den = 1.0 + u * u
        return torch.stack((2.0 * u / den, (1.0 - u * u) / den), dim=1).float(), sc
    return (Zd / Zd.norm(dim=1, keepdim=True).clamp(min=1e-6)).float(), 1.0


def batch_unique_safe_align(
    Z_orig: torch.Tensor,
    batch_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    B: int,
    n_rounds: int = 10,
    seed: int = 0,
    return_state: bool = False,
):
    """GPU Block-Coordinate Z_orig Ridge-Intercept alignment with batch-entropy normalization.

    Uses contiguous O(N) batch grouping (zero O(B * N) mask scans) and continuous adaptive
    anchor capacity scaling smoothly above 40k cells up to 256 anchors for million-cell atlases.
    """
    device = Z_orig.device
    N, K = Z_orig.shape
    if B <= 1 or N < 2:
        return (Z_orig, None) if return_state else Z_orig

    # Continuous monotone anchor capacity: identical to min(100, N/30) for N <= 40k,
    # scaling smoothly as 0.5*sqrt(N) up to 256 for 1M-10M whole-organism atlases.
    cap_al = min(256, max(100, int(round(math.sqrt(N) * 0.5))))
    M_al = max(1, min(cap_al, max(2, int(round(N / 30.0))), N))
    batch_counts = torch.bincount(batch_idx, minlength=B).float().clamp(min=1.0)
    n_harm = float(B) / float((1.0 / batch_counts.double()).sum().item())
    bw_batch = (n_harm / batch_counts.double()).float()
    lam_b = torch.full((B, 1), max(1.0, 0.2 * n_harm / float(M_al)), dtype=torch.float32, device=device)
    theta = 2.0 / max(math.log2(float(B)), 1.0)

    # Pre-group cell indices contiguously by batch ONCE -> O(N) instead of O(B * N) per round!
    b_ord = torch.argsort(batch_idx, stable=True)
    b_cnt = torch.bincount(batch_idx, minlength=B).cpu().numpy()
    b_starts = [0]
    for c in b_cnt:
        b_starts.append(b_starts[-1] + int(c))
    Z_ord = Z_orig[b_ord]
    w_ord = singlet_w[b_ord]
    b_idx_ord = batch_idx[b_ord]

    Z_cur = Z_ord.clone()
    sigma = 0.1

    # Deterministic medoid-Gonzalez seed on the unit sphere (zero RNG; invariant to row order, seed, -Z, and Z @ Q)
    Z_unit, scale_1d = _to_unit_sphere(Z_cur)
    c_mean = Z_unit.double().mean(dim=0)
    c_mean = c_mean / c_mean.norm().clamp(min=1e-12)
    c_idx = torch.empty(M_al, dtype=torch.long, device=device)
    c_idx[0] = torch.argmax(Z_unit.double() @ c_mean)
    min_d = (1.0 - (Z_unit.double() @ Z_unit[c_idx[0]].double())).clamp(min=0.0)
    for j in range(1, M_al):
        c_idx[j] = torch.argmax(min_d)
        d_new = (1.0 - (Z_unit.double() @ Z_unit[c_idx[j]].double())).clamp(min=0.0)
        min_d = torch.minimum(min_d, d_new)
    Y = Z_unit[c_idx].clone()
    R = torch.empty((N, M_al), dtype=torch.float32, device=device)
    for s0 in range(0, N, 65536):
        e0 = min(N, s0 + 65536)
        R[s0:e0] = torch.softmax(-2.0 * (1.0 - (Z_unit[s0:e0] @ Y.T)) / sigma, dim=1)

    for rd in range(n_rounds):
        Z_unit, _ = _to_unit_sphere(Z_cur, scale_1d)
        # Synchronous deterministic damped Harmony-style EM (zero randperm, float64 aggregation)
        for _ in range(4):
            Y_sum = torch.zeros((M_al, Z_unit.shape[1]), dtype=torch.float64, device=device)
            O_bm = torch.zeros((B, M_al), dtype=torch.float64, device=device)
            for s0 in range(0, N, 65536):
                e0 = min(N, s0 + 65536)
                Rw_c = (R[s0:e0] * (w_ord[s0:e0] * bw_batch[b_idx_ord[s0:e0]])[:, None]).double()
                Y_sum += Rw_c.T @ Z_unit[s0:e0].double()
                O_bm.index_add_(0, b_idx_ord[s0:e0], Rw_c)
            Y_blk = (Y_sum / Y_sum.norm(dim=1, keepdim=True).clamp(min=1e-6)).float()
            E_bm = O_bm.sum(dim=0, keepdim=True) / float(B)
            div_pen = (theta * torch.log(((E_bm + 1.0) / (O_bm + 1.0)).clamp(min=1e-4))).float()
            for s0 in range(0, N, 65536):
                e0 = min(N, s0 + 65536)
                R_new = torch.softmax(-2.0 * (1.0 - (Z_unit[s0:e0] @ Y_blk.T)) / sigma + div_pen[b_idx_ord[s0:e0]], dim=1)
                R[s0:e0] = 0.5 * R[s0:e0] + 0.5 * R_new

        O_bm = torch.zeros((B, M_al), dtype=torch.float32, device=device)
        Z_sum_bm = torch.zeros((B, M_al, K), dtype=torch.float32, device=device)
        for b in range(B):
            bs0, be0 = b_starts[b], b_starts[b + 1]
            if be0 <= bs0:
                continue
            Rw_b = R[bs0:be0] * (w_ord[bs0:be0] * bw_batch[b])[:, None]
            O_bm[b] = Rw_b.sum(dim=0)
            Z_sum_bm[b] = Rw_b.T @ Z_ord[bs0:be0]

        w_bm = O_bm / (O_bm + lam_b)
        bar_z = Z_sum_bm / O_bm.clamp(min=1e-6)[:, :, None]
        mu_m = (w_bm[:, :, None] * bar_z).sum(dim=0) / w_bm.sum(dim=0).clamp(min=1e-6)[:, None]
        beta_bm = w_bm[:, :, None] * (bar_z - mu_m[None, :, :])

        Z_next = torch.empty_like(Z_ord)
        for b in range(B):
            bs0, be0 = b_starts[b], b_starts[b + 1]
            if be0 <= bs0:
                continue
            Z_next[bs0:be0] = Z_ord[bs0:be0] - (R[bs0:be0] @ beta_bm[b])

        if rd >= 2:
            rel_chg = float((Z_next - Z_cur).norm().item() / max(float(Z_cur.norm().item()), 1e-6))
            Z_cur = Z_next
            if rel_chg < 1e-3:
                break
        else:
            Z_cur = Z_next

    Z_out = torch.empty_like(Z_orig)
    Z_out[b_ord] = Z_cur
    if not return_state:
        return Z_out

    # Export lean final-round ridge operator state for canonical known-batch transform() (0 change to Z_out!)
    beta_bar_b = (O_bm[:, :, None] * beta_bm).sum(dim=1) / O_bm.sum(dim=1, keepdim=True).clamp(min=1e-6)
    align_state = {
        "Y_blk": Y_blk,
        "beta_bm": beta_bm,
        "beta_bar_b": beta_bar_b,
        "div_pen": div_pen,
        "sigma": float(sigma),
        "M_al": int(M_al),
        "scale_1d": float(scale_1d),
    }
    return Z_out, align_state


def project_align_known_batches(
    Z_q: torch.Tensor,
    align_state: dict,
    known_batch_codes: torch.Tensor,
) -> torch.Tensor:
    """Canonical known-batch ridge alignment for transform() queries (exact row-wise independent fixed point).

    For every row assigned to a known reference batch b in [0, B), solves the exact damped fixed point
    Z_cur = Z_q - R(Z_cur; b) @ beta_bm[b] initialized at Z_q - beta_bar_b[b], converging each row
    independently via per-row active masking so a 1-cell query matches a multi-thousand-cell query bit-for-bit.
    """
    N_q, K = Z_q.shape
    if N_q == 0 or K == 0 or align_state is None:
        return Z_q
    device = Z_q.device
    Y_blk = align_state["Y_blk"].to(device=device, dtype=torch.float32)
    beta_bm = align_state["beta_bm"].to(device=device, dtype=torch.float32)
    beta_bar_b = align_state["beta_bar_b"].to(device=device, dtype=torch.float32)
    div_pen = align_state["div_pen"].to(device=device, dtype=torch.float32)
    sigma = float(align_state["sigma"])
    scale_1d = float(align_state.get("scale_1d", 1.0))
    B = int(beta_bm.shape[0])

    Z_out = Z_q.clone()
    valid_k = (known_batch_codes >= 0) & (known_batch_codes < B)
    if not bool(valid_k.any()):
        return Z_out

    for b_id in torch.unique(known_batch_codes[valid_k]).tolist():
        b_int = int(b_id)
        mk = known_batch_codes == b_int
        Z_raw_sub = Z_q[mk]
        n_sub = Z_raw_sub.shape[0]
        dp_b = div_pen[b_int]
        bb = beta_bm[b_int]
        Z_cur = Z_raw_sub - beta_bar_b[b_int][None, :]
        # Per-row active masking guarantees exact row-wise independence (1-cell == N-cell query!)
        active = torch.ones(n_sub, dtype=torch.bool, device=device)
        for _ in range(12):
            act_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
            if act_idx.numel() == 0:
                break
            Z_next_act = torch.empty((act_idx.numel(), K), dtype=torch.float32, device=device)
            for s0 in range(0, act_idx.numel(), 65536):
                e0 = min(act_idx.numel(), s0 + 65536)
                idx_c = act_idx[s0:e0]
                Zu, _ = _to_unit_sphere(Z_cur[idx_c], scale_1d)
                Rq = torch.softmax(-2.0 * (1.0 - (Zu @ Y_blk.T)) / sigma + dp_b[None, :], dim=1)
                Z_next_act[s0:e0] = Z_raw_sub[idx_c] - (Rq @ bb)
            Z_prev_act = Z_cur[act_idx]
            row_rel = (Z_next_act - Z_prev_act).norm(dim=1) / Z_prev_act.norm(dim=1).clamp(min=1e-6)
            done_m = row_rel < 1e-4
            Z_cur[act_idx] = torch.where(done_m[:, None], Z_next_act, 0.5 * Z_prev_act + 0.5 * Z_next_act)
            if bool(done_m.any()):
                active[act_idx[done_m]] = False
        Z_out[mk] = Z_cur
    return Z_out
