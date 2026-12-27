"""Unsupervised per-sample droplet occupancy via symmetric molecular predictability and asymmetric log-depth."""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
import torch
from scipy.special import expit, gammainc

from ._matrix import RowBlockMatrix


def _log_rising(a: torch.Tensor, k: torch.Tensor, *, moments: bool = False):
    threshold = (1.0 / (120.0 * torch.finfo(a.dtype).eps)) ** (1.0 / 7.0)
    z = torch.log1p(k / a)
    large = a >= threshold
    s = (
        (a + k - 0.5) * z - k
        + torch.expm1(-z) / (12.0 * a)
        - torch.expm1(-3.0 * z) / (360.0 * a.pow(3))
        + torch.expm1(-5.0 * z) / (1260.0 * a.pow(5))
    )
    f = torch.where(large, s, torch.lgamma(a + k) - torch.lgamma(a) - k * a.log())
    f = torch.where(k > 1, f, 0.0)
    if not moments:
        return f
    ds = (
        z
        - torch.expm1(-z) / (2.0 * a)
        - torch.expm1(-2.0 * z) / (12.0 * a.square())
        + torch.expm1(-4.0 * z) / (120.0 * a.pow(4))
        - torch.expm1(-6.0 * z) / (252.0 * a.pow(6))
    )
    h = 1.0 - (a / k.clamp_min(1.0)) * torch.where(large, ds, torch.digamma(a + k) - torch.digamma(a))
    return f, torch.where(k > 1, h, 0.0)


def _quantized_log_depth(d: np.ndarray) -> np.ndarray:
    a = np.asarray(d, dtype=np.longdouble)
    h = np.maximum(a, 1.0)
    t = np.log1p(1.0 / h)
    u = np.where(a > 0.0, np.log(h) + (a + 1.0) * t - 1.0, -1.0)
    return np.asarray(u, dtype=np.float64)


def _symmetric_molecular_vote(ell: np.ndarray) -> np.ndarray:
    """Exact symmetric log-odds vote integrating over uniform mixture fraction t in [0, 1]."""
    positive = ell >= 0.0
    x = np.abs(ell)
    small = x <= math.sqrt(2.0 * np.finfo(float).eps)
    a = np.where(small, 1.0, x)
    m0 = np.where(small, 1.0 - x / 2.0, -np.expm1(-a) / a)
    m1 = np.where(small, 0.5 - x / 3.0, gammainc(2.0, a) / (a * a))
    maj = np.maximum(m0 - m1, 1e-300)
    minor = np.maximum(m1, 1e-300)
    large = np.log(2.0 * maj)
    tiny = np.log(2.0 * minor)
    return np.where(positive, large - tiny, tiny - large)


class _AsymDepth:
    """Two-component asymmetric Laplace quantized log-depth mixture with exact Jeffreys scale penalty."""

    def __init__(self, d: np.ndarray):
        a = np.asarray(d, dtype=np.float64)
        u, self.ix, self.mass = np.unique(a, return_counts=True, return_inverse=True)
        self.d = u
        self.u = _quantized_log_depth(u)
        self.ld = np.log(np.where(u > 0.0, u, 1.0))
        self.nd = np.log1p(u)
        self.n = len(a)
        self._prepare()

    def _quantile(self, w: np.ndarray, tau: float) -> float:
        c = np.cumsum(w, dtype=np.float64)
        tot = float(c[-1])
        if tot <= 0.0:
            return self._quantile(self.mass.astype(np.float64), tau)
        h = tot * tau
        i = int(np.searchsorted(c, h, "left"))
        if i >= len(self.d):
            return float(self.nd[-1])
        if c[i] == h:
            j = min(int(np.searchsorted(c, h, "right")), len(self.ld) - 1)
            return 0.5 * float(self.nd[i] + self.ld[j])
        prev_c = float(c[i - 1]) if i > 0 else 0.0
        f = (h - prev_c) / max(float(w[i]), 1e-30)
        return float(np.log(max(self.d[i] + max(0.0, min(1.0, f)), 1e-12)))

    def _errors(self, m: float) -> tuple[np.ndarray, np.ndarray]:
        L = np.maximum(m - self.u, 0.0)
        R = np.maximum(self.u - m, 0.0)
        i = int(np.searchsorted(self.nd, m, "right"))
        if i < len(self.d) and (self.d[i] == 0.0 or self.ld[i] < m):
            dv = self.d[i]
            u = m - self.ld[i]
            v = m - self.nd[i]
            L[i] = math.exp(m) if dv == 0.0 else dv * (math.expm1(u) - u)
            R[i] = (dv + 1.0) * (math.expm1(v) - v)
        return L, R

    def _rates(self, L: float, R: float) -> tuple[float, float]:
        n = float(self.n)
        L = max(L, 1e-12)
        R = max(R, 1e-12)
        h = (R - L) / (2.0 * n + 1.0)
        t = math.hypot(h, 2.0 * math.sqrt(L * R))
        r = (t + h) / (2.0 * R) if h >= 0.0 else (2.0 * L) / max(t - h, 1e-30)
        a = n / (L + r * R)
        b = a * r
        return a, b

    @staticmethod
    def _penalty(a: float, b: float) -> float:
        return 0.5 * (math.log(a) + math.log(b)) - math.log(a + b)

    def _update(self, q: np.ndarray, tau: float):
        f = np.bincount(self.ix, weights=1.0 - q, minlength=len(self.d))
        c = np.bincount(self.ix, weights=q, minlength=len(self.d))
        m = self._quantile(f, tau)
        M = self._quantile(c, tau)
        if m > M:
            m = M = self._quantile(self.mass.astype(np.float64), tau)
        l0, r0 = self._errors(m)
        l1, r1 = self._errors(M)
        L = float(np.sum(f * l0) + np.sum(c * l1))
        R = float(np.sum(f * r0) + np.sum(c * r1))
        a, b = self._rates(L, R)
        z = math.log(a * b / (a + b))
        v = z - a * l0 - b * r0
        w = z - a * l1 - b * r1
        return (m, M, a, b, float(f.sum() / self.n), float(c.sum() / self.n)), (v, w)

    def _prepare(self) -> None:
        q = np.ones(self.n, dtype=np.float64)
        last = -math.inf
        tau = 0.5
        eps_f = np.finfo(float).eps
        for _ in range(128):
            par, (_, u) = self._update(q, tau)
            a, b = par[2], par[3]
            score = float(np.sum(u * self.mass)) + self._penalty(a, b)
            improve = score - last
            err = math.sqrt(eps_f) * (1.0 + self.n + abs(score))
            res = abs(b / (a + b) - tau)
            tau = b / (a + b)
            last = score
            if res <= math.sqrt(eps_f) and improve <= err:
                break
        self.base = u
        self.p0 = self._penalty(a, b)
        self.tau0 = tau

    def fit(self, vote: np.ndarray) -> tuple[np.ndarray, float]:
        n = self.n
        if len(self.d) <= 1:
            return np.ones(n, dtype=np.float64), -math.inf
        x = self.u[self.ix]
        alts = [(0.0, np.ones(n, dtype=np.float64))]
        starts = [np.full(n, 0.5, dtype=np.float64)]
        c = np.cumsum(self.mass)[:-1]
        S = np.cumsum(self.mass * (self.u - float(np.mean(x))))[:-1]
        k = int(np.argmax(S * S / (c * (n - c))))
        starts.append((x > self.u[k]).astype(np.float64))
        eps_f = np.finfo(float).eps
        tol_q = math.sqrt(np.finfo(np.float32).eps)
        for q_init in starts:
            q = q_init
            tau = 0.5
            prev = -math.inf
            for _ in range(128):
                par, (v, w) = self._update(q, tau)
                _, _, a, b, p0, p1 = par
                dp = self._penalty(a, b) - self.p0
                l0 = (v - self.base)[self.ix] - vote + (math.log(p0) if p0 > 0.0 else -math.inf)
                l1 = (w - self.base)[self.ix] + (math.log(p1) if p1 > 0.0 else -math.inf)
                gain = float(np.sum(np.logaddexp(l0, l1))) + dp
                out = expit(l1 - l0)
                res = max(float(np.max(np.abs(q - out))), abs(b / (a + b) - tau))
                imp = gain - prev
                eps = math.sqrt(eps_f) * (1.0 + n + abs(gain))
                if not (np.isfinite(out).all() and math.isfinite(gain)):
                    break
                if imp < -eps:
                    break
                if res <= tol_q and imp <= eps:
                    prev, q = gain, out
                    break
                if imp == 0.0 and prev == gain:
                    break
                prev, q = gain, out
                tau = b / (a + b)
            alts.append((prev, q))
        best_gain, best_q = max(alts, key=lambda r: r[0])
        ev = best_gain - math.log(max(n, 2))
        mix = expit(-ev) + expit(ev) * best_q
        return mix.astype(np.float64), float(ev)


def _estimate_range_occupancy(
    mat: RowBlockMatrix,
    st: int,
    en: int,
    G: int,
    block: int = 1 << 20,
) -> tuple[np.ndarray, float]:
    """Streamed GPU/CPU per-sample occupancy directly over RowBlockMatrix rows [st, en)."""
    n = en - st
    device = mat.device
    if n < 30 or G < 2:
        return np.ones(n, dtype=np.float64), -math.inf

    # Pass 1: verify non-negative integer counts, compute exact count GCD (PCR-scale invariance), row totals d, gene totals Y
    d_t = torch.zeros(n, dtype=torch.float64, device=device)
    Y_t = torch.zeros(G, dtype=torch.float64, device=device)
    n_nonint = 0
    n_nnz = 0
    g_gcd = 0
    for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
        if vl.numel() == 0:
            continue
        n_nnz += int(vl.numel())
        if not bool(torch.isfinite(vl).all().item()) or float(vl.min().item()) < 0.0:
            return np.ones(n, dtype=np.float64), -math.inf
        n_nonint += int((vl != vl.round()).sum().item())
        if n_nonint > 0 and n_nonint / max(n_nnz, 1) > 1e-4:
            return np.ones(n, dtype=np.float64), -math.inf
        if g_gcd != 1:
            vi_np = vl.detach().round().to(torch.int64).cpu().numpy()
            pos = vi_np[vi_np > 0]
            if pos.size > 0:
                g_cur = int(np.gcd.reduce(pos))
                g_gcd = g_cur if g_gcd == 0 else math.gcd(g_gcd, g_cur)
        v64 = vl.double()
        d_t[r0 - st : r1 - st].index_add_(0, rl.long(), v64)
        Y_t.index_add_(0, cl.long(), v64)

    if n_nnz == 0 or (n_nonint / max(n_nnz, 1)) > 1e-4:
        return np.ones(n, dtype=np.float64), -math.inf
    inv_scale = (1.0 / float(g_gcd)) if (n_nonint == 0 and g_gcd > 1) else 1.0
    if inv_scale != 1.0:
        d_t = (d_t * inv_scale).round()
        Y_t = (Y_t * inv_scale).round()
    tot_Y = float(Y_t.sum().item())
    if tot_Y <= 0.0:
        return np.ones(n, dtype=np.float64), -math.inf
    d = d_t.cpu().numpy()
    unique, inv = np.unique(d, return_inverse=True)
    if len(unique) <= 1:
        return np.ones(n, dtype=np.float64), -math.inf

    P = Y_t / tot_Y
    # Pass 2: compute exact next-molecule coincidence J_g directly on device
    J_t = torch.zeros(G, dtype=torch.float64, device=device)
    d_safe = d_t.clamp_min(1.0)
    for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
        if vl.numel() == 0:
            continue
        v64 = vl.double() * inv_scale
        c_idx = cl.long()
        w_e = v64 * (v64 - 1.0 + P[c_idx]) / d_safe[r0 - st + rl.long()]
        J_t.index_add_(0, c_idx, w_e)
    r_t = torch.where(Y_t > 0.0, J_t / Y_t.clamp_min(1.0), P)
    h_t = torch.where(P < 1.0, (r_t - P) / (1.0 - P).clamp_min(1e-30), torch.zeros_like(P)).clamp(0.0, 1.0 - 1e-9)

    he = 0.5 * h_t
    s = (he > 0.0) & (P > 0.0)
    if not bool(s.any().item()):
        return np.ones(n, dtype=np.float64), -math.inf
    A_r = (1.0 - he) / torch.where(s, he, torch.ones_like(he))

    hh = torch.zeros(len(unique), dtype=torch.float64, device=device)
    rates, scale_s = A_r[s], P[s]
    step = max(1, block // max(int(rates.numel()), 1))
    du = torch.as_tensor(unique, dtype=torch.float64, device=device)
    ip = torch.as_tensor(inv, dtype=torch.long, device=device)
    for u0 in range(0, len(du), step):
        sl = slice(u0, u0 + step)
        hh[sl] = (_log_rising(rates[None, :], du[sl, None], moments=True)[1] * scale_s[None, :]).sum(1)
    base = hh[ip]

    # Pass 3: accumulate exact log-likelihood ratio ell_i directly on device in bounded nnz tiles
    y_acc = torch.zeros((n, 2), dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_row_range(st, en):
        m_nnz = int(vl.numel())
        if m_nnz == 0:
            continue
        for k0 in range(0, m_nnz, block):
            k1 = min(k0 + block, m_nnz)
            r_loc = (r0 - st) + rl[k0:k1].long()
            c_loc = cl[k0:k1].long()
            v64 = vl[k0:k1].double() * inv_scale
            t_v = d_safe[r_loc]
            a_v = A_r[c_loc]
            p0 = P[c_loc].clamp_min(1e-30)
            num = _log_rising(a_v * p0, v64)
            den, hbar = _log_rising(a_v, t_v, moments=True)
            q = torch.stack([num - (v64 / t_v) * den, (v64 / t_v) * hbar], dim=1)
            q[~s[c_loc]] = 0.0
            y_acc.index_add_(0, r_loc, q)

    bias = (y_acc[:, 1] - base).clamp_min(-1.0 + 1e-12)
    ell = (y_acc[:, 0] - d_safe * torch.log1p(bias)).cpu().numpy()
    ell = np.where(d > 1.0, ell, 0.0)
    vote = _symmetric_molecular_vote(ell)
    return _AsymDepth(d).fit(vote)


def estimate_sample_occupancy_blocks(
    mat: RowBlockMatrix,
    sample_starts: np.ndarray,
    n_samples: int,
    G: int,
) -> tuple[np.ndarray, float]:
    """Per-sample zero-cutoff droplet occupancy posterior w_i in (0, 1] and max log-evidence."""
    n = int(sample_starts[-1])
    w_all = np.ones(n, dtype=np.float64)
    max_ev = -math.inf
    for s in range(n_samples):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        w_s, ev_s = _estimate_range_occupancy(mat, st, en, G)
        w_all[st:en] = w_s
        if ev_s > max_ev:
            max_ev = ev_s
    return w_all, max_ev


def estimate_sample_occupancy(
    X_csr: sp.csr_matrix,
    device: torch.device,
    sample_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Convenience wrapper accepting a CSR count matrix and optional per-row sample labels."""
    n, G = X_csr.shape
    if n < 30 or G < 2 or X_csr.nnz == 0:
        return np.ones(n, dtype=np.float64), -math.inf
    if sample_idx is None:
        mat = RowBlockMatrix(X_csr, device=device)
        return _estimate_range_occupancy(mat, 0, n, G)
    sample_idx = np.asarray(sample_idx)
    uniq = np.unique(sample_idx)
    w_all = np.ones(n, dtype=np.float64)
    max_ev = -math.inf
    for s_val in uniq:
        idx = np.flatnonzero(sample_idx == s_val)
        if len(idx) < 30:
            continue
        mat_s = RowBlockMatrix(X_csr[idx], device=device)
        w_s, ev_s = _estimate_range_occupancy(mat_s, 0, len(idx), G)
        w_all[idx] = w_s
        if ev_s > max_ev:
            max_ev = ev_s
    return w_all, max_ev
