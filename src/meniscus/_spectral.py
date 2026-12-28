"""Spectral count-physics core for Meniscus.

Implements:
  1. Per-sample technical PCR-amplification factor phi_s >= 1.0 using low-mean Fano
     initialization followed by unconditional within-cluster occupied-strata Bessel-corrected
     Fano refinement, separating technical PCR amplification from biological DE.
  2. Row-block streamed depth-homoskedastic asinh-stabilized Negative Binomial Pearson
     residual transform: y_ig = s * asinh((x_ig - mu_ig) / (s * sigma_ig)), where
     mu_ig = L_i * p_g, sigma_ig = sqrt(mu_ig + mu_ig^2 / theta), and s = 2.0 (2-sigma
     linear-to-logarithmic transition), evaluated in strictly O(nnz) via factored
     Chebyshev-SVD low-rank zero-entry offsets (< 2^31 nnz per shard, constant VRAM).
  3. Strictly-positive smooth spike-and-slab Empirical-Bayes Wiener gene weighting built
     from occupied-batch Bessel-corrected conditional NB Pearson residual variance and
     linear within-batch variance-fraction attenuation (v_win / v_tot).
  4. Self-stopping block randomized SVD (expanding up to K_max = 128) with symmetric
     convergence-stopped power iterations and 3-draw exact Gamma-Poisson NB parallel null.
  5. Exact occupied-strata Bessel-corrected conditional Empirical-Bayes NB dispersion.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.special as scsp
import warnings
import scipy.sparse as sp
import torch

from ._matrix import RowBlockMatrix


def _csr_mm(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Multiply a CSR matrix by a dense matrix in fixed row order on CUDA.

    Repeated CUDA sparse products can differ in reduction order even under
    deterministic algorithms. A row is a weighted sum of the corresponding
    rows of rhs. The last offset preserves empty rows, including trailing ones.
    """
    if not matrix.is_cuda:
        return torch.matmul(matrix, rhs)
    return torch.nn.functional.embedding_bag(
        matrix.col_indices(), rhs, matrix.crow_indices(), mode="sum",
        per_sample_weights=matrix.values(), include_last_offset=True,
    )


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _chunked_scatter_add_1d(out: torch.Tensor, idx_i32: torch.Tensor, src: torch.Tensor, chunk: int = 16_000_000):
    n = idx_i32.numel()
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        out.scatter_add_(0, idx_i32[s0:e0].long(), src[s0:e0])


def _build_int32_csr_pair(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_f32: torch.Tensor,
    N: int,
    G: int,
    assume_row_sorted: bool = False,
):
    """Build compact int32 CSR (N x G) and transposed CSR (G x N) for a single shard (< 2^31 nnz)."""
    device = val_f32.device
    if row_i32.numel() >= (1 << 31):
        raise ValueError(f"Single shard nnz ({row_i32.numel()}) exceeds int32 CSR limit; reduce max_block_nnz.")
    if not assume_row_sorted and row_i32.numel() > 1 and not bool(torch.all(row_i32[:-1] <= row_i32[1:]).item()):
        order = torch.argsort(row_i32, stable=True)
        row_i32 = row_i32[order]
        col_i32 = col_i32[order]
        val_f32 = val_f32[order]
    if device.type == "cpu":
        # Compressed transpose is a stable counting scatter, including duplicate
        # and empty rows. No int64 permutation the length of the nonzero array.
        crow = torch.searchsorted(row_i32.contiguous(), torch.arange(N+1, dtype=row_i32.dtype), out_int32=True)
        shard = sp.csr_matrix((val_f32.numpy(), col_i32.numpy(), crow.numpy()), shape=(N, G), copy=False)
        rev = shard.tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            fwd = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G))
            adj = torch.sparse_csr_tensor(
                torch.from_numpy(rev.indptr), torch.from_numpy(rev.indices), torch.from_numpy(rev.data), size=(G, N)
            )
        return fwd, adj
    counts_r = torch.bincount(row_i32.long(), minlength=N)
    crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
    crow[1:] = torch.cumsum(counts_r, dim=0).to(torch.int32)

    col_order = torch.argsort(col_i32, stable=True)
    col_sorted = col_i32[col_order]
    row_by_col = row_i32[col_order]
    val_by_col = val_f32[col_order]
    counts_c = torch.bincount(col_sorted.long(), minlength=G)
    ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
    ccol[1:] = torch.cumsum(counts_c, dim=0).to(torch.int32)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        D_csr = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)
        D_csr_T = torch.sparse_csr_tensor(ccol, row_by_col, val_by_col, size=(G, N), device=device)
    return D_csr, D_csr_T


def _build_int32_csr_forward(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_f32: torch.Tensor,
    N: int,
    G: int,
    crow: torch.Tensor | None = None,
):
    """Build forward-only int32 CSR (N x G) for a shard (< 2^31 nnz), avoiding transpose sort."""
    device = val_f32.device
    if crow is None:
        counts_r = torch.bincount(row_i32.long(), minlength=N)
        crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
        crow[1:] = torch.cumsum(counts_r, dim=0).to(torch.int32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)


def _moments(blocks):
    """CPU event slices for one-dimensional ordered scatter sums.

    Keep the original shard row base even if a slice begins inside a row.
    Sums update the same accumulator in input order. Do not use these
    slices for a block reduction, matrix product or vector nonlinearity.
    """
    from ._ambient import CHUNK
    for start, stop, row, col, val in blocks:
        if val.device.type != "cpu":
            yield start, stop, row, col, val
        else:
            for first in range(0, val.numel(), CHUNK):
                at = slice(first, first + CHUNK)
                yield start, stop, row[at], col[at], val[at]


def estimate_batch_pcr_factor(
    mat_or_row,
    col_or_starts,
    val_or_S,
    batch_or_G,
    n_batches: int | None = None,
    N: int | None = None,
    G: int | None = None,
) -> torch.Tensor:
    """Estimate per-sample technical PCR amplification factor phi_s >= 1.0 in O(nnz).

    Uses the 25th-percentile residual Fano factor among the lowest-mean 25% of expressed
    genes (where biological mean^2 overdispersion vanishes cleanly, yielding ~1.00 on UMI).
    Expects (RowBlockMatrix, sample_starts_np, S, G) streamed per capture sample.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat: RowBlockMatrix = mat_or_row
        sample_starts = col_or_starts
        S = int(val_or_S)
        G_use = int(batch_or_G)
        device = mat.device
        phi_s = torch.ones(S, dtype=torch.float32, device=device)
        for s in range(S):
            st, en = int(sample_starts[s]), int(sample_starts[s + 1])
            n_s = en - st
            if n_s < 2:
                continue
            L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
            s_x = torch.zeros(G_use, dtype=torch.float64, device=device)
            s_x2 = torch.zeros(G_use, dtype=torch.float64, device=device)
            # Pass 1 on sample slice [st, en): L_s, s_x, s_x2
            for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
                if rl.numel() == 0:
                    continue
                vd = vl.double()
                L_s.scatter_add_(0, (rl.long() + (r0 - st)), vd)
                c_l = cl.long()
                s_x.scatter_add_(0, c_l, vd)
                s_x2.scatter_add_(0, c_l, vd * vd)
            tot_L = float(L_s.sum().item())
            if tot_L <= 0.0:
                continue
            s_xl = torch.zeros(G_use, dtype=torch.float64, device=device)
            for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
                if rl.numel() == 0:
                    continue
                s_xl.scatter_add_(0, cl.long(), vl.double() * L_s[rl.long() + (r0 - st)])
            p_g = s_x / tot_L
            sum_L2 = float((L_s * L_s).sum().item())
            ss_res = (s_x2 - 2.0 * p_g * s_xl + (p_g * p_g) * sum_L2).clamp(min=0.0)
            valid = s_x >= 20.0
            n_val = int(valid.sum().item())
            if n_val > 0:
                fano = (ss_res[valid] / s_x[valid]).float()
                mean_g = (s_x[valid] / float(n_s)).float()
                if n_val >= 16:
                    m_q25 = torch.quantile(mean_g, 0.25)
                    fano_lo = fano[mean_g <= m_q25]
                    phi_raw = max(1.0, float(torch.quantile(fano_lo, 0.25).item())) if fano_lo.numel() > 0 else max(1.0, float(torch.quantile(fano, 0.25).item()))
                else:
                    phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
                w_conf = (float(n_s) / (float(n_s) + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
                phi_s[s] = math.exp(w_conf * math.log(phi_raw))
        return phi_s

    raise TypeError("estimate_batch_pcr_factor expects a RowBlockMatrix.")


def refine_conditional_sample_pcr_factor(
    mat: RowBlockMatrix,
    state_idx: torch.Tensor,
    sample_starts: np.ndarray,
    M: int,
    S: int,
    G: int,
) -> torch.Tensor:
    """Unconditional within-cluster occupied-strata Bessel-corrected PCR factor refinement in O(nnz).

    Conditions on pass-1 micro-states inside each physical capture channel so biological
    differential expression across cell types cannot inflate phi_s on UMI protocols, while
    recovering true read-amplification factors on Smart-seq2/Fluidigm/amplified libraries.
    """
    device = mat.device
    phi_s = torch.ones(S, dtype=torch.float32, device=device)
    for s in range(S):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        n_s = en - st
        if n_s < 2:
            continue
        st_s = state_idx[st:en]
        L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
        Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
        g_gcd_s = 0
        nonint_s = False
        for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
            if rl.numel() == 0:
                continue
            r_loc = rl.long() + (r0 - st)
            vd = vl.double()
            if not nonint_s and g_gcd_s != 1:
                vr = torch.round(vd)
                if bool((torch.abs(vd - vr) > 1e-6).any().item()):
                    nonint_s = True
                else:
                    vi = vr.long()
                    vi_pos = vi[vi > 0]
                    if vi_pos.numel() > 0:
                        b_gcd = int(np.gcd.reduce(vi_pos.cpu().numpy()))
                        g_gcd_s = b_gcd if g_gcd_s == 0 else math.gcd(g_gcd_s, b_gcd)
            L_s.scatter_add_(0, r_loc, vd)
            Y_mg.view(-1).scatter_add_(0, st_s[r_loc] * G + cl.long(), vd)

        L_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L_sm.scatter_add_(0, st_s, L_s)
        n_occ = float(torch.count_nonzero(L_sm).item())
        if n_occ == 0.0:
            continue
        L2_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L2_sm.scatter_add_(0, st_s, L_s * L_s)
        P_mg = Y_mg / L_sm.clamp(min=1.0)[:, None]
        sum_mu2 = ((P_mg * P_mg) * L2_sm[:, None]).sum(dim=0)

        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        sum_xmu = torch.zeros(G, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
            if rl.numel() == 0:
                continue
            r_loc = rl.long() + (r0 - st)
            c_l = cl.long()
            vd = vl.double()
            mu = L_s[r_loc] * P_mg[st_s[r_loc], c_l]
            s_x.scatter_add_(0, c_l, vd)
            s_x2.scatter_add_(0, c_l, vd * vd)
            sum_xmu.scatter_add_(0, c_l, vd * mu)

        # Exact unequal-depth Kish Bessel expectation: E[sum_i (X_ig - L_i P_mg)^2] = phi * sum_m P_mg * (L_m - L2_m / L_m)
        e1_sm = (L_sm - L2_sm / L_sm.clamp(min=1.0)).clamp(min=0.0)
        eff_sx = (P_mg * e1_sm[:, None]).sum(dim=0)
        df_res = max(float(n_s) - n_occ, 1.0)
        ss_res = (s_x2 - 2.0 * sum_xmu + sum_mu2).clamp(min=0.0)
        # Exact NB variance law under PCR scaling phi: E[fano_g] = phi + (1 / theta_g) * mu_bar_g
        # where mu_bar_g = sum_m P_mg^2 * L2_sm / eff_sx is the variance-weighted mean expected count.
        mu_bar = sum_mu2 / eff_sx.clamp(min=1e-12)
        valid = (s_x >= 20.0) & (eff_sx >= 1.0)
        n_val = int(valid.sum().item())
        if n_val > 0:
            fano_v = (ss_res[valid] / eff_sx[valid]).double()
            mu_v = mu_bar[valid].double()
            f_q25 = max(1.0, float(torch.quantile(fano_v, 0.25).item()))
            # Smooth C^inf scale-invariant inverse-mean weighted quantile-0.25 IRLS mu -> 0+ intercept
            w_mu = 1.0 / (1.0 + mu_v / f_q25)

            def _wls_nonneg(w_vec: torch.Tensor) -> tuple[float, float]:
                sw = float(w_vec.sum().item())
                if sw <= 1e-12:
                    return f_q25, 0.0
                mx = float((w_vec * mu_v).sum().item()) / sw
                my = float((w_vec * fano_v).sum().item()) / sw
                dx = mu_v - mx
                vxx = float((w_vec * dx * dx).sum().item())
                if vxx <= 1e-12:
                    return max(1.0, my), 0.0
                beta = max(0.0, float((w_vec * dx * (fano_v - my)).sum().item()) / vxx)
                alpha = my - beta * mx
                if alpha < 1.0:
                    alpha = 1.0
                    m2 = float((w_vec * mu_v * mu_v).sum().item())
                    beta = max(0.0, float((w_vec * mu_v * (fano_v - 1.0)).sum().item()) / max(m2, 1e-12))
                return alpha, beta

            alpha_f, beta_f = _wls_nonneg(w_mu)
            delta_f = 0.05 * f_q25
            for _ in range(8):
                r_f = fano_v - (alpha_f + beta_f * mu_v)
                tau_w = torch.where(r_f >= 0.0, 0.25, 0.75)
                alpha_f, beta_f = _wls_nonneg(w_mu * tau_w / torch.sqrt(r_f * r_f + delta_f * delta_f))
            phi_raw = max(1.0, float(alpha_f))
            w_conf = (df_res / (df_res + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
            phi_est = math.exp(w_conf * math.log(phi_raw))
            if not nonint_s and g_gcd_s > 1:
                phi_est = max(phi_est, float(g_gcd_s))
            phi_s[s] = phi_est
    return phi_s


# Two-sigma transition scale between linear NB Pearson residuals and logarithmic compression.
_ASINH_SCALE: float = 2.0
# Factored Chebyshev-SVD low-rank table cache for zero-entry NB offsets over log-depth x log(p/theta).
_CHEB_CACHE: dict[tuple[str, float, str], tuple[torch.Tensor, torch.Tensor, float, float, float, float, int]] = {}
_CHEB_A_RANGE: tuple[float, float] = (-2.0, 18.0)   # L in [0.135, 6.57e7]
_CHEB_B_RANGE: tuple[float, float] = (-28.0, 4.0)   # p / theta in [6.9e-13, 54.6]
_CHEB_NODES: int = 56


def _get_cheb_offset_table(kind: str, alpha: float, device: torch.device):
    """Build or fetch float64 Chebyshev-SVD factors for 1-D functions of u = L_i * (p_g / theta).

    Factors out the symmetric geometric power u^p so relative error stays ~1e-6 across
    the entire 20-decade span:
      - kind == "y1": asinh(alpha * sqrt(u / (1 + u))) = u^0.25 * h1(log u)
      - kind == "y2": asinh(alpha * sqrt(u / (1 + u)))^2 = u^0.5 * h2(log u)
      - kind == "f2": u / (1 + u) = u^0.5 * h_f2(log u)
    """
    a_key = round(float(alpha), 8) if kind != "f2" else 0.0
    key = (kind, a_key, str(device))
    cached = _CHEB_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_CHEB_CACHE) >= 256:
        _CHEB_CACHE.clear()

    a_lo, a_hi = _CHEB_A_RANGE
    b_lo, b_hi = _CHEB_B_RANGE
    n_pts = _CHEB_NODES
    k = np.arange(n_pts, dtype=np.float64)
    xn = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * n_pts))
    a = 0.5 * (a_hi + a_lo) + 0.5 * (a_hi - a_lo) * xn
    b = 0.5 * (b_hi + b_lo) + 0.5 * (b_hi - b_lo) * xn
    t = a[:, None] + b[None, :]

    pos_t = t >= 0.0
    r_sig = np.empty_like(t)
    r_sig[pos_t] = 1.0 / np.sqrt(1.0 + np.exp(-t[pos_t]))
    r_sig[~pos_t] = np.exp(0.5 * t[~pos_t]) / np.sqrt(1.0 + np.exp(t[~pos_t]))

    if kind in ("y1", "y2"):
        # Subtract exact analytical NB null expectation E_{X~NB(mu, th)}[asinh((X - mu) / (s * sd))]
        # via the zero-entry offset so E_{H0}[y_unbiased(X, mu) | L_i] == 0 across all depths and dispersions:
        # exact discrete NB PMF sum for mu <= 400; exact matching-shape continuous Gamma quadrature (64-pt
        # Gauss-Legendre in probability quantile space) for mu > 400 (max error <= 2e-4 everywhere, no step).
        s_scale = _ASINH_SCALE
        th_val = max((alpha * s_scale) ** 2, 1.0)
        lmu_min = float(t.min()) + math.log(th_val)
        lmu_max = float(t.max()) + math.log(th_val)
        lmu_grid = np.linspace(lmu_min, lmu_max, 512)
        mu_grid = np.exp(lmu_grid)
        b_grid = np.zeros_like(mu_grid)
        lg_th = float(scsp.gammaln(th_val))
        gl_x, gl_w = np.polynomial.legendre.leggauss(64)
        gl_u = 0.5 * (gl_x + 1.0)
        gl_w = 0.5 * gl_w
        for ii, mu_v in enumerate(mu_grid):
            if mu_v <= 1e-12:
                continue
            sd_v = math.sqrt(mu_v + (mu_v * mu_v) / th_val)
            if mu_v <= 400.0:
                km = min(6000, int(math.ceil(mu_v + 12.0 * sd_v + 20)))
                kv = np.arange(km + 1, dtype=np.float64)
                lp = (
                    scsp.gammaln(kv + th_val) - lg_th - scsp.gammaln(kv + 1.0)
                    + th_val * math.log(th_val / (th_val + mu_v))
                    + kv * math.log(mu_v / (th_val + mu_v))
                )
                b_grid[ii] = float(np.dot(np.exp(lp), np.arcsinh((kv - mu_v) / (s_scale * sd_v))))
            else:
                # Exact continuous limit X ~ Gamma(k_eff, scale=mu/k_eff) matching exact NB mean & variance
                k_eff = mu_v / (1.0 + mu_v / th_val)
                x_q = scsp.gammaincinv(k_eff, gl_u) * (mu_v / k_eff)
                b_grid[ii] = float(np.dot(gl_w, np.arcsinh((x_q - mu_v) / (s_scale * sd_v))))
        b_mat = np.interp(t + math.log(th_val), lmu_grid, b_grid)
        val = np.arcsinh(alpha * r_sig) + b_mat
        if kind == "y1":
            K_mat = val * np.exp(-0.25 * t)
            tol = 1e-8
        else:
            K_mat = (val * val) * np.exp(-0.5 * t)
            tol = 1e-9
    else:
        abs_t = np.abs(t)
        K_mat = np.exp(-0.5 * abs_t) / (1.0 + np.exp(-abs_t))
        tol = 1e-9

    U, S, Vt = np.linalg.svd(K_mat, full_matrices=False)
    r = max(1, int(np.sum(S > tol * S[0])))
    T = np.cos(np.outer(np.arccos(xn), np.arange(n_pts, dtype=np.float64)))
    Tinv = (2.0 / n_pts) * T.T
    Tinv[0] *= 0.5
    Cu = torch.as_tensor(Tinv @ (U[:, :r] * np.sqrt(S[:r])), dtype=torch.float64, device=device)
    Cv = torch.as_tensor(Tinv @ (Vt[:r, :].T * np.sqrt(S[:r])), dtype=torch.float64, device=device)
    entry = (Cu, Cv, a_lo, a_hi, b_lo, b_hi, n_pts)
    _CHEB_CACHE[key] = entry
    return entry


def _eval_cheb_basis(x: torch.Tensor, n_pts: int) -> torch.Tensor:
    """Evaluate Chebyshev polynomials T_0(x)..T_{n_pts-1}(x) in float64 via recurrence."""
    xc = x.clamp(-1.0, 1.0)
    cols = [torch.ones_like(xc)]
    if n_pts > 1:
        cols.append(xc)
        for _ in range(2, n_pts):
            cols.append(2.0 * xc * cols[-1] - cols[-2])
    return torch.stack(cols, dim=1)


def _eval_zero_offset_factors(
    L_safe: torch.Tensor,
    b_g: torch.Tensor,
    scale_g: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float64 (U_L, V_b) such that -s * asinh(r0_ig / s) ≈ -(U_L @ V_b.T)."""
    Cu, Cv, a_lo, a_hi, b_lo, b_hi, n_pts = _get_cheb_offset_table("y1", alpha, L_safe.device)
    la = torch.log(L_safe.double().clamp(min=math.exp(a_lo), max=math.exp(a_hi)))
    act = (b_g > 0).double()
    lb = torch.log(b_g.double().clamp(min=math.exp(b_lo), max=math.exp(b_hi)))
    xa = 2.0 * (la - a_lo) / (a_hi - a_lo) - 1.0
    xb = 2.0 * (lb - b_lo) / (b_hi - b_lo) - 1.0
    N = la.numel()
    U_L = torch.empty((N, Cu.shape[1]), dtype=torch.float64, device=L_safe.device)
    for s0 in range(0, N, 65536):
        e0 = min(N, s0 + 65536)
        U_L[s0:e0] = (_eval_cheb_basis(xa[s0:e0], n_pts) @ Cu) * torch.exp(0.25 * la[s0:e0])[:, None]
    V_b = (_eval_cheb_basis(xb, n_pts) @ Cv) * (torch.exp(0.25 * lb) * float(scale_g) * act)[:, None]
    return U_L, V_b


def _eval_zero_offset_sq_sum(
    kind: str,
    L_safe: torch.Tensor,
    b_g: torch.Tensor,
    scale_g: float | torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Return float64 column sums of squared zero-entry offsets in O((N + G) * r), chunked over cells."""
    Cu, Cv, a_lo, a_hi, b_lo, b_hi, n_pts = _get_cheb_offset_table(kind, alpha, L_safe.device)
    la = torch.log(L_safe.double().clamp(min=math.exp(a_lo), max=math.exp(a_hi)))
    act = (b_g > 0).double()
    lb = torch.log(b_g.double().clamp(min=math.exp(b_lo), max=math.exp(b_hi)))
    xa = 2.0 * (la - a_lo) / (a_hi - a_lo) - 1.0
    xb = 2.0 * (lb - b_lo) / (b_hi - b_lo) - 1.0
    u_sum = torch.zeros(Cu.shape[1], dtype=torch.float64, device=L_safe.device)
    N = la.numel()
    for s0 in range(0, N, 65536):
        e0 = min(N, s0 + 65536)
        u_s = (_eval_cheb_basis(xa[s0:e0], n_pts) @ Cu) * torch.exp(0.5 * la[s0:e0])[:, None]
        u_sum += u_s.sum(dim=0)
    sc_t = scale_g.double() if isinstance(scale_g, torch.Tensor) else float(scale_g)
    V_b = (_eval_cheb_basis(xb, n_pts) @ Cv) * (torch.exp(0.5 * lb) * sc_t * act)[:, None]
    return (V_b @ u_sum).clamp(min=0.0)


def _asinh_pearson_delta(ve: torch.Tensor, mu: torch.Tensor, inv_th: float) -> torch.Tensor:
    """Nonzero increment y(x) - y(0) of the asinh-stabilized NB Pearson residual in O(nnz)."""
    inv_sig = torch.rsqrt((mu + (mu * mu) * inv_th).clamp(min=1e-18))
    inv_s = 1.0 / _ASINH_SCALE
    return _ASINH_SCALE * (torch.asinh(((ve - mu) * inv_sig) * inv_s) - torch.asinh((-mu * inv_sig) * inv_s))


def _gram_rows(n_genes, genes, rows, weights, basis):
    """Column sums of the weighted row basis, without repeated index columns."""
    from ._ambient import _added
    if genes.device.type == "cpu":
        # The quantizer is shared by this *whole* contraction, not each strip.
        # Monotonicity of absolute products lets us choose the largest basis
        # entry before expanding the row. Accumulation in integer units is
        # independent of strip order and identical to _added on the full tensor.
        from ._ambient import CHUNK, _unit
        width = basis.shape[1]
        result = torch.zeros((n_genes, width), dtype=torch.long, device=genes.device)
        if not len(rows) or not width:
            return result.double()
        largest = weights.abs() * basis.abs().amax(1).index_select(0, rows)
        unit = _unit(largest, len(rows))
        tile = max(1, CHUNK // width)
        for i in range(0, len(rows), tile):
            take = slice(i, i + tile)
            # Match _added: ordinary type promotion for products, then float64
            # before division (the unit need not be representable in float32).
            value = (weights[take, None] * basis.index_select(0, rows[take])).double()
            result.index_add_(0, genes[take], value.div_(unit).round_().long())
            del value
        return result.double().mul_(unit)
    if genes.device.type != "cuda":
        return _added((n_genes, basis.shape[1]), genes, weights[:, None] * basis[rows])
    order = torch.argsort(genes.int(), stable=True)
    ptr = torch.searchsorted(genes[order], torch.arange(n_genes + 1, dtype=genes.dtype, device=genes.device))
    return torch.nn.functional.embedding_bag(
        rows[order], basis, ptr, mode="sum", per_sample_weights=weights[order], include_last_offset=True,
    )


def _asinh_pearson_stats_streamed(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    theta_scalar: float,
    theta_g: torch.Tensor | None = None,
):
    """Streamed O(nnz) summary statistics for asinh-NB-Pearson residuals and conditional NB dispersion.

    Computes float64-accumulated column mean ``cm_y``, total variance ``v_y_tot``, within-batch
    variance ``v_y_win``, and occupied-batch Bessel-corrected conditional NB Pearson residual
    variance ``v_p_cond`` (evaluated against each batch's own gene share ``p_{bg}`` so cross-batch
    multiplicative shifts never inflate biological dispersion, while zero-count batches contribute
    zero degrees of freedom).
    """
    device = mat.device
    N, G = mat.n_obs, mat.n_vars
    L = torch.zeros(N, dtype=torch.float64, device=device)
    s_x = torch.zeros(G, dtype=torch.float64, device=device)
    nz_c = torch.zeros(G, dtype=torch.long, device=device)
    use_b = (batch_idx is not None) and (n_batches > 1)
    s_xb = torch.zeros((n_batches, G), dtype=torch.float64, device=device) if use_b else None

    for r0, r1, rl, cl, vl in _moments(mat.iter_blocks()):
        if rl.numel() == 0:
            continue
        r_g = rl.long() + r0
        cs = cl.long()
        ve = vl.double() / phi_cell[r_g].double()
        L.scatter_add_(0, r_g, ve)
        s_x.scatter_add_(0, cs, ve)
        nz_c.scatter_add_(0, cs, torch.ones_like(cs))
        if s_xb is not None:
            s_xb.view(-1).scatter_add_(0, batch_idx[r_g] * G + cs, ve)
        del ve, cs, r_g, rl, cl, vl

    L_safe64 = L.clamp(min=1.0)
    L_safe = L_safe64.float()
    L_ref = float(torch.median(L_safe).item())
    p_glob = (s_x / L_safe64.sum().clamp(min=1.0)).float()

    th_use = max(float(theta_scalar), 1.0)
    inv_th = 1.0 / th_use
    b_g = p_glob * inv_th
    alpha = math.sqrt(th_use) / _ASINH_SCALE

    from ._ambient import _added
    U_L, V_b = _eval_zero_offset_factors(L_safe, b_g, _ASINH_SCALE, alpha)
    sum_y = -(V_b @ U_L.sum(dim=0))
    sum_y2 = ((V_b @ (U_L.T @ U_L)) * V_b).sum(dim=1)
    du_acc = torch.zeros_like(V_b)

    sum_yb = None
    if use_b:
        Ub_sum = torch.zeros((n_batches, U_L.shape[1]), dtype=torch.float64, device=device)
        Ub_sum.index_add_(0, batch_idx, U_L)
        sum_yb = -(Ub_sum @ V_b.T)

    # Zero-entry sums of squared NB Pearson residuals for conditional dispersion v_p_cond (per-gene theta_g!)
    _th_src = getattr(theta_g, "_theta_for_v_p", theta_g) if theta_g is not None else None
    th_p_vec = _th_src.clamp(min=1.0, max=500.0).double() if _th_src is not None else torch.full((G,), th_use, dtype=torch.float64, device=device)
    inv_th_vec = (1.0 / th_p_vec).float()
    inv_th_vec64 = 1.0 / th_p_vec
    c_p = math.sqrt(float(max(N, 1)))
    p_bg = None
    cb_p = None
    if use_b and s_xb is not None:
        Lb_tot = torch.zeros(n_batches, dtype=torch.float64, device=device)
        Lb_tot.scatter_add_(0, batch_idx, L_safe64)
        p_bg = (s_xb / Lb_tot.clamp(min=1.0)[:, None]).float()
        Nb_f = torch.bincount(batch_idx, minlength=n_batches).float().clamp(min=1.0)
        cb_p = torch.sqrt(Nb_f)
        sum_p2 = torch.zeros(G, dtype=torch.float64, device=device)
        Cu2, Cv2, a_lo, a_hi, b_lo, b_hi, n_pts = _get_cheb_offset_table("f2", 0.0, device)
        la_all = torch.log(L_safe64.clamp(min=math.exp(a_lo), max=math.exp(a_hi)))
        xa_all = 2.0 * (la_all - a_lo) / (a_hi - a_lo) - 1.0
        ub_f2 = torch.zeros((n_batches, Cu2.shape[1]), dtype=torch.float64, device=device)
        for s0 in range(0, N, 65536):
            e0 = min(N, s0 + 65536)
            us = (_eval_cheb_basis(xa_all[s0:e0], n_pts) @ Cu2) * torch.exp(0.5 * la_all[s0:e0])[:, None]
            ub_f2.index_add_(0, batch_idx[s0:e0], us)
        for b in range(n_batches):
            bg_b = p_bg[b] * inv_th_vec
            act_b = (bg_b > 0).double()
            lb_b = torch.log(bg_b.double().clamp(min=math.exp(b_lo), max=math.exp(b_hi)))
            xb_b = 2.0 * (lb_b - b_lo) / (b_hi - b_lo) - 1.0
            vb_b = (_eval_cheb_basis(xb_b, n_pts) @ Cv2) * (torch.exp(0.5 * lb_b) * th_p_vec * act_b)[:, None]
            sum_p2 += (vb_b @ ub_f2[b]).clamp(min=0.0)
    else:
        sum_p2 = _eval_zero_offset_sq_sum("f2", L_safe, p_glob * inv_th_vec, th_p_vec, 0.0)

    # Cache dy_nz ONLY when the entire matrix fits in a single shard (zero extra pass on <= 60M nnz)
    single_shard = len(mat._blocks) == 1
    dy_nz_single: torch.Tensor | None = None
    inv_s = 1.0 / _ASINH_SCALE
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0:
            continue
        r_g = rl.long() + r0
        cs = cl.long()
        ve = vl / phi_cell[r_g]
        mu = L_safe[r_g] * p_glob[cs]
        # Keep the full vector length of the transcendental calls. Only
        # reuse temporaries, never a view of the input counts.
        inv_sig = (mu * mu).mul_(inv_th).add_(mu).clamp_(min=1e-18).rsqrt_()
        r_0 = (-mu).mul_(inv_sig)
        dy = ((ve - mu) * inv_sig).mul_(inv_s).asinh_().mul_(_ASINH_SCALE)
        dy.sub_((r_0 * inv_s).asinh_().mul_(_ASINH_SCALE))
        del mu
        if single_shard:
            dy_nz_single = dy
        del r_0, inv_sig
        dyd = dy.double()
        # Exact Gram column sums for A = D - U_L V_b^T:
        # diag(A^T A) = diag(D^T D) + diag(V_b (U_L^T U_L) V_b^T) - 2 diag((D^T U_L) V_b^T)
        if device.type == "cpu":
            cs_np = cs.numpy()
            dyd_np = dyd.numpy()
            sum_y += torch.from_numpy(np.bincount(cs_np, weights=dyd_np, minlength=G))
            sum_y2 += torch.from_numpy(np.bincount(cs_np, weights=dyd_np * dyd_np, minlength=G))
            D_sp = sp.coo_matrix((dyd_np, (rl.numpy(), cs_np)), shape=(r1 - r0, G))
            du_acc += torch.from_numpy(np.asarray(D_sp.T @ U_L[r0:r1].numpy(), dtype=np.float64))
            del D_sp
            if sum_yb is not None:
                bins = batch_idx[r_g].long().mul_(G).add_(cs)
                sum_yb += torch.from_numpy(np.bincount(bins.numpy(), weights=dyd_np, minlength=n_batches * G)).view(n_batches, G)
                del bins
            del cs_np, dyd_np
        else:
            sum_y += _added((G,), cs, dyd, dim=0)
            sum_y2 += _added((G,), cs, dyd * dyd, dim=0)
            _nnz_b = cs.numel()
            for _c0 in range(0, _nnz_b, 2_000_000):
                _c1 = min(_nnz_b, _c0 + 2_000_000)
                du_acc += _gram_rows(G, cs[_c0:_c1], r_g[_c0:_c1], dyd[_c0:_c1], U_L)
            if sum_yb is not None:
                sum_yb += _added((n_batches * G,), batch_idx[r_g] * G + cs, dyd, dim=0).view(n_batches, G)
        del dyd, dy

        # Smoothly sqrt(N_b)-bounded per-gene NB Pearson increment kills single-cell outlier variance spikes
        if p_bg is not None and cb_p is not None:
            bi = batch_idx[r_g]
            mu_b = L_safe[r_g] * p_bg[bi, cs]
            inv_sig = (mu_b * mu_b).mul_(inv_th_vec[cs]).add_(mu_b).clamp_(min=1e-18).rsqrt_()
            r_0 = mu_b.neg_().mul_(inv_sig)
            radius = cb_p[bi]
            del mu_b, bi
        else:
            mu_g = L_safe[r_g] * p_glob[cs]
            inv_sig = (mu_g * mu_g).mul_(inv_th_vec[cs]).add_(mu_g).clamp_(min=1e-18).rsqrt_()
            r_0 = mu_g.neg_().mul_(inv_sig)
            radius = c_p
            del mu_g
        dp = ((ve * inv_sig) / radius).tanh_().mul_(radius).double()
        del inv_sig, radius, ve, r_g, rl, cl, vl
        cross = r_0.double().mul_(2.0).mul_(dp)
        sum_p2.scatter_add_(0, cs, dp.square_().add_(cross))
        del dp, r_0, cross, cs

    sum_y2 = sum_y2 - 2.0 * (V_b * du_acc).sum(dim=1)
    del du_acc
    nf = float(max(N, 1))
    cm_y = (sum_y / nf).float()
    v_y_tot = ((sum_y2 - (sum_y * sum_y) / nf) / nf).clamp(min=1e-6).float()
    if sum_yb is not None:
        Nb = torch.bincount(batch_idx, minlength=n_batches).double().clamp(min=1.0)
        ss_between = ((sum_yb * sum_yb) / Nb[:, None]).sum(dim=0)
        v_y_win = ((sum_y2 - ss_between) / nf).clamp(min=0.0).float()
    else:
        v_y_win = v_y_tot

    tiny32 = torch.finfo(torch.float32).tiny
    if use_b and s_xb is not None:
        Nb_df = (torch.bincount(batch_idx, minlength=n_batches).double() - 1.0).clamp(min=0.0)
        df_occ = ((s_xb > 0).double() * Nb_df[:, None]).sum(dim=0).clamp(min=1.0)
        v_p_cond = (sum_p2 / df_occ).clamp(min=tiny32).float()
    else:
        df_occ = torch.full((G,), max(nf - 1.0, 1.0), dtype=torch.float64, device=device)
        v_p_cond = (sum_p2 / df_occ).clamp(min=tiny32).float()

    # Exact NB 4th-cumulant Satterthwaite effective degrees of freedom for v_p_cond:
    # For X_i ~ NB(mu_i, th) in effective molecule units (L_safe = sum(vl / phi_cell)),
    # Var((X_i - mu_i)^2 / V_i) = 2 + 1/V_i + 6/th where V_i = mu_i + mu_i^2/th,
    # giving Var_{H0}(v_{p,g}) = (1/df_occ^2) * sum_{i in occ} (2 + 1/V_{ig} + 6/th)
    # and exact Satterthwaite df nu_g^Satt = 2 / Var_{H0}(v_{p,g}).
    var_sum = torch.zeros(G, dtype=torch.float64, device=device)
    c_base_g = 2.0 + 6.0 * inv_th_vec64
    if n_batches > 1 and batch_idx is not None:
        for b_i in range(n_batches):
            mb = (batch_idx == b_i)
            n_bi = int(mb.sum().item())
            if n_bi < 2:
                continue
            Lb = L_safe[mb].double()
            pb = p_bg[b_i].double()
            occ_b = pb > 0.0
            if not occ_b.any():
                continue
            pb_o = pb[occ_b]
            ith_o = inv_th_vec64[occ_b]
            inv_v_acc = torch.zeros(pb_o.numel(), dtype=torch.float64, device=device)
            for j0 in range(0, n_bi, 1024):
                mu_b = Lb[j0 : j0 + 1024, None] * pb_o[None, :]
                inv_v_acc += (1.0 / (mu_b + mu_b * mu_b * ith_o[None, :]).clamp(min=1e-12)).sum(dim=0)
            var_sum[occ_b] += float(n_bi) * c_base_g[occ_b] + inv_v_acc
    else:
        Lb = L_safe.double()
        pb = p_glob.double()
        occ_b = pb > 0.0
        if occ_b.any():
            pb_o = pb[occ_b]
            ith_o = inv_th_vec64[occ_b]
            inv_v_acc = torch.zeros(pb_o.numel(), dtype=torch.float64, device=device)
            for j0 in range(0, N, 1024):
                mu_b = Lb[j0 : j0 + 1024, None] * pb_o[None, :]
                inv_v_acc += (1.0 / (mu_b + mu_b * mu_b * ith_o[None, :]).clamp(min=1e-12)).sum(dim=0)
            var_sum[occ_b] += float(N) * c_base_g[occ_b] + inv_v_acc
    df_satt = torch.where(
        var_sum > 0.0,
        (2.0 * df_occ.double() * df_occ.double()) / var_sum.clamp(min=1e-12),
        torch.ones_like(var_sum),
    ).clamp(min=1.0)
    df_occ = df_satt.float()
    return dy_nz_single, cm_y, v_y_tot, v_y_win, v_p_cond, L_safe, L_ref, p_glob, nz_c, U_L, V_b, df_occ


def _asinh_pearson_stats_coo(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    N: int,
    G: int,
    theta_scalar: float,
):
    """Fast single-shard asinh-NB-Pearson stats for exact null draws (<= 15k cells)."""
    device = val_eff.device
    L = torch.zeros(N, dtype=torch.float64, device=device)
    _chunked_scatter_add_1d(L, row, val_eff.double())
    s_x = torch.zeros(G, dtype=torch.float64, device=device)
    _chunked_scatter_add_1d(s_x, col, val_eff.double())
    L_safe64 = L.clamp(min=1.0)
    L_safe = L_safe64.float()
    p_glob = (s_x / L_safe64.sum().clamp(min=1.0)).float()

    th_use = max(float(theta_scalar), 1.0)
    inv_th = 1.0 / th_use
    b_g = p_glob * inv_th
    alpha = math.sqrt(th_use) / _ASINH_SCALE

    from ._ambient import _added
    U_L, V_b = _eval_zero_offset_factors(L_safe, b_g, _ASINH_SCALE, alpha)
    sum_y = -(V_b @ U_L.sum(dim=0))
    sum_y2 = ((V_b @ (U_L.T @ U_L)) * V_b).sum(dim=1)
    du_acc = torch.zeros_like(V_b)

    nnz = row.numel()
    dy_nz = torch.empty(nnz, dtype=torch.float32, device=device)
    inv_s = 1.0 / _ASINH_SCALE
    for s0 in range(0, nnz, 16_000_000):
        e0 = min(nnz, s0 + 16_000_000)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        ve = val_eff[s0:e0]
        mu = L_safe[rs] * p_glob[cs]
        inv_sig = torch.rsqrt((mu + (mu * mu) * inv_th).clamp(min=1e-18))
        y_0 = _ASINH_SCALE * torch.asinh((-mu * inv_sig) * inv_s)
        y_x = _ASINH_SCALE * torch.asinh(((ve - mu) * inv_sig) * inv_s)
        dy = y_x - y_0
        dy_nz[s0:e0] = dy
        dyd = dy.double()
        sum_y += _added((G,), cs, dyd, dim=0)
        sum_y2 += _added((G,), cs, dyd * dyd, dim=0)
        _nnz_c = cs.numel()
        for _c0 in range(0, _nnz_c, 2_000_000):
            _c1 = min(_nnz_c, _c0 + 2_000_000)
            du_acc += _gram_rows(G, cs[_c0:_c1], rs[_c0:_c1], dyd[_c0:_c1], U_L)

    sum_y2 = sum_y2 - 2.0 * (V_b * du_acc).sum(dim=1)
    nf = float(max(N, 1))
    cm_y = (sum_y / nf).float()
    v_y = ((sum_y2 - (sum_y * sum_y) / nf) / nf).clamp(min=1e-6).float()
    return dy_nz, cm_y, v_y, U_L, V_b


def _trigamma_inverse(y: float) -> float:
    """Exact Newton solver for polygamma(1, x) = y on x > 0 (Smyth 2004)."""
    if y <= 0.0:
        return float("inf")
    eps32 = float(np.finfo(np.float32).eps)
    # Exact asymptotic limits where psi_1(x) = 1/x^2 (x -> 0+) or 1/x + 1/(2x^2) (x -> +inf)
    if y * eps32 >= 1.0:
        return 1.0 / math.sqrt(y)
    if y <= eps32:
        return 1.0 / y + 0.5
    x = 0.5 + 1.0 / y
    tiny64 = float(np.finfo(np.float64).tiny)
    while True:
        tri = float(scsp.polygamma(1, x))
        tri2 = float(scsp.polygamma(2, x))
        dif = tri * (1.0 - tri / y) / tri2
        x_new = max(tiny64, x + dif)
        if abs(x_new - x) <= eps32 * max(1.0, x_new) or abs(tri - y) <= eps32 * y:
            return x_new
        x = x_new


def _log_erfcx_safe(u: np.ndarray) -> np.ndarray:
    """Overflow-safe log(erfcx(u)) for all real u using erfcx(u) = 2*exp(u^2) - erfcx(-u)."""
    out = np.empty_like(u, dtype=np.float64)
    # Below -sqrt(-log(eps64)) ~ -6.0, erfcx(-u) is negligible relative to 2*exp(u^2)
    cut = -math.sqrt(-math.log(float(np.finfo(np.float64).eps)))
    neg_big = u < cut
    out[neg_big] = math.log(2.0) + u[neg_big] * u[neg_big]
    m = ~neg_big
    out[m] = np.log(np.maximum(scsp.erfcx(u[m]), float(np.finfo(np.float64).tiny)))
    return out


def _inv_mills_erfcx(u: np.ndarray) -> np.ndarray:
    """Overflow-safe inverse Mills ratio sqrt(2/pi) / erfcx(u) for all real u."""
    out = np.zeros_like(u, dtype=np.float64)
    cut = -math.sqrt(-math.log(float(np.finfo(np.float64).eps)))
    m = u >= cut
    out[m] = math.sqrt(2.0 / math.pi) / np.maximum(scsp.erfcx(u[m]), float(np.finfo(np.float64).tiny))
    return out


def _wiener_gene_weights(
    v_y_win: torch.Tensor,
    v_y_tot: torch.Tensor,
    v_p_cond: torch.Tensor,
    nz_c: torch.Tensor,
    df_occ: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Empirical-Bayes gene weights via Smyth (2004) F-null + closed-form Normal-vs-EMG EM.

    Every term is derived with zero hand-set constants from exact NB 4th-cumulant
    Satterthwaite degrees of freedom ``nu_g = df_occ`` and the Law of Total Variance:
    1. Null variance model ``v_{p,g} | H_0 ~ v_0 * F(nu_g, d_0)``: Smyth (2004) lower-half
       robust moments on well-sampled genes (``nu_g >= median(nu_g)``) solve
       ``psi_1(d_0 / 2) = max(0, Var_left(e_g) - median(psi_1(nu_g / 2)))`` via exact
       trigamma inverse, giving fixed per-gene log-scale SD
       ``sig_g = sqrt(psi_1(nu_g / 2) + psi_1(d_0 / 2))`` (reducing identically to pure
       chi-squared when ``Var_left <= psi_1(nu/2)``).
    2. Significance ``p_sig`` and amplitude ``s_bio``: self-stopping closed-form ``erfcx``
       Normal-vs-EMG EM over ``(pi_1, tau_1)`` with ``v_0 >= 1`` null center, yielding exact
       posterior probability ``p_sig = P(H_1 | e_g)`` and exact posterior biological signal
       share ``s_bio = 1 - E[exp(-E_g) | e_g, H_1] = 1 - erfcx(u + sig_g/sqrt(2))/erfcx(u)``.
    3. Within-batch share ``f_win = V_win / V_tot`` (identically 1 for a single batch).
    Combined weight ``wiener = sqrt(p_sig * s_bio) * f_win`` and SVD scale
    ``w_g = wiener / sqrt(V_tot)``.
    """
    device = v_y_win.device
    G = v_y_win.shape[0]
    tiny64 = float(np.finfo(np.float64).tiny)
    eps32 = float(np.finfo(np.float32).eps)
    valid = (nz_c > 0) & (v_y_tot > tiny64) & (v_p_cond > tiny64)
    n_val = int(valid.sum().item())

    p_sig_f = torch.zeros(G, dtype=torch.float32, device=device)
    s_bio = torch.zeros(G, dtype=torch.float32, device=device)
    f_win = torch.zeros(G, dtype=torch.float32, device=device)
    wiener = torch.zeros(G, dtype=torch.float32, device=device)
    w_g = torch.zeros(G, dtype=torch.float32, device=device)

    if n_val > 0:
        v_mask = valid.detach().cpu().numpy()
        nu_v = df_occ.double().clamp(min=1.0).detach().cpu().numpy()[v_mask]
        vp_v = v_p_cond.double().clamp(min=tiny64).detach().cpu().numpy()[v_mask]
        half_nu = 0.5 * nu_v
        e_v = np.log(vp_v) - scsp.digamma(half_nu) + np.log(half_nu)
        psi1_nu = scsp.polygamma(1, half_nu)

        # Fixed Smyth (2004) lower-half robust moment estimate of prior df d_0 on well-sampled genes
        ws = nu_v >= float(np.median(nu_v))
        e_ws = e_v[ws]
        psi1_ws = psi1_nu[ws]
        c0 = float(np.median(e_ws))
        left = e_ws[e_ws <= c0]
        if left.size >= 2:
            inv_q75 = math.sqrt(2.0) * float(scsp.erfinv(0.5))
            sig_left = float(np.median(c0 - left)) / inv_q75
            var_left = sig_left * sig_left
        else:
            var_left = 0.0
        psi1_excess = max(0.0, var_left - float(np.median(psi1_ws)))
        if psi1_excess > eps32:
            d0 = 2.0 * _trigamma_inverse(psi1_excess)
            digamma_shift = float(scsp.digamma(0.5 * d0) - math.log(0.5 * d0))
            psi1_d0 = psi1_excess
        else:
            d0 = float("inf")
            digamma_shift = 0.0
            psi1_d0 = 0.0

        sig_g = np.sqrt(np.maximum(psi1_nu + psi1_d0, tiny64))
        inv_s2 = 1.0 / math.sqrt(2.0)
        sqrt_pi_2 = math.sqrt(0.5 * math.pi)
        w_prec = 1.0 / np.maximum(sig_g * sig_g, tiny64)
        lo_pi = 1.0 / (float(n_val) + 1.0)
        hi_pi = 1.0 - lo_pi
        pi1 = 0.5
        v0 = 1.0
        mu0 = math.log(v0) - digamma_shift
        tau1 = max(float(np.mean(np.maximum(e_v - mu0, 0.0))), float(np.median(sig_g)))
        min_tau = float(np.min(sig_g)) * eps32
        log_v0_cap = max(0.0, c0 + digamma_shift)
        log_clamp = -math.log(float(np.finfo(np.float64).eps))

        # Self-stopping closed-form erfcx Normal-vs-EMG EM (zero fixed step cap)
        ll_prev = -float("inf")
        while True:
            mu0 = math.log(v0) - digamma_shift
            x = e_v - mu0
            lam = 1.0 / max(tau1, eps32)
            u = (sig_g * lam - x / sig_g) * inv_s2
            log_bf = np.log(np.maximum(lam * sig_g * sqrt_pi_2, tiny64)) + _log_erfcx_safe(u)
            log_po = math.log(pi1 / (1.0 - pi1))
            z_post = np.clip(log_bf + log_po, -log_clamp, log_clamp)
            p_v = 1.0 / (1.0 + np.exp(-z_post))
            # Exact per-gene marginal log-likelihood (up to fixed -0.5*log(2*pi) - log(sig_g))
            ll_cur = float(np.mean(-0.5 * (x / sig_g) ** 2 + math.log(1.0 - pi1) + np.logaddexp(0.0, z_post)))

            e_E = np.maximum(sig_g * (_inv_mills_erfcx(u) - math.sqrt(2.0) * u), eps32)
            pi_new = float(np.clip(np.mean(p_v), lo_pi, hi_pi))
            p_sum = float(np.sum(p_v))
            tau_new = max(float(np.sum(p_v * e_E)) / max(p_sum, tiny64), min_tau)
            w_n = (1.0 - p_v) * w_prec
            wn_sum = float(np.sum(w_n))
            if wn_sum > tiny64:
                log_v0_new = min(log_v0_cap, max(0.0, float(np.sum(w_n * e_v)) / wn_sum + digamma_shift))
                v0_new = math.exp(log_v0_new)
            else:
                v0_new = 1.0
            param_conv = (
                abs(pi_new - pi1) <= eps32
                and abs(tau_new - tau1) <= eps32 * max(1.0, tau1)
                and abs(v0_new - v0) <= eps32 * max(1.0, v0)
            )
            ll_conv = math.isfinite(ll_prev) and abs(ll_cur - ll_prev) <= eps32 * max(1.0, abs(ll_cur))
            pi1, tau1, v0 = pi_new, tau_new, v0_new
            if param_conv or ll_conv:
                break
            ll_prev = ll_cur

        mu0 = math.log(v0) - digamma_shift
        x = e_v - mu0
        lam = 1.0 / max(tau1, eps32)
        u = (sig_g * lam - x / sig_g) * inv_s2
        log_bf = np.log(np.maximum(lam * sig_g * sqrt_pi_2, tiny64)) + _log_erfcx_safe(u)
        p_v = 1.0 / (1.0 + np.exp(-np.clip(log_bf + math.log(pi1 / (1.0 - pi1)), -log_clamp, log_clamp)))
        log_ratio_exp = _log_erfcx_safe(u + sig_g * inv_s2) - _log_erfcx_safe(u)
        s_v = np.clip(1.0 - np.exp(np.minimum(log_ratio_exp, 0.0)), 0.0, 1.0)

        p_full = np.zeros(G, dtype=np.float32)
        p_full[v_mask] = p_v.astype(np.float32)
        s_full = np.zeros(G, dtype=np.float32)
        s_full[v_mask] = s_v.astype(np.float32)
        p_sig_f = torch.as_tensor(p_full, dtype=torch.float32, device=device)
        s_bio = torch.as_tensor(s_full, dtype=torch.float32, device=device)
        f_win = (v_y_win.double() / v_y_tot.double().clamp(min=tiny64)).clamp(min=0.0, max=1.0).float() * valid.float()
        wiener = torch.sqrt((p_sig_f * s_bio).clamp(min=0.0)) * f_win
        w_g = (wiener.double() / torch.sqrt(v_y_tot.double().clamp(min=tiny64))).float() * valid.float()

    return w_g, wiener, p_sig_f, s_bio, f_win, max(1, int(round(float(wiener.sum().item()))))


def _safe_svd_f64(B_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float64 SVD of small (k x G) projected matrix with eigh and CPU float64 LinAlgError fallbacks."""
    B64 = B_mat.double()
    try:
        U_b, S_v, Vh = torch.linalg.svd(B64, full_matrices=False)
        return U_b.float(), S_v.float(), Vh.float()
    except torch.linalg.LinAlgError:
        try:
            G64 = B64 @ B64.T
            ev, U_b = torch.linalg.eigh(0.5 * (G64 + G64.T))
            idx = torch.argsort(ev, descending=True)
            S_v = torch.sqrt(ev[idx].clamp(min=0.0))
            U_b = U_b[:, idx]
            Vh = (U_b.T @ B64) / S_v.clamp(min=1e-12)[:, None]
            return U_b.float(), S_v.float(), Vh.float()
        except torch.linalg.LinAlgError:
            U_c, S_c, Vh_c = torch.linalg.svd(B64.cpu(), full_matrices=False)
            return (
                U_c.to(B_mat.device, dtype=torch.float32),
                S_c.to(B_mat.device, dtype=torch.float32),
                Vh_c.to(B_mat.device, dtype=torch.float32),
            )


def _safe_eigh_f64(T_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float64 symmetric eigendecomposition with CPU fallback on cuSOLVER LinAlgError."""
    T64 = 0.5 * (T_mat.double() + T_mat.double().T)
    try:
        return torch.linalg.eigh(T64)
    except torch.linalg.LinAlgError:
        ev_c, ec_c = torch.linalg.eigh(T64.cpu())
        return ev_c.to(T_mat.device, dtype=torch.float64), ec_c.to(T_mat.device, dtype=torch.float64)


def _converged_power_svd(mv, mvt, G: int, r_sub: int, device: torch.device, gen: torch.Generator, min_iter: int = 3, max_iter: int = 6, tol: float = 2e-3, col_priority: torch.Tensor | None = None):
    """Symmetric convergence-stopped subspace-iteration SVD (column-order & seed invariant when col_priority is supplied)."""
    r_sub = max(1, min(int(r_sub), int(G)))
    if col_priority is not None and int(col_priority.numel()) == G:
        top_g = torch.topk(col_priority.double(), k=r_sub, largest=True, sorted=True).indices
        Omega = torch.zeros((G, r_sub), dtype=torch.float32, device=device)
        Omega[top_g, torch.arange(r_sub, device=device)] = 1.0
    else:
        Omega = torch.randn((G, r_sub), dtype=torch.float32, device=device, generator=gen)
    Q, _ = torch.linalg.qr(mv(Omega), mode="reduced")
    k_chk = max(1, r_sub - 14) if r_sub > 16 else r_sub
    prev_s: torch.Tensor | None = None
    for it in range(max_iter):
        B_t = mvt(Q)
        Qz, R_z = torch.linalg.qr(B_t, mode="reduced")
        Q, _ = torch.linalg.qr(mv(Qz), mode="reduced")
        if it + 1 >= min_iter:
            cur_s = torch.linalg.svdvals(R_z)[:k_chk]
            if prev_s is not None and prev_s.shape == cur_s.shape:
                rel = float(((cur_s - prev_s).abs() / prev_s.clamp(min=1e-6)).max().item())
                if rel < tol:
                    break
            prev_s = cur_s
    B_mat = mvt(Q).T
    U_b, S_vals, Vh = _safe_svd_f64(B_mat)
    U_out = Q @ U_b
    V_out = Vh.T
    piv = torch.argmax(V_out.abs(), dim=0)
    sgn = torch.where(V_out[piv, torch.arange(V_out.shape[1], device=device)] >= 0.0, 1.0, -1.0)
    return U_out * sgn[None, :], S_vals, V_out * sgn[None, :]


def _fused_block_krylov_ata_svd(
    ata,
    G: int,
    k_target: int,
    device: torch.device,
    gen: torch.Generator,
    V_prev: torch.Tensor | None = None,
    AV_prev: torch.Tensor | None = None,
    k_prev_checked: int = 0,
    q_min: int = 4,
    q_max: int = 12,
    oversample: int = 10,
    tol: float = 2e-3,
    col_priority: torch.Tensor | None = None,
):
    """Self-stopping fused single-pass block-Krylov SVD (Musco & Musco 2015) with full Ritz recycling.

    Computes right singular vectors and singular values of A via float64 Rayleigh-Ritz on
    the CGS2-orthonormalized block-Krylov subspace of A^T A, checking convergence of the top
    k_target Ritz values against ``tol`` starting at step ``q_min`` (up to ``q_max``).
    """
    k_prev = 0 if V_prev is None else int(V_prev.shape[1])
    rem_dim = G - k_prev
    if rem_dim <= 0 and V_prev is not None and AV_prev is not None:
        T_mat = 0.5 * (V_prev.T @ AV_prev + AV_prev.T @ V_prev)
        ev, ec = _safe_eigh_f64(T_mat)
        idx = torch.argsort(ev, descending=True)
        V_o = V_prev @ ec[:, idx]; AV_o = AV_prev @ ec[:, idx]
        piv = torch.argmax(V_o.abs(), dim=0)
        sgn = torch.where(V_o[piv, torch.arange(V_o.shape[1], device=device)] >= 0.0, 1.0, -1.0)
        return torch.sqrt(ev[idx].clamp(min=0.0)), V_o * sgn[None, :], AV_o * sgn[None, :]

    k_add = max(1, k_target - k_prev_checked)
    b = min(k_add + oversample, rem_dim)
    if col_priority is not None and int(col_priority.numel()) == G:
        score_g = col_priority.double().clamp(min=0.0)
        if V_prev is not None and k_prev > 0:
            score_g = score_g * (1.0 - (V_prev * V_prev).sum(dim=1)).clamp(min=0.0)
        top_g = torch.topk(score_g, k=b, largest=True, sorted=True).indices
        Omega = torch.zeros((G, b), dtype=torch.float64, device=device)
        Omega[top_g, torch.arange(b, device=device)] = 1.0
        if V_prev is not None and k_prev > 0:
            Omega = Omega - V_prev @ (V_prev.T @ Omega)
    else:
        Omega = torch.randn((G, b), dtype=torch.float32, device=device, generator=gen).double()
        if V_prev is not None and k_prev > 0:
            Omega = Omega - V_prev @ (V_prev.T @ Omega)
            Omega = Omega - V_prev @ (V_prev.T @ Omega)
    V_cur, R0 = torch.linalg.qr(Omega, mode="reduced")
    keep0 = R0.diagonal().abs() > 1e-10 * R0.diagonal().abs().max().clamp(min=1e-12)
    V_cur = V_cur[:, keep0]
    if V_cur.shape[1] == 0 and V_prev is not None and AV_prev is not None:
        T_mat = 0.5 * (V_prev.T @ AV_prev + AV_prev.T @ V_prev)
        ev, ec = _safe_eigh_f64(T_mat)
        idx = torch.argsort(ev, descending=True)
        V_o = V_prev @ ec[:, idx]; AV_o = AV_prev @ ec[:, idx]
        piv = torch.argmax(V_o.abs(), dim=0)
        sgn = torch.where(V_o[piv, torch.arange(V_o.shape[1], device=device)] >= 0.0, 1.0, -1.0)
        return torch.sqrt(ev[idx].clamp(min=0.0)), V_o * sgn[None, :], AV_o * sgn[None, :]

    Vs: list[torch.Tensor] = []
    AVs: list[torch.Tensor] = []
    total_dim = k_prev
    prev_s: torch.Tensor | None = None
    for t in range(q_max):
        W = ata(V_cur.float()).double()
        Vs.append(V_cur)
        AVs.append(W)
        total_dim += int(V_cur.shape[1])

        if (t + 1) >= q_min or total_dim >= G or (t + 1) == q_max:
            Q_tmp = torch.cat([V_prev] + Vs, dim=1) if (V_prev is not None and k_prev > 0) else torch.cat(Vs, dim=1)
            AQ_tmp = torch.cat([AV_prev] + AVs, dim=1) if (AV_prev is not None and k_prev > 0) else torch.cat(AVs, dim=1)
            T_tmp = 0.5 * (Q_tmp.T @ AQ_tmp + AQ_tmp.T @ Q_tmp)
            ev_tmp, _ = _safe_eigh_f64(T_tmp)
            s_desc = torch.sqrt(torch.flip(ev_tmp, dims=[0]).clamp(min=0.0))
            k_chk = min(k_target, int(s_desc.numel()))
            cur_s = s_desc[:k_chk]
            if prev_s is not None and prev_s.shape == cur_s.shape and (t + 1) >= q_min:
                rel = float(((cur_s - prev_s).abs() / prev_s.clamp(min=1e-6)).max().item())
                if rel < tol:
                    break
            prev_s = cur_s
        if (t + 1) >= q_max or total_dim >= G:
            break

        Z = W.clone()
        if V_prev is not None and k_prev > 0:
            Z = Z - V_prev @ (V_prev.T @ Z)
            Z = Z - V_prev @ (V_prev.T @ Z)
        for V_j in Vs:
            Z = Z - V_j @ (V_j.T @ Z)
        for V_j in Vs:
            Z = Z - V_j @ (V_j.T @ Z)
        V_next, R_next = torch.linalg.qr(Z, mode="reduced")
        rmax = R_next.diagonal().abs().max().clamp(min=1e-12)
        keep = R_next.diagonal().abs() > 1e-10 * rmax
        if not bool(keep.any().item()):
            break
        V_cur = V_next[:, keep]
        if total_dim + int(V_cur.shape[1]) > G:
            V_cur = V_cur[:, : G - total_dim]
        if V_cur.shape[1] == 0:
            break

    if V_prev is not None and AV_prev is not None and k_prev > 0:
        Q_basis = torch.cat([V_prev] + Vs, dim=1)
        AQ_basis = torch.cat([AV_prev] + AVs, dim=1)
    else:
        Q_basis = torch.cat(Vs, dim=1)
        AQ_basis = torch.cat(AVs, dim=1)

    T_mat = 0.5 * (Q_basis.T @ AQ_basis + AQ_basis.T @ Q_basis)
    eigvals, eigvecs = _safe_eigh_f64(T_mat)
    idx = torch.argsort(eigvals, descending=True)
    S_all = torch.sqrt(eigvals[idx].clamp(min=0.0))
    V_all = Q_basis @ eigvecs[:, idx]
    AV_all = AQ_basis @ eigvecs[:, idx]
    piv = torch.argmax(V_all.abs(), dim=0)
    sgn = torch.where(V_all[piv, torch.arange(V_all.shape[1], device=device)] >= 0.0, 1.0, -1.0)
    return S_all, V_all * sgn[None, :], AV_all * sgn[None, :]

def _sample_exact_nb_null_edges(
    L_safe: torch.Tensor,
    p_glob: torch.Tensor,
    theta_g: torch.Tensor,
    wiener_data: torch.Tensor,
    theta_scalar: float,
    N: int,
    G: int,
    n_draws: int = 3,
    seed: int = 0,
):
    """Compute exact Gamma-Poisson NB parallel-analysis null edges (max over 3 draws)."""
    device = L_safe.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 77)
    n_null = min(N, 15_000)
    act_g = torch.nonzero(p_glob > 0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return None
    # Canonical column-permutation-invariant ordering by (p_glob, theta_g, wiener_data)
    act_g = act_g[torch.argsort(wiener_data[act_g], descending=True, stable=True)]
    act_g = act_g[torch.argsort(theta_g[act_g], descending=True, stable=True)]
    act_g = act_g[torch.argsort(p_glob[act_g], descending=True, stable=True)]
    G_n = int(act_g.numel())
    p_ord = p_glob[act_g]
    th_ord = theta_g[act_g].clamp(min=1.0, max=500.0)
    w_ord = wiener_data[act_g]
    L_sorted, _ = torch.sort(L_safe, descending=True)

    s0_norm_max = 0.0
    s1_norm_max = 0.0
    ch = max(1, min(G_n, int(6_000_000 // max(n_null, 1))))

    for _ in range(n_draws):
        if n_null < N:
            sub = torch.randperm(N, device=device, generator=gen)[:n_null]
            L_n = L_sorted[sub]
        else:
            L_n = L_sorted

        rl, cl, vl = [], [], []
        for s in range(0, G_n, ch):
            e = min(G_n, s + ch)
            mu_ch = L_n[:, None] * p_ord[s:e][None, :]
            th_ch = th_ord[s:e][None, :]
            gam = torch._standard_gamma(th_ch.expand_as(mu_ch), generator=gen) / th_ch
            cnt = torch.poisson((mu_ch * gam).clamp(min=0.0, max=1e6), generator=gen)
            nz = torch.nonzero(cnt > 0, as_tuple=False)
            if nz.numel() > 0:
                rl.append(nz[:, 0].to(torch.int32))
                cl.append((nz[:, 1] + s).to(torch.int32))
                vl.append(cnt[nz[:, 0], nz[:, 1]])
        if len(rl) == 0:
            continue
        rn = torch.cat(rl)
        cn = torch.cat(cl)
        vn = torch.cat(vl)
        dy_nz, cm_n, v_n, U_Ln, V_bn = _asinh_pearson_stats_coo(rn, cn, vn, n_null, G_n, theta_scalar)
        # Apply the data's OWN gene variance weights w_ord so every column of the null matrix
        # has the exact same noise variance w_ord_g^2 as the data matrix (eliminating bulk mismatch!)
        act_n = v_n > 1e-6
        wn_g = torch.where(act_n, w_ord / torch.sqrt(v_n.clamp(min=1e-6)), torch.zeros_like(w_ord))
        Dn_csr, Dn_csr_T = _build_int32_csr_pair(rn, cn, dy_nz * wn_g[cn.long()], n_null, G_n)
        V_bn_w = V_bn * wn_g.double()[:, None]
        V_bn_wf = V_bn_w.float()
        U_Lnf = U_Ln.float()
        cm_nw = cm_n * wn_g
        if (N > G_n) and G_n >= 4:
            cm_nw64 = cm_nw.double()

            def ata_n(V):
                H = _csr_mm(Dn_csr, V) - U_Lnf @ (V_bn_wf.T @ V) - (cm_nw @ V)[None, :]
                Hd = H.double()
                return (
                    _csr_mm(Dn_csr_T, H).double()
                    - V_bn_w @ (U_Ln.T @ Hd)
                    - cm_nw64[:, None] * Hd.sum(dim=0, keepdim=True)
                )

            Sn_rec, _, _ = _fused_block_krylov_ata_svd(
                ata_n, G_n, min(2, G_n), device, gen, q_min=4, q_max=12, oversample=10, tol=2e-3
            )
            Sn = Sn_rec.float()
        else:
            r_n = min(16, max(2, min(n_null, G_n) - 1))

            def mv_n(V):
                return _csr_mm(Dn_csr, V) - U_Lnf @ (V_bn_wf.T @ V) - (cm_nw @ V)[None, :]

            def mvt_n(U):
                return _csr_mm(Dn_csr_T, U) - V_bn_wf @ (U_Lnf.T @ U) - cm_nw[:, None] * U.sum(dim=0, keepdim=True)

            _, Sn, _ = _converged_power_svd(mv_n, mvt_n, G_n, r_n, device, gen, min_iter=3, max_iter=12, tol=2e-3)
        wiener_null = torch.where(act_n, w_ord, torch.zeros_like(w_ord))
        c_max_n = max(float(wiener_null.max().item()), 1e-6)
        e_null = max(float((wiener_null ** 2).sum().item()), 1e-12)
        denom_bulk = c_max_n * math.sqrt(float(n_null)) + math.sqrt(e_null)
        denom_r1 = c_max_n * math.sqrt(float(n_null))
        s0_norm_max = max(s0_norm_max, float(Sn[0].item()) / max(denom_r1, 1e-12))
        s1_val = float(Sn[1].item()) if Sn.numel() >= 2 else float(Sn[0].item())
        s1_norm_max = max(s1_norm_max, s1_val / denom_bulk)
        del Dn_csr, Dn_csr_T, rn, cn, vn, dy_nz, U_Ln, V_bn

    if s0_norm_max <= 0.0:
        return None
    return s0_norm_max, s1_norm_max


def _operator_fits(mat: RowBlockMatrix) -> bool:
    """Retain CSR and CSRᵀ by shard if both fit in one sort's workspace.

    Each pair uses two copies of a float64 value and an int32 index per
    nonzero plus both indptr vectors. We budget six int64 temporaries per
    nonzero of the largest configured shard (the streamed column sort).
    Unknown-size backed inputs and larger operators remain streamed.
    """
    n = mat.total_nnz
    d = mat.device
    if n < 0:
        return False
    need = 24 * n + 4 * (mat.n_obs + len(mat._blocks) * (mat.n_vars + 2))
    scratch = 48 * mat.max_block_nnz
    if need > scratch:
        return False
    if d.type == "cuda":
        free = torch.cuda.mem_get_info(d)[0] + torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d)
        return need + scratch <= free
    return True


def _operator_cache(mat: RowBlockMatrix, weighted):
    if mat.device.type != "cuda" or not _operator_fits(mat):
        return None
    pairs = []
    for start, stop, row, col, val in mat.iter_blocks():
        if row.numel() == 0:
            pairs.append((start, stop, None, None))
            continue
        data = weighted(row.long() + start, col.long(), val).double()
        fwd, rev = _build_int32_csr_pair(row, col, data, stop - start, mat.n_vars, assume_row_sorted=True)
        pairs.append((start, stop, fwd, rev))
    return pairs


def _cpu_residual_cache(mat: RowBlockMatrix, weighted, itemsize: int):
    """Store immutable residual marks in their original precision, by shard.

    The existing column-sort allowance bounds retained storage, not the
    number of observations. Every retained CSR has one marker and one
    int32 index per event, plus its int32 row starts. Make the stable
    transpose on demand if a second orientation would exceed the budget.
    Backed inputs with unknown size continue to stream.
    """
    n = mat.total_nnz
    if n < 0:
        return None
    scratch = 48 * mat.max_block_nnz
    shards = len(mat._blocks)
    one = n * (itemsize + 4) + 4 * (mat.n_obs + shards)
    if one > scratch:
        return None
    both = one + n * (itemsize + 4) + 4 * shards * (mat.n_vars + 1) <= scratch
    pairs = []
    for start, stop, row, col, val in mat.iter_blocks():
        fwd = rev = None
        if row.numel():
            if row.numel() >= (1 << 31):
                return None
            marks = weighted(row.long() + start, col.long(), val)
            size = stop - start
            ptr = torch.searchsorted(row.contiguous(), torch.arange(size + 1, device=row.device, dtype=row.dtype), out_int32=True)
            fwd = sp.csr_matrix((marks.numpy(), col.numpy(), ptr.numpy()), shape=(size, mat.n_vars), copy=False)
            if both:
                rev = fwd.tocsc().T
        pairs.append((start, stop, fwd, rev))
    return pairs


def _cached_mm(matrix, dense: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(matrix):
        return _csr_mm(matrix, dense)
    # Preserve the original float64 sparse product, including the exact order
    # of the stored rows. The packed binary32 marks expand without rounding.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        sparse = torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices),
            torch.from_numpy(matrix.data).double(), size=matrix.shape,
        )
    return _csr_mm(sparse, dense)


def anscombe_nb_svd(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    theta_g: torch.Tensor | None = None,
    K_fixed: int | None = None,
    compute_null: bool = True,
    seed: int = 0,
):
    """Row-block streamed asinh-NB-Pearson SVD with adaptive self-stopping rank (up to K_max=128)."""
    device = mat.device
    N, G = mat.n_obs, mat.n_vars
    if theta_g is None:
        th_med = 10.0
        theta_use = torch.full((G,), 10.0, dtype=torch.float32, device=device)
    else:
        th_med = float(torch.median(theta_g.clamp(min=1.0, max=500.0)).clamp(min=2.0, max=50.0).item())
        theta_use = theta_g

    dy_nz_single, cm_y, v_y_tot, v_y_win, v_p_cond, L_safe, L_ref, p_glob, nz_c, U_L, V_b, df_occ = (
        _asinh_pearson_stats_streamed(mat, phi_cell, batch_idx, n_batches, th_med, theta_g=theta_g)
    )
    w_g, wiener_data, gene_sig, gene_amp, gene_fwin, n_sel = _wiener_gene_weights(
        v_y_win, v_y_tot, v_p_cond, nz_c, df_occ
    )
    cm_w = cm_y * w_g
    cm_w64 = cm_w.double()
    V_b_w = V_b * w_g.double()[:, None]
    V_b_wf = V_b_w.float()
    U_Lf = U_L.float()
    inv_th = 1.0 / max(float(th_med), 1.0)

    K_max = min(128, max(2, min(N, G) - 2))
    tau_null = 0.0
    s0_edge = s1_edge = None
    if K_fixed is None and compute_null:
        edges = _sample_exact_nb_null_edges(L_safe, p_glob, theta_use, wiener_data, th_med, N, G, n_draws=3, seed=seed)
        if edges is not None:
            s0_norm, s1_norm = edges
            c_max_d = max(float(wiener_data.max().item()), 1e-6)
            e_data = max(float((wiener_data ** 2).sum().item()), 1e-12)
            scale_d = c_max_d * math.sqrt(float(N)) + math.sqrt(e_data)
            scale_r1 = c_max_d * math.sqrt(float(N))
            s0_edge = max(s0_norm * scale_r1, s1_norm * scale_d)
            s1_edge = s1_norm * scale_d
            tau_null = s1_edge

    # Build matvec operators: fast cached single-shard CSR pair when nnz <= max_block_nnz,
    # otherwise constant-VRAM row-block streamed forward CSR + per-shard cuSPARSE D_blk_T.
    single_shard = (len(mat._blocks) == 1) and (dy_nz_single is not None)
    D_csr = D_csr_T = None
    def _weighted(row, col, val):
        return _asinh_pearson_delta(val / phi_cell[row], L_safe[row] * p_glob[col], inv_th) * w_g[col]

    use_fused_krylov = (N > G) and (G >= 4)
    cached = None if (single_shard or use_fused_krylov) else _operator_cache(mat, _weighted)
    if not single_shard and use_fused_krylov and device.type == "cpu":
        cached = _cpu_residual_cache(mat, _weighted, max(w_g.element_size(), phi_cell.element_size()))
    if single_shard:
        r0, r1, rl, cl, _ = next(mat.iter_blocks())
        D_csr, D_csr_T = _build_int32_csr_pair(rl, cl, (dy_nz_single * w_g[cl.long()]).double(), N, G, assume_row_sorted=True)
        del dy_nz_single

        def mv(V: torch.Tensor) -> torch.Tensor:
            Vd = V.double()
            return (_csr_mm(D_csr, Vd) - U_L @ (V_b_w.T @ Vd) - (cm_w64 @ Vd)[None, :]).float()

        def mvt(U: torch.Tensor) -> torch.Tensor:
            Ud = U.double()
            return (_csr_mm(D_csr_T, Ud) - V_b_w @ (U_L.T @ Ud) - cm_w64[:, None] * Ud.sum(dim=0, keepdim=True)).float()
    elif cached is not None:
        def mv(V: torch.Tensor) -> torch.Tensor:
            Vd = V.double()
            out = torch.empty((N, V.shape[1]), dtype=torch.float32, device=device)
            v_low = V_b_w.T @ Vd
            shift = (cm_w64 @ Vd)[None, :]
            for r0, r1, fwd, _ in cached:
                blk = -(U_L[r0:r1] @ v_low) - shift
                if fwd is not None:
                    blk = _cached_mm(fwd, Vd) + blk
                out[r0:r1] = blk.float()
            return out

        def mvt(U: torch.Tensor) -> torch.Tensor:
            Ud = U.double()
            out = -(V_b_w @ (U_L.T @ Ud)) - cm_w64[:, None] * Ud.sum(dim=0, keepdim=True)
            for r0, r1, _, rev in cached:
                if rev is not None:
                    out += _csr_mm(rev, Ud[r0:r1])
            return out.float()
    else:
        def mv(V: torch.Tensor) -> torch.Tensor:
            Vd = V.double()
            out = torch.empty((N, V.shape[1]), dtype=torch.float32, device=device)
            v_low = V_b_w.T @ Vd
            shift = (cm_w64 @ Vd)[None, :]
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                blk = -(U_L[r0:r1] @ v_low) - shift
                if rl.numel() > 0:
                    r_g = rl.long() + r0
                    cs = cl.long()
                    ve = vl / phi_cell[r_g]
                    vals_w = (_asinh_pearson_delta(ve, L_safe[r_g] * p_glob[cs], inv_th) * w_g[cs]).double()
                    D_blk = _build_int32_csr_forward(rl, cl, vals_w, n_b, G)
                    blk = _csr_mm(D_blk, Vd) + blk
                    del D_blk, vals_w
                out[r0:r1] = blk.float()
            return out

        def mvt(U: torch.Tensor) -> torch.Tensor:
            Ud = U.double()
            out = -(V_b_w @ (U_L.T @ Ud)) - cm_w64[:, None] * Ud.sum(dim=0, keepdim=True)
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                if rl.numel() == 0:
                    continue
                r_g = rl.long() + r0
                cs = cl.long()
                ve = vl / phi_cell[r_g]
                vals_w = (_asinh_pearson_delta(ve, L_safe[r_g] * p_glob[cs], inv_th) * w_g[cs]).double()
                col_ord = torch.argsort(cl, stable=True)
                col_s = cl[col_ord]
                row_bc = rl[col_ord]
                val_bc = vals_w[col_ord]
                ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
                ccol[1:] = torch.cumsum(torch.bincount(col_s.long(), minlength=G), dim=0).to(torch.int32)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    D_blk_T = torch.sparse_csr_tensor(ccol, row_bc, val_bc, size=(G, n_b), device=device)
                out += _csr_mm(D_blk_T, Ud[r0:r1])
                del D_blk_T, col_ord, col_s, row_bc, val_bc, vals_w
            return out.float()

    if K_fixed is not None:
        k_schedule = [min(K_fixed, K_max)]
    else:
        k_schedule = [k for k in (50, 128) if k < K_max] + [K_max]
        seen = set()
        k_schedule = [k for k in k_schedule if not (k in seen or seen.add(k))]

    U_full = S_vals = V_full = None
    K_raw = k_schedule[0]
    if use_fused_krylov:
        def ata(V: torch.Tensor) -> torch.Tensor:
            if single_shard and D_csr is not None and D_csr_T is not None:
                Vd = V.double()
                Hd = _csr_mm(D_csr, Vd) - U_L @ (V_b_w.T @ Vd) - (cm_w64 @ Vd)[None, :]
                return (
                    _csr_mm(D_csr_T, Hd)
                    - V_b_w @ (U_L.T @ Hd)
                    - cm_w64[:, None] * Hd.sum(dim=0, keepdim=True)
                )
            Vd = V.double()
            v_low64 = V_b_w.T @ Vd
            Y = torch.zeros((G, V.shape[1]), dtype=torch.float64, device=device)
            u_h = torch.zeros((U_L.shape[1], V.shape[1]), dtype=torch.float64, device=device)
            shift64 = (cm_w64 @ Vd)[None, :]
            h_sum = torch.zeros((1, V.shape[1]), dtype=torch.float64, device=device)
            if cached is not None:
                for r0, r1, fwd, rev in cached:
                    Hd_b = -(U_L[r0:r1] @ v_low64) - shift64
                    if fwd is not None:
                        Hd_b = _cached_mm(fwd, Vd) + Hd_b
                        Y += _cached_mm(rev if rev is not None else fwd.tocsc().T, Hd_b)
                    u_h += U_L[r0:r1].T @ Hd_b
                    h_sum += Hd_b.sum(dim=0, keepdim=True)
                    del Hd_b
                return Y - V_b_w @ u_h - cm_w64[:, None] * h_sum
            for r0, r1, rl, cl, vl in mat.iter_blocks():
                n_b = r1 - r0
                Hd_b = -(U_L[r0:r1] @ v_low64) - shift64
                if rl.numel() > 0:
                    r_g = rl.long() + r0
                    cs = cl.long()
                    ve = vl / phi_cell[r_g]
                    vals_w = (_asinh_pearson_delta(ve, L_safe[r_g] * p_glob[cs], inv_th) * w_g[cs]).double()
                    D_blk, D_blk_T = _build_int32_csr_pair(rl, cl, vals_w, n_b, G, assume_row_sorted=True)
                    Hd_b = _csr_mm(D_blk, Vd) + Hd_b
                    Y += _csr_mm(D_blk_T, Hd_b)
                    del D_blk, D_blk_T, vals_w
                u_h += U_L[r0:r1].T @ Hd_b
                h_sum += Hd_b.sum(dim=0, keepdim=True)
                del Hd_b
            return Y - V_b_w @ u_h - cm_w64[:, None] * h_sum

        V_rec = AV_rec = None
        k_prev_chk = 0
        for step_i, k_try in enumerate(k_schedule):
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31 + 101 * step_i)
            q_min_s = 3 if K_fixed is not None else (4 if step_i == 0 else 2)
            S_rec, V_rec, AV_rec = _fused_block_krylov_ata_svd(
                ata, G, k_try, device, gen,
                V_prev=V_rec, AV_prev=AV_rec, k_prev_checked=k_prev_chk,
                q_min=q_min_s, q_max=12, oversample=10, tol=2e-3,
                col_priority=wiener_data.double() + 1e-6 * p_glob.double(),
            )
            S_vals = S_rec.float()
            V_full = V_rec.float()
            if K_fixed is not None or s1_edge is None:
                K_raw = min(k_try, S_vals.numel())
                break
            m_cmp = min(k_try, S_vals.numel())
            tau_vec = torch.full((m_cmp,), s1_edge, dtype=S_vals.dtype, device=device)
            tau_vec[0] = s0_edge
            # tau_vec[0] = s0_edge > s1_edge = tau_vec[1:] is non-flat; count all passing components so weak multi-cluster structure is preserved.
            K_raw = int((S_vals[:m_cmp] > 1.08 * tau_vec).sum().item())
            if K_raw < m_cmp or k_try >= K_max:
                break
            k_prev_chk = m_cmp
            keep_r = min(int(V_rec.shape[1]), 512)
            V_rec = V_rec[:, :keep_r]
            AV_rec = AV_rec[:, :keep_r]
    else:
        for k_try in k_schedule:
            r_sub = min(k_try + 14, max(2, min(N, G) - 1))
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31)
            U_full, S_vals, V_full = _converged_power_svd(mv, mvt, G, r_sub, device, gen, min_iter=3, max_iter=6, tol=2e-3, col_priority=wiener_data.double() + 1e-6 * p_glob.double())
            if K_fixed is not None or s1_edge is None:
                K_raw = min(k_try, S_vals.numel())
                break
            m_cmp = min(k_try, S_vals.numel())
            tau_vec = torch.full((m_cmp,), s1_edge, dtype=S_vals.dtype, device=device)
            tau_vec[0] = s0_edge
            # tau_vec[0] = s0_edge > s1_edge = tau_vec[1:] is non-flat; count all passing components so weak multi-cluster structure is preserved.
            K_raw = int((S_vals[:m_cmp] > 1.08 * tau_vec).sum().item())
            if K_raw < m_cmp or k_try >= K_max:
                break

    assert S_vals is not None and V_full is not None
    if K_fixed is not None:
        K_star = min(K_fixed, S_vals.numel())
    elif s1_edge is not None:
        K_star = min(K_max, K_raw)
    else:
        K_star = min(K_max, S_vals.numel())

    K_star = min(K_star, S_vals.numel())
    S_k = S_vals[:K_star]
    V_k = V_full[:, :K_star]
    if K_star == 0:
        U_k = torch.empty((N, 0), dtype=torch.float32, device=device)
        Z = torch.empty((N, 0), dtype=torch.float32, device=device)
    elif U_full is None:
        Z = mv(V_k)
        U_k = Z / S_k.clamp(min=1e-12)[None, :]
    else:
        U_k = U_full[:, :K_star]
        Z = U_k * S_k[None, :]
    if D_csr is not None:
        del D_csr, D_csr_T
    if cached is not None:
        cached.clear()
        del cached
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "Z": Z,
        "U": U_k,
        "S": S_k,
        "V": V_k,
        "cm_w": cm_w,
        "w_g": w_g,
        "gene_weight": wiener_data,
        "gene_significance": gene_sig,
        "gene_amplitude": gene_amp,
        "gene_within_batch_share": gene_fwin,
        "p_glob": p_glob,
        "th_med": th_med,
        "L_ref": L_ref,
        "L": L_safe,
        "K_star": K_star,
        "K_raw": K_raw,
        "tau_null": tau_null,
        "n_selected_genes": n_sel,
    }




def depth_norm_rate_svd(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    L_safe: torch.Tensor,
    L_ref: float,
    wiener_data: torch.Tensor,
    K_use: int,
    device: torch.device,
    seed: int = 0,
) -> dict:
    """Compute depth-invariant rate embedding Z_rate on globally centered log1p(X_eff * L_ref / L_eff).

    Decouples downstream composition geometry (X_meniscus, transform(), integration, denoise())
    from the homoskedastic asinh-NB-Pearson detection space used for exact K_raw null calibration,
    Smyth (2004) gene weights, doublet scoring, and rare-lineage ambient micro-clustering.
    """
    N, G = mat.n_obs, mat.n_vars
    if K_use <= 0:
        return {
            "Z": torch.empty((N, 0), dtype=torch.float32, device=device),
            "U": torch.empty((N, 0), dtype=torch.float32, device=device),
            "S": torch.empty((0,), dtype=torch.float32, device=device),
            "V": torch.empty((G, 0), dtype=torch.float32, device=device),
            "cm_w": torch.zeros(G, dtype=torch.float32, device=device),
            "w_g": torch.zeros(G, dtype=torch.float32, device=device),
            "emb_mode": "rate_log1p",
        }

    sc_i = (float(L_ref) / L_safe.clamp(min=1.0)).float()
    sum_y = torch.zeros(G, dtype=torch.float64, device=device)
    sum_y2 = torch.zeros(G, dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_blocks():
        if rl.numel() == 0:
            continue
        rg = rl.long() + r0
        cs = cl.long()
        ve = vl / phi_cell[rg]
        ts = torch.log1p((ve * sc_i[rg]).clamp(min=0.0)).double()
        sum_y.scatter_add_(0, cs, ts)
        sum_y2.scatter_add_(0, cs, ts * ts)

    inv_N = 1.0 / float(max(N, 1))
    cm_e = sum_y * inv_N
    v_tot_e = (sum_y2 * inv_N - cm_e * cm_e).clamp(min=1e-6)
    w_e = (wiener_data.double() / torch.sqrt(v_tot_e)).float()
    cm_ew64 = cm_e * w_e.double()

    # Cache lexicographically sorted float64 CSR/CSR^T when single-block (<=128k cells),
    # and stream block-by-block when multi-block so 1M+ corpora stay strictly bounded in VRAM.
    def _build_blk_csr(rl_b: torch.Tensor, cl_b: torch.Tensor, vl_b: torch.Tensor, r0_b: int, nb_b: int, need_t: bool):
        nnz_b = int(rl_b.numel())
        assert nnz_b < (1 << 31), "Row-block nnz exceeds int32 CSR index capacity"
        rl_l = rl_b.long()
        cs_l = cl_b.long()
        key_r = rl_l * G + cs_l
        if nnz_b > 1 and bool((key_r[1:] <= key_r[:-1]).any().item()):
            ord_r = torch.argsort(key_r)
            rl_l = rl_l[ord_r]
            cs_l = cs_l[ord_r]
            vl_use = vl_b[ord_r]
        else:
            vl_use = vl_b
        rg = rl_l + r0_b
        ve = vl_use / phi_cell[rg]
        vals_w = (torch.log1p((ve * sc_i[rg]).clamp(min=0.0)) * w_e[cs_l]).double()
        if not need_t:
            crow = torch.zeros(nb_b + 1, dtype=torch.int32, device=device)
            crow[1:] = torch.cumsum(torch.bincount(rl_l, minlength=nb_b).to(torch.int32), dim=0, dtype=torch.int32)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                return torch.sparse_csr_tensor(crow, cs_l.to(torch.int32), vals_w, size=(nb_b, G), device=device)
        col_ord = torch.argsort(cs_l * nb_b + rl_l)
        col_s = cs_l[col_ord]
        row_s = rl_l[col_ord].to(torch.int32)
        val_s = vals_w[col_ord]
        ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
        ccol[1:] = torch.cumsum(torch.bincount(col_s, minlength=G).to(torch.int32), dim=0, dtype=torch.int32)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            return torch.sparse_csr_tensor(ccol, row_s, val_s, size=(G, nb_b), device=device)

    def _weighted(row, col, val):
        return torch.log1p((val / phi_cell[row] * sc_i[row]).clamp(min=0.0)) * w_e[col]

    cached = None if len(mat._blocks) == 1 else _operator_cache(mat, _weighted)
    cached_single = None
    if len(mat._blocks) == 1:
        r0, r1, rl, cl, vl = next(mat.iter_blocks())
        if rl.numel() > 0:
            cached_single = (
                _build_blk_csr(rl, cl, vl, r0, r1 - r0, need_t=False),
                _build_blk_csr(rl, cl, vl, r0, r1 - r0, need_t=True),
            )

    def mv(V_in: torch.Tensor) -> torch.Tensor:
        Vd = V_in.double()
        shift_g = (cm_ew64 @ Vd)[None, :]
        if cached_single is not None:
            return (_csr_mm(cached_single[0], Vd) - shift_g).float()
        out_m = torch.empty((N, Vd.shape[1]), dtype=torch.float64, device=device)
        if cached is not None:
            for r0, r1, fwd, _ in cached:
                out_m[r0:r1] = -shift_g if fwd is None else _csr_mm(fwd, Vd) - shift_g
            return out_m.float()
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            if rl.numel() == 0:
                out_m[r0:r1] = -shift_g
            else:
                D_b = _build_blk_csr(rl, cl, vl, r0, r1 - r0, need_t=False)
                out_m[r0:r1] = _csr_mm(D_b, Vd) - shift_g
                del D_b
        return out_m.float()

    def mvt(U_in: torch.Tensor) -> torch.Tensor:
        Ud = U_in.double()
        out_t = -(cm_ew64[:, None] * Ud.sum(dim=0, keepdim=True))
        if cached_single is not None:
            return (out_t + _csr_mm(cached_single[1], Ud)).float()
        if cached is not None:
            for r0, r1, _, rev in cached:
                if rev is not None:
                    out_t = out_t + _csr_mm(rev, Ud[r0:r1])
            return out_t.float()
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            if rl.numel() == 0:
                continue
            D_bT = _build_blk_csr(rl, cl, vl, r0, r1 - r0, need_t=True)
            out_t = out_t + _csr_mm(D_bT, Ud[r0:r1])
            del D_bT
        return out_t.float()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 17)
    r_sub = min(K_use + 12, min(N, G) - 1) if min(N, G) > 2 else 1
    _, S_e, V_e = _converged_power_svd(
        mv, mvt, G, r_sub, device, gen, min_iter=3, max_iter=6, tol=2e-3, col_priority=wiener_data.double() + 1e-6
    )
    K_out = min(K_use, int(S_e.shape[0]))
    V_k = V_e[:, :K_out].float()
    # Exact frozen-basis projection Z_rate = mv(V_k) ensures zero online transform() drift
    Z_k = mv(V_k)
    S_k = torch.linalg.norm(Z_k.double(), dim=0).clamp(min=1e-12).float()
    U_k = Z_k / S_k[None, :]
    del cached_single
    if cached is not None:
        cached.clear()
        del cached
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "Z": Z_k,
        "U": U_k,
        "S": S_k,
        "V": V_k,
        "cm_w": cm_ew64.float(),
        "w_g": w_e,
        "emb_mode": "rate_log1p",
    }


def _det_coo_matmul_f64(rl: torch.Tensor, cl: torch.Tensor, vals64: torch.Tensor, n_rows: int, Vd: torch.Tensor) -> torch.Tensor:
    """Bit-for-bit deterministic COO-by-dense float64 projection using exact integer _added."""
    from ._ambient import _added
    K = int(Vd.shape[1])
    out = torch.zeros((n_rows, K), dtype=torch.float64, device=Vd.device)
    nnz = int(rl.numel())
    if nnz == 0 or K == 0:
        return out
    chunk = max(65536, min(524288, 16_000_000 // max(K, 1)))
    for a in range(0, nnz, chunk):
        b = min(nnz, a + chunk)
        prod = vals64[a:b, None] * Vd[cl[a:b]]
        out += _added((n_rows, K), rl[a:b].long(), prod, dim=0)
    return out


def project_anscombe_nb_frozen(
    mat_or_row,
    col_or_spec,
    val_eff_q: torch.Tensor | None = None,
    N_q: int | None = None,
    spec_state: dict | None = None,
    phi_cell: torch.Tensor | None = None,
):
    """Exact O(nnz * K*) frozen linear projection onto the asinh-NB-Pearson basis.

    Uses a RowBlockMatrix (streamed, constant VRAM) per capture sample.
    Requires ``p_glob`` inside ``spec_state`` (persist alongside ``cm_w``/``w_g`` in save/load).
    """
    _st_chk = col_or_spec if isinstance(mat_or_row, RowBlockMatrix) else spec_state
    if _st_chk is not None and _st_chk.get("emb_mode") == "rate_log1p":
        st = _st_chk
        V = st["V"]
        K = int(V.shape[1])
        cm_w = st["cm_w"]
        w_g = st["w_g"]
        L_ref = float(st["L_ref"])
        if isinstance(mat_or_row, RowBlockMatrix):
            mat_q = mat_or_row
            device = mat_q.device
            N_use = mat_q.n_obs
            L_q = torch.zeros(N_use, dtype=torch.float64, device=device)
            for r0, r1, rl, cl, vl in mat_q.iter_blocks():
                if rl.numel() > 0:
                    rg = rl.long() + r0
                    ve = vl.double() / phi_cell[rg].double() if phi_cell is not None else vl.double()
                    L_q.scatter_add_(0, rg, ve)
            L_qs = L_q.clamp(min=1.0).float()
            if K == 0:
                return torch.empty((N_use, 0), dtype=torch.float32, device=device), L_qs
            sc_q = (L_ref / L_qs).float()
            Vd = V.double()
            G_v = int(V.shape[0])
            Z_q64 = torch.zeros((N_use, K), dtype=torch.float64, device=device)
            for r0, r1, rl, cl, vl in mat_q.iter_blocks():
                nnz_b = int(rl.numel())
                if nnz_b == 0:
                    continue
                assert nnz_b < (1 << 31), "Query block nnz exceeds int32 CSR index capacity"
                nb = r1 - r0
                rl_l = rl.long()
                cs_l = cl.long()
                key_r = rl_l * G_v + cs_l
                if nnz_b > 1 and bool((key_r[1:] <= key_r[:-1]).any().item()):
                    ord_r = torch.argsort(key_r)
                    rl_l = rl_l[ord_r]
                    cs_l = cs_l[ord_r]
                    vl_use = vl[ord_r]
                else:
                    vl_use = vl
                rg = rl_l + r0
                ve = vl_use / phi_cell[rg] if phi_cell is not None else vl_use
                ts64 = (torch.log1p((ve * sc_q[rg]).clamp(min=0.0)) * w_g[cs_l]).double()
                crow = torch.zeros(nb + 1, dtype=torch.int32, device=device)
                crow[1:] = torch.cumsum(torch.bincount(rl_l, minlength=nb).to(torch.int32), dim=0, dtype=torch.int32)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    S_b = torch.sparse_csr_tensor(crow, cs_l.to(torch.int32), ts64, size=(nb, G_v), device=device)
                Z_q64[r0:r1] = _csr_mm(S_b, Vd)
            Z_q = Z_q64.float()
        else:
            row_q, col_q = mat_or_row, col_or_spec
            assert val_eff_q is not None and N_q is not None and spec_state is not None
            device = val_eff_q.device
            N_use = int(N_q)
            L_q = torch.zeros(N_use, dtype=torch.float64, device=device)
            if row_q.numel() > 0:
                L_q.scatter_add_(0, row_q.long(), val_eff_q.double())
            L_qs = L_q.clamp(min=1.0).float()
            if K == 0:
                return torch.empty((N_use, 0), dtype=torch.float32, device=device), L_qs
            sc_q = (L_ref / L_qs).float()
            Vd = V.double()
            G_v = int(V.shape[0])
            nnz_q = int(row_q.numel())
            assert nnz_q < (1 << 31), "Query COO nnz exceeds int32 CSR index capacity"
            if nnz_q == 0:
                Z_q = torch.zeros((N_use, K), dtype=torch.float32, device=device)
            else:
                rl = row_q.long()
                cl = col_q.long()
                key = rl * G_v + cl
                if nnz_q > 1 and bool((key[1:] <= key[:-1]).any().item()):
                    ord_k = torch.argsort(key)
                    rl = rl[ord_k]
                    cl = cl[ord_k]
                    vq = val_eff_q[ord_k]
                else:
                    vq = val_eff_q
                ts64 = (torch.log1p((vq * sc_q[rl]).clamp(min=0.0)) * w_g[cl]).double()
                Z_q = _det_coo_matmul_f64(rl, cl, ts64, N_use, Vd).float()
        Z_q = Z_q - (cm_w.double() @ V.double()).float()[None, :]
        return Z_q, L_qs

    if isinstance(mat_or_row, RowBlockMatrix):
        mat_q: RowBlockMatrix = mat_or_row
        st = col_or_spec
        device = mat_q.device
        V = st["V"]
        K = V.shape[1]
        cm_w = st["cm_w"]
        w_g = st["w_g"]
        p_glob = st.get("p_glob")
        if p_glob is None:
            raise KeyError("spec_state is missing 'p_glob'; persist 'p_glob' in Meniscus.save()/load().")
        th_med = max(float(st["th_med"]), 1.0)
        inv_th = 1.0 / th_med
        N_use = mat_q.n_obs

        L_q = torch.zeros(N_use, dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in mat_q.iter_blocks():
            if rl.numel() > 0:
                rg = rl.long() + r0
                ve = vl.double() / phi_cell[rg].double() if phi_cell is not None else vl.double()
                L_q.scatter_add_(0, rg, ve)
        L_qs = L_q.clamp(min=1.0).float()
        if K == 0:
            return torch.empty((N_use, 0), dtype=torch.float32, device=device), L_qs

        Z_q64 = torch.zeros((N_use, K), dtype=torch.float64, device=device)
        Vd = V.double()
        G_v = int(V.shape[0])
        for r0, r1, rl, cl, vl in mat_q.iter_blocks():
            if rl.numel() == 0:
                continue
            nb = r1 - r0
            rg = rl.long() + r0
            cs = cl.long()
            ve = vl / phi_cell[rg] if phi_cell is not None else vl
            ts64 = (_asinh_pearson_delta(ve, L_qs[rg] * p_glob[cs], inv_th) * w_g[cs]).double()
            crow = torch.zeros(nb + 1, dtype=torch.int32, device=device)
            crow[1:] = torch.cumsum(torch.bincount(rl.long(), minlength=nb).to(torch.int32), dim=0, dtype=torch.int32)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                S_b = torch.sparse_csr_tensor(crow, cl.to(torch.int32), ts64, size=(nb, G_v), device=device)
            Z_q64[r0:r1] = _csr_mm(S_b, Vd)
        Z_q = Z_q64.float()
    else:
        row_q, col_q = mat_or_row, col_or_spec
        assert val_eff_q is not None and N_q is not None and spec_state is not None
        st = spec_state
        device = val_eff_q.device
        V = st["V"]
        K = V.shape[1]
        cm_w = st["cm_w"]
        w_g = st["w_g"]
        p_glob = st.get("p_glob")
        if p_glob is None:
            raise KeyError("spec_state is missing 'p_glob'; persist 'p_glob' in Meniscus.save()/load().")
        th_med = max(float(st["th_med"]), 1.0)
        inv_th = 1.0 / th_med
        N_use = N_q

        from ._ambient import _ordered_totals
        Vd = V.double()
        G_v = int(V.shape[0])
        nnz_q = int(row_q.numel())
        assert nnz_q < (1 << 31), 'Query COO nnz exceeds int32 CSR index capacity'
        if nnz_q > 1 and bool((row_q[1:] < row_q[:-1]).any().item()):
            ord_r = torch.argsort(row_q, stable=True)
            rq_s, cq_s, vq_s = row_q[ord_r], col_q[ord_r], val_eff_q[ord_r]
            del ord_r
        else:
            rq_s, cq_s, vq_s = row_q, col_q, val_eff_q
        ptr_r = torch.searchsorted(rq_s.contiguous(), torch.arange(N_q + 1, dtype=rq_s.dtype, device=device))
        if device.type == "cuda":
            L_q = _ordered_totals(vq_s, ptr_r)
        else:
            from ._ambient import _row_totals
            L_q = _row_totals(rq_s, vq_s, N_q, ptr_r)
        L_qs = L_q.clamp(min=1.0).float()
        if nnz_q == 0 or K == 0:
            Z_q = torch.zeros((N_q, K), dtype=torch.float32, device=device)
        else:
            # Stream the same contiguous rows through the forward CSR product.
            ptr_cpu = ptr_r.cpu().numpy()
            Z_q64 = torch.zeros((N_q, K), dtype=torch.float64, device=device)
            slab_nnz = 4_000_000
            r0 = 0
            while r0 < N_q:
                p0 = int(ptr_cpu[r0])
                r1 = min(N_q, int(np.searchsorted(ptr_cpu, p0 + slab_nnz, side="right")) - 1)
                if r1 <= r0:
                    r1 = r0 + 1
                p1 = int(ptr_cpu[r1])
                if p1 > p0:
                    nb = r1 - r0
                    rl_b = (rq_s[p0:p1].long() - r0)
                    cl_b = cq_s[p0:p1].long()
                    vq_b = vq_s[p0:p1]
                    key_b = rl_b * G_v + cl_b
                    if (p1 - p0) > 1 and bool((key_b[1:] <= key_b[:-1]).any().item()):
                        ord_b = torch.argsort(key_b, stable=True)
                        rl_b, cl_b, vq_b = rl_b[ord_b], cl_b[ord_b], vq_b[ord_b]
                        del ord_b
                    del key_b
                    ts64 = (_asinh_pearson_delta(vq_b, L_qs[rl_b + r0] * p_glob[cl_b], inv_th) * w_g[cl_b]).double()
                    crow = (ptr_r[r0 : r1 + 1] - p0).to(torch.int32)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=UserWarning)
                        S_b = torch.sparse_csr_tensor(crow, cl_b.to(torch.int32), ts64, size=(nb, G_v), device=device)
                    Z_q64[r0:r1] = _csr_mm(S_b, Vd)
                    del rl_b, cl_b, vq_b, ts64, crow, S_b
                r0 = r1
            Z_q = Z_q64.float()
            del Z_q64, ptr_r

    alpha = math.sqrt(th_med) / _ASINH_SCALE
    U_Lq, V_b = _eval_zero_offset_factors(L_qs, p_glob * inv_th, _ASINH_SCALE, alpha)
    Z_q = Z_q - U_Lq.float() @ ((V_b.float() * w_g[:, None]).T @ V) - (cm_w @ V)[None, :]
    return Z_q, L_qs

def _finalize_eb_dispersion(
    s_x: torch.Tensor,
    s_x2: torch.Tensor,
    sum_mu2: torch.Tensor,
    sum_xmu: torch.Tensor,
    eff_sx: torch.Tensor,
    eff_mu2: torch.Tensor,
) -> torch.Tensor:
    ss_res = (s_x2 - 2.0 * sum_xmu + sum_mu2).clamp(min=0.0)
    alpha_raw = ((ss_res - eff_sx) / eff_mu2.clamp(min=1e-6)).float()
    valid = (s_x >= 20.0) & (eff_sx >= 1.0) & (eff_mu2 > 1e-3) & (alpha_raw > 1e-4) & (alpha_raw < 50.0)
    n_val = int(valid.sum().item())
    w_hp = float(n_val) / (float(n_val) + 10.0)
    if n_val > 0:
        log_a = torch.log(alpha_raw[valid])
        mu_emp = float(torch.median(log_a).clamp(-5.0, 2.0).item())
        mad = float((torch.median(torch.abs(log_a - mu_emp)) * 1.4826).item())
        tau2_emp = max(0.05, min(1.5, mad * mad))
    else:
        mu_emp, tau2_emp = -2.3, 0.5
    mu_prior = w_hp * mu_emp + (1.0 - w_hp) * (-2.3)
    tau2 = w_hp * tau2_emp + (1.0 - w_hp) * 0.5
    var_est = (2.0 / s_x.clamp(min=2.0)).float()
    w = tau2 / (tau2 + var_est)
    log_a_raw = torch.log(alpha_raw.clamp(min=1e-4, max=50.0))
    alpha_eb = torch.exp(w * log_a_raw + (1.0 - w) * mu_prior)
    th_out = (1.0 / alpha_eb.clamp(min=1e-3, max=1.0)).clamp(min=1.0, max=1000.0)
    # Exact delta-method eff_mu2-aware EB shrinkage for gene-level Pearson dispersion v_p_cond:
    # prevents low-eff_mu2 sparse genes with alpha_raw <= 0 from snapping to Poisson (theta=500),
    # while preserving exact per-gene theta_g on well-sampled bursty/clean genes!
    alpha_hat = alpha_raw.clamp(min=math.exp(mu_prior))
    var_p = (2.0 / (eff_mu2.clamp(min=1e-6) * (alpha_hat * alpha_hat)) + 2.0 / s_x.clamp(min=2.0)).float()
    w_p = tau2 / (tau2 + var_p)
    alpha_p_eb = torch.exp(w_p * log_a_raw + (1.0 - w_p) * mu_prior)
    th_out._theta_for_v_p = (1.0 / alpha_p_eb.clamp(min=1e-3, max=1.0)).clamp(min=1.0, max=500.0)
    return th_out


def estimate_conditional_eb_dispersion_streamed(
    mat: RowBlockMatrix,
    phi_cell: torch.Tensor,
    state_idx: torch.Tensor,
    group_starts: np.ndarray,
    M: int,
    S: int,
    G_use: int,
) -> torch.Tensor:
    """Streamed O(nnz) Conditional EB NB overdispersion theta_g with occupied-strata Bessel correction."""
    device = mat.device

    s_x = torch.zeros(G_use, dtype=torch.float64, device=device)
    s_x2 = torch.zeros(G_use, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros(G_use, dtype=torch.float64, device=device)
    sum_xmu = torch.zeros(G_use, dtype=torch.float64, device=device)
    eff_sx = torch.zeros(G_use, dtype=torch.float64, device=device)
    eff_mu2 = torch.zeros(G_use, dtype=torch.float64, device=device)

    for s in range(S):
        st, en = int(group_starts[s]), int(group_starts[s + 1])
        n_s = en - st
        if n_s == 0:
            continue
        st_s = state_idx[st:en]
        L_s = torch.zeros(n_s, dtype=torch.float64, device=device)
        Y_mg = torch.zeros((M, G_use), dtype=torch.float64, device=device)
        for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            ve = vl.double() / phi_cell[r_g].double()
            L_s.scatter_add_(0, r_loc, ve)
            Y_mg.view(-1).scatter_add_(0, st_s[r_loc] * G_use + cl.long(), ve)

        L_s_safe = L_s.clamp(min=1.0)
        L_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L_sm.scatter_add_(0, st_s, L_s_safe)
        L2_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L2_sm.scatter_add_(0, st_s, L_s_safe * L_s_safe)
        L3_sm = torch.zeros(M, dtype=torch.float64, device=device)
        L3_sm.scatter_add_(0, st_s, L_s_safe * L_s_safe * L_s_safe)

        L_sm_c = L_sm.clamp(min=1.0)
        P_mg = Y_mg / L_sm_c[:, None]
        sum_mu2 += ((P_mg * P_mg) * L2_sm[:, None]).sum(dim=0)
        e1_sm = (L_sm - L2_sm / L_sm_c).clamp(min=0.0)
        e2_sm = (L2_sm + (L2_sm * L2_sm) / (L_sm_c * L_sm_c) - 2.0 * L3_sm / L_sm_c).clamp(min=0.0)
        eff_sx += (P_mg * e1_sm[:, None]).sum(dim=0)
        eff_mu2 += ((P_mg * P_mg) * e2_sm[:, None]).sum(dim=0)

        for r0, r1, rl, cl, vl in _moments(mat.iter_row_range(st, en)):
            if rl.numel() == 0:
                continue
            r_g = rl.long() + r0
            r_loc = r_g - st
            c_l = cl.long()
            ve = vl.double() / phi_cell[r_g].double()
            mu = L_s_safe[r_loc] * P_mg[st_s[r_loc], c_l]
            s_x.scatter_add_(0, c_l, ve)
            s_x2.scatter_add_(0, c_l, ve * ve)
            sum_xmu.scatter_add_(0, c_l, ve * mu)

    return _finalize_eb_dispersion(s_x, s_x2, sum_mu2, sum_xmu, eff_sx, eff_mu2)




def estimate_conditional_eb_dispersion_from_clusters(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    M: int,
    B: int,
    G: int,
) -> torch.Tensor:
    """Compatibility COO shim delegating to estimate_conditional_eb_dispersion_streamed."""
    device = val_eff.device
    N = int(L_eff.shape[0])
    r_np = row.detach().cpu().numpy().astype(np.int64, copy=False)
    c_np = col.detach().cpu().numpy().astype(np.int64, copy=False)
    v_np = val_eff.detach().cpu().numpy().astype(np.float32, copy=False)
    b_np = batch_idx.detach().cpu().numpy().astype(np.int64, copy=False)
    ord_np = np.argsort(b_np, kind="stable")
    inv_ord = np.empty(N, dtype=np.int64)
    inv_ord[ord_np] = np.arange(N, dtype=np.int64)
    b_cnt = np.bincount(b_np, minlength=B)
    g_starts = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(b_cnt, out=g_starts[1:])
    ord_t = torch.as_tensor(ord_np, dtype=torch.long, device=device)
    X_ord = sp.coo_matrix((v_np, (inv_ord[r_np], c_np)), shape=(N, G), dtype=np.float32).tocsr()
    mat = RowBlockMatrix(X_ord, device=device)
    phi_ones = torch.ones(N, dtype=torch.float32, device=device)
    return estimate_conditional_eb_dispersion_streamed(mat, phi_ones, state_idx[ord_t], g_starts, M, B, G)
