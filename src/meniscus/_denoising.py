"""Adaptive-manifold reversible co-neighbor leave-one-molecule-out (LOMO) count denoiser."""
from __future__ import annotations

import math
import warnings
from typing import Iterator
import numpy as np
import scipy.sparse as sp
import torch
import os
from contextlib import contextmanager


def _torch_version_ge(major: int, minor: int) -> bool:
    parts = torch.__version__.split("+")[0].split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (IndexError, ValueError):
        return False


@contextmanager
def _cuda_deterministic_scope(device: torch.device):
    """Scope deterministic CUDA algorithms & disable TF32 strictly on CUDA; no-op on CPU.

    On PyTorch < 2.9 without CUBLAS_WORKSPACE_CONFIG set, disables TF32 without toggling
    global use_deterministic_algorithms so cuBLAS does not spam warnings or stall kernels.
    """
    use_cuda = torch.cuda.is_available() and (device.type == "cuda")
    if not use_cuda:
        yield
        return
    enable_det = _torch_version_ge(2, 9) or bool(os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    if enable_det:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        if enable_det:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


from ._doublet import gpu_batched_knn


def _build_loo_transition_operator(
    Z_emb: np.ndarray,
    device: torch.device,
) -> tuple[sp.csr_matrix, int]:
    """Build 1-step leave-one-out Gaussian manifold transition matrix P_1 (IVF-Flat above 50k)."""
    N = Z_emb.shape[0]
    if N <= 1:
        return sp.eye(N, format="csr", dtype=np.float32), 1
    Z_t = torch.as_tensor(Z_emb, dtype=torch.float32, device=device)
    k_den = max(min(15, N - 1), min(50, int(round(math.sqrt(N) * 0.35))))
    self_pos = torch.arange(N, dtype=torch.long, device=device)
    dists, nbrs = gpu_batched_knn(Z_t, Z_t, k=k_den, self_ref_pos=self_pos)
    sig_col = min(k_den - 1, max(4, k_den // 3))
    sig = dists[:, sig_col : sig_col + 1].clamp(min=1e-4)
    W = torch.exp(-0.5 * (dists / sig) ** 2)
    W = W / W.sum(dim=1, keepdim=True).clamp(min=1e-12)

    rows_k = np.repeat(np.arange(N, dtype=np.int32), k_den)
    cols_k = nbrs.detach().cpu().numpy().astype(np.int32).ravel()
    vals_k = W.detach().cpu().numpy().astype(np.float32).ravel()
    P_1 = sp.csr_matrix((vals_k, (rows_k, cols_k)), shape=(N, N), dtype=np.float32)
    P_1.sort_indices()
    return P_1, k_den


def _prepare_effective_counts(
    X_csr: sp.csr_matrix,
    batch_idx: np.ndarray,
    phi_b: np.ndarray | None,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    N = X_csr.shape[0]
    if phi_b is not None:
        phi_cell = np.maximum(phi_b[batch_idx].astype(np.float64), 1.0)
        X_eff_csr = sp.diags(1.0 / phi_cell) @ X_csr
    else:
        phi_cell = np.ones(N, dtype=np.float64)
        X_eff_csr = X_csr
    L = np.asarray(X_eff_csr.sum(axis=1)).ravel().astype(np.float64)
    return X_eff_csr.tocsr(), phi_cell, L


def _build_reversible_factors(
    P_1: sp.csr_matrix,
    L_safe: np.ndarray,
    ambient_fraction: np.ndarray | None = None,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Build reversible co-neighbor 2-hop factors K = B @ C with 1^T K = 1^T and K @ L_safe = L_safe.

    B = diag(L_safe) @ P_1 @ diag(1 / (P_1^T @ L_safe)), C = P_1^T, and exact diagonal
    d_i = K_ii = L_safe_i * sum_j (P_1)_ij^2 / (P_1^T L_safe)_j.
    """
    # Weight P_1 columns by clean effective molecules L_j * (1 - rho_j) (or L_j when ambient_fraction is None)
    # so reversible K preserves exact mass conservation (1^T K = 1^T, K L_safe = L_safe) while downweighting
    # low-UMI ambient-heavy hubs.
    P1_s = P_1.tocsr().astype(np.float64)
    w_col = np.asarray(L_safe, dtype=np.float64)
    if ambient_fraction is not None and len(ambient_fraction) == len(w_col):
        w_col = w_col * np.clip(1.0 - np.asarray(ambient_fraction, dtype=np.float64), 1e-4, 1.0)
    P1_s = (P1_s @ sp.diags(w_col)).tocsr()
    rs_w = np.maximum(np.asarray(P1_s.sum(axis=1)).ravel(), 1e-12)
    P1_s = (sp.diags(1.0 / rs_w) @ P1_s).tocsr()
    P1_s.sort_indices()
    s = np.maximum(np.asarray(P1_s.T @ L_safe).ravel(), 1e-12)
    B_sp = (sp.diags(L_safe) @ P1_s @ sp.diags(1.0 / s)).tocsr()
    B_sp.sort_indices()
    C_sp = P1_s.T.tocsr()
    C_sp.sort_indices()
    d = np.clip(L_safe * np.asarray(P1_s.power(2) @ (1.0 / s)).ravel(), 0.0, 1.0 - 1e-12)
    return B_sp, C_sp, d


def _to_device_csr64(M: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return torch.sparse_csr_tensor(
            torch.as_tensor(M.indptr, dtype=torch.int32, device=device),
            torch.as_tensor(M.indices, dtype=torch.int32, device=device),
            torch.as_tensor(M.data, dtype=torch.float64, device=device),
            size=M.shape,
            device=device,
        )


def _solve_lomo_2src_weights_torch(
    Xg: torch.Tensor,
    KX: torch.Tensor,
    d_col: torch.Tensor,
    ones_row: torch.Tensor,
) -> torch.Tensor:
    """Safeguarded 1-D Newton-bisection maximizing exact 2-source (K, own) LOMO log-likelihood on [0, 1]."""
    delta = torch.minimum(Xg, torch.ones_like(Xg))
    Ng = torch.matmul(ones_row, Xg)
    denom = (Ng - delta).clamp(min=1e-12)
    pK = (KX - d_col * delta).clamp(min=0.0) / denom
    pOwn = (Xg - delta).clamp(min=0.0) / denom
    mask_pos = (Xg > 0.0) & ((pK + pOwn) > 1e-15)
    Xw = torch.where(mask_pos, Xg, torch.zeros_like(Xg))
    b_sz = int(Xg.shape[1])
    w_out = torch.ones(b_sz, dtype=torch.float64, device=Xg.device)
    has_g = torch.matmul(ones_row, Xw).squeeze(0) > 0.0
    if not bool(has_g.any().item()):
        return w_out
    # Skip all-zero or uninformative genes before Newton iterations
    active = torch.nonzero(has_g, as_tuple=False).squeeze(1)
    Xw_a = Xw[:, active]
    pK_a = pK[:, active]
    pOwn_a = pOwn[:, active]
    diff = pK_a - pOwn_a
    na = int(active.numel())
    lo = torch.zeros(na, dtype=torch.float64, device=Xg.device)
    hi = torch.ones(na, dtype=torch.float64, device=Xg.device)
    w = torch.full((na,), 0.5, dtype=torch.float64, device=Xg.device)
    for _ in range(32):
        mix = (w[None, :] * pK_a + (1.0 - w[None, :]) * pOwn_a).clamp(min=1e-30)
        ratio = diff / mix
        g1 = torch.matmul(ones_row, Xw_a * ratio).squeeze(0)
        g2 = -torch.matmul(ones_row, Xw_a * ratio * ratio).squeeze(0)
        lo = torch.where(g1 > 0.0, w, lo)
        hi = torch.where(g1 < 0.0, w, hi)
        sg2 = torch.where(g2 < -1e-30, g2, torch.full_like(g2, -1.0))
        step_n = torch.where(g2 < -1e-30, w - g1 / sg2, 0.5 * (lo + hi))
        w_new = torch.where((step_n > lo) & (step_n < hi), step_n, 0.5 * (lo + hi))
        if float(torch.max(torch.abs(w_new - w)).item()) <= 1e-12:
            w = w_new
            break
        w = w_new
    w_out[active] = w
    return w_out


def _solve_lomo_2src_weights_numpy(
    Xg: np.ndarray,
    KX: np.ndarray,
    d_col: np.ndarray,
) -> np.ndarray:
    """CPU float64 safeguarded 1-D Newton-bisection for 2-source (K, own) LOMO weights on [0, 1]."""
    delta = np.minimum(Xg, 1.0)
    Ng = Xg.sum(axis=0, keepdims=True)
    denom = np.maximum(Ng - delta, 1e-12)
    pK = np.maximum(KX - d_col * delta, 0.0) / denom
    pOwn = np.maximum(Xg - delta, 0.0) / denom
    mask_pos = (Xg > 0.0) & ((pK + pOwn) > 1e-15)
    Xw = np.where(mask_pos, Xg, 0.0)
    b_sz = int(Xg.shape[1])
    w_out = np.ones(b_sz, dtype=np.float64)
    has_g = Xw.sum(axis=0) > 0.0
    if not bool(np.any(has_g)):
        return w_out
    active = np.flatnonzero(has_g)
    Xw_a = Xw[:, active]
    pK_a = pK[:, active]
    pOwn_a = pOwn[:, active]
    diff = pK_a - pOwn_a
    na = int(active.size)
    lo = np.zeros(na, dtype=np.float64)
    hi = np.ones(na, dtype=np.float64)
    w = np.full(na, 0.5, dtype=np.float64)
    for _ in range(32):
        mix = np.maximum(w[None, :] * pK_a + (1.0 - w[None, :]) * pOwn_a, 1e-30)
        ratio = diff / mix
        g1 = (Xw_a * ratio).sum(axis=0)
        g2 = -(Xw_a * ratio * ratio).sum(axis=0)
        lo = np.where(g1 > 0.0, w, lo)
        hi = np.where(g1 < 0.0, w, hi)
        sg2 = np.where(g2 < -1e-30, g2, -1.0)
        step_n = np.where(g2 < -1e-30, w - g1 / sg2, 0.5 * (lo + hi))
        w_new = np.where((step_n > lo) & (step_n < hi), step_n, 0.5 * (lo + hi))
        if float(np.max(np.abs(w_new - w))) <= 1e-12:
            w = w_new
            break
        w = w_new
    w_out[active] = w
    return w_out


def _compute_lomo_weights_streamed(
    X_sub_csc: sp.csc_matrix,
    B_sp: sp.csr_matrix,
    C_sp: sp.csr_matrix,
    d: np.ndarray,
    device: torch.device,
    chunk_genes: int,
) -> np.ndarray:
    """Compute per-gene 2-source LOMO weights w_g in bounded memory (O(N * chunk_genes) working buffer)."""
    N, G_sub = X_sub_csc.shape
    w_all = np.ones(G_sub, dtype=np.float64)
    col_nnz = np.diff(X_sub_csc.indptr)
    nz_genes = np.flatnonzero(col_nnz > 0)
    if nz_genes.size == 0:
        return w_all
    use_gpu = (device.type == "cuda") and (B_sp.nnz < (1 << 31)) and (C_sp.nnz < (1 << 31))
    if use_gpu:
        B_t = _to_device_csr64(B_sp, device)
        C_t = _to_device_csr64(C_sp, device)
        d_col_t = torch.as_tensor(d, dtype=torch.float64, device=device)[:, None]
        ones_row = torch.ones((1, N), dtype=torch.float64, device=device)
        for p0 in range(0, nz_genes.size, chunk_genes):
            g_sel = nz_genes[p0 : p0 + chunk_genes]
            Xg = torch.as_tensor(X_sub_csc[:, g_sel].toarray(), dtype=torch.float64, device=device)
            KX = torch.matmul(B_t, torch.matmul(C_t, Xg)).clamp(min=0.0)
            w_all[g_sel] = _solve_lomo_2src_weights_torch(Xg, KX, d_col_t, ones_row).detach().cpu().numpy()
    else:
        d_col = d[:, None]
        for p0 in range(0, nz_genes.size, chunk_genes):
            g_sel = nz_genes[p0 : p0 + chunk_genes]
            Xg = X_sub_csc[:, g_sel].toarray().astype(np.float64)
            KX = np.maximum(B_sp @ (C_sp @ Xg), 0.0)
            w_all[g_sel] = _solve_lomo_2src_weights_numpy(Xg, KX, d_col)
    return w_all


def denoise_adaptive_manifold_eb_gene_iter(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    gene_indices: np.ndarray | None = None,
    chunk_genes: int | None = None,
    ambient_fraction: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Streaming GPU/CPU 2-source per-gene LOMO (reversible K, own) denoiser yielding (g0, g1, mu_block).

    Operates in effective molecule units (X / phi_cell), conserves exact per-gene effective
    count mass, uses no global pool (w_0 = 0, so disconnected graph components have zero
    cross-component transfer), and falls back to the rank-1 profile L_safe * p_g when Z_emb
    has zero latent rank. ``theta_g`` is accepted for API compatibility.
    """
    _ = theta_g
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    X_eff_csr, phi_cell, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
    L_safe = np.maximum(L, 1.0)
    if gene_indices is not None:
        g_idx = np.asarray(gene_indices, dtype=np.int64)
        X_sub_csc = X_eff_csr[:, g_idx].tocsc()
    else:
        X_sub_csc = X_eff_csr.tocsc()
    G_sub = X_sub_csc.shape[1]
    if chunk_genes is None:
        chunk_genes = max(16, min(4096, int(8_000_000 // max(N, 1))))

    if Z_emb.shape[1] == 0 or N <= 1:
        L_tot = max(float(L.sum()), 1.0)
        for g0 in range(0, G_sub, chunk_genes):
            g1 = min(G_sub, g0 + chunk_genes)
            p_g = np.asarray(X_sub_csc[:, g0:g1].sum(axis=0)).ravel().astype(np.float64) / L_tot
            yield g0, g1, (L_safe[:, None] * p_g[None, :] * phi_cell[:, None]).astype(np.float32)
        return

    with _cuda_deterministic_scope(device):
        P_1, _ = _build_loo_transition_operator(Z_emb, device)
    B_sp, C_sp, d = _build_reversible_factors(P_1, L_safe, ambient_fraction=ambient_fraction)
    col_nnz = np.diff(X_sub_csc.indptr)
    use_gpu = (device.type == "cuda") and (B_sp.nnz < (1 << 31)) and (C_sp.nnz < (1 << 31))

    if use_gpu:
        B_t = _to_device_csr64(B_sp, device)
        C_t = _to_device_csr64(C_sp, device)
        d_col_t = torch.as_tensor(d, dtype=torch.float64, device=device)[:, None]
        phi_t = torch.as_tensor(phi_cell, dtype=torch.float64, device=device)[:, None]
        ones_row = torch.ones((1, N), dtype=torch.float64, device=device)
        for g0 in range(0, G_sub, chunk_genes):
            g1 = min(G_sub, g0 + chunk_genes)
            blk_nnz = col_nnz[g0:g1]
            if not bool(np.any(blk_nnz > 0)):
                yield g0, g1, np.zeros((N, g1 - g0), dtype=np.float32)
                continue
            nz_loc = np.flatnonzero(blk_nnz > 0)
            if nz_loc.size < (g1 - g0):
                mu_c = np.zeros((N, g1 - g0), dtype=np.float32)
                with _cuda_deterministic_scope(device):
                    Xg = torch.as_tensor(X_sub_csc[:, g0 + nz_loc].toarray(), dtype=torch.float64, device=device)
                    KX = torch.matmul(B_t, torch.matmul(C_t, Xg)).clamp(min=0.0)
                    w_g = _solve_lomo_2src_weights_torch(Xg, KX, d_col_t, ones_row)
                    mu_c[:, nz_loc] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_t).detach().cpu().numpy().astype(np.float32)
                yield g0, g1, mu_c
            else:
                with _cuda_deterministic_scope(device):
                    Xg = torch.as_tensor(X_sub_csc[:, g0:g1].toarray(), dtype=torch.float64, device=device)
                    KX = torch.matmul(B_t, torch.matmul(C_t, Xg)).clamp(min=0.0)
                    w_g = _solve_lomo_2src_weights_torch(Xg, KX, d_col_t, ones_row)
                    mu_c = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_t).detach().cpu().numpy().astype(np.float32)
                yield g0, g1, mu_c
    else:
        d_col = d[:, None]
        phi_col = phi_cell[:, None]
        for g0 in range(0, G_sub, chunk_genes):
            g1 = min(G_sub, g0 + chunk_genes)
            blk_nnz = col_nnz[g0:g1]
            if not bool(np.any(blk_nnz > 0)):
                yield g0, g1, np.zeros((N, g1 - g0), dtype=np.float32)
                continue
            nz_loc = np.flatnonzero(blk_nnz > 0)
            if nz_loc.size < (g1 - g0):
                mu_c = np.zeros((N, g1 - g0), dtype=np.float32)
                Xg = X_sub_csc[:, g0 + nz_loc].toarray().astype(np.float64)
                KX = np.maximum(B_sp @ (C_sp @ Xg), 0.0)
                w_g = _solve_lomo_2src_weights_numpy(Xg, KX, d_col)
                mu_c[:, nz_loc] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_col).astype(np.float32)
                yield g0, g1, mu_c
            else:
                Xg = X_sub_csc[:, g0:g1].toarray().astype(np.float64)
                KX = np.maximum(B_sp @ (C_sp @ Xg), 0.0)
                w_g = _solve_lomo_2src_weights_numpy(Xg, KX, d_col)
                mu_c = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_col).astype(np.float32)
                yield g0, g1, mu_c


def denoise_adaptive_manifold_eb_iter(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    gene_indices: np.ndarray | None = None,
    chunk_rows: int = 2048,
    axis: str = "cells",
    ambient_fraction: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Bounded-memory streaming 2-source per-gene LOMO denoiser over cell slabs or gene slabs.

    For ``axis='cells'``, solves the O(G) per-gene LOMO weights in one streaming gene pass and
    then emits each ``(s0, e0)`` cell slab via sparse ``(B[s0:e0] @ C) @ X_eff`` without ever
    materializing an N x G dense array.
    """
    if axis == "genes":
        yield from denoise_adaptive_manifold_eb_gene_iter(
            X_csr,
            Z_emb,
            theta_g,
            batch_idx,
            device,
            phi_b=phi_b,
            gene_indices=gene_indices,
            chunk_genes=chunk_rows if chunk_rows <= 1024 else None,
            ambient_fraction=ambient_fraction,
        )
        return

    _ = theta_g
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    X_eff_csr, phi_cell, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
    L_safe = np.maximum(L, 1.0)
    if gene_indices is not None:
        g_idx = np.asarray(gene_indices, dtype=np.int64)
        X_sub_csr = X_eff_csr[:, g_idx].tocsr()
    else:
        X_sub_csr = X_eff_csr
    G_sub = X_sub_csr.shape[1]
    step_r = max(1, int(chunk_rows))

    if Z_emb.shape[1] == 0 or N <= 1:
        L_tot = max(float(L.sum()), 1.0)
        p_g = np.asarray(X_sub_csr.sum(axis=0)).ravel().astype(np.float64) / L_tot
        for s0 in range(0, N, step_r):
            e0 = min(N, s0 + step_r)
            yield s0, e0, (L_safe[s0:e0, None] * p_g[None, :] * phi_cell[s0:e0, None]).astype(np.float32)
        return

    with _cuda_deterministic_scope(device):
        P_1, _ = _build_loo_transition_operator(Z_emb, device)
    B_sp, C_sp, d = _build_reversible_factors(P_1, L_safe, ambient_fraction=ambient_fraction)
    cg = max(16, min(4096, int(8_000_000 // max(N, 1))))
    with _cuda_deterministic_scope(device):
        w_all = _compute_lomo_weights_streamed(X_sub_csr.tocsc(), B_sp, C_sp, d, device, chunk_genes=cg)
    X_sub_f64 = X_sub_csr.astype(np.float64)
    w_row = w_all[None, :]
    omw_row = 1.0 - w_row
    for s0 in range(0, N, step_r):
        e0 = min(N, s0 + step_r)
        K_sub = (B_sp[s0:e0, :] @ C_sp).tocsr()
        KX_blk = np.maximum((K_sub @ X_sub_f64).toarray(), 0.0)
        X_blk = X_sub_f64[s0:e0, :].toarray()
        mu_blk = ((w_row * KX_blk + omw_row * X_blk) * phi_cell[s0:e0, None]).astype(np.float32)
        yield s0, e0, mu_blk


def denoise_adaptive_manifold_eb(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    return_sparse_operator: bool = False,
    gene_indices: np.ndarray | None = None,
    chunk_rows: int = 2048,
    ambient_fraction: np.ndarray | None = None,
) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
    """Compute exact 2-source per-gene LOMO reversible co-neighbor denoised expression rates.

    ``theta_g`` and ``chunk_rows`` are retained for API compatibility.
    """
    _ = chunk_rows
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")

    if return_sparse_operator:
        P_1, _ = _build_loo_transition_operator(Z_emb, device)
        _, _, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
        if N <= 100_000 and Z_emb.shape[1] > 0:
            L_safe = np.maximum(L, 1.0)
            B_sp, C_sp, _ = _build_reversible_factors(P_1, L_safe, ambient_fraction=ambient_fraction)
            K_sp = (B_sp @ C_sp).tocsr()
            K_loo = (K_sp - sp.diags(K_sp.diagonal(), format="csr")).tocsr().astype(np.float32)
            K_loo.eliminate_zeros()
            return K_loo, L.astype(np.float32)
        return P_1, L.astype(np.float32)

    G_out = int(len(gene_indices)) if gene_indices is not None else G
    if Z_emb.shape[1] == 0 or N <= 1:
        mu_eb = np.empty((N, G_out), dtype=np.float32)
        for g0, g1, mu_g in denoise_adaptive_manifold_eb_gene_iter(
            X_csr, Z_emb, theta_g, batch_idx, device, phi_b=phi_b, gene_indices=gene_indices, ambient_fraction=ambient_fraction
        ):
            mu_eb[:, g0:g1] = mu_g
        return mu_eb

    X_eff_csr, phi_cell, L = _prepare_effective_counts(X_csr, batch_idx, phi_b)
    L_safe = np.maximum(L, 1.0)
    X_sub_csc = (X_eff_csr[:, np.asarray(gene_indices, dtype=np.int64)] if gene_indices is not None else X_eff_csr).tocsc()
    col_nnz = np.diff(X_sub_csc.indptr)
    nz_g = np.flatnonzero(col_nnz > 0)
    mu_eb = np.zeros((N, G_out), dtype=np.float32)
    if nz_g.size == 0:
        return mu_eb
    with _cuda_deterministic_scope(device):
        P_1, _ = _build_loo_transition_operator(Z_emb, device)
    B_sp, C_sp, d = _build_reversible_factors(P_1, L_safe, ambient_fraction=ambient_fraction)
    chunk_genes = max(16, min(4096, int(8_000_000 // max(N, 1))))
    use_gpu = (device.type == "cuda") and (B_sp.nnz < (1 << 31)) and (C_sp.nnz < (1 << 31))
    all_nz = (nz_g.size == G_out)
    if use_gpu:
        with _cuda_deterministic_scope(device):
            B_t = _to_device_csr64(B_sp, device)
            C_t = _to_device_csr64(C_sp, device)
            d_col_t = torch.as_tensor(d, dtype=torch.float64, device=device)[:, None]
            phi_t = torch.as_tensor(phi_cell, dtype=torch.float64, device=device)[:, None]
            ones_row = torch.ones((1, N), dtype=torch.float64, device=device)
            for p0 in range(0, nz_g.size, chunk_genes):
                p1 = min(int(nz_g.size), p0 + chunk_genes)
                if all_nz:
                    Xg = torch.as_tensor(X_sub_csc[:, p0:p1].toarray(), dtype=torch.float64, device=device)
                    KX = torch.matmul(B_t, torch.matmul(C_t, Xg)).clamp(min=0.0)
                    w_g = _solve_lomo_2src_weights_torch(Xg, KX, d_col_t, ones_row)
                    mu_eb[:, p0:p1] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_t).detach().cpu().numpy().astype(np.float32)
                else:
                    g_sel = nz_g[p0:p1]
                    Xg = torch.as_tensor(X_sub_csc[:, g_sel].toarray(), dtype=torch.float64, device=device)
                    KX = torch.matmul(B_t, torch.matmul(C_t, Xg)).clamp(min=0.0)
                    w_g = _solve_lomo_2src_weights_torch(Xg, KX, d_col_t, ones_row)
                    mu_eb[:, g_sel] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_t).detach().cpu().numpy().astype(np.float32)
    else:
        d_col = d[:, None]
        for p0 in range(0, nz_g.size, chunk_genes):
            p1 = min(int(nz_g.size), p0 + chunk_genes)
            if all_nz:
                Xg = X_sub_csc[:, p0:p1].toarray().astype(np.float64)
                KX = np.maximum(B_sp @ (C_sp @ Xg), 0.0)
                w_g = _solve_lomo_2src_weights_numpy(Xg, KX, d_col)
                mu_eb[:, p0:p1] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_cell[:, None]).astype(np.float32)
            else:
                g_sel = nz_g[p0:p1]
                Xg = X_sub_csc[:, g_sel].toarray().astype(np.float64)
                KX = np.maximum(B_sp @ (C_sp @ Xg), 0.0)
                w_g = _solve_lomo_2src_weights_numpy(Xg, KX, d_col)
                mu_eb[:, g_sel] = ((w_g[None, :] * KX + (1.0 - w_g[None, :]) * Xg) * phi_cell[:, None]).astype(np.float32)
    return mu_eb
