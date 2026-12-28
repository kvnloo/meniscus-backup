"""Count-physics PU doublet detector with paired homotypic control, core-anchored 2-lineage LLR,
empirical-Bayes co-expression mutual exclusivity, and zero-interior mixture-proportion calibration."""
from __future__ import annotations

import hashlib
import math
import numpy as np
import torch

from ._alignment import fast_kmeans_anchors
from ._ambient import CHUNK, _unit, _added, _merge_from_counts_matrix, _segment_totals, _ordered_totals, _exact_counts, _row_totals
from ._matrix import RowBlockMatrix, safe_multinomial
from ._spectral import project_anscombe_nb_frozen, _build_int32_csr_forward, _csr_mm


def _row_median(x: torch.Tensor) -> torch.Tensor:
    """Exact deterministic lower median along dim=1 (avoids non-deterministic CUDA median-with-indices)."""
    return torch.sort(x, dim=1).values[:, (x.shape[1] - 1) // 2]


def _gpu_batched_knn_exact(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
):
    """Exact batched L2 k-NN with dynamic slab cap and optional self-match masking."""
    device = X_query.device
    Nq = X_query.shape[0]
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)
    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)
    ref_norm2 = (X_ref**2).sum(dim=1)[None, :]
    ref_T = X_ref.T
    eff_batch = min(batch_size, max(64, 64_000_000 // max(Nr, 1)))
    # Always compute the query norms on the original slab. A transpose can
    # make the reduction run down a different dimension on a shorter panel.
    # Only split the standard row-major single-precision kernel. BLAS can
    # reduce in a different order for other precisions and transposed queries.
    split = device.type == "cpu" and X_query.dtype == torch.float32 and X_query.is_contiguous()
    panel = min(eff_batch, max(64, CHUNK // max(Nr, 1))) if split else eff_batch
    work = X_query.new_empty((min(Nq, panel), Nr)) if device.type == "cpu" else None

    def groups():
        for start in range(0, Nq, eff_batch):
            length = min(Nq - start, eff_batch)
            norms = (X_query[start:start + length] ** 2).sum(dim=1, keepdim=True)
            count = (length + panel - 1) // panel
            for i in range(count):
                a, b = i * length // count, (i + 1) * length // count
                yield start + a, start + b, norms[a:b]

    for s0, e0, q_norm2 in groups():
        q = X_query[s0:e0]
        if work is not None:
            d2 = work[: len(q)]
            torch.add(q_norm2, ref_norm2, out=d2)
        else:
            d2 = q_norm2 + ref_norm2
        d2.addmm_(q, ref_T, alpha=-2.0)
        d2.clamp_(min=0.0)
        if self_ref_pos is not None and Nr > 0:
            pos = self_ref_pos[s0:e0]
            pos_c = pos.clamp(0, Nr - 1)[:, None]
            cur = d2.gather(1, pos_c)
            valid = ((pos >= 0) & (pos < Nr))[:, None]
            d2.scatter_(1, pos_c, torch.where(valid, torch.full_like(cur, float("inf")), cur))
        vals, inds = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
        dists_out[s0:e0] = torch.sqrt(vals.clamp(min=0.0))
        idx_out[s0:e0] = inds
    return dists_out, idx_out


def build_ivf_index(X_ref: torch.Tensor, seed: int = 0) -> dict:
    """Build reusable centroid-partitioned IVF-Flat index on X_ref for repeated fast k-NN queries."""
    device = X_ref.device
    Nr, K = X_ref.shape
    n_list = min(1024, max(64, int(round(math.sqrt(Nr)))))
    assign = fast_kmeans_anchors(X_ref, n_list, seed=seed, n_tries=1, n_lloyd=8)
    n_list_eff = int(assign.max().item()) + 1
    cnts = torch.bincount(assign, minlength=n_list_eff)
    ne = cnts > 0
    if not bool(ne.all().item()):
        remap = torch.full((n_list_eff,), -1, dtype=torch.long, device=device)
        remap[ne] = torch.arange(int(ne.sum().item()), dtype=torch.long, device=device)
        assign = remap[assign]
        cnts = cnts[ne]
        n_list_eff = int(cnts.numel())
    centroids = torch.zeros((n_list_eff, K), dtype=torch.float64, device=device)
    _m_ids = torch.arange(n_list_eff, device=device)
    for _s0 in range(0, assign.shape[0], 8192):
        _e0 = min(_s0 + 8192, assign.shape[0])
        _I = (assign[_s0:_e0, None] == _m_ids[None, :]).double()
        centroids += _I.T @ X_ref[_s0:_e0].double()
    centroids = (centroids / cnts.double()[:, None].clamp(min=1.0)).float()
    ref_ord = torch.argsort(assign, stable=True)
    list_cnt = cnts.cpu().numpy()
    list_starts = np.zeros(n_list_eff + 1, dtype=np.int64)
    list_starts[1:] = np.cumsum(list_cnt)
    return {
        "centroids": centroids,
        "ref_ord": ref_ord,
        "X_ref_ord": X_ref[ref_ord],
        "list_starts": list_starts,
    }


def _gpu_batched_knn_ivf(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    seed: int = 0,
    ivf_index: dict | None = None,
):
    """Centroid-partitioned IVF-Flat k-NN runtime scaling path for Nr > 50,000 (O(Nq * sqrt(Nr)))."""
    device = X_query.device
    Nq, K = X_query.shape
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)

    if ivf_index is None:
        ivf_index = build_ivf_index(X_ref, seed=seed)
    centroids = ivf_index["centroids"]
    ref_ord = ivf_index["ref_ord"]
    X_ref_ord = ivf_index.get("X_ref_ord")
    if X_ref_ord is None:
        X_ref_ord = X_ref[ref_ord]
        ivf_index["X_ref_ord"] = X_ref_ord
    list_starts = ivf_index["list_starts"]
    n_list_eff = int(centroids.shape[0])
    n_probe = max(12, min(32, max(n_list_eff, 64) // 6))

    p_eff = min(n_probe, n_list_eff)
    _, q_probes = _gpu_batched_knn_exact(X_query, centroids, k=p_eff)
    q_primary = q_probes[:, 0]
    q_ord = torch.argsort(q_primary, stable=True)
    q_cnt = torch.bincount(q_primary, minlength=n_list_eff).cpu().numpy()
    q_starts = np.zeros(n_list_eff + 1, dtype=np.int64)
    q_starts[1:] = np.cumsum(q_cnt)

    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)

    if self_ref_pos is not None and device.type == "cpu":
        origin = torch.arange(Nr, device=device)
        slot = torch.empty_like(origin)
    for c_id in range(n_list_eff):
        qs, qe = int(q_starts[c_id]), int(q_starts[c_id + 1])
        if qe <= qs:
            continue
        q_idx = q_ord[qs:qe]
        cand_lists = torch.unique(q_probes[q_idx]).cpu().numpy()
        if len(cand_lists) > 48:
            dc = ((centroids - centroids[c_id]) ** 2).sum(dim=1)
            cand_lists = torch.topk(dc, k=min(48, n_list_eff), largest=False).indices.cpu().numpy()
        slices = []
        ref_orig_slices = []
        for l_id in cand_lists:
            ls, le = int(list_starts[l_id]), int(list_starts[l_id + 1])
            if le > ls:
                slices.append(X_ref_ord[ls:le])
                ref_orig_slices.append(ref_ord[ls:le])
        if not slices:
            d_c, i_c = _gpu_batched_knn_exact(
                X_query[q_idx], X_ref, k=k_eff,
                self_ref_pos=(self_ref_pos[q_idx] if self_ref_pos is not None else None),
            )
            dists_out[q_idx] = d_c
            idx_out[q_idx] = i_c
            continue
        X_cand = torch.cat(slices, dim=0)
        ref_orig = torch.cat(ref_orig_slices, dim=0)
        if X_cand.shape[0] < k_eff:
            d_c, i_c = _gpu_batched_knn_exact(
                X_query[q_idx], X_ref, k=k_eff,
                self_ref_pos=(self_ref_pos[q_idx] if self_ref_pos is not None else None),
            )
            dists_out[q_idx] = d_c
            idx_out[q_idx] = i_c
            continue

        self_loc = None
        if self_ref_pos is not None:
            sp_q = self_ref_pos[q_idx]
            if device.type == "cpu":
                # ref_orig is unique. Its inverse supplies the self exclusion
                # in linear time, including queries absent from this bank.
                slot.fill_(-1)
                slot[ref_orig] = origin[:len(ref_orig)]
                self_loc = slot[sp_q.clamp(0, Nr - 1)]
                self_loc.masked_fill_((sp_q < 0) | (sp_q >= Nr), -1)
            elif (sp_q >= 0).any():
                ro_sort, ro_perm = torch.sort(ref_orig)
                pos_s = torch.searchsorted(ro_sort, sp_q.clamp(min=0))
                in_b = (sp_q >= 0) & (pos_s < ro_sort.numel())
                matched = torch.zeros_like(in_b)
                if in_b.any():
                    matched[in_b] = ro_sort[pos_s[in_b]] == sp_q[in_b]
                self_loc = torch.full_like(sp_q, -1)
                if matched.any():
                    self_loc[matched] = ro_perm[pos_s[matched]]

        d_c, i_loc = _gpu_batched_knn_exact(X_query[q_idx], X_cand, k=k_eff, self_ref_pos=self_loc)
        dists_out[q_idx] = d_c
        idx_out[q_idx] = ref_orig[i_loc]

    return dists_out, idx_out


def gpu_batched_knn(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
    use_ivf_above: int = 50_000,
    ivf_index: dict | None = None,
):
    """Batched L2 k-NN with exact slab cap (<= 50k ref) and IVF-Flat runtime scaling (> 50k ref)."""
    if X_ref.shape[0] > use_ivf_above and X_query.shape[0] > 512:
        return _gpu_batched_knn_ivf(X_query, X_ref, k=k, self_ref_pos=self_ref_pos, ivf_index=ivf_index)
    return _gpu_batched_knn_exact(X_query, X_ref, k=k, self_ref_pos=self_ref_pos, batch_size=batch_size)


def _parent_merge_cpu(mat, phi_val, sample_start, p1_loc, p2_loc, n_syn):
    """Add the two sorted count rows in the same integer units as ``_added``."""
    rows, cols, values = [], [], []
    # The reference rounds in blocks of 4,096 parent pairs. Retain exactly its
    # block boundaries and integer unit, including extreme dynamic ranges.
    for start in range(0, n_syn, 4096):
        stop = min(start + 4096, n_syn)
        left = mat.fetch_rows_csr(p1_loc[start:stop].numpy() + sample_start)
        right = mat.fetch_rows_csr(p2_loc[start:stop].numpy() + sample_start)
        terms = left.nnz + right.nnz
        if not terms:
            continue
        lo = torch.as_tensor(left.data, dtype=torch.float32) / phi_val
        hi = torch.as_tensor(right.data, dtype=torch.float32) / phi_val
        extents = [torch.aminmax(v) for v in (lo, hi) if v.numel()]
        least = min(pair[0] for pair in extents)
        most = max(pair[1] for pair in extents)
        # Each parent is a canonical CSR row, so a gene has at most two
        # contributing counts. In this case binary32 addition is the final
        # rounding of their exact sum, just as after integer coalescence.
        if _exact_counts(least, most, terms, 2):
            left.data, right.data = lo.numpy(), hi.numpy()
            summed = left + right
        else:
            unit = max(_unit(v, terms) for v in (lo, hi) if v.numel())
            for side, v in ((left, lo), (right, hi)):
                side.data = torch.round(v.double() / unit).long().numpy()
            # CSR addition drops explicit zeros. Keep them when rounding sends an
            # input to zero: even a zero event occupies a random-stream position.
            if (left.nnz and left.data.min() == 0) or (right.nnz and right.data.min() == 0):
                import scipy.sparse as sp
                joined = sp.vstack((left, right), format="csr")
                perm = np.arange(2*(stop-start)).reshape(2, -1).T.ravel()
                joined = joined[perm]
                summed = sp.csr_matrix((joined.data, joined.indices, joined.indptr[::2]), shape=left.shape)
                summed.sum_duplicates()
            else:
                summed = left + right
        summed.sort_indices()
        rows.append(np.repeat(np.arange(start, stop, dtype=np.int32), np.diff(summed.indptr)))
        cols.append(np.asarray(summed.indices, dtype=np.int32))
        values.append(summed.data if summed.dtype == np.float32 else (summed.data.astype(np.float64) * unit).astype(np.float32))
    if not rows:
        return torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.int32), torch.empty(0)
    return tuple(torch.from_numpy(np.concatenate(part)) for part in (rows, cols, values))


def _build_synthetic_doublet_coo_from_sample(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    p1_loc: torch.Tensor,
    p2_loc: torch.Tensor,
    n_syn: int,
    G: int,
):
    """Form exact physical droplet sums X_{p1} + X_{p2} inside one capture channel in O(nnz_sample)."""
    device = mat.device
    Nb = sample_end - sample_start
    if device.type == "cpu":
        return _parent_merge_cpu(mat, phi_val, sample_start, p1_loc, p2_loc, n_syn)
    sample_csr = mat.sample_csr_device(sample_start, sample_end)
    def inputs(start, end, dtype):
        if sample_csr is None:
            def load(parents):
                ids = parents[start:end].cpu().numpy().astype(np.int64) + sample_start
                row, col, values = mat.fetch_rows_device_coo(ids)
                return row.to(dtype).mul_(int(G)).add_(col), values / phi_val
        else:
            ptr, col, values = sample_csr
            def load(parents):
                ids = parents[start:end]
                p0 = ptr[ids]
                counts = ptr[ids + 1] - p0
                size = int(counts.sum().item())
                key = torch.repeat_interleave(torch.arange(end-start, dtype=dtype, device=device),
                                              counts, output_size=size)
                source = p0 + counts - counts.cumsum(0)
                index = source[key] + torch.arange(size, dtype=torch.long, device=device)
                return key.mul_(int(G)).add_(col[index]), values[index] / phi_val
        return load(p1_loc), load(p2_loc)

    def combine(start, end):
        # The largest linear key in this slab is (end-start)*G-1.
        dtype = torch.int32 if (end-start)*int(G) < 2**31 else torch.long
        (a, va), (b, vb) = inputs(start, end, dtype)
        if not a.numel() and not b.numel():
            return None
        packed = torch.cat((a, b))
        del a, b
        ordered, order = torch.sort(packed, stable=True)
        del packed
        values = torch.cat((va, vb))[order]
        del va, vb, order
        keys, sizes = torch.unique_consecutive(ordered, return_counts=True)
        del ordered
        offsets = sizes.new_empty(len(sizes)+1)
        offsets[0] = 0
        torch.cumsum(sizes, dim=0, out=offsets[1:])
        del sizes
        totals = _ordered_totals(values, offsets).float()
        del offsets, values
        row = (keys // int(G)).to(torch.int32).add_(start)
        return row, (keys % int(G)).to(torch.int32), totals

    r_parts, c_parts, v_parts = [], [], []
    for start in range(0, int(n_syn), 4096):
        piece = combine(start, min(int(n_syn), start+4096))
        if piece is not None:
            r_parts.append(piece[0])
            c_parts.append(piece[1])
            v_parts.append(piece[2])
        del piece
    if not r_parts:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
        )
    row = torch.cat(r_parts)
    r_parts.clear()
    col = torch.cat(c_parts)
    c_parts.clear()
    return row, col, torch.cat(v_parts)


def _binomial_thin_to_targets(
    r_syn: torch.Tensor,
    c_syn: torch.Tensor,
    v_syn: torch.Tensor,
    n_syn: int,
    L_tgt: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Binomial-thin synthetic doublet counts to exact per-row target depths L_tgt."""
    device = v_syn.device
    if r_syn.numel() == 0:
        return r_syn, c_syn, v_syn
    # Synthetic parents are coalesced in row order; thinning preserves it.
    if device.type == "cuda":
        offsets = torch.searchsorted(r_syn.contiguous(), torch.arange(n_syn + 1, dtype=r_syn.dtype, device=device))
        L_syn = _ordered_totals(v_syn, offsets)
    else:
        L_syn = _row_totals(r_syn, v_syn, n_syn)
    p_thin = (L_tgt.double() / L_syn.clamp(min=1.0)).clamp(0.0, 1.0).float()
    pe = p_thin[r_syn]
    v_int = torch.floor(v_syn)
    v_frac = (v_syn - v_int).clamp(0.0, 1.0)
    vt_int = torch.binomial(v_int, pe, generator=gen)
    del v_int
    v_frac.mul_(pe)
    del pe
    u = torch.rand(v_frac.shape, dtype=v_frac.dtype, device=device, generator=gen)
    v_out = vt_int.add_((u < v_frac).float())
    del v_frac, vt_int, u
    keep = v_out > 0.0
    return r_syn[keep], c_syn[keep], v_out[keep]


def _binomial_thin_synthetic_coo(
    r_syn: torch.Tensor,
    c_syn: torch.Tensor,
    v_syn: torch.Tensor,
    n_syn: int,
    L_obs: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Binomial-thin synthetic doublet counts to match empirical L_obs depth."""
    if r_syn.numel() == 0:
        return r_syn, c_syn, v_syn
    idx_t = torch.randint(0, int(L_obs.shape[0]), (n_syn,), device=v_syn.device, generator=gen)
    return _binomial_thin_to_targets(r_syn, c_syn, v_syn, n_syn, L_obs[idx_t], gen)


def _orth_unit_sphere(Z: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Orthogonalize Z against span{1, sqrt(L), log(L)} via rank-aware float64 SVD and project onto S^{K-1}."""
    N = Z.shape[0]
    L64 = L.to(dtype=torch.float64).clamp(min=1.0)
    ones = torch.ones((N, 1), dtype=torch.float64, device=Z.device)
    sL = torch.sqrt(L64)[:, None]
    lL = torch.log(L64)[:, None]
    B = torch.cat(
        [
            ones,
            (sL - sL.mean()) / sL.std().clamp(min=1e-4),
            (lL - lL.mean()) / lL.std().clamp(min=1e-4),
        ],
        dim=1,
    )
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    Ur = U[:, S > (1e-10 * S[0].clamp(min=1.0))]
    Z64 = Z.to(dtype=torch.float64)
    Zo = (Z64 - Ur @ (Ur.T @ Z64)).to(dtype=Z.dtype)
    if Zo.shape[1] == 1:
        return Zo / Zo.square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
    return Zo / Zo.norm(dim=1, keepdim=True).clamp(min=1e-6)


_PASS2_MC_REPS = 8


def _knn_log_density_ratio(
    U_query: torch.Tensor,
    U_obs_ref: torch.Tensor,
    U_syn: torch.Tensor,
    k_comb: int,
    self_ref_pos: torch.Tensor | None,
    use_ivf_above: int | None = None,
    obs_weights: torch.Tensor | None = None,
    ivf_index: dict | None = None,
) -> torch.Tensor:
    """Symmetric Gaussian-kernel k-NN log density ratio log(p_syn(x) / p_0(x)).

    When ``obs_weights`` (singlet posterior weights) are supplied on Pass 2, the
    denominator estimates the deconvolved singlet density ``p_0(x)`` rather than
    the contaminated observed mixture ``p_obs(x)``.
    """
    n_ref_obs = U_obs_ref.shape[0]
    n_syn = U_syn.shape[0]
    U_all = torch.cat([U_obs_ref, U_syn], dim=0)
    k_eff = min(k_comb, U_all.shape[0] - (1 if self_ref_pos is not None else 0))
    k_eff = max(1, min(k_eff, U_all.shape[0]))
    if use_ivf_above is not None:
        dists, nbrs = gpu_batched_knn(U_query, U_all, k=k_eff, self_ref_pos=self_ref_pos, use_ivf_above=use_ivf_above, ivf_index=ivf_index)
    else:
        dists, nbrs = _gpu_batched_knn_exact(U_query, U_all, k=k_eff, self_ref_pos=self_ref_pos)
    sig = dists[:, k_eff // 2 : k_eff // 2 + 1].clamp(min=1e-4)
    kw = torch.exp(-0.5 * (dists / sig) ** 2)
    is_syn = (nbrs >= n_ref_obs).float()
    if obs_weights is None:
        eps_obs = 0.5 * (float(n_ref_obs) / float(max(n_syn, 1)))
        p_d = ((kw * is_syn).sum(dim=1) + 0.5) / (kw.sum(dim=1) + 0.5 + eps_obs)
        r = (p_d / (1.0 - p_d).clamp(min=1e-6)) * (float(n_ref_obs) / float(max(n_syn, 1)))
    else:
        n_eff_obs = float(obs_weights.sum().clamp(min=1.0).item())
        w_obs_n = obs_weights[nbrs.clamp(max=n_ref_obs - 1)]
        kw_syn = (kw * is_syn).sum(dim=1)
        kw_sng = (kw * (1.0 - is_syn) * w_obs_n).sum(dim=1)
        eps_obs = 0.5 * (n_eff_obs / float(max(n_syn, 1)))
        r = ((kw_syn + 0.5) / (kw_sng + eps_obs).clamp(min=1e-6)) * (n_eff_obs / float(max(n_syn, 1)))
    return torch.log(r.clamp(min=1e-6, max=1e6))

def _ratio_pair(obs, ref, synthetic, count, kc, pos, held, ivf, weights):
    """Share only the reference index. Each query bank keeps its own probe groups."""
    index = None
    if obs.device.type == "cpu" and ivf is not None and len(ref) + len(synthetic) > ivf:
        index = build_ivf_index(torch.cat((ref, synthetic)))
    measured = _knn_log_density_ratio(obs, ref, synthetic, kc, pos, ivf, weights, index)
    generated = _knn_log_density_ratio(synthetic[:count], ref, synthetic, kc, held, ivf, weights, index)
    return measured, generated


def _effective_axis_sd(Z_centered: torch.Tensor, mass: torch.Tensor | None = None) -> float:
    """Participation-ratio-normalized single-axis SD of centered coordinates."""
    var_d = (Z_centered**2).mean(dim=0) if mass is None else _mean_measure(Z_centered**2, mass)
    tot_v = float(var_d.sum().item())
    pr = (tot_v * tot_v) / max(float((var_d**2).sum().item()), 1e-8)
    return math.sqrt(max(tot_v / max(pr, 1.0), 1e-6))


def _mann_whitney_auc_se(a_neg: np.ndarray, a_pos: np.ndarray) -> tuple[float, float]:
    """Tie-exact Mann-Whitney AUC with conservative max(null, Hanley-McNeil) standard error."""
    n0 = len(a_neg)
    n1 = len(a_pos)
    if n0 == 0 or n1 == 0:
        return 0.5, 1.0
    x_sorted = np.sort(np.concatenate([a_neg.astype(np.float64), a_pos.astype(np.float64)]))
    pos64 = a_pos.astype(np.float64)
    lo = np.searchsorted(x_sorted, pos64, side="left")
    hi = np.searchsorted(x_sorted, pos64, side="right")
    auc = float((0.5 * (lo + hi + 1.0).sum() - 0.5 * n1 * (n1 + 1)) / (n0 * n1))
    var_null = (n0 + n1 + 1.0) / (12.0 * n0 * n1)
    q1 = auc / max(2.0 - auc, 1e-6)
    q2 = 2.0 * auc * auc / max(1.0 + auc, 1e-6)
    var_hm = max(
        0.0,
        (auc * (1.0 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / (n0 * n1),
    )
    return auc, math.sqrt(max(var_null, var_hm, 1e-12))




# Storage budget shared with the forward sparse product. Arithmetic is independent
# of how the input is partitioned: the unit belongs to the whole row block.
_SPARSE_WORK = 4_000_000


def _runs(n):
    for start in range(0, n, _SPARSE_WORK):
        yield slice(start, start + _SPARSE_WORK)


def _parts_sum(n, pieces, device):
    """Reduce regenerated (index, value) pieces with the same unit as _added.

    Absolute sum after quantization is bounded by 2**62 + number of terms / 2.
    No partial conversion to floating point, even for signed terms.
    """
    terms = 0
    largest = torch.zeros((), dtype=torch.float64, device=device)
    for _, value in pieces():
        if value.numel():
            terms += value.numel()
            largest = torch.maximum(largest, value.abs().max().double())
    unit = _unit(largest, terms)
    tally = torch.zeros(n, dtype=torch.long, device=device)
    for index, value in pieces():
        tally.scatter_add_(0, index.long(), torch.round(value.double() / unit).long())
    return tally.double() * unit


def _lineage_counts(rl, cl, vl, phi, weights, groups, n_groups, genes):
    def pieces():
        for part in _runs(len(vl)):
            row = rl[part].long()
            count = (vl[part].double() / float(phi)) * weights[row].double()
            yield groups[row] * genes + cl[part].long(), count

    return _parts_sum(n_groups * genes, pieces, vl.device).view(n_groups, genes)


def _detected_counts(rl, cl, vl, threshold, weights, genes):
    def pieces():
        for part in _runs(len(vl)):
            take = torch.nonzero(vl[part] >= threshold, as_tuple=True)[0]
            yield cl[part][take], weights[rl[part][take].long()]

    return _parts_sum(genes, pieces, vl.device)




def _occupied(r, v, n, threshold):
    """Row counts of true predicates; all integers are exactly representable."""
    counts = torch.zeros(n, dtype=torch.long, device=r.device)
    for part in _runs(len(v)):
        counts.scatter_add_(0, r[part].long(), (v[part] >= threshold).long())
    return counts


def _presence_rows(r, c, v, n_rows, threshold, gene_map, width):
    """Fill exactly the original binary panels, with no whole-sample selection."""
    if r.numel() > 1 and bool((r[1:] < r[:-1]).any().item()):
        order = torch.argsort(r, stable=True)
        r, c, v = r[order], c[order], v[order]
    block = 8192
    edge = torch.arange(0, n_rows, block, dtype=r.dtype, device=r.device)
    start = torch.searchsorted(r.contiguous(), edge).tolist() + [r.numel()]
    for k, row in enumerate(range(0, n_rows, block)):
        begin, end = start[k], start[k+1]
        if begin == end:
            continue
        stop = min(n_rows, row + block)
        panel = torch.zeros((stop - row, width), dtype=torch.float32, device=r.device)
        for a in range(begin, end, _SPARSE_WORK):
            part = slice(a, min(a + _SPARSE_WORK, end))
            mapped = gene_map[c[part]]
            keep = torch.nonzero((v[part] >= threshold) & (mapped >= 0), as_tuple=True)[0]
            panel[r[part][keep].long() - row, mapped[keep]] = 1.0
        yield row, stop, panel


def _fit_coexpr_exclusivity_stream(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    G: int,
    w_g: torch.Tensor | None,
    w_cell: torch.Tensor,
    device: torch.device,
    max_genes: int = 500,
):
    """Empirical-Bayes binary co-expression mutual-exclusivity model (streamed, constant memory)."""
    Nb = sample_end - sample_start
    if Nb < 15:
        return None
    w_tot = float(w_cell.sum().clamp(min=1.0).item())
    cnt_g = torch.zeros(G, dtype=torch.float64, device=device)
    thr = 0.5 * phi_val
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        start = r0 - sample_start
        cnt_g += _detected_counts(rl, cl, vl, thr, w_cell[start:start + r1 - r0], G)

    pg = (cnt_g / w_tot).float()
    sc_g = pg * (1.0 - pg) * (pg >= 0.01).float() * (pg <= 0.90).float()
    if w_g is not None and w_g.numel() == G:
        sc_g = sc_g * (w_g > 0).float()
    n_avail = int((sc_g > 0).sum().item())
    if n_avail < 10:
        return None
    H = min(max_genes, n_avail)
    sel = torch.argsort(sc_g.double(), descending=True, stable=True)[:H]
    g_map = torch.full((G,), -1, dtype=torch.long, device=device)
    g_map[sel] = torch.arange(H, dtype=torch.long, device=device)

    C = torch.zeros((H, H), dtype=torch.float64, device=device)
    w_sqrt = w_cell.sqrt()
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        first = r0 - sample_start
        for a, b, panel in _presence_rows(rl, cl, vl, r1-r0, thr, g_map, H):
            panel.mul_(w_sqrt[first+a:first+b, None])
            C += (panel.T @ panel).double()

    p_s = pg[sel].double().clamp(1e-6, 1.0 - 1e-6)
    p_ind = p_s[:, None] * p_s[None, :]
    p11_eb = (C + 5.0 * p_ind) / (w_tot + 5.0)
    W = torch.log(p_ind / p11_eb.clamp(min=1e-9)).clamp(min=0.0).float()
    W.fill_diagonal_(0.0)
    return g_map, H, W


def _eval_coexpr_exclusivity_stream(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    model,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate log1p mutual-exclusivity co-expression score over observed cells (streamed)."""
    Nb = sample_end - sample_start
    out = torch.zeros(Nb, dtype=torch.float32, device=device)
    if model is None:
        return out
    g_map, H, W = model
    thr = 0.5 * phi_val
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        first = r0 - sample_start
        for a, b, panel in _presence_rows(rl, cl, vl, r1-r0, thr, g_map, H):
            out[first+a:first+b] = 0.5 * ((panel @ W) * panel).sum(dim=1)
    return torch.log1p(out.clamp(min=0.0))


def _eval_coexpr_exclusivity_coo(
    r: torch.Tensor,
    c: torch.Tensor,
    v: torch.Tensor,
    n_rows: int,
    model,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate log1p mutual-exclusivity co-expression score on synthetic COO droplets."""
    out = torch.zeros(n_rows, dtype=torch.float32, device=device)
    if model is None or r.numel() == 0:
        return out
    g_map, H, W = model
    for a, b, panel in _presence_rows(r, c, v, n_rows, 0.5, g_map, H):
        out[a:b] = 0.5 * ((panel @ W) * panel).sum(dim=1)
    return torch.log1p(out.clamp(min=0.0))


def _fit_core_lineages(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    Z_b: torch.Tensor,
    G: int,
    s_ght_o: torch.Tensor,
    singlet_w: torch.Tensor,
    gen: torch.Generator,
    seed: int = 0,
    mass: torch.Tensor | None = None,
):
    """Fit harmonic-JSD-merged lineage profiles weighted by homotypic-core posterior,
    pruning clusters statistically indistinguishable from a 50/50 mixture of two larger clusters."""
    device = Z_b.device
    Nb = sample_end - sample_start
    if Nb < 25:
        return None

    w_core = (torch.sigmoid(-s_ght_o) * singlet_w).clamp(min=0.02)
    if mass is not None:
        w_core = (w_core * mass).float()
        M_raw = max(2, min(32, int(round(math.sqrt(max(float(mass.sum().item()), 1.0)) * 0.5))))
    else:
        M_raw = max(2, min(32, int(round(math.sqrt(Nb) * 0.5))))
    st = fast_kmeans_anchors(Z_b, M_raw, seed=seed)
    M_st = int(st.max().item()) + 1
    if M_st < 2:
        return None

    Y_st = torch.zeros((M_st, G), dtype=torch.float64, device=device)
    has_nz = False
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        has_nz = True
        rows = slice(r0 - sample_start, r1 - sample_start)
        Y_st += _lineage_counts(rl, cl, vl, phi_val, w_core[rows], st[rows], M_st, G)
    if not has_nz:
        return None

    lin, M_lin = _merge_from_counts_matrix(Y_st, st, M_st)
    if M_lin < 2:
        return None

    Y_mg = torch.zeros((M_lin, G), dtype=torch.float64, device=device)
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        rows = slice(r0 - sample_start, r1 - sample_start)
        Y_mg += _lineage_counts(rl, cl, vl, phi_val, w_core[rows], lin[rows], M_lin, G)

    # Prune doublet-bridge clusters matching a 50/50 mixture of two larger clusters
    # under the exact same unequal-depth harmonic JSD null used by _merge_from_counts_matrix.
    if M_lin >= 3:
        g_tot = Y_mg.sum(dim=0)
        act_g = torch.nonzero(g_tot >= 5.0, as_tuple=False).squeeze(-1)
        if int(act_g.numel()) > 0:
            Y_sub = Y_mg[:, act_g].cpu().numpy()
            L_sub = Y_sub.sum(axis=1)
            n_g = Y_sub.shape[1]
            P_sub = (Y_sub + 1e-6) / np.maximum(L_sub[:, None] + 1e-6 * n_g, 1.0)
            keep_c = np.ones(M_lin, dtype=bool)
            # Test smallest clusters first so genuine larger parent lineages remain intact
            for c in np.argsort(L_sub):
                if int(keep_c.sum()) <= 2:
                    break
                if L_sub[c] <= 1.0:
                    keep_c[c] = False
                    continue
                pc = P_sub[c]
                lc = float(L_sub[c])
                alive = [k for k in range(M_lin) if keep_c[k] and k != c and L_sub[k] > lc]
                if len(alive) < 2:
                    continue
                is_bridge = False
                for ia in range(len(alive)):
                    c1 = alive[ia]
                    p1 = P_sub[c1]
                    l1 = float(L_sub[c1])
                    y1 = Y_sub[c1]
                    for ib in range(ia + 1, len(alive)):
                        c2 = alive[ib]
                        pm = 0.5 * (p1 + P_sub[c2])
                        mid = 0.5 * (pc + pm)
                        d_jsd = float(0.5 * (np.sum(pc * np.log(pc / mid)) + np.sum(pm * np.log(pm / mid))))
                        df = max(float(np.sum((Y_sub[c] + 0.5 * (y1 + Y_sub[c2])) >= 5.0)) - 1.0, 1.0)
                        harm = (1.0 / lc + 0.25 / l1 + 0.25 / float(L_sub[c2])) / 8.0
                        if d_jsd <= (df + 3.0 * math.sqrt(2.0 * df)) * harm + 0.025:
                            is_bridge = True
                            break
                    if is_bridge:
                        break
                if is_bridge:
                    keep_c[c] = False
            if int(keep_c.sum()) >= 2 and not bool(keep_c.all()):
                keep_t = torch.as_tensor(keep_c, dtype=torch.bool, device=device)
                Y_mg = Y_mg[keep_t]
                M_lin = int(Y_mg.shape[0])

    p_bulk = (Y_mg.sum(dim=0) / Y_mg.sum().clamp(min=1.0)).float()
    P_mg = ((Y_mg.float() + 10.0 * p_bulk[None, :]) / (Y_mg.sum(dim=1, keepdim=True).float() + 10.0)).clamp(min=1e-9)
    logP1 = torch.log(P_mg)
    pair_i, pair_j, pairs = [], [], []
    for c1 in range(M_lin):
        for c2 in range(c1 + 1, M_lin):
            pair_i.append(c1)
            pair_j.append(c2)
            pairs.append(torch.log((0.5 * P_mg[c1] + 0.5 * P_mg[c2]).clamp(min=1e-9)))
    logP2 = torch.stack(pairs, dim=0)
    pair_i_t = torch.tensor(pair_i, dtype=torch.long, device=device)
    pair_j_t = torch.tensor(pair_j, dtype=torch.long, device=device)
    return P_mg, logP1, logP2, pair_i_t, pair_j_t

def _row_offsets(row, size):
    """Locate contiguous runs in an ordered row array, including empty rows."""
    return torch.searchsorted(row.contiguous(), torch.arange(size + 1, dtype=row.dtype, device=row.device))


def _row_sums(terms, ptr):
    """Sum a temporary array in the same integer units as the scatter reduction."""
    if terms.device.type != "cpu":
        return _segment_totals(terms, ptr)
    # Both extrema suffice for the shared unit. This consumes only temporaries.
    lo, hi = torch.aminmax(terms)
    unit = _unit(torch.stack((lo, hi)), len(terms))
    # On a short run, even the largest possible sum of absolute rounded
    # integers fits in a binary64 mantissa.  Accumulate in place there; very
    # long rows keep the integer path. +0 restores the integer sum's zero sign.
    widest = int(np.diff(ptr).max())
    largest = round(max(abs(float(lo)), abs(float(hi))) / unit)
    vals = terms.div_(unit).round_()
    dtype = np.float64 if widest * largest <= 1 << 53 else np.int64
    if dtype == np.int64:
        vals = vals.long()
    nonempty = ptr[:-1] != ptr[1:]
    total = np.zeros(len(ptr) - 1, dtype=dtype)
    total[nonempty] = np.add.reduceat(vals.numpy(), ptr[:-1][nonempty])
    return torch.from_numpy(total).double().add_(0.0).mul_(unit)


def _score_llr_block(
    rc: torch.Tensor,
    cc: torch.Tensor,
    vc: torch.Tensor,
    n_c: int,
    G: int,
    P_mg: torch.Tensor,
    logP1: torch.Tensor,
    logP2: torch.Tensor,
    pair_i_t: torch.Tensor,
    pair_j_t: torch.Tensor,
    top_k: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact profile-alpha 2-lineage Poisson mixture LLR over top-k coarse 50/50 candidate pairs (chunked & deterministic)."""
    if rc.numel() > 1 and not bool((rc[1:] >= rc[:-1]).all().item()):
        order = torch.argsort(rc, stable=True)
        rc, cc, vc = rc[order], cc[order], vc[order]
    out = torch.empty(n_c, dtype=torch.float32, device=device)
    starts = _row_offsets(rc, n_c)
    n_pairs = int(logP2.shape[0])
    tk = min(top_k, n_pairs)
    scratch = None
    if device.type == 'cpu':
        # Reuse one set of event vectors across all sparse products, across
        # proposals and across Newton steps. Keep the original solve width
        # and the global dyadic units of every block.
        cuts = torch.cat((starts[:-1:4096], starts[-1:]))
        extent = int(cuts.diff().max()) if n_c else 0
        scratch = P_mg.new_empty((6, extent), dtype=torch.float64)
        flat = P_mg.contiguous().view(-1).double()
    for b0 in range(0, n_c, 4096):
        b1_idx = min(n_c, b0 + 4096)
        p0, p1 = int(starts[b0].item()), int(starts[b1_idx].item())
        nc_s = b1_idx - b0
        if p1 <= p0:
            out[b0:b1_idx] = 0.0
            continue
        offset = starts[b0:b1_idx + 1] - p0
        if scratch is None:
            r_s = rc[p0:p1].long() if b0 == 0 else rc[p0:p1].long() - b0
            c_s = cc[p0:p1].long()
            vcd = vc[p0:p1].double()
            mix = gradient = None
        else:
            row, vcd, p1_nz, dp_nz, mix, gradient = scratch[:, :p1 - p0]
            r_s = row.view(torch.long).copy_(rc[p0:p1]).sub_(b0)
            c_s = cc[p0:p1]
            vcd.copy_(vc[p0:p1])
        Xt = _build_int32_csr_forward(r_s.int(), c_s.int(), vcd, nc_s, G, crow=offset.int())
        if device.type == "cpu":
            offset = offset.numpy()
        b1 = _csr_mm(Xt, logP1.double().T).max(dim=1).values.float()
        top_v = torch.full((nc_s, tk), -1e30, dtype=torch.float64, device=device)
        top_i = torch.zeros((nc_s, tk), dtype=torch.long, device=device)
        for s0 in range(0, n_pairs, 64):
            s1 = min(n_pairs, s0 + 64)
            mm = _csr_mm(Xt, logP2[s0:s1].double().T)
            vv, vi = torch.topk(mm, k=min(tk, int(mm.shape[1])), dim=1)
            top_v, sel = torch.topk(torch.cat([top_v, vv], dim=1), k=tk, dim=1)
            top_i = torch.gather(torch.cat([top_i, vi + s0], dim=1), 1, sel)
        best_v = top_v[:, 0].double()
        del Xt
        for ki in range(tk):
            ci = top_i[:, ki]
            if scratch is None:
                p1_nz = P_mg[pair_i_t[ci][r_s], c_s].double()
                dp_nz = P_mg[pair_j_t[ci][r_s], c_s].double().sub_(p1_nz)
            else:
                # Before the first gradient, its storage holds one linear
                # address per event. Each profile is read exactly once.
                addr = gradient.view(torch.long)
                for indices, target in ((pair_i_t, p1_nz), (pair_j_t, dp_nz)):
                    torch.take(indices[ci].mul_(G), r_s, out=addr).add_(c_s)
                    torch.take(flat, addr, out=target)
                dp_nz.sub_(p1_nz)
            alpha = torch.full((nc_s,), 0.5, dtype=torch.float64, device=device)

            def probability():
                a = torch.take(alpha, r_s, out=mix) if mix is not None else alpha[r_s]
                return a.mul_(dp_nz).add_(p1_nz).clamp_(min=1e-9)

            for _ in range(4):
                if scratch is None:
                    pmix = alpha[r_s].mul_(dp_nz).add_(p1_nz).clamp_(min=1e-9)
                    ratio = dp_nz / pmix
                    del pmix
                    first = vcd * ratio
                    hess = _row_sums(ratio.mul_(first), offset)
                else:
                    ratio = torch.div(dp_nz, probability(), out=mix)
                    first = torch.mul(vcd, ratio, out=gradient)
                    hess = _row_sums(torch.mul(first, ratio, out=mix), offset)
                grad = _row_sums(first, offset)
                del ratio, first
                alpha = (alpha + (grad / hess.clamp(min=1e-6)).clamp(-0.3, 0.3)).clamp(0.05, 0.95)
            ll2_prof = _row_sums(probability().log_().mul_(vcd), offset)
            best_v = torch.maximum(best_v, ll2_prof)
        out[b0:b1_idx] = (best_v.float() - b1).clamp(min=0.0)
    return out


def _eval_llr_stream(
    mat: RowBlockMatrix,
    phi_val: float,
    sample_start: int,
    sample_end: int,
    L_b: torch.Tensor,
    G: int,
    lin_pack,
    device: torch.device,
    top_k: int = 1,
) -> torch.Tensor:
    """Evaluate profile-alpha 2-lineage LLR log1p(max(0, LL2 - LL1) / sqrt(L)) over observed cells."""
    Nb = sample_end - sample_start
    out = torch.zeros(Nb, dtype=torch.float32, device=device)
    if lin_pack is None:
        return out
    P_mg, logP1, logP2, pair_i_t, pair_j_t = lin_pack
    cell_blk = 4096
    for r0, r1, rl, cl, vl in mat.iter_row_range(sample_start, sample_end):
        if rl.numel() == 0:
            continue
        n_sh = r1 - r0
        ve = vl / phi_val
        starts = _row_offsets(rl, n_sh)
        for c0 in range(0, n_sh, cell_blk):
            c1_e = min(n_sh, c0 + cell_blk)
            p0, p1_e = int(starts[c0].item()), int(starts[c1_e].item())
            if p1_e <= p0:
                continue
            g0 = (r0 - sample_start) + c0
            g1 = (r0 - sample_start) + c1_e
            out[g0:g1] = _score_llr_block(
                rl[p0:p1_e].long() - c0,
                cl[p0:p1_e].long(),
                ve[p0:p1_e],
                c1_e - c0,
                G,
                P_mg,
                logP1,
                logP2,
                pair_i_t,
                pair_j_t,
                top_k,
                device,
            )
    return torch.log1p(out / torch.sqrt(L_b.clamp(min=1.0)))


def _eval_llr_coo(
    r: torch.Tensor,
    c: torch.Tensor,
    v: torch.Tensor,
    n_rows: int,
    L: torch.Tensor,
    G: int,
    lin_pack,
    device: torch.device,
    top_k: int = 1,
) -> torch.Tensor:
    """Evaluate profile-alpha 2-lineage LLR identically on synthetic COO droplets."""
    out = torch.zeros(n_rows, dtype=torch.float32, device=device)
    if lin_pack is None or r.numel() == 0:
        return out
    P_mg, logP1, logP2, pair_i_t, pair_j_t = lin_pack
    rl_l = r
    if rl_l.numel() > 1 and bool((rl_l[1:] < rl_l[:-1]).any().item()):
        ord_r = torch.argsort(rl_l, stable=True)
        rl, cl, vl = rl_l[ord_r], c[ord_r], v[ord_r]
    else:
        rl, cl, vl = rl_l, c, v
    starts = _row_offsets(rl, n_rows)
    cell_blk = 4096
    for c0 in range(0, n_rows, cell_blk):
        c1_e = min(n_rows, c0 + cell_blk)
        p0, p1_e = int(starts[c0].item()), int(starts[c1_e].item())
        if p1_e <= p0:
            continue
        out[c0:c1_e] = _score_llr_block(
            rl[p0:p1_e] - c0,
            cl[p0:p1_e] if device.type == "cpu" else cl[p0:p1_e].long(),
            vl[p0:p1_e],
            c1_e - c0,
            G,
            P_mg,
            logP1,
            logP2,
            pair_i_t,
            pair_j_t,
            top_k,
            device,
        )
    return torch.log1p(out / torch.sqrt(L.clamp(min=1.0)))


def _calibrate_bls_in_support(
    r_obs_raw: np.ndarray,
    r_syn_raw: np.ndarray,
    r_post: np.ndarray,
    c_sup: float = 1.0,
    sep_sp: float = 1.0,
    w_het: float | None = None,
    r_obs_views_only: np.ndarray | None = None,
    observed_mass: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-interior Blanchard-Lee-Scott (2010) PU mixture-proportion calibration.

    Uses ``r_obs_raw`` and ``r_syn_raw`` to estimate the smoothly regularized adaptive BLS
    prevalence bound ``pi_eff`` at ``t* = max(2.0, q_25(r_syn_raw))`` and maps ``r_post`` to
    posterior doublet probabilities (legacy ``c_sup`` and ``sep_sp`` kwargs are retained for API compatibility).
    """
    w_eff = float(np.clip(w_het, 0.0, 1.0)) if w_het is not None else 1.0
    return _calibrate_continuous_bls(
        r_post,
        r_syn_raw,
        w_het=w_eff,
        r_obs_views_only=r_obs_views_only,
        r_obs_tail=r_obs_raw,
        observed_mass=observed_mass,
    )


def _calibrate_continuous_bls(
    r_post_obs: np.ndarray,
    r_post_syn: np.ndarray,
    w_het: float,
    r_obs_views_only: np.ndarray | None = None,
    r_obs_tail: np.ndarray | None = None,
    observed_mass: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Continuous adaptive BLS calibration on r_post with smooth quadratic support regularization.

    Evaluates the distribution-free BLS upper-tail bound at ``t* = max(2.0, q_25(r_post_syn))``,
    regularized smoothly via ``p_obs_ge * p_syn_ge / (p_syn_ge**2 + 0.05**2)`` so ``pi_bls``
    vanishes continuously as ``p_syn_ge -> 0``.

    Posterior mapping:
      - Warmup Pass 1 (unweighted observed kNN denominator, ``r_obs_views_only`` provided):
        applies the unweighted PU identity ``clip(pi_eff * r_ov, 0, 1)`` directly to observed-
        denominator kNN views (``r_loc``, ``r_glb``, ``r_sp``) without mixing denominator scales.
      - Singlet-weighted passes (``r_obs_views_only is None``, denominator ``q_w ~= p_0``):
        Bayes posterior ``pi_eff * r_post / ((1 - pi_eff) + pi_eff * r_post)``.
    """
    no, ns = len(r_post_obs), len(r_post_syn)
    if no < 5 or ns < 5 or w_het <= 1e-6 or (r_obs_tail is not None and len(r_obs_tail) < 5):
        return np.zeros(no, dtype=np.float32), 0.0
    ro = np.maximum(r_post_obs.astype(np.float64), 0.0)
    rt = ro if r_obs_tail is None else np.maximum(r_obs_tail.astype(np.float64), 0.0)
    rs = np.maximum(r_post_syn.astype(np.float64), 0.0)
    t_star = max(2.0, float(np.quantile(rs, 0.25)))
    p_syn_ge = float((rs >= t_star).mean())
    p_obs_ge = float((rt >= t_star).mean()) if observed_mass is None else float(np.average(rt >= t_star, weights=observed_mass))
    if p_syn_ge <= 0.0 or p_obs_ge <= 0.0:
        return np.zeros(no, dtype=np.float32), 0.0
    pi_bls = float(np.clip((p_obs_ge * p_syn_ge) / (p_syn_ge * p_syn_ge + 0.05 * 0.05), 0.0, 0.45))
    pi_eff = float(np.clip(float(w_het) * pi_bls, 0.0, 0.45))
    if pi_eff <= 1e-6:
        return np.zeros(no, dtype=np.float32), 0.0
    if r_obs_views_only is not None:
        r_ov = np.maximum(r_obs_views_only.astype(np.float64), 0.0)
        prob = np.clip(pi_eff * r_ov, 0.0, 1.0).astype(np.float32)
    else:
        prob = ((pi_eff * ro) / np.maximum((1.0 - pi_eff) + pi_eff * ro, 1e-30)).astype(np.float32)
    return prob, float(pi_eff)




def _median_measure(x: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """Weighted lower quantile median over arbitrary non-negative measure mass."""
    order = torch.argsort(x, dim=-1, stable=True)
    values = x.gather(-1, order)
    weight = mass.gather(-1, order).double()
    cdf = weight.cumsum(-1)
    tot = cdf[..., -1:].clamp_min(1e-30)
    at = (cdf < (tot / 2.0)).sum(-1, keepdim=True).clamp(max=x.shape[-1] - 1)
    return values.gather(-1, at).squeeze(-1)


def _mean_measure(x: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    weight = mass / mass.sum().clamp_min(1e-30)
    shape = (len(mass),) + (1,) * (x.ndim - 1)
    return (weight.view(shape) * x).sum(dim=0).to(x.dtype)


def _second_parent(occupancy: torch.Tensor, first: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    cdf = np.cumsum(occupancy.detach().double().cpu().numpy())
    cdf_t = torch.as_tensor(np.r_[0.0, cdf], device=first.device)
    left = cdf_t[first]
    held = cdf_t[first + 1] - left
    width = (cdf_t[-1] - held).clamp_min(1e-30)
    u = torch.rand(len(first), dtype=torch.float64, device=first.device, generator=gen)
    target = u * width
    shifted = torch.where(target < left, target, target + held)
    j = torch.searchsorted(cdf_t[1:], shifted, right=True).clamp(max=len(occupancy) - 1)
    same = j == first
    if bool(same.any().item()):
        j = torch.where(same, (first + 1) % len(occupancy), j)
    return j


def _mass_sphere(Z: torch.Tensor, L: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    w = occupancy.double()
    r = w.sqrt()[:, None]
    U = L.double().clamp(min=1.0)
    A = torch.stack((U.sqrt(), U.log()), dim=1)
    C = A - _mean_measure(A, w)
    B = torch.cat((torch.ones_like(r), C / _mean_measure(C.square(), w).sqrt().clamp_min(1e-4)), dim=1)
    P, s, V = torch.linalg.svd(B * r, full_matrices=False)
    take = s > (1e-10 * s[0].clamp(min=1.0))
    F = Z.double()
    Q = (F - ((B @ V[take].T) / s[take]) @ (P[:, take].T @ (r * F))).to(Z.dtype)
    if Q.shape[1] == 1:
        return Q / _mean_measure(Q.square(), w).sqrt().clamp_min(1e-6)
    return Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-6)


def _rank_measure(negative: np.ndarray, positive: np.ndarray, mass: torch.Tensor) -> tuple[float, float]:
    weights = mass.detach().double().cpu().numpy()
    order = np.argsort(negative, kind="stable")
    cdf = np.r_[0.0, np.cumsum(weights[order])]
    n0, n1 = max(float(cdf[-1]), 1e-12), max(len(positive), 1)
    tab = negative[order]
    lo = np.searchsorted(tab, positive, side="left")
    hi = np.searchsorted(tab, positive, side="right")
    auc = float(np.sum(0.5 * (cdf[lo] + cdf[hi])) / (n0 * n1))
    var_null = (n0 + n1 + 1.0) / (12.0 * n0 * n1)
    q1 = auc / max(2.0 - auc, 1e-12)
    q2 = 2.0 * auc * auc / max(1.0 + auc, 1e-12)
    var_hm = max(0.0, (auc * (1.0 - auc) + (n1 - 1.0) * (q1 - auc * auc) + (n0 - 1.0) * (q2 - auc * auc)) / (n0 * n1))
    return auc, math.sqrt(max(var_null, var_hm, 1e-12))


def score_doublets_nb_pu(
    mat: RowBlockMatrix,
    phi_s: torch.Tensor,
    spec_state: dict,
    sample_starts: np.ndarray,
    n_samples: int,
    G: int,
    n_passes: int = 3,
    seed: int = 0,
    occupancy: torch.Tensor | None = None,
):
    """Per-capture-channel count-physics PU doublet scoring in strictly O(nnz)."""
    device = mat.device
    Z_obs_all = spec_state["Z"]
    L_obs_all = spec_state["L"]
    w_g = spec_state.get("w_g")
    N = Z_obs_all.shape[0]

    dbl_prob_all = torch.zeros(N, dtype=torch.float32, device=device)
    log_bf_all = torch.zeros(N, dtype=torch.float32, device=device)
    pi_d_sample = torch.zeros(n_samples, dtype=torch.float32, device=device)

    # Per-cell detected gene counts (>= 0.5 effective molecules; PCR-scale and fractional-EM invariant)
    ng_all = torch.zeros(N, dtype=torch.float64, device=device)
    for s_i in range(n_samples):
        st_i, en_i = int(sample_starts[s_i]), int(sample_starts[s_i + 1])
        thr_i = 0.5 * float(phi_s[s_i].item())
        for r0, r1, rl, cl, vl in mat.iter_row_range(st_i, en_i):
            if rl.numel() > 0:
                ng_all[r0:r1] += _occupied(rl, vl, r1 - r0, thr_i).double()
    ng_all = ng_all.float().clamp(min=1.0)

    for s in range(n_samples):
        st, en = int(sample_starts[s]), int(sample_starts[s + 1])
        Nb = en - st
        if Nb < 3:
            continue

        phi_val = float(phi_s[s].item())
        Z_b = Z_obs_all[st:en]
        L_b = L_obs_all[st:en]
        ng_b = ng_all[st:en]
        mass = occupancy[st:en].double() if occupancy is not None else None
        mass_np = mass.cpu().numpy() if mass is not None else None
        if mass is not None:
            ref_size = max(1, math.ceil(float(mass.sum().item())))
            n_syn_full = min(ref_size * 2, 40_000)
            k_nn = max(15, min(60, int(round(math.sqrt(ref_size))))) if Nb >= 16 else max(3, Nb - 1)
        else:
            n_syn_full = min(Nb * 2, 40_000)
            k_nn = max(15, min(60, int(round(math.sqrt(Nb))))) if Nb >= 16 else max(3, Nb - 1)
        gen = torch.Generator(device=device)
        _l_sig = int.from_bytes(hashlib.blake2b(np.sort(np.round(L_b.detach().cpu().numpy() * phi_val).astype(np.float32)).tobytes(), digest_size=4).digest(), 'little')
        gen.manual_seed(int((seed + 19 + _l_sig) & 0x7FFFFFFF))

        ls_obs = torch.log(L_b.clamp(min=1.0))

        # Constant-memory reference pool for large capture channels
        if mass is None and Nb > 40_000:
            ref_sub = torch.randperm(Nb, device=device, generator=gen)[:40_000]
            Z_b_ref = Z_b[ref_sub]
            L_b_ref = L_b[ref_sub]
            ls_ref = ls_obs[ref_sub]
            mass_ref = None
            self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
            self_pos[ref_sub] = torch.arange(ref_sub.numel(), dtype=torch.long, device=device)
            ivf_thr = 50_000
        elif mass is not None and Nb > 80_000:
            occ_idx = torch.nonzero(mass >= 0.5, as_tuple=False).view(-1)
            if occ_idx.numel() >= 40_000:
                ref_sub = occ_idx[torch.randperm(occ_idx.numel(), device=device, generator=gen)[:40_000]]
            else:
                bg_idx = torch.nonzero(mass < 0.5, as_tuple=False).view(-1)
                n_bg = min(40_000 - int(occ_idx.numel()), int(bg_idx.numel()))
                bg_take = bg_idx[torch.randperm(bg_idx.numel(), device=device, generator=gen)[:n_bg]]
                ref_sub = torch.cat([occ_idx, bg_take], dim=0)
            Z_b_ref = Z_b[ref_sub]
            L_b_ref = L_b[ref_sub]
            ls_ref = ls_obs[ref_sub]
            mass_ref = mass[ref_sub]
            self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
            self_pos[ref_sub] = torch.arange(ref_sub.numel(), dtype=torch.long, device=device)
            ivf_thr = 50_000
        else:
            ref_sub = None
            Z_b_ref = Z_b
            L_b_ref = L_b
            ls_ref = ls_obs
            mass_ref = mass
            self_pos = torch.arange(Nb, dtype=torch.long, device=device)
            ivf_thr = None
        n_ref = int(Z_b_ref.shape[0])
        k_hom = max(2, min(15, n_ref - 1))

        # Centered and square-root spectrally whitened coordinates
        if mass_ref is None:
            z_mean = Z_b_ref.mean(dim=0, keepdim=True)
            z_sd = ((Z_b_ref - z_mean) ** 2).mean(dim=0).sqrt().clamp(min=1e-4)
        else:
            z_mean = _mean_measure(Z_b_ref, mass_ref)[None]
            z_sd = _mean_measure((Z_b_ref - z_mean) ** 2, mass_ref).sqrt().clamp(min=1e-4)
        z_sqrt_sd = z_sd.sqrt()
        Z0_obs = Z_b - z_mean
        Z0_ref = Z_b_ref - z_mean
        Zw_obs = Z0_obs / z_sqrt_sd
        Zw_ref = Z0_ref / z_sqrt_sd
        s0_axis = _effective_axis_sd(Z0_ref, mass_ref)
        sw_axis = _effective_axis_sd(Zw_ref, mass_ref)

        # Depth-adjusted gene-richness residual
        X_dm = torch.stack([torch.ones_like(ls_ref), ls_ref, ls_ref * ls_ref], dim=1)
        ng_ref = ng_b[ref_sub] if ref_sub is not None else ng_b
        if mass_ref is None:
            coef_rich = torch.linalg.lstsq(X_dm, torch.log(ng_ref)[:, None]).solution[:, 0]
        else:
            root = (mass_ref / mass_ref.sum().clamp_min(1e-30)).sqrt().to(X_dm.dtype)[:, None]
            coef_rich = torch.linalg.lstsq(root * X_dm, root * torch.log(ng_ref)[:, None]).solution[:, 0]
        rich_obs = torch.log(ng_b) - (coef_rich[0] + coef_rich[1] * ls_obs + coef_rich[2] * ls_obs * ls_obs)
        rich_ref = rich_obs[ref_sub] if ref_sub is not None else rich_obs
        if mass_ref is None:
            r_mad = float((torch.median(torch.abs(rich_ref - torch.median(rich_ref))) * 1.4826).clamp(min=0.05).item())
        else:
            r_mad = float((_median_measure(torch.abs(rich_ref - _median_measure(rich_ref, mass_ref)), mass_ref) * 1.4826).clamp(min=0.05).item())

        # Local neighbors for paired homotypic synthetic control and initial local depth
        sp_ref = torch.arange(n_ref, dtype=torch.long, device=device)
        _, nbr_ref_all = _gpu_batched_knn_exact(Z_b_ref, Z_b_ref, k=min(max(k_nn, k_hom), n_ref - 1), self_ref_pos=sp_ref)
        nbr_hom = nbr_ref_all[:, :k_hom]
        if ref_sub is None:
            nb_lo_init = nbr_ref_all[:, : min(k_nn, n_ref - 1)]
        else:
            _, nb_lo_init = _gpu_batched_knn_exact(Z_b, Z_b_ref, k=min(k_nn, n_ref), self_ref_pos=self_pos)

        # Per-pass synthetic budgets: compact warm-up on pass 1, full n_syn_full on final pass;
        # depth-thinned paired control capped at 12,000 for bounded thinning/projection cost.

        # Deterministic micro-state partition of Z_b_ref for exact cross-state heterotypic parent sampling
        m_bal = min(max(int(Z_b_ref.shape[1]) + 2, 6), max(2, n_ref // 20))
        c_ref = fast_kmeans_anchors(Z_b_ref, m_bal, seed=seed)
        c_ord = torch.argsort(c_ref, stable=True)
        c_sorted = c_ref[c_ord]
        c_sizes = torch.bincount(c_sorted, minlength=m_bal)
        c_ends = torch.cumsum(c_sizes, dim=0)
        c_starts = c_ends - c_sizes
        n_c_nonempty = int((c_sizes > 0).sum().item())

        singlet_w_b = torch.ones(Nb, dtype=torch.float32, device=device)
        score_obs = torch.zeros(Nb, dtype=torch.float32, device=device)
        prob_b = np.zeros(Nb, dtype=np.float32)
        pi_hat = 0.0
        w_het = 0.0

        _rp_acc = None
        _rpg_list: list[torch.Tensor] = []
        n_warmup = max(0, n_passes - 1)
        n_rep = _PASS2_MC_REPS if n_passes > 1 else 1
        for _step in range(n_warmup + n_rep):
            it = _step if _step < n_warmup else n_warmup
            is_final_pass = it == (n_passes - 1)
            n_syn = n_syn_full if (it == n_passes - 1) else min(n_syn_full, 16_000)
            n_thin = min(n_syn, 12_000)
            kc = min(k_nn, n_ref + n_syn - 1)
            kc_sp = min(k_nn * 3, max(3, (n_ref + n_thin) // 2), n_ref + n_thin - 1)
            kc_gh = min(k_nn, 2 * n_thin - 1)
            n_s_eval = min(n_thin, 4000)
            syn_self = torch.arange(n_ref, n_ref + n_s_eval, dtype=torch.long, device=device)

            w_ref = singlet_w_b[ref_sub] if ref_sub is not None else singlet_w_b
            if mass_ref is not None:
                w_ref = w_ref * mass_ref
            p_w = w_ref / w_ref.sum().clamp(min=1e-8)
            p1_r = safe_multinomial(p_w, n_syn, generator=gen)
            if n_c_nonempty >= 2:
                # Smooth C^inf collision-compensated mixture: draw p2 ~ (1 - p_hom^2)*p_w + p_hom^2*(p_w | c(p2) != c(p1))
                # Zero thresholds: preserves ~99% natural pairing on balanced tissues while eliminating 96%^2 homotypic collapse!
                cw = torch.zeros(m_bal, dtype=torch.float64, device=device)
                cw.scatter_add_(0, c_ref, p_w.double())
                if int((cw > 0.0).sum().item()) >= 2:
                    p_hom_cur = float((cw * cw).sum().item())
                    alpha_cross = p_hom_cur * p_hom_cur
                    c1 = c_ref[p1_r]
                    off_p = cw[None, :].expand(m_bal, m_bal).clone()
                    off_p.fill_diagonal_(0.0)
                    off_s = off_p.sum(dim=1, keepdim=True)
                    off_p = torch.where(off_s > 0.0, off_p / off_s.clamp_min(1e-30), cw[None, :])
                    mix_p = (1.0 - alpha_cross) * cw[None, :] + alpha_cross * off_p
                    cdf_c = torch.cumsum(mix_p, dim=1)
                    cdf_c[:, -1] = 1.0
                    u_c = torch.rand(n_syn, dtype=torch.float64, device=device, generator=gen)
                    c2 = torch.searchsorted(cdf_c[c1].contiguous(), u_c[:, None]).squeeze(1).clamp(max=m_bal - 1)
                    w_ord_c = p_w[c_ord].double()
                    c_pref = torch.cumsum(w_ord_c, dim=0)
                    c_base = torch.where(c_starts > 0, c_pref[(c_starts - 1).clamp_min(0)], torch.zeros_like(c_starts, dtype=torch.float64))
                    c_tot = (c_pref[(c_ends - 1).clamp_min(0)] - c_base).clamp_min(0.0)
                    u_in = torch.rand(n_syn, dtype=torch.float64, device=device, generator=gen)
                    tgt = c_base[c2] + u_in * c_tot[c2]
                    pos_in = torch.searchsorted(c_pref, tgt).clamp(min=c_starts[c2], max=(c_ends[c2] - 1).clamp_min(0))
                    p2g_r = c_ord[pos_in]
                else:
                    p2g_r = safe_multinomial(p_w, n_syn, generator=gen) if mass_ref is None else _second_parent(w_ref, p1_r, gen)
            else:
                p2g_r = safe_multinomial(p_w, n_syn, generator=gen) if mass_ref is None else _second_parent(w_ref, p1_r, gen)
            if bool((p2g_r == p1_r).any().item()):
                pos_w = torch.nonzero(p_w > 0.0, as_tuple=False).squeeze(1)
                if pos_w.numel() >= 2:
                    pos_rank = torch.searchsorted(pos_w, p2g_r).clamp(max=int(pos_w.numel()) - 1)
                    alt_p2 = pos_w[(pos_rank + 1) % int(pos_w.numel())]
                    p2g_r = torch.where(p2g_r == p1_r, alt_p2, p2g_r)
                else:
                    p2g_r = torch.where(p2g_r == p1_r, (p2g_r + 1) % n_ref, p2g_r)
            p1_t = p1_r[:n_thin]
            if mass_ref is None:
                w_nbr = w_ref[nbr_hom[p1_t]].clamp(min=1e-6)
            else:
                w_nbr = w_ref[nbr_hom[p1_t]]
                w_nbr = torch.where(w_nbr.sum(dim=1, keepdim=True) > 0.0, w_nbr, torch.ones_like(w_nbr))
            cdf = torch.cumsum(w_nbr / w_nbr.sum(dim=1, keepdim=True).clamp_min(1e-30), dim=1)
            ch = (torch.rand((n_thin, 1), device=device, generator=gen) > cdf).sum(dim=1).clamp(max=k_hom - 1)
            p2h_t = nbr_hom[p1_t, ch]

            if ref_sub is not None:
                p1_loc, p2g_loc, p2h_loc = ref_sub[p1_r], ref_sub[p2g_r], ref_sub[p2h_t]
            else:
                p1_loc, p2g_loc, p2h_loc = p1_r, p2g_r, p2h_t

            r_syn, c_syn, v_syn = _build_synthetic_doublet_coo_from_sample(
                mat, phi_val, st, en, p1_loc, p2g_loc, n_syn, G
            )
            Z_syn_full, L_syn_full = project_anscombe_nb_frozen(r_syn, c_syn, v_syn, n_syn, spec_state)


            # Paired depth-matched binomial thinning (shared target depths cancel Monte Carlo depth noise)
            idx_t = torch.randint(0, n_ref, (n_thin,), device=device, generator=gen) if mass_ref is None else safe_multinomial(mass_ref, n_thin, generator=gen)
            L_tgt = L_b_ref[idx_t]
            if n_thin < n_syn:
                m_th = slice(None, int(torch.searchsorted(r_syn, n_thin)))
                r_gs, c_gs, v_gs = r_syn[m_th], c_syn[m_th], v_syn[m_th]
            else:
                r_gs, c_gs, v_gs = r_syn, c_syn, v_syn
            r_gt, c_gt, v_gt = _binomial_thin_to_targets(r_gs, c_gs, v_gs, n_thin, L_tgt, gen)
            Z_gt, L_gt = project_anscombe_nb_frozen(r_gt, c_gt, v_gt, n_thin, spec_state)
            del r_gt, c_gt, v_gt, r_gs, c_gs, v_gs
            r_hom, c_hom, v_hom = _build_synthetic_doublet_coo_from_sample(
                mat, phi_val, st, en, p1_loc[:n_thin], p2h_loc, n_thin, G
            )
            r_ht, c_ht, v_ht = _binomial_thin_to_targets(r_hom, c_hom, v_hom, n_thin, L_tgt, gen)
            Z_ht, L_ht = project_anscombe_nb_frozen(r_ht, c_ht, v_ht, n_thin, spec_state)
            del r_ht, c_ht, v_ht, r_hom, c_hom, v_hom

            # Depth-thinned heterotypic-vs-homotypic density ratio log(p_glob_thin / p_hom_thin).
            # Querying unthinned Z_syn_full matches unthinned observed doublets in Z_b; ght_self
            # unconditionally masks the thinned child Z_gt[i] of each synthetic parent pair.
            n_ge = min(n_thin, n_syn, 4000)
            ght_self = torch.arange(n_thin, n_thin + n_ge, dtype=torch.long, device=device)
            s_ght_o = _knn_log_density_ratio(Z_b, Z_ht, Z_gt, kc_gh, None, use_ivf_above=ivf_thr)
            s_ght_g_full = _knn_log_density_ratio(Z_syn_full[:n_ge], Z_ht, Z_gt, kc_gh, ght_self, use_ivf_above=ivf_thr)

            # Paired homotypic-controlled heterotypic shrinkage estimated under matched unweighted Pass-1 sampling
            if it == 0:
                if mass_ref is None:
                    Z_sp_all = _orth_unit_sphere(
                        torch.cat([Z_b_ref, Z_gt, Z_ht], dim=0),
                        torch.cat([L_b_ref, L_gt, L_ht], dim=0),
                    )
                else:
                    Z_sp_all = _mass_sphere(
                        torch.cat([Z_b_ref, Z_gt, Z_ht], dim=0),
                        torch.cat([L_b_ref, L_gt, L_ht], dim=0),
                        torch.cat([mass_ref, mass_ref.new_ones(2 * n_thin)]),
                    )
                Zo_sp = Z_sp_all[:n_ref]
                Zg_sp = Z_sp_all[n_ref : n_ref + n_thin]
                Zh_sp = Z_sp_all[n_ref + n_thin :]
                sp_o_go = _knn_log_density_ratio(Zo_sp, Zo_sp, Zg_sp, kc_sp, sp_ref, use_ivf_above=ivf_thr, obs_weights=mass_ref).cpu().numpy()
                sp_g_go = _knn_log_density_ratio(Zg_sp[:n_s_eval], Zo_sp, Zg_sp, kc_sp, syn_self, obs_weights=mass_ref).cpu().numpy()
                sp_o_ho = _knn_log_density_ratio(Zo_sp, Zo_sp, Zh_sp, kc_sp, sp_ref, use_ivf_above=ivf_thr, obs_weights=mass_ref).cpu().numpy()
                sp_h_ho = _knn_log_density_ratio(Zh_sp[:n_s_eval], Zo_sp, Zh_sp, kc_sp, syn_self, obs_weights=mass_ref).cpu().numpy()
                if mass_ref is None:
                    a_go, se_go = _mann_whitney_auc_se(sp_o_go, sp_g_go)
                    a_ho, se_ho = _mann_whitney_auc_se(sp_o_ho, sp_h_ho)
                else:
                    a_go, se_go = _rank_measure(sp_o_go, sp_g_go, mass_ref)
                    a_ho, se_ho = _rank_measure(sp_o_ho, sp_h_ho, mass_ref)
                d_go = max(0.0, 2.0 * a_go - 1.0)
                d_ho = max(0.0, 2.0 * a_ho - 1.0)
                se_d = 2.0 * math.sqrt(se_go * se_go + se_ho * se_ho)
                d_net = max(0.0, d_go - d_ho)
                # Exact probit Cohen's d Wiener shrinkage against homotypic nuisance + 2-SE positive-part James-Stein
                c_go = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(min(d_go, 0.9999), dtype=torch.float64)).item())
                c_ho = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(min(d_ho, 0.9999), dtype=torch.float64)).item())
                w_wiener = max(0.0, c_go * c_go - c_ho * c_ho) / max(c_go * c_go, 1e-8)
                if Z_b_ref.shape[1] == 1:
                    # In 1D, averaging (z1+z2)/2 contracts variance by 1/sqrt(2) even on a uniform continuum;
                    # verify cross-pairs actually land in a lower-density valley of Z_obs than homotypic pairs do.
                    k_val = min(k_nn, max(1, n_ref - 1))
                    d_gt_obs, _ = _gpu_batched_knn_exact(Zg_sp[:n_s_eval], Zo_sp, k=k_val)
                    d_ht_obs, _ = _gpu_batched_knn_exact(Zh_sp[:n_s_eval], Zo_sp, k=k_val)
                    a_val, _ = _mann_whitney_auc_se(d_ht_obs[:, -1].cpu().numpy(), d_gt_obs[:, -1].cpu().numpy())
                    d_net = min(d_net, max(0.0, 2.0 * a_val - 1.0))
                w_js = max(0.0, 1.0 - (4.0 * se_d * se_d) / max(d_net * d_net, 1e-12)) if d_net > 0.0 else 0.0
                w_het = float(w_wiener * w_js)
                del Z_sp_all, Zo_sp, Zg_sp, Zh_sp
            del Z_gt, L_gt, Z_ht, L_ht

            # Core-anchored 2-lineage profile-alpha LLR and EB co-expression exclusivity:
            # On final-pass replicates (_step > n_warmup), singlet_w_b is frozen; local-depth covariates are invariant and lineage/co-expression models are frozen at the first final-pass replicate.
            if (not is_final_pass) or (_step == n_warmup):
                w_core = (torch.sigmoid(-s_ght_o) * singlet_w_b).clamp(min=0.02)
                if mass is not None:
                    w_core = (w_core * mass).float()
                lin_pack = _fit_core_lineages(mat, phi_val, st, en, Z_b, G, s_ght_o, singlet_w_b, gen, seed=seed, mass=mass)
                llr_o = _eval_llr_stream(mat, phi_val, st, en, L_b, G, lin_pack, device, top_k=1)
                cx_model = _fit_coexpr_exclusivity_stream(mat, phi_val, st, en, G, w_g, w_core, device, max_genes=500)
                pmi_o = _eval_coexpr_exclusivity_stream(mat, phi_val, st, en, cx_model, device)

                # Singlet-anchored local and global log-depth covariates
                keep_s = (w_ref >= 0.5) if mass_ref is None else ((singlet_w_b[ref_sub] if ref_sub is not None else singlet_w_b) >= 0.5)
                if it > 0 and int(keep_s.sum().item()) >= max(k_nn, 15):
                    Z_sr = Z_b_ref[keep_s]
                    ls_sr = ls_ref[keep_s]
                    w_sr = mass_ref[keep_s] if mass_ref is not None else None
                    _, nb_lo = _gpu_batched_knn_exact(Z_b, Z_sr, k=min(k_nn, int(Z_sr.shape[0])))
                    if w_sr is None:
                        dL_obs = ls_obs - _row_median(ls_sr[nb_lo])
                        ls_med = ls_sr.median()
                        ls_mad = float((torch.median(torch.abs(ls_sr - ls_med)) * 1.4826).clamp(min=0.15).item())
                    else:
                        dL_obs = ls_obs - _median_measure(ls_sr[nb_lo], w_sr[nb_lo])
                        ls_med = _median_measure(ls_sr, w_sr)
                        ls_mad = float((_median_measure(torch.abs(ls_sr - ls_med), w_sr) * 1.4826).clamp(min=0.15).item())
                else:
                    Z_sr, ls_sr, w_sr = Z_b_ref, ls_ref, mass_ref
                    if w_sr is None:
                        dL_obs = ls_obs - _row_median(ls_ref[nb_lo_init])
                        ls_med = ls_ref.median()
                        ls_mad = float((torch.median(torch.abs(ls_ref - ls_med)) * 1.4826).clamp(min=0.15).item())
                    else:
                        dL_obs = ls_obs - _median_measure(ls_ref[nb_lo_init], mass_ref[nb_lo_init])
                        ls_med = _median_measure(ls_ref, mass_ref)
                        ls_mad = float((_median_measure(torch.abs(ls_ref - ls_med), mass_ref) * 1.4826).clamp(min=0.15).item())
                dL_ref = dL_obs[ref_sub] if ref_sub is not None else dL_obs
                if mass_ref is None:
                    dL_mad = float((torch.median(torch.abs(dL_ref - torch.median(dL_ref))) * 1.4826).clamp(min=0.15).item())
                else:
                    dL_mad = float((_median_measure(torch.abs(dL_ref - _median_measure(dL_ref, mass_ref)), mass_ref) * 1.4826).clamp(min=0.15).item())
            llr_g = _eval_llr_coo(r_syn, c_syn, v_syn, n_syn, L_syn_full, G, lin_pack, device, top_k=1)
            pmi_g = _eval_coexpr_exclusivity_coo(r_syn, c_syn, v_syn, n_syn, cx_model, device)
            del c_syn

            l_sd = float(llr_g.std().clamp(min=0.15).item())
            p_sd = float(pmi_g.std().clamp(min=0.25).item())

            ls_syn = torch.log(L_syn_full.clamp(min=1.0))
            _, nb_ls = _gpu_batched_knn_exact(Z_syn_full, Z_sr, k=min(k_nn, int(Z_sr.shape[0])))
            dL_syn = (ls_syn - _row_median(ls_sr[nb_ls])) if w_sr is None else (ls_syn - _median_measure(ls_sr[nb_ls], w_sr[nb_ls]))
            ng_syn = _occupied(r_syn, v_syn, n_syn, 0.5).float().clamp(min=1.0)
            del r_syn, v_syn
            rich_syn = torch.log(ng_syn) - (coef_rich[0] + coef_rich[1] * ls_syn + coef_rich[2] * ls_syn * ls_syn)

            Z0_syn = Z_syn_full - z_mean
            Zw_syn = Z0_syn / z_sqrt_sd

            # Four complementary symmetric Radon-Nikodym density-ratio views
            U_loc_o = torch.cat(
                [
                    Z0_obs,
                    (dL_obs * (0.5 * s0_axis / dL_mad))[:, None],
                    (rich_obs * (0.35 * s0_axis / r_mad))[:, None],
                    (llr_o * (0.35 * s0_axis / l_sd))[:, None],
                    (pmi_o * (0.35 * s0_axis / p_sd))[:, None],
                ],
                dim=1,
            )
            U_loc_g = torch.cat(
                [
                    Z0_syn,
                    (dL_syn * (0.5 * s0_axis / dL_mad))[:, None],
                    (rich_syn * (0.35 * s0_axis / r_mad))[:, None],
                    (llr_g * (0.35 * s0_axis / l_sd))[:, None],
                    (pmi_g * (0.35 * s0_axis / p_sd))[:, None],
                ],
                dim=1,
            )
            U_loc_ref = U_loc_o[ref_sub] if ref_sub is not None else U_loc_o

            U_glb_o = torch.cat(
                [
                    Zw_obs,
                    ((ls_obs - ls_med) * (0.5 * sw_axis / ls_mad))[:, None],
                    (rich_obs * (0.35 * sw_axis / r_mad))[:, None],
                    (llr_o * (0.35 * sw_axis / l_sd))[:, None],
                    (pmi_o * (0.35 * sw_axis / p_sd))[:, None],
                ],
                dim=1,
            )
            U_glb_g = torch.cat(
                [
                    Zw_syn,
                    ((ls_syn - ls_med) * (0.5 * sw_axis / ls_mad))[:, None],
                    (rich_syn * (0.35 * sw_axis / r_mad))[:, None],
                    (llr_g * (0.35 * sw_axis / l_sd))[:, None],
                    (pmi_g * (0.35 * sw_axis / p_sd))[:, None],
                ],
                dim=1,
            )
            U_glb_ref = U_glb_o[ref_sub] if ref_sub is not None else U_glb_o

            ow_use = w_ref if (it > 0 or mass_ref is not None) else None
            syn_self_g = torch.arange(n_ref, n_ref + n_ge, dtype=torch.long, device=device)
            sc_loc_o, sc_loc_g = _ratio_pair(U_loc_o, U_loc_ref, U_loc_g, n_ge, kc, self_pos, syn_self_g, ivf_thr, ow_use)
            sc_glb_o, sc_glb_g = _ratio_pair(U_glb_o, U_glb_ref, U_glb_g, n_ge, kc, self_pos, syn_self_g, ivf_thr, ow_use)

            if mass is None:
                Z_spu = _orth_unit_sphere(
                    torch.cat([Z_b, Z_syn_full], dim=0),
                    torch.cat([L_b, L_syn_full], dim=0),
                )
            else:
                Z_spu = _mass_sphere(
                    torch.cat([Z_b, Z_syn_full], dim=0),
                    torch.cat([L_b, L_syn_full], dim=0),
                    torch.cat([mass, mass.new_ones(n_syn)]),
                )
            Z_spu_o = Z_spu[:Nb]
            Z_spu_g = Z_spu[Nb:]
            Z_spu_ref = Z_spu_o[ref_sub] if ref_sub is not None else Z_spu_o
            sc_sp_o, sc_sp_g = _ratio_pair(Z_spu_o, Z_spu_ref, Z_spu_g, n_ge, kc, self_pos, syn_self_g, ivf_thr, ow_use)
            del Z_spu, Z_spu_o, Z_spu_g, Z_spu_ref, U_loc_o, U_loc_g, U_loc_ref, U_glb_o, U_glb_g, U_glb_ref

            r_loc = torch.exp(sc_loc_o.clamp(-15.0, 15.0))
            r_glb = torch.exp(sc_glb_o.clamp(-15.0, 15.0))
            r_sp = torch.exp(sc_sp_o.clamp(-15.0, 15.0))
            r_loc_g = torch.exp(sc_loc_g.clamp(-15.0, 15.0))
            r_glb_g = torch.exp(sc_glb_g.clamp(-15.0, 15.0))
            r_sp_g = torch.exp(sc_sp_g.clamp(-15.0, 15.0))
            r_ght_o = torch.exp(s_ght_o.clamp(-15.0, 15.0))
            r_ght_g = torch.exp(s_ght_g_full.clamp(-15.0, 15.0))
            w_s0 = (singlet_w_b if mass is None else (singlet_w_b * mass)) / (singlet_w_b if mass is None else (singlet_w_b * mass)).sum().clamp(min=1e-8)
            c_loc = max(float((w_s0 * r_loc).sum().item()), 0.25)
            c_glb = max(float((w_s0 * r_glb).sum().item()), 0.25)
            c_sp = max(float((w_s0 * r_sp).sum().item()), 0.25)
            c_ght = max(float((w_s0 * r_ght_o).sum().item()), 0.25)

            r_post = 0.25 * (r_loc / c_loc + r_glb / c_glb + r_sp / c_sp + r_ght_o / c_ght) * torch.exp(0.5 * llr_o.clamp(0.0, 15.0))
            r_post_g = 0.25 * (r_loc_g / c_loc + r_glb_g / c_glb + r_sp_g / c_sp + r_ght_g / c_ght) * torch.exp(0.5 * llr_g[:n_ge].clamp(0.0, 15.0))
            score_obs = torch.log(r_post.clamp(min=1e-6, max=1e6))

            if is_final_pass and n_rep > 1:
                _rp_acc = r_post.double() if _rp_acc is None else (_rp_acc + r_post.double())
                _rpg_list.append(r_post_g.detach())
                if _step < n_warmup + n_rep - 1:
                    continue
                r_post = (_rp_acc / float(n_rep)).float()
                r_post_g = torch.cat(_rpg_list, dim=0)
                score_obs = torch.log(r_post.clamp(min=1e-6, max=1e6))

            r_obs_v = ((r_loc / c_loc + r_glb / c_glb + r_sp / c_sp) / 3.0).detach().cpu().numpy() if it == 0 else None
            prob_b, pi_hat = _calibrate_bls_in_support(
                r_post.detach().cpu().numpy(),
                r_post_g.detach().cpu().numpy(),
                r_post.detach().cpu().numpy(),
                observed_mass=mass_np,
                c_sup=1.0,
                sep_sp=1.0,
                w_het=w_het,
                r_obs_views_only=r_obs_v,
            )
            if not is_final_pass:
                singlet_w_b = torch.as_tensor(1.0 - prob_b, dtype=torch.float32, device=device).clamp(min=0.05)

        if mass is None:
            dbl_prob_all[st:en] = torch.as_tensor(prob_b, dtype=torch.float32, device=device)
            log_bf_all[st:en] = score_obs.detach()
        else:
            dbl_prob_all[st:en] = (torch.as_tensor(prob_b, dtype=torch.float32, device=device) * mass.float())
            log_bf_all[st:en] = (score_obs.detach() + torch.log(mass.clamp_min(1e-30)).float())
        pi_d_sample[s] = float(pi_hat)

    return {
        "doublet_prob": dbl_prob_all,
        "log_bf": log_bf_all,
        "pi_d_batch": pi_d_sample,
    }
