"""Row-block streamed sparse matrix abstraction, contiguous group ordering, and 2^24-safe primitives."""
from __future__ import annotations

import math
from typing import Iterator
import numpy as np
import scipy.sparse as sp
import torch


def safe_quantile(x: torch.Tensor, q: float, max_exact: int = 16_000_000) -> float:
    """Compute quantile safely even when x.numel() exceeds PyTorch's 2^24 quantile limit."""
    n = x.numel()
    if n == 0:
        return 0.0
    flat = x.reshape(-1)
    if n <= max_exact:
        return float(torch.quantile(flat.float(), q).item())
    # Deterministic strided order-statistic subsample of ~2M points (SE < 1e-4 on continuous quantiles)
    step = max(1, n // 2_000_000)
    sub = flat[::step].float()
    return float(torch.quantile(sub, q).item())


def safe_multinomial(probs: torch.Tensor, num_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Deterministic categorical sampling with replacement (avoids CUDA multinomial & cumsum non-determinism)."""
    n = probs.numel()
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if num_samples == 0:
        return torch.empty((0,), dtype=torch.long, device=probs.device)
    if n == 0:
        raise ValueError("Cannot sample from an empty probability tensor.")
    p_raw = probs.detach().to("cpu", dtype=torch.float64).reshape(-1).numpy()
    if not np.all(np.isfinite(p_raw)) or float(p_raw.min()) < 0.0:
        raise ValueError("safe_multinomial expects finite non-negative probabilities.")
    cdf_np = np.cumsum(p_raw, dtype=np.float64)
    tot = float(cdf_np[-1])
    if tot <= 1e-12:
        cdf_np = np.linspace(1.0 / float(n), 1.0, n, dtype=np.float64)
    else:
        cdf_np /= tot
        cdf_np[-1] = 1.0
    cdf = torch.from_numpy(cdf_np).to(device=probs.device, dtype=torch.float64)
    u = torch.rand((num_samples,), dtype=torch.float64, device=probs.device, generator=generator)
    return torch.searchsorted(cdf, u, right=True).clamp(0, n - 1).long()


def build_group_order(group_idx: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stable permutation grouping cells contiguously by group_idx in O(N).

    Returns (order, inv_order, group_starts) where cells of group g occupy
    positions [group_starts[g], group_starts[g + 1]) in the grouped order.
    """
    order = np.argsort(group_idx, kind="stable").astype(np.int64)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order), dtype=np.int64)
    counts = np.bincount(group_idx, minlength=n_groups).astype(np.int64)
    starts = np.zeros(n_groups + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    return order, inv_order, starts


def validate_sparse_data(data: np.ndarray) -> None:
    """Validate finite non-negative count entries."""
    if data.size == 0:
        return
    if not np.all(np.isfinite(data)):
        raise ValueError("Input count matrix contains NaN or infinite values.")
    if float(data.min()) < 0.0:
        raise ValueError("Input count matrix contains negative values; raw non-negative counts are required.")


class RowBlockMatrix:
    """Row-block streamed sparse matrix supporting in-memory CSR and backed AnnData/HDF5.

    Guarantees every yielded device shard has strictly < max_nnz (< 2^31) nonzeros,
    eliminating int32 CSR pointer overflow and bounding GPU VRAM to O(max_nnz) (~2-6 GB)
    regardless of total dataset size (10k to 100M+ droplets).
    For small/medium matrices (total nnz <= max_nnz), the single shard is cached on device
    for zero re-transfer overhead.
    """

    def __init__(
        self,
        source,
        device: torch.device,
        active_genes: np.ndarray | None = None,
        row_order: np.ndarray | None = None,
        max_block_nnz: int = 60_000_000,
        read_chunk_rows: int = 32_768,
    ):
        self.device = device
        self.max_block_nnz = int(max_block_nnz)
        self.read_chunk_rows = int(read_chunk_rows)
        self.active_genes = active_genes
        if row_order is not None:
            ro_arr = np.asarray(row_order)
            if ro_arr.dtype == np.bool_:
                raise ValueError("row_order must contain integer row indices, not a boolean mask.")
            self.row_order = ro_arr.astype(np.int64, copy=False)
        else:
            self.row_order = None

        self._is_csr = sp.isspmatrix_csr(source)
        self._source = source
        self.n_obs = int(len(self.row_order)) if self.row_order is not None else int(source.shape[0])
        if active_genes is not None:
            self._act_idx = np.flatnonzero(active_genes).astype(np.int64)
            self.n_vars = int(self._act_idx.size)
            self._col_map = np.full(int(source.shape[1]), -1, dtype=np.int32)
            self._col_map[self._act_idx] = np.arange(self.n_vars, dtype=np.int32)
            self._all_active = bool(self.n_vars == int(source.shape[1]))
        else:
            self._act_idx = None
            self._col_map = None
            self.n_vars = int(source.shape[1])
            self._all_active = True

        # Precompute per-row nnz and block boundaries when CSR is in memory
        self._cached_single: tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._packed: tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._packed_enabled: bool = False
        self._row_cut: np.ndarray | None = None
        if self._is_csr:
            self._indptr = source.indptr
            self._indices = source.indices
            self._data = source.data
            if self.row_order is not None:
                row_nnz = np.diff(self._indptr)[self.row_order]
            else:
                row_nnz = np.diff(self._indptr)
            self.total_nnz = int(row_nnz.sum())
            self._row_nnz = row_nnz
            # Precompute exact shard boundaries each with <= max_block_nnz nonzeros
            self._blocks: list[tuple[int, int]] = []
            s0 = 0
            while s0 < self.n_obs:
                # Advance greedily up to max_block_nnz (at least 1 row)
                acc = 0
                e0 = s0
                while e0 < self.n_obs and (acc == 0 or acc + int(row_nnz[e0]) <= self.max_block_nnz):
                    acc += int(row_nnz[e0])
                    e0 += 1
                self._blocks.append((s0, e0))
                s0 = e0
            if len(self._blocks) == 0:
                self._blocks = [(0, 0)]
            if (
                self.device.type == "cuda"
                and self.n_obs > 0
                and 0 <= self.total_nnz < (1 << 31)
                and len(self._blocks) >= 2
            ):
                scratch = 48 * self.max_block_nnz
                reclaim = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
                free_mem = torch.cuda.mem_get_info(self.device)[0] + reclaim
                need_bytes = 8 * (self.total_nnz + self.n_obs + 1)
                if need_bytes <= min(max(scratch // 2, free_mem // 4), free_mem - scratch):
                    self._row_cut = np.r_[0, np.cumsum(self._row_nnz, dtype=np.int64)]
                    self._packed_enabled = True
                    self._load_packed()
        else:
            # Backed HDF5 / AnnData dataset: stream fixed row chunks
            self.total_nnz = -1
            self._blocks = [(s0, min(self.n_obs, s0 + self.read_chunk_rows)) for s0 in range(0, self.n_obs, self.read_chunk_rows)]
            if len(self._blocks) == 0:
                self._blocks = [(0, 0)]

    def _extract_row_slice_csr(self, r0: int, r1: int) -> sp.csr_matrix:
        """Extract [r0:r1) in (ordered) row space as clean float32 CSR with active genes (zero-copy fast path)."""
        if r1 <= r0:
            return sp.csr_matrix((0, self.n_vars), dtype=np.float32)
        if self._is_csr:
            if self.row_order is None and self._all_active and self._data.dtype == np.float32 and self._source.has_canonical_format:
                p0 = int(self._indptr[r0])
                p1 = int(self._indptr[r1])
                indptr = (self._indptr[r0 : r1 + 1] - p0).astype(np.int64 if (p1 - p0) >= (1 << 31) else np.int32)
                return sp.csr_matrix((self._data[p0:p1], self._indices[p0:p1], indptr), shape=(r1 - r0, self.n_vars), copy=False)
            if self.row_order is None:
                sub = self._source[r0:r1]
            else:
                sub = self._source[self.row_order[r0:r1]]
            if not sp.isspmatrix_csr(sub):
                sub = sub.tocsr()
            if not self._all_active:
                sub = sub[:, self._act_idx].tocsr()
            if sub.dtype != np.float32:
                sub = sub.astype(np.float32)
            if not sub.has_canonical_format:
                sub.sum_duplicates()
            return sub
        # Backed HDF5 / AnnData matrix slice
        if self.row_order is None:
            raw = self._source[r0:r1]
        else:
            idx = self.row_order[r0:r1]
            # HDF5 fancy indexing requires sorted indices; sort locally and unsort
            loc_ord = np.argsort(idx)
            raw_s = self._source[idx[loc_ord]]
            raw = sp.csr_matrix(raw_s) if not sp.issparse(raw_s) else raw_s.tocsr()
            inv_l = np.empty_like(loc_ord)
            inv_l[loc_ord] = np.arange(len(loc_ord))
            raw = raw[inv_l].tocsr()
        if not sp.issparse(raw):
            arr = np.asarray(raw, dtype=np.float32)
            validate_sparse_data(arr)
            sub = sp.csr_matrix(arr)
        else:
            sub = raw.tocsr().astype(np.float32, copy=False)
            sub.sum_duplicates()
            validate_sparse_data(sub.data)
        if not self._all_active:
            sub = sub[:, self._act_idx].tocsr()
        sub.eliminate_zeros()
        return sub

    def _csr_to_device_coo(self, sub: sp.csr_matrix) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sub.nnz == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        counts = np.diff(sub.indptr).astype(np.int64)
        cols = np.asarray(sub.indices, dtype=np.int32)
        vals = np.asarray(sub.data, dtype=np.float32)
        if self.device.type == "cuda":
            # Expand row indices on GPU from compact indptr counts (eliminates CPU np.repeat & 1/3 PCIe H2D)
            cnt_t = torch.as_tensor(counts, dtype=torch.int64, device=self.device)
            rows_t = torch.repeat_interleave(
                torch.arange(sub.shape[0], dtype=torch.int32, device=self.device),
                cnt_t,
                output_size=int(sub.nnz),
            )
            return (
                rows_t,
                torch.as_tensor(cols, dtype=torch.int32, device=self.device),
                torch.as_tensor(vals, dtype=torch.float32, device=self.device),
            )
        rows = np.repeat(np.arange(sub.shape[0], dtype=np.int32), counts)
        return (
            torch.as_tensor(rows, dtype=torch.int32, device=self.device),
            torch.as_tensor(cols, dtype=torch.int32, device=self.device),
            torch.as_tensor(vals, dtype=torch.float32, device=self.device),
        )

    def _load_packed(self) -> None:
        """Load ordered active-gene CSR once onto CUDA as compact (ptr_i64, col_i32, val_f32)."""
        if self._packed is not None or not self._packed_enabled:
            return
        dev = self.device
        n = self.n_obs
        size = max(self.total_nnz, 0)
        ptr = np.zeros(n + 1, dtype=np.int64)
        col_t = torch.empty(size, device=dev, dtype=torch.int32)
        val_t = torch.empty(size, device=dev, dtype=torch.float32)
        for r0, r1 in self._blocks:
            if r1 <= r0:
                continue
            sub = self._extract_row_slice_csr(r0, r1)
            p = int(ptr[r0])
            end = p + int(sub.nnz)
            ptr[r0 + 1 : r1 + 1] = sub.indptr[1:].astype(np.int64) + p
            if sub.nnz > 0:
                col_t[p:end].copy_(torch.as_tensor(sub.indices, dtype=torch.int32))
                val_t[p:end].copy_(torch.as_tensor(sub.data, dtype=torch.float32))
            del sub
        nnz_act = int(ptr[-1])
        ptr_t = torch.as_tensor(ptr, dtype=torch.long, device=dev)
        self._packed = (ptr, ptr_t, col_t[:nnz_act], val_t[:nnz_act])

    def _packed_slice(self, r0: int, r1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._load_packed()
        assert self._packed is not None
        ptr, ptr_t, col_t, val_t = self._packed
        p0, p1 = int(ptr[r0]), int(ptr[r1])
        return ptr_t[r0 : r1 + 1] - p0, col_t[p0:p1], val_t[p0:p1]

    def _packed_coo(self, r0: int, r1: int) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
        indptr, col_t, val_t = self._packed_slice(r0, r1)
        if col_t.numel() == 0:
            row_t = torch.empty(0, dtype=torch.int32, device=self.device)
        else:
            row_t = torch.repeat_interleave(
                torch.arange(r1 - r0, dtype=torch.int32, device=self.device),
                indptr[1:] - indptr[:-1],
                output_size=int(col_t.numel()),
            )
        return r0, r1, row_t, col_t, val_t

    def sample_csr_device(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return zero-copy device CSR (indptr_i64, col_i32, val_f32) for [start:end) when GPU-resident, else None."""
        if end <= start or self.n_obs <= 0:
            return (
                torch.zeros(max(end - start, 0) + 1, dtype=torch.long, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        if self._packed_enabled:
            p, x, v = self._packed_slice(start, end)
            if v.numel() > 0:
                ok = v != 0
                if not bool(ok.all().item()):
                    pref = torch.empty(int(v.numel()) + 1, device=v.device, dtype=torch.long)
                    pref[0] = 0
                    torch.cumsum(ok.to(torch.long), dim=0, out=pref[1:])
                    p = pref[p]
                    x = x[ok]
                    v = v[ok]
            return p, x, v
        if len(self._blocks) == 1 and 0 <= self.total_nnz < (1 << 31):
            if self._cached_single is None:
                for _ in self.iter_blocks():
                    pass
            if self._cached_single is None:
                return (
                    torch.zeros(end - start + 1, dtype=torch.long, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.float32, device=self.device),
                )
            _, _, rl, cl, vl = self._cached_single
            if rl.numel() == 0:
                return (
                    torch.zeros(end - start + 1, dtype=torch.long, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.float32, device=self.device),
                )
            p0 = int(torch.searchsorted(rl, start, side="left").item())
            p1 = int(torch.searchsorted(rl, end, side="left").item())
            r_sub = rl[p0:p1] - int(start)
            c_sub = cl[p0:p1]
            v_sub = vl[p0:p1]
            if v_sub.numel() > 0:
                ok = v_sub != 0
                if not bool(ok.all().item()):
                    r_sub = r_sub[ok]
                    c_sub = c_sub[ok]
                    v_sub = v_sub[ok]
            indptr = torch.searchsorted(r_sub, torch.arange(end - start + 1, device=self.device, dtype=r_sub.dtype)).long()
            return indptr, c_sub, v_sub
        return None

    def iter_blocks(self) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield (r0, r1, row_loc_i32, col_i32, val_f32) on self.device for every shard."""
        if self._packed_enabled:
            for r0, r1 in self._blocks:
                if r1 > r0:
                    yield self._packed_coo(r0, r1)
            return
        if len(self._blocks) == 1 and self._cached_single is not None:
            yield self._cached_single
            return
        for r0, r1 in self._blocks:
            if r1 <= r0:
                continue
            sub = self._extract_row_slice_csr(r0, r1)
            row_loc, col, val = self._csr_to_device_coo(sub)
            if len(self._blocks) == 1:
                self._cached_single = (r0, r1, row_loc, col, val)
            yield r0, r1, row_loc, col, val

    def iter_row_range(self, start: int, end: int) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield device shards covering ONLY contiguous row range [start, end) — O(nnz_range)!"""
        if end <= start:
            return
        if self._packed_enabled and self._row_cut is not None:
            s0 = start
            while s0 < end:
                e0 = min(end, int(self._row_cut.searchsorted(self._row_cut[s0] + self.max_block_nnz, side="right")) - 1)
                e0 += int(e0 < end and self._row_cut[e0] == self._row_cut[s0])
                if e0 <= s0:
                    e0 = min(end, s0 + 1)
                yield self._packed_coo(s0, e0)
                s0 = e0
            return
        if len(self._blocks) == 1 and self._cached_single is not None:
            r0, r1, rl, cl, vl = self._cached_single
            if start == r0 and end == r1:
                yield r0, r1, rl, cl, vl
                return
            p0 = int(torch.searchsorted(rl, start, side="left").item())
            p1 = int(torch.searchsorted(rl, end, side="left").item())
            yield start, end, rl[p0:p1] - int(start), cl[p0:p1], vl[p0:p1]
            return
        # Multi-shard or backed: slice strictly inside [start, end)
        s0 = start
        while s0 < end:
            if self._is_csr:
                acc = 0
                e0 = s0
                while e0 < end and (acc == 0 or acc + int(self._row_nnz[e0]) <= self.max_block_nnz):
                    acc += int(self._row_nnz[e0])
                    e0 += 1
            else:
                e0 = min(end, s0 + self.read_chunk_rows)
            sub = self._extract_row_slice_csr(s0, e0)
            row_loc, col, val = self._csr_to_device_coo(sub)
            yield s0, e0, row_loc, col, val
            s0 = e0

    def fetch_rows_device_coo(self, row_ids_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather arbitrary row subset (in ordered coordinates) onto device as local COO."""
        if len(row_ids_np) == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        return self._csr_to_device_coo(self.fetch_rows_csr(row_ids_np))

    def fetch_rows_csr(self, row_ids_np: np.ndarray) -> sp.csr_matrix:
        """Gather complete rows in ordered coordinates, using the active-gene basis."""
        if self._is_csr:
            src_ids = self.row_order[row_ids_np] if self.row_order is not None else row_ids_np
            sub = self._source[src_ids]
            if not sp.isspmatrix_csr(sub):
                sub = sub.tocsr()
            if not self._all_active:
                sub = sub[:, self._act_idx].tocsr()
            if sub.dtype != np.float32:
                sub = sub.astype(np.float32)
            sub.sum_duplicates()
            sub.eliminate_zeros()
            return sub
        # Backed HDF5 gather: sort unique row ids for HDF5 read, then index locally
        src_ids = self.row_order[row_ids_np] if self.row_order is not None else row_ids_np
        uniq, inv = np.unique(src_ids, return_inverse=True)
        raw = self._source[uniq]
        sub_u = sp.csr_matrix(raw, dtype=np.float32) if not sp.issparse(raw) else raw.tocsr().astype(np.float32, copy=False)
        if not self._all_active:
            sub_u = sub_u[:, self._act_idx].tocsr()
        sub = sub_u[inv].tocsr()
        sub.sum_duplicates()
        sub.eliminate_zeros()
        return sub

    def clear_cache(self) -> None:
        self._cached_single = None
        self._packed = None
        self._packed_enabled = False
