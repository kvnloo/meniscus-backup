"""Byte-level comparisons of CPU reductions with their unsplit definitions."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import _ambient as amb
from meniscus import _doublet as dbl
from meniscus import _spectral as spec
from meniscus._matrix import RowBlockMatrix


def same_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize('tail', [1, 2, 3])
def test_query_panel_preserves_order_and_distances(tail):
    gen = torch.Generator().manual_seed(12)
    n, m, d = 64 + tail, 32000, 10
    ref = torch.randn((m, d), generator=gen)
    ref[1::71] = ref[0].clone()
    q = torch.randn((n, d), generator=gen)
    q[0] = ref[0]
    mask = torch.arange(n)
    dist = (q ** 2).sum(1, keepdim=True) + (ref ** 2).sum(1)
    dist.addmm_(q, ref.T, alpha=-2.).clamp_min_(0.)
    dist[mask, mask] = torch.inf
    v, i = dist.topk(60, dim=1, largest=False, sorted=True)
    dv, di = dbl._gpu_batched_knn_exact(q, ref, 60, mask)
    same_bits(dv, v.sqrt())
    same_bits(di, i)


def test_shared_gram_units_across_strips(monkeypatch):
    gen = torch.Generator().manual_seed(77)
    basis = torch.randn((23, 13), dtype=torch.float64, generator=gen)
    rows = torch.randint(len(basis), (318,), generator=gen)
    genes = torch.randint(1, 8, rows.shape, generator=gen)
    weights = torch.randn(rows.shape, dtype=torch.float64, generator=gen)
    weights[0] = 2. ** 45
    weights[-1] = 2. ** -25
    genes[-1] = 0
    full = amb._added((9, basis.shape[1]), genes, weights[:, None] * basis[rows])
    assert not full[0].count_nonzero()
    monkeypatch.setattr(amb, 'CHUNK', 7 * basis.shape[1])
    same_bits(spec._gram_rows(9, genes, rows, weights, basis), full)


def test_sparse_totals_and_quantized_zeros():
    gen = torch.Generator().manual_seed(74)
    rows = torch.tensor([0, 0, 0, 2, 4, 4], dtype=torch.int32)
    order = torch.randperm(len(rows), generator=gen)
    for exponent in (1, 12, 85):
        values = torch.tensor([3., 5., 2. ** -exponent, 1., 4. / 3., 9.])
        for p in (torch.arange(len(rows)), order):
            ref = amb._added((6,), rows[p].long(), values[p].double())
            same_bits(amb._row_totals(rows[p], values[p], 6), ref)
        sparse = sp.csr_matrix((values.numpy(), (rows.numpy(), np.arange(len(rows)))), shape=(6, 6))
        mat = RowBlockMatrix(sparse, torch.device('cpu'))
        left = torch.tensor([0, 1, 4, 3]); right = torch.tensor([2, 5, 4, 1])
        r, c, v = dbl._parent_merge_cpu(mat, 1.5, 0, left, right, len(left))
        assert (r.tolist(), c.tolist()) == ([0]*4 + [2]*2, [0, 1, 2, 3, 4, 5])
        # The final tiny term rounds to zero but cannot disappear from the RNG stream.
        events = torch.cat((values / 1.5, values[-2:] / 1.5))
        index = torch.tensor([0, 1, 2, 3, 4, 5, 4, 5])
        same_bits(v, amb._added((6,), index, events.double()).float())


def test_sparse_gram_promotes_before_quantizing(monkeypatch):
    gen = torch.Generator().manual_seed(595)
    rows = torch.randint(0, 12, (69,), generator=gen)
    genes = torch.randint(0, 5, rows.shape, generator=gen)
    monkeypatch.setattr(amb, "CHUNK", 13)
    for wb, bb in ((torch.float32, torch.float32), (torch.float64, torch.float32),
                   (torch.float32, torch.float64), (torch.float64, torch.float64)):
        basis = torch.randn((12, 5), dtype=bb, generator=gen)
        weights = torch.randn(rows.shape, dtype=wb, generator=gen)
        for scale in (1., 2. ** -120):
            w = weights * scale
            full = amb._added((5, basis.shape[1]), genes, w[:, None] * basis[rows])
            same_bits(spec._gram_rows(5, genes, rows, w, basis), full)


@pytest.mark.parametrize('dtype,transposed', [(torch.float32, True), (torch.float64, False)])
def test_query_slab_keeps_the_original_norm_and_blas_layout(dtype, transposed):
    gen = torch.Generator().manual_seed(7333)
    n, m, d = 86, 32768, 11
    q = torch.randn((d, n) if transposed else (n, d), generator=gen, dtype=dtype)
    q = q.T if transposed else q
    ref = torch.randn(m, d, generator=gen, dtype=dtype)
    # Large common offset and repeated vectors expose tiny changes in the norm
    # or the dot products: a perturbation can change both distance and identity.
    offset = torch.finfo(dtype).eps ** -0.5
    q.add_(offset)
    ref.add_(offset)
    ref[::7] = ref[1].clone()
    scores = (q ** 2).sum(1, keepdim=True) + (ref ** 2).sum(1)
    scores.addmm_(q, ref.T, alpha=-2.).clamp_min_(0.)
    dist, index = scores.topk(60, dim=1, largest=False, sorted=True)
    actual, ids = dbl._gpu_batched_knn_exact(q, ref, 60)
    same_bits(actual, dist.sqrt().float())
    same_bits(ids, index)


@pytest.mark.parametrize("chunk, retained", [(20, 0), (210, 1), (555, 2)])
def test_residual_storage_is_exact_bounded_and_in_input_order(chunk, retained):
    y = np.arange(73 * 16, dtype=np.float32).reshape(73, 16) + 1
    y[8:12] = 0
    y = sp.csr_matrix(y)
    order = np.random.default_rng(924).permutation(y.shape[0])
    active = np.arange(y.shape[1]) % 7 != 0
    mat = RowBlockMatrix(y, torch.device("cpu"), row_order=order, active_genes=active, max_block_nnz=chunk)
    def marks(rows, cols, values):
        return (values - (rows + 1).float()) / (cols + 1).float()
    tables = spec._cpu_residual_cache(mat, marks, 4)
    if not retained:
        assert tables is None
        return
    assert tables is not None
    memory = 0
    gen = torch.Generator().manual_seed(893)
    for raw, pair in zip(mat.iter_blocks(), tables, strict=True):
        start, stop, rows, cols, values = raw
        first, last, fwd, rev = pair
        assert (start, stop) == (first, last)
        if not rows.numel():
            assert fwd is None and rev is None
            continue
        assert (rev is not None) == (retained == 2)
        ref = spec._build_int32_csr_pair(rows, cols, marks(rows.long() + start, cols.long(), values).double(),
                                         stop - start, mat.n_vars, assume_row_sorted=True)
        for r, m in zip(ref, (fwd, rev if rev is not None else fwd.tocsc().T)):
            dense = torch.randn((m.shape[1], 9), dtype=torch.float64, generator=gen)
            same_bits(spec._cached_mm(m, dense), spec._csr_mm(r, dense))
        memory += sum(a.nbytes for m in (fwd, rev) if m is not None for a in (m.indices, m.indptr, m.data))
    assert 0 < memory <= 48 * chunk
    np.testing.assert_array_equal(y.toarray()[order][:, active], mat._extract_row_slice_csr(0, mat.n_obs).toarray())


@pytest.mark.parametrize("size", [17, 8192])
def test_segmented_likelihood_sums_preserve_rounding_and_signs(size):
    # With few rows a sum of quantized integers needs more than 53 bits;
    # many short rows fit exactly in a double. Check both against scatter.
    gen = torch.Generator().manual_seed(660)
    row = torch.arange(size).repeat_interleave(3)
    row = row[row % 11 != 2]
    offsets = dbl._row_offsets(row, size).numpy()
    terms = torch.randn(len(row), dtype=torch.float64, generator=gen)
    terms[::3] *= 2. ** -62
    terms[1::3] = -terms[2::3]
    for values in (terms, torch.full_like(terms, -0.)):
        expected = amb._added((size,), row, values)
        same_bits(dbl._row_sums(values.clone(), offsets), expected)


def test_ordered_pair_thinning_preserves_all_draws():
    gen = torch.Generator().manual_seed(1008)
    rows = torch.tensor([0, 0, 0, 2, 2, 3, 4, 4], dtype=torch.int32)
    cols = torch.tensor([2, 3, 7, 1, 5, 1, 4, 6], dtype=torch.int32)
    # The event at index 2, rounded to zero in an earlier parent join,
    # still consumes a draw from the fractional stream.
    values = torch.tensor([3.5, 1., 0., 7., 17., .25, .9, 5.])
    target = torch.tensor([2., 4., 13., 0., 7., 0.])
    depth = amb._added(target.shape, rows.long(), values)
    prob = (target.double() / depth.clamp(min=1.)).clamp(0., 1.).float()[rows.long()]
    state = gen.get_state()
    base = values.floor()
    kept = torch.binomial(base, prob, generator=gen)
    kept += (torch.rand(len(rows), generator=gen) < (values - base) * prob).float()
    end = gen.get_state()
    gen.set_state(state)
    actual = dbl._binomial_thin_to_targets(rows, cols, values, len(target), target, gen)
    live = kept > 0
    for got, want in zip(actual, (rows[live], cols[live], kept[live])):
        same_bits(got, want)
    same_bits(gen.get_state(), end)
