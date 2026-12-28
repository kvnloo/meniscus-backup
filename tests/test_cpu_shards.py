"""A shard has one global dyadic unit, including all missing or zero cells."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import _ambient as a
from meniscus._matrix import RowBlockMatrix


@pytest.mark.parametrize("step", [1, 7, 32, 143])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_shard_has_one_rounding_unit(monkeypatch, dtype, step):
    monkeypatch.setattr(a, "CHUNK", step)
    gen = torch.Generator().manual_seed(793)
    device = torch.device('cpu')
    phi = (1.0 + torch.rand(17, generator=gen)).double()
    w = torch.rand(17, generator=gen).double()
    state = torch.randint(5, (17,), generator=gen)
    cols = torch.randint(13, (127,), generator=gen, dtype=torch.int32)
    row = torch.randint(15, (127,), generator=gen, dtype=torch.int32).sort().values
    for power in (0, 32, 66):
        x = torch.rand(127, generator=gen, dtype=dtype)
        x[-1] = 2. ** power
        x[3::11] = 0.
        old = x.clone()
        left = torch.rand(17, generator=gen, dtype=torch.double)
        y = torch.rand((5, 13), generator=gen, dtype=torch.double)
        left_ref = left + a._added((17,), row.long(), x.double() / phi[row.long()])
        eff = x.double() / phi[row.long()] * w[row.long()]
        target = state[row.long()] * 13 + cols.long()
        y_ref = y + a._added((65,), target, eff).view_as(y)
        a._shard_sum(row, x, phi, left)
        a._shard_sum(row, x, phi, y, cols, state, w)
        for truth, val in [(y_ref, y), (left_ref, left), (old, x)]:
            assert truth.numpy().tobytes() == val.numpy().tobytes()


@pytest.mark.parametrize("scale", [0., 1., 10.])
@pytest.mark.parametrize("capacity", [2, 2000])
def test_ordered_clean_csr_keeps_empty_rows_zeros_and_active_map(scale, capacity):
    rng = np.random.default_rng(775)
    x = sp.csr_matrix(rng.poisson(.7, (43, 19)).astype('f'))
    x.data[::7] = 0.
    raw = x.copy()
    active = np.arange(x.shape[1]) % 3 != 1
    genes = np.flatnonzero(active)
    perm = np.r_[np.arange(10), np.arange(32, 18, -1), 23, 23, np.arange(34, 43)]
    mat = RowBlockMatrix(x, torch.device('cpu'), active, perm, max_block_nnz=capacity)
    out = a._CleanCSR(mat, x.shape[1], genes)
    for b, e in ((0, 0), (0, 5), (5, 8), (8, len(perm))):
        for first, last, r, c, v in mat.iter_row_range(b, e):
            out.write(first, last, r.numpy(), c.numpy(), v.numpy() * scale)
    z = out.finish()
    ref = (raw[perm] * scale).multiply(active).tocsr()
    ref.eliminate_zeros()
    assert z.shape == ref.shape
    for p in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(z, p), getattr(ref, p))
        np.testing.assert_array_equal(getattr(raw, p), getattr(x, p))
