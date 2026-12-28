"""The accelerated flow key must contain every rounded coefficient."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from meniscus import _flow as flow


@pytest.mark.parametrize("width", [1, 3, 15, 16, 17, 28, 29, 64, 149, 257, 1024])
@pytest.mark.parametrize("order", [0, 1])
def test_depth_table_keeps_all_distinct_responses(width, order):
    gen = torch.Generator().manual_seed(414)
    genes, n = 179, 511
    mat = SimpleNamespace(device=torch.device('cpu'), total_nnz=10000, max_block_nnz=2000000)
    amp = torch.randn(genes, width, dtype=torch.float64, generator=gen)
    if order:
        amp = amp.T.contiguous().T
    vectors = torch.randn((17, width), dtype=amp.dtype, generator=gen)
    vectors[1] = vectors[0]
    vectors[1, 0] = torch.nextafter(vectors[0, 0], vectors[0, 0].new_tensor(0.))
    vectors[2], vectors[3] = 0., -0.
    groups = [vectors[(torch.arange(n)+i) % len(vectors)] for i in range(2)]
    events = torch.randint(n, (3911,), generator=gen)
    features = torch.randint(genes, (len(events),), generator=gen)
    banks = flow._gain_bank(mat, amp, *groups)
    assert len(banks[0][0]) == len(vectors)
    assert banks[0][0] is banks[1][0]
    for bank, rows in zip(banks, groups):
        actual = flow._event_gain(bank, amp, rows, events, features)
        expected = (amp[features] * rows[events]).sum(1)
        assert actual.numpy().tobytes() == expected.numpy().tobytes()


def test_depth_table_never_expands_wide_sparse_input():
    gen = torch.Generator().manual_seed(913)
    amp = torch.randn((100, 8), dtype=torch.float64, generator=gen)
    rows = torch.randn((1001, 8), dtype=torch.float64, generator=gen)
    for nnz, capacity in [(2000, 60000000), (-1, 20), (200005, 10000)]:
        mat = SimpleNamespace(device=torch.device('cpu'), total_nnz=nnz, max_block_nnz=capacity)
        assert flow._gain_bank(mat, amp, rows, rows) == (None, None)
