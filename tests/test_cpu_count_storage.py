import torch
from types import SimpleNamespace
from meniscus import _ambient as a


def _reference(blocks, cell, genes, weight):
    keys, parts = torch.zeros(0, dtype=torch.long), torch.zeros((0, 2), dtype=torch.float64)
    for row, gene, x in blocks():
        k = torch.round(x).long().clamp(min=1)
        k = torch.where(k < 64, k, 64 + (16 * torch.log2(k.double() / 64)).long()).clamp(max=511)
        w = weight[row]
        mixed = torch.cat([keys, (cell[row] * genes + gene) * 512 + k])
        v = torch.cat([parts, torch.stack([w, w * x.double()], 1)])
        keys, to = torch.unique(mixed, return_inverse=True)
        parts = a._added((len(keys), 2), to, v)
    return keys, parts


def test_sparse_and_ragged_dyadic_count_recurrence():
    gen = torch.Generator().manual_seed(71763)
    for seed in range(12):
        n, g = 112, 7
        cell = torch.randint(5, (n,), generator=gen)
        r = torch.randint(n, (2719,), generator=gen)
        c = torch.randint(g, (len(r),), generator=gen)
        x = (3 * torch.rand(len(r), generator=gen)).double()
        w = torch.rand(n, generator=gen).double()
        if seed % 2:
            x[::23] = 2. ** 55
        if seed % 3 == 0:
            w[1::2].neg_()
        if seed % 4 == 0:
            w = w.float()
        w[0::11] = 0.
        w[2::3] *= 2. ** -90
        if seed % 5 == 0:
            w *= 2. ** -34
        def blocks():
            yield r[:0], c[:0], x[:0]
            for i in range(0, len(r), 113):
                yield r[i:i + 113], c[i:i + 113], x[i:i + 113]
            yield r[:0], c[:0], x[:0]
        ks, ps = _reference(blocks, cell, g, w)
        proposed = a._count_table(blocks, cell, g, w)
        if seed % 2:
            assert proposed is None
        else:
            assert proposed is not None
            assert torch.equal(ks, proposed[0])
            assert torch.equal(ps.view(torch.int64), proposed[1].view(torch.int64))
        state = SimpleNamespace(G=g, device=cell.device)
        a._Types._histogram(state, blocks, cell, w)
        assert torch.equal(state._cell, ks // 512 // g)
        assert torch.equal(state._gene, ks // 512 % g)
        if proposed is not None:
            assert torch.equal(state._w.view(torch.int64), ps[:, 0].view(torch.int64))
            assert torch.equal(state._x.view(torch.int64), (ps[:, 1] / ps[:, 0].clamp(min=1e-300)).view(torch.int64))
        else:                                                                  # without the table blocks are put together in another order: equal up to the grid that sums are taken on
            terms = torch.stack([w[r].double(), w[r].double() * x.double()], 1).abs()
            grid = float(terms.max()) * len(r) ** 2 * 2. ** -62
            sure = ps[:, 0] > 1e6 * grid
            assert bool(((state._w - ps[:, 0]).abs() <= grid).all())
            assert bool(((state._x * state._w - ps[:, 1]).abs()[sure] <= grid + 1e-12 * ps[sure, 1].abs()).all())


def test_sparse_group_uses_sparse_space_before_allocating_endpoints(monkeypatch):
    # Only two labels are present. The gap is a name, not a memory request.
    cell = torch.tensor([0, 1 << 26])
    weight = torch.ones(2)
    def blocks():
        yield torch.arange(2), torch.tensor([0, 2]), torch.ones(2)
    keys, parts = _reference(blocks, cell, 3, weight)
    full = torch.full
    def bounded(shape, *args, **kwargs):
        if torch.Size(shape).numel() > len(cell) * 3:
            raise AssertionError("allocated unobserved group labels")
        return full(shape, *args, **kwargs)
    monkeypatch.setattr(torch, "full", bounded)
    state = SimpleNamespace(G=3, device=cell.device)
    a._Types._histogram(state, blocks, cell, weight)
    assert torch.equal(state._cell, keys // 512 // 3)
    assert torch.equal(state._gene, keys // 512 % 3)
    assert torch.equal(state._w, parts[:, 0])
