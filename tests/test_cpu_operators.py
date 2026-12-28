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


def test_peer_derivatives_retain_positive_zero():
    levels = amb._Levels(4., torch.device('cpu'))
    n, g = 4, 71
    rate = torch.ones((n, g, levels.J))
    kind = (torch.arange(g) % 3)[None].expand(n, -1)
    shape = (n, g, levels.E)
    table = amb._Tables(torch.full(shape, 1000.), torch.ones(shape), torch.ones(shape),
                        -torch.ones((n, g, 1)), torch.ones((n, g, 1)), torch.ones(n), .2, False)
    state = levels.begin(torch.ones(levels.E), 1, table)
    parts, makes, density = levels.seen(rate, table, kind, state.silent, state.own,
                                       state.pace, state.spread, state.deviation)
    truth = levels.together(parts.sum(1), state.nobody, state.common, state.deviation, False)
    made = torch.where((kind > 0)[..., None], makes, truth[1])
    expected = (*truth, made, parts[1] + truth[1] * parts[5], parts[2] + truth[1] * parts[6],
                (density * rate).sum(-1))
    actual = amb._peer_sum(levels, rate, table, kind, state, state.deviation)
    for got, want in zip(actual, expected):
        same_bits(got, want)


def test_conditional_likelihood_keeps_full_nonlinear_width():
    levels = amb._Levels(9., torch.device('cpu'))
    t, v, g = 2, 7, 129
    gen = torch.Generator().manual_seed(4321)

    def rand(*shape):
        return torch.rand(shape, generator=gen)

    types = torch.arange(t)
    pick = types.repeat_interleave(v)
    kind = torch.randint(0, 3, (t, g), generator=gen)
    rate = levels.rates(rand(t, g).double() * 500, torch.full((t,), 100.), rand(g).double())
    width = len(amb.SHARES_OF_SOUP)
    growth = amb._Growth(rand(t, g), .1 + rand(t, g), rand(t, g),
                         rand(t, width), rand(t).double(), rand(t, width))
    vague, more = rand(g), .01 * rand(t * v, 1)
    rest, law = rand(7, t, g, levels.E), -rand(g, levels.E)
    state = amb._State(rand(t, 3), rand(t, 3, levels.pieces.shape[1]), .25, rand(levels.E),
                       torch.ones(1), rand(t), .25 * rand(t), torch.tensor(.25), .1 * rand(g, levels.E))
    state = state._replace(own=state.own / state.own.sum(-1, keepdim=True))
    first = tuple(r[pick] for r in rate)
    tables = levels.tables(first, .2, amb._Growth(*(r[pick] for r in growth)), more, vague)
    silent, own = state.silent[pick], state.own[pick]
    work = torch.empty_like(first[0])
    apply = amb._variant_block(
        levels, rate[0], tables, kind[pick], state.pace[pick], state.spread[pick],
        state.deviation, rest, state.nobody, state.common, v, work,
    )
    for i in range(4):
        mine, m, n, seen = levels.seen_together_contracted(
            first[0], tables, kind[pick], silent, own, state.pace[pick], state.spread[pick],
            state.deviation, rest, state.nobody, state.common, v, keep=(i == 3),
        )
        basis = torch.einsum("bkp,kpj->bkj", own, levels.pieces)
        for got, expected in zip(apply(silent, basis, i == 3), (mine, m, n, seen)):
            if expected is None:
                assert got is None
            else:
                same_bits(got, expected)
        if i < 3:
            made = (m * torch.softmax(law + seen, -1)).sum(-1)
            count = levels.count(first[0], None, made, kind[pick], norm=n)
            same_bits(levels.count(rate[0], None, made, kind[pick], norm=n, work=work), count)
            silent, own = levels.update(own, count)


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


@pytest.mark.parametrize('types, genes', [(2, 1), (3, 1), (3, 13), (8, 350)])
def test_curvature_uses_the_full_ordered_reduction(types, genes):
    import torch.backends.opt_einsum as oe

    gen = torch.Generator().manual_seed(55)
    b = torch.rand(types, genes, 131, generator=gen)
    b[::2].mul_(1e-6)
    weight = torch.randn(genes, 131, generator=gen)
    storage = b.new_empty(types * types * (genes + 3) * 131)
    with oe.flags(enabled=False):
        original = torch.einsum("age,bge,ge->ab", b, b, weight)
        same_bits(amb._curvature(b, weight, storage), original)
    if oe.is_available():
        with oe.flags(enabled=True):
            original = torch.einsum("age,bge,ge->ab", b, b, weight)
            same_bits(amb._curvature(b, weight), original)


def test_reverse_positions_and_all_norms():
    gen = torch.Generator().manual_seed(290)
    levels = amb._Levels(9., torch.device("cpu"))
    t, genes = 3, 241
    k = torch.randint(3, (t, genes), generator=gen)
    rates = torch.randn(t, 2 * genes, levels.J, generator=gen)[:, ::2].abs()
    seed = torch.rand(t, levels.E, 2 * genes, generator=gen) * (levels.J + 2) - 1
    for positions in (seed.transpose(1, 2)[:, ::2], seed[:, None, :, 0].expand(t, genes, -1)):
        prior = torch.rand(t, 3, levels.pieces.shape[1], generator=gen)
        values = torch.einsum("bkp,kpj->bkj", prior, levels.pieces)
        table = rates * levels.density(prior, k)
        upper = amb._upper(table)
        y = amb._read(upper, positions) @ levels._filter(.2, table.dtype)
        normalizer = upper[..., 0]
        simple = levels._from(table, positions, .2, return_norm=True)
        loop = amb._upper_map(levels, rates, k, positions, .2)(values)
        for value, norm in (simple, loop):
            same_bits(value, y)
            same_bits(norm, normalizer)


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


@pytest.mark.parametrize("seed,t,v,g,grid", [(135, 4, 10, 1, False), (134, 4, 3, 17, True), (162, 3, 4, 3, False)])
def test_full_width_shared_likelihood_matches_unfactored(seed, t, v, g, grid):
    # A CPU vector kernel and its scalar tail can round log(1+exp(x))
    # differently. Using identical entries is not enough: width matters.
    gen = torch.Generator().manual_seed(seed)
    lev = amb._Levels([4., 9.][seed % 2], torch.device("cpu"))
    b, e, j, p = t * v, lev.E, lev.J, lev.pieces.shape[1]
    def uniform(*s):
        return torch.rand(s, generator=gen)
    def normal(*s):
        return torch.randn(s, generator=gen)
    rate = uniform(b, g, j).log().exp().clamp(min=1e-12)
    rate[:, ::5, :j // 2] = 1e-12
    tab = amb._Tables(normal(b, g, e).mul_(5).clamp_(-50, 20),
                      uniform(b, 1 if grid else g, e).mul_(j + 4).sub_(2).expand(-1, g, -1),
                      uniform(b, g, e), normal(b, g, 1) * .3, uniform(b, g, 1).square().clamp(min=1e-8),
                      torch.ones(b), amb.STRAY[seed % 4], False)
    kind = torch.randint(0, len(lev.pieces), (b, g), generator=gen)
    silent = uniform(b, 3).clamp_(1e-4, .9999)
    own = uniform(b, 3, p)
    own /= own.sum(-1, keepdim=True)
    args = (uniform(b).double() + .5, (uniform(b) * .15 + .02).double(), normal(g, e) * .1,
            normal(7, t, g, e) * .2, .2, torch.tensor(.25, dtype=torch.float64), v)
    apply = amb._variant_block(lev, rate, tab, kind, *args)
    for put in (True, False):
        old = lev.seen_together_contracted(rate, tab, kind, silent, own, *args, keep=put)
        new = apply(silent, torch.einsum("bkp,kpj->bkj", own, lev.pieces), put)
        for u, w in zip(old, new):
            if u is None:
                assert w is None
            else:
                same_bits(u, w)
        silent = silent.flip([0])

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
