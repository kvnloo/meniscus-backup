"""States of droplets, tissues without cell types, and what the empty droplets say: ambient RNA."""
import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

import meniscus._ambient as amb
from meniscus import Meniscus
from meniscus._matrix import RowBlockMatrix

CPU = torch.device("cpu")


def _types(rng, types=3, genes=400, own=60):
    P = rng.gamma(2.0, 1.0, (1, genes)).repeat(types, 0)
    for c in range(types):
        P[c, c * own:(c + 1) * own] *= 12.0
    return P / P.sum(1, keepdims=True)


def _shallow_together(seed=0, n=900):
    """Droplets of three types; the shallow ones of all types were put into one state."""
    rng = np.random.default_rng(seed)
    P, c = _types(rng), np.arange(n) % 3
    depth = rng.lognormal(np.log(1500.0), 0.8, n)
    X = sp.csr_matrix(rng.poisson(depth[:, None] * P[c]).astype(np.float32))
    return X, c, np.where(depth < np.quantile(depth, 0.3), 3, c)


def _purity(state, c):
    return sum(np.bincount(c[state == s]).max() for s in np.unique(state)) / len(c)


def test_shallow_droplets_leave_the_state_that_holds_all_types():
    X, c, state = _shallow_together()
    assert _purity(state, c) < 0.85
    found = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(c)), torch.as_tensor(state)).numpy()
    assert _purity(found, c) > 0.97


def test_sorting_does_not_depend_on_the_order_of_droplets():
    X, c, state = _shallow_together(1)
    order = np.random.default_rng(2).permutation(len(c))
    one = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(c)), torch.as_tensor(state)).numpy()
    two = amb.sorted_droplets(RowBlockMatrix(X[order], device=CPU), torch.ones(len(c)), torch.as_tensor(state[order])).numpy()
    np.testing.assert_array_equal(one[order], two)


def test_a_state_of_empty_rows_takes_no_droplets():
    X, c, state = _shallow_together(3)
    X, state = sp.vstack([sp.csr_matrix((5, X.shape[1]), dtype=np.float32), X], format="csr"), np.r_[np.full(5, 4), state]
    found = amb.sorted_droplets(RowBlockMatrix(X, device=CPU), torch.ones(len(state)), torch.as_tensor(state)).numpy()
    assert _purity(found[5:], c) > 0.97


def test_nothing_is_removed_from_cells_without_types_and_without_soup():
    """Cells spread over a plane of states: cut into types, neighbours share much RNA, which is no soup."""
    rng, n, genes = np.random.default_rng(40), 600, 500
    base = np.log(rng.lognormal(-1.5, 0.8, genes))
    M = base + sum(np.outer(rng.beta(1, 1, n), rng.normal(0, 1.0, genes)) for _ in range(2))
    P = np.exp(M)
    P /= P.sum(1, keepdims=True)
    depth = np.exp(rng.normal(np.log(5000.0), 0.45, n)).clip(200, 40000)
    X = sp.csr_matrix(rng.poisson(rng.gamma(5.0, depth[:, None] * P / 5.0)).astype(np.float32))
    for given in (dict(), dict(empty_profile=np.asarray(X.sum(0)).ravel())):
        clean = Meniscus(device="cpu", seed=0).fit_transform(X, **given)["X_clean"]
        assert abs(clean.sum() / X.sum() - 1) < 1e-6


def test_molecules_spilled_together_count_once_in_the_soup():
    genes = 60
    even = np.tile((np.arange(genes) % 3 + 1.0).astype(np.float32), (100, 1))
    spilled = even.copy()
    spilled[:2, 0] = 150.0
    shares = []
    for X in (even, spilled):
        m = RowBlockMatrix(sp.csr_matrix(X), device=CPU)
        count, squares = amb.summarise_empties(lambda: ((r.long(), g.long(), x) for _, _, r, g, x in m.iter_blocks()), genes, CPU)
        np.testing.assert_allclose(count, X.sum(0))
        np.testing.assert_allclose(squares, (X ** 2).sum(0))
        bulk = torch.as_tensor(even.sum(0) / even.sum(), dtype=torch.float64)
        shares.append(float(amb._soup_profile(torch.as_tensor(count), torch.as_tensor(squares), bulk)[0]))
    raw = spilled[:, 0].sum() / spilled.sum()
    assert shares[1] < shares[0] + 0.3 * (raw - shares[0])


def _with_broken_cells(soup, seed=5, n=1500, genes=1200, types=10, markers=30, rare=0.06, uneven=0.8):
    """Droplets of ten types, all of about the same depth, beside soup that is nearly all of two genes, each of which one rare type makes: red cells and plasma cells broke.  The amount of soup differs a lot from droplet to droplet."""
    rng = np.random.default_rng(seed)
    P, shared = np.zeros((types, genes)), 2 + markers * types
    P[:, shared:] = rng.gamma(2.0, 1.0, genes - shared)                        # genes of all types
    P *= 0.8 / P.sum(1, keepdims=True)
    for c in range(types):
        P[c, 2 + markers * c:2 + markers * (c + 1)] = 0.2 / markers            # and of one
    for c in range(2):
        P[c] *= 0.5
        P[c, c] = 0.5
    broken = (0.45 * P[0] + 0.45 * P[1] + 0.1 * P[2:].mean(0)) * rng.lognormal(0.0, 0.5, genes)          # what is lost from broken cells differs from that of the cells, gene by gene
    c = rng.choice(types, n, p=np.r_[rare, rare, np.full(types - 2, (1 - 2 * rare) / (types - 2))])
    own = rng.poisson((rng.lognormal(0.0, 0.4, n) * 2000.0)[:, None] * P[c])
    foreign = rng.poisson((soup * rng.gamma(uneven ** -2, uneven ** 2, n))[:, None] * broken / broken.sum())
    return own, foreign, c


def test_soup_of_two_genes_that_every_droplet_shows_is_removed():
    own, foreign, c = _with_broken_cells(300.0)
    X = (own + foreign).astype(np.float32)
    assert (X[:, :2] > 0).mean() > 0.99                                        # no type can be seen not to make them
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X))["X_clean"].toarray()
    others = c > 1
    assert clean[others][:, :2].sum() < 0.25 * X[others][:, :2].sum()          # of the cells that do not make them, all is soup
    assert clean[:, 2:].sum() > 0.97 * own[:, 2:].sum()
    assert clean[c == 0, 0].sum() > 0.8 * own[c == 0, 0].sum() and clean[c == 1, 1].sum() > 0.8 * own[c == 1, 1].sum()


def test_nothing_is_removed_where_no_cell_broke():
    X = sp.csr_matrix(_with_broken_cells(0.0)[0].astype(np.float32))
    clean = Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"]
    assert abs(clean.sum() / X.sum() - 1) < 1e-6


def test_three_shallow_droplets():
    X = np.zeros((3, 20), dtype=np.float32)
    X[0, [4, 7, 9]] = 1.0
    X[2, [10, 13, 16, 18]] = 1.0
    out = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X))
    assert np.isfinite(out["ambient_fraction"]).all()


def test_the_equations_for_how_types_grow_can_always_be_solved():
    """What genes say about the growth of the types that make them, their own deviations fitted along, is never negative definite, so that with any prior there is a solution."""
    gen = torch.Generator().manual_seed(0)
    for scale in (1e-3, 1.0, 1e4):
        bend = scale * torch.rand((2, 6, 40, 9), generator=gen)                 # two explanations, six types, forty genes, nine levels
        pull, move = scale * torch.randn(bend.shape, generator=gen), torch.randn((2, 1, 40, 9), generator=gen)
        doubt = 1 / (bend.sum(1, keepdim=True) + 1e-6 * scale)                 # nothing else is known of a gene
        matrix = amb._Levels.own_growth(pull, bend, torch.ones_like(bend), torch.rand(move.shape, generator=gen), move, doubt, torch.ones_like(bend))[0]
        assert float(torch.linalg.eigvalsh((matrix + matrix.mT) / 2).min()) > -1e-4 * scale


def test_a_type_without_droplets_shows_nothing():
    """Types that were joined leave numbers without droplets."""
    X = sp.csr_matrix(np.random.default_rng(6).poisson(3.0, (200, 30)).astype(np.float32))
    m, depth = RowBlockMatrix(X, device=CPU), torch.as_tensor(np.asarray(X.sum(1)).ravel(), dtype=torch.float64)
    blocks = lambda: ((r.long(), g.long(), x.double()) for _, _, r, g, x in m.iter_blocks())
    type_of = torch.arange(200) % 2 * 2                                        # types 0 and 2: there is no 1
    types = amb._Types(blocks, type_of, type_of, torch.ones(200, dtype=torch.float64), depth, 3, torch.full((30,), 10.0, dtype=torch.float64))
    assert torch.isfinite(types.rate).all() and torch.isfinite(types.Y).all()
    assert (types.Y[1] == 0).all() and (types.Y[[0, 2]] > 0).all()


def test_own_leaks_do_not_have_the_profile_of_one_rare_type():
    """Without soup leaks have the profile of all cells or a plain mean over the types, also if the empty droplets look like one rare type."""
    Y = torch.eye(3, dtype=torch.float64).repeat_interleave(10, 1) * torch.tensor([[1e6], [3e5], [1e4]], dtype=torch.float64)          # every type makes ten genes of its own
    bulk, rare = Y.sum(0) / Y.sum(), Y[2] / Y[2].sum()
    torch.testing.assert_close(amb._mean_profile(bulk, bulk, Y), bulk)
    mean = amb._mean_profile(rare, bulk, Y)
    torch.testing.assert_close(mean.sum(), torch.ones((), dtype=torch.float64))
    assert 10 * float(bulk[20:].sum()) < float(mean[20:].sum()) < 0.34


def test_soup_that_follows_capture_is_told_by_its_profile():
    """Soup that is in proportion to what a droplet captures looks like own RNA but for its profile, which is that of the empty droplets: more of some types than there is of them."""
    rng, genes = np.random.default_rng(3), 900
    P = rng.gamma(0.5, 1.0, (5, genes)) * rng.lognormal(0.0, 1.0, genes)
    for c in range(5):
        P[c, [g for g in range(500) if g // 100 != c]] = 0.0                   # what other types make
    P /= P.sum(1, keepdims=True)
    soup = np.array([0.05, 0.05, 0.1, 0.2, 0.6]) @ P                                   # cells of the last types broke more often than others
    c, size = np.repeat(np.arange(5), [600, 400, 300, 200, 60]), rng.lognormal(0.0, 0.5, 1560)
    native, foreign = rng.poisson((6000.0 * size)[:, None] * P[c]), rng.poisson((400.0 * size)[:, None] * soup)
    cells, empties = (ad.AnnData(sp.csr_matrix(x.astype(np.float32))) for x in (native + foreign, rng.poisson(60.0 * soup, (4000, genes))))
    cells.var_names = empties.var_names = [f"g{i}" for i in range(genes)]
    out = Meniscus(device="cpu", seed=0).fit_transform(cells, empty_adata=empties, copy=True)
    clean = out.layers["meniscus_clean"].toarray()
    assert 0.6 < (native + foreign - clean).sum() / foreign.sum() < 1.3
    assert np.minimum(clean, native).sum() > 0.95 * native.sum()


def test_zeros_and_ones_are_no_soup():
    """If counts are cut at one, what every droplet shows is exactly one, in all types alike and whatever the depth, as if it were soup.  But molecules fall into droplets at random: some would hold none, and some two."""
    rng = np.random.default_rng(5)
    P = rng.gamma(0.5, 1.0, (4, 600)) * rng.lognormal(0.0, 1.0, 600)
    for c in range(4):
        P[c, 60 * c:60 * (c + 1)] = 0.0                                        # each type lacks some genes
    P /= P.sum(1, keepdims=True)
    X = rng.poisson((rng.lognormal(np.log(3000.0), 0.5, 1200))[:, None] * P[np.arange(1200) % 4])
    kind = torch.arange(1200) % 4
    given = lambda values: amb._molecules(((r.long(), g.long(), x.double()) for _, _, r, g, x in RowBlockMatrix(sp.csr_matrix(values.astype(np.float32)), device=CPU).iter_blocks()), kind, 4, 600)
    assert given(X) > 0 > max(given(X > 0), given(np.minimum(X, 2)), given(np.log1p(X)))
    ones = sp.csr_matrix((X > 0).astype(np.float32))
    assert Meniscus(device="cpu", seed=0).fit_transform(ones)["X_clean"].sum() > 0.999 * ones.sum()


def test_evidence_counts_as_far_as_it_holds_when_genes_are_drawn_anew():
    """The evidence for soup is the sum of what genes say.  If they agree it counts in full; if some say much for soup and others much against it, their sum proves nothing."""
    agree, differ = torch.full((2000,), 0.01), torch.zeros(2000)
    differ[:100], differ[100:180] = 1.0, -1.0                                  # a sum of 20 with an error of 13
    assert amb._claim(20.0, agree) > 0.999
    assert amb._claim(20.0, differ) == 0.0
    assert amb._claim(-1.0, agree) == 0.0


def test_groups_of_one_noisy_kind_are_one_type():
    """Single genes differ much from droplet to droplet, and one droplet is thirty times deeper than the others of its group: the group has the profile of that droplet.  It is no type of its own."""
    rng, G = np.random.default_rng(0), 400
    P = rng.gamma(0.5, 1.0, (2, G))
    P /= P.sum(1, keepdims=True)
    state = np.repeat(np.arange(6), [60] * 5 + [20])
    depth = rng.lognormal(np.log(2000.0), 0.3, len(state))
    depth[-1] = 60000.0
    s, one = torch.as_tensor(state), torch.ones(len(state))
    for kinds in (1, 2):
        X = rng.poisson(depth[:, None] * P[state % kinds] * rng.gamma(1.0, 1.0, (len(state), G))).astype(np.float32)
        counts = torch.as_tensor(np.stack([X[state == k].sum(0) for k in range(6)])).double()
        assert amb._merge_from_counts_matrix(counts, s, 6)[1] == kinds + 1     # by chance alone they would not differ so much
        kind, found = amb.merge_states_by_chi2_jsd(RowBlockMatrix(sp.csr_matrix(X), torch.device("cpu")), one, s, one, 6, G)
        assert found == kinds
        assert len(set(zip((state % kinds).tolist(), kind.tolist()))) == kinds


def test_one_noisy_kind_of_cell_holds_no_soup():
    """One kind of cell, and depth and single genes differ widely from droplet to droplet.  Droplets that chance made alike pass for types, and what they lack for soup."""
    rng, n, G = np.random.default_rng(6), 600, 500
    p = rng.lognormal(0.0, 1.25, G)
    p /= p.sum()
    noise = rng.lognormal(0.0, 0.74, G) * np.exp(0.9 * rng.normal(size=n))[:, None] * 1.2
    X = sp.csr_matrix(rng.poisson(rng.gamma(1 / noise, noise * p) * (1200.0 * np.exp(1.4 * rng.normal(size=n)))[:, None]).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert abs(sp.csr_matrix(out["X_clean"]) - X).sum() == 0


def _with_types(types, soup, seed=7, n=1600, genes=900, own=30):
    """Droplets of many types, each with genes that no other makes, beside soup of the profile of all cells together."""
    rng = np.random.default_rng(seed)
    P = np.zeros((types, genes))
    P[:, own * types:] = rng.gamma(2.0, 1.0, genes - own * types) if genes > own * types else 0.0
    for c in range(types):
        P[c, own * c:own * (c + 1)] = rng.gamma(2.0, 4.0, own)
    P *= rng.lognormal(0.0, 0.3, P.shape)
    P /= P.sum(1, keepdims=True)
    c = np.arange(n) % types
    native = rng.poisson((rng.lognormal(0.0, 0.4, n) * 3000.0)[:, None] * P[c])
    return native, rng.poisson((soup * rng.gamma(25.0, 1.0 / 25.0, n))[:, None] * P.mean(0)), c


def test_more_types_than_can_be_fitted_at_once():
    """Twenty types: some are joined to judge the soup, all are cleaned."""
    native, foreign, _ = _with_types(20, 250.0)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix((native + foreign).astype(np.float32)))["X_clean"].toarray()
    removed = (native + foreign - clean).sum() / foreign.sum()
    assert 0.6 < removed < 1.2
    assert np.abs(clean - native).sum() < 0.8 * foreign.sum()


def _counts(rng, depth, profile, shape):
    """Counts [droplets, genes] of so many molecules of a profile, which differ from droplet to droplet by a gamma law."""
    mean = depth[:, None] * profile
    return rng.poisson(mean * rng.gamma(shape, 1.0 / shape, mean.shape))


def test_what_all_types_make_does_not_hide_the_soup():
    """Six types make every gene, thirty of them ten times as much as the others do: a third of what a type shows could as well be RNA of other cells.  An eighth of all counts is soup."""
    rng, genes, n = np.random.default_rng(444), 600, 100
    base, own, foreign = rng.gamma(1.0, 1.0, genes), [], []
    P = np.tile(base / base.sum(), (6, 1))
    for c in range(6):
        P[c, 30 * c:30 * (c + 1)] *= 10.0
    P /= P.sum(1, keepdims=True)
    for c in range(6):
        depth, soup = rng.lognormal(np.log(2000.0), 0.5, n), rng.lognormal(np.log(300.0), 0.2, n)
        own.append(_counts(rng, depth, P[c], 15.0))
        foreign.append(_counts(rng, soup, P.mean(0), 25.0))
    own, foreign = np.vstack(own), np.vstack(foreign)
    X = sp.csr_matrix((own + foreign).astype(np.float32))
    for given in (dict(), dict(empty_profile=P.mean(0))):
        clean = Meniscus(device="cpu", seed=0).fit_transform(X, **given)["X_clean"].toarray()
        assert 0.6 < (own + foreign - clean).sum() / foreign.sum() < 1.5
        assert np.minimum(clean, own).sum() > 0.9 * own.sum()


def test_a_burst_of_a_few_genes_is_no_soup():
    """Droplets of three types that differ in depth by sixty genes of their own only: what all types make alike does not follow the depth, as soup would not, but is their own."""
    rng, genes = np.random.default_rng(444), 600
    base, X = rng.gamma(1.0, 1.0, genes), []
    shared = np.r_[np.zeros(200), base[200:]] / base[200:].sum()
    for c in range(3):
        burst = np.zeros(genes)
        burst[60 * c:60 * (c + 1)] = 1.0 / 60.0
        X.append(_counts(rng, rng.lognormal(np.log(1000.0), 0.15, 250), shared, 20.0) + _counts(rng, rng.lognormal(np.log(1500.0), 0.9, 250), burst, 15.0))
    X = sp.csr_matrix(np.vstack(X).astype(np.float32))
    clean = Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"]
    assert clean[:, 200:].sum() > 0.99 * X[:, 200:].sum() and clean.sum() > 0.99 * X.sum()


def test_explanations_side_by_side_are_as_one_by_one():
    """A graphics card fits several explanations at once: they do not see each other."""
    pairs, claims = [], amb._Search.claims

    def compare(self, best):
        models, loads, abreast = [best | dict(kappa=kappa) for kappa in (0.0, 0.3, 0.9)], [best["total"]] * 3, self.abreast
        for work in (lambda: self._fit(models, 3, loads), lambda: self._by_type(models, loads)):
            both = []
            for self.abreast in (1, 3):
                both.append(work())
            pairs.extend(zip(*both))
        self.abreast = abreast
        return claims(self, best)

    native, foreign, _ = _with_types(4, 300.0, n=400, genes=300)
    amb._Search.claims = compare
    try:
        Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix((native + foreign).astype(np.float32)))
    finally:
        amb._Search.claims = claims
    assert len(pairs) == 6
    for one, other in pairs:
        assert one["foreign"] == other["foreign"] and abs(one["score"] - other["score"]) < 1e-5 * abs(one["score"])
        torch.testing.assert_close(one["state"].silent, other["state"].silent, atol=2e-3, rtol=0)
