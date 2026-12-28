"""Anchor workspace reuse must preserve ties and all rows of the Lloyd pass."""
import pytest
import torch

from meniscus._alignment import fast_kmeans_anchors


def _reference(z, groups, rounds):
    # Independent dense formula, for a single aggregation panel.
    centered = z.double() - z.double().sum(0) / len(z)
    size = centered.norm(dim=1).clamp(min=1e-12)
    scale = float(torch.quantile(size.float(), 0.98))
    x = centered * (scale / size).clamp(max=1.)[:, None]
    norm = (x * x).sum(1)
    seeds = [norm.argmin()]
    nearest = ((x - x[seeds[0]]) ** 2).sum(1)
    for _ in range(1, groups):
        seeds.append(nearest.argmax())
        nearest = torch.minimum(nearest, ((x - x[seeds[-1]]) ** 2).sum(1))
    centers = x[torch.stack(seeds)].clone()
    for _ in range(rounds):
        dist = norm[:, None] + (centers * centers).sum(1) - 2. * (x @ centers.T)
        labels = dist.clamp_min(0.).argmin(1)
        mask = (labels[:, None] == torch.arange(groups)).double()
        total = mask.sum(0)
        live = total > 0
        centers[live] = (mask.T @ x)[live] / total[live, None]
    return labels


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('width', [1, 7, 33])
def test_strided_anchor_assignment(dtype, width):
    g = torch.Generator().manual_seed(218)
    z = torch.randn(width, 315, generator=g, dtype=dtype).T
    z[::7] = z[1].clone()
    z[-1] *= 1e4
    before = z.clone()
    expected = _reference(z, 9, 5)
    assigned = fast_kmeans_anchors(z, 9, n_lloyd=5)
    assert torch.equal(assigned, expected)
    assert torch.equal(before, z)


@pytest.mark.parametrize('n', [8191, 8192, 8193, 65535, 65536, 65537])
def test_scratch_tail_preserves_two_tied_populations(n):
    # Both one-dimensional groups have identical within-group coordinates,
    # including the lone last row of a new panel.
    ids = torch.arange(n) % 2
    z = torch.stack([ids.float(), -ids.float()], dim=1)
    assert torch.equal(fast_kmeans_anchors(z, 2), ids)
    assert fast_kmeans_anchors(torch.zeros_like(z), 3).count_nonzero() == 0
