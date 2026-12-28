"""Ambient RNA of one physical sample (capture channel).

A droplet of depth L that holds a cell of type c shows of gene g, on average,

    soup       s_g                 dissolved RNA: the same amount in every droplet, whatever cell it holds
    swapped    r * L * b_g         molecules exchanged between droplets while the library is made and read: the same share of
                                   every droplet, with the profile b of all cells together
    own        o_cg * L / L_c      what the type makes, in proportion to depth; zero for genes it does not make
    second     m_i * P_kg          another cell, or a second state, in the same droplet: many genes of one other type at once

Soup and swapped molecules are foreign and are removed; everything else stays.  Three facts tell soup from own RNA:
no type can lie below the soup; types that do not make a gene all meet exactly at the soup; soup does not grow with depth.
With empty droplets the soup's profile is theirs, up to the error their counts leave.  Without them its level relative to
the cells' bulk is learned over all genes, and the claim that there is soup at all has to be proven by its lack of growth.

The droplets' counts are summed by cell type and depth (``_Types``).  An explanation of a sample (``_Search``) holds the
soup's level of every gene, every type's share of swapped molecules, and how much own RNA types show and how it grows with
depth.  Levels lie on a grid and are averaged over; everything else is fitted to them by expectation maximisation
(``_Levels.fit``).  The best explanation is searched from several first guesses and compared with the best one without
soup; how much better it is decides how much is removed.  Then every type, every state of it, and every count is judged.
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Iterator, NamedTuple

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor

from ._matrix import RowBlockMatrix

F64 = torch.float64
Blocks = Callable[[], Iterator[tuple[Tensor, Tensor, Tensor]]]

# Resolution of the numerical grids: results do not depend on them once they are fine enough.
STEP = 0.1                      # step of every grid of log rates
CHUNK, GENES = 2_000_000, 4000  # counts, and genes, handled at once
DEPTH_BINS = 8                  # depth bins per type (equal weight)
MAIN_TYPES, ENOUGH = 12, 20     # the largest types, of at least 20 droplets, decide about the soup; all types are cleaned
TOGETHER = 4                    # types whose share of foreign RNA is improved at once
ROUGH_GENES, SEARCH_GENES = 1000, 2000      # genes that decide which explanation is the best, at first and later; it is then fitted to all genes

# Statistical constants.
SMOOTH, STRANGE = 0.6, 1.2      # own expression has no features sharper than this (log units), relative to that of the other cells, and to the soup where only the soup clearly holds the gene; a sharper pile is foreign RNA
WITNESS = 1.0                   # a gene can prove a type silent if another type shows it more than e^WITNESS times higher
PROOF = 3.0                     # log likelihood that a claim needs (one in twenty)
ODD_FOLD = 10.0                 # a droplet is odd for a gene from this many times the type's typical rate on
EXACT = 0.03                    # relative accuracy that is claimed for any mean of counts
SWAP_CENTRE, SWAP_SPREAD = 0.006, 0.4       # share of a droplet's molecules that were swapped in, where it can be measured: 0.3 to 1.3 % (log-normal)
SWAP_DIFFER = 0.3               # by how much it differs from type to type (log units)
SWAP_KNOWN, SWAP_VAGUE = 0.2, 0.5           # swapped molecules have the profile of all cells, gene by gene up to this much; from cells that were not given that of the soup, up to this much
SOUP_SPREAD = 0.2               # the amount of soup differs from droplet to droplet, and from type to type, by this much (relative), as the depth of empty droplets does
PRECISE = 0.05                  # foreign RNA follows depth as expected, up to this much in the exponent; own genes differ more, by how much is measured type by type
PACE_SPREAD = 0.1               # the typical own gene of a type follows depth about like all its own RNA together, up to this much in the exponent
TAIL = 4.0                      # exponents stray from what is expected as in a t distribution with this many degrees of freedom: some genes stray far
EVEN = 0.05, 5.0                # own genes are thought to follow depth this evenly until this many of them say otherwise


# --------------------------------------------------------------------------- small numerical helpers
def _unit(value: Tensor, terms: int) -> float:
    """A power of two in which sums of so many of these values are integers below 2^62."""
    return 2.0 ** (math.ceil(math.log2(max(float(value.abs().max()) * terms, 1e-200))) - 62) if value.numel() else 1.0


def _exact_counts(low: Tensor, high: Tensor, terms: int, width: int) -> bool:
    """Can binary32 counts bypass integer quantization and sum exactly in binary64?"""
    a, b = float(low), float(high)
    if not 0.0 < a <= b < math.inf:
        return False
    # Every positive binary32 in [a,b] is a multiple of q.  The lower bound on
    # the exponent also covers subnormals. Reject if quantization can change a
    # value, or any partial sum could need more than 53 bits on that lattice.
    q = math.ldexp(1.0, max(-149, math.frexp(a)[1] - 24))
    return q >= _unit(high, terms) and b / q <= (1 << 53) // width


def _row_totals(rows: Tensor, values: Tensor, size: int, offsets: Tensor | None = None) -> Tensor:
    """Row sums for ordered CPU counts, in exactly the units of ``_added``."""
    if values.dtype == torch.float32 and values.numel():
        if offsets is None and bool(torch.all(rows[1:] >= rows[:-1])):
            offsets = torch.searchsorted(rows.contiguous(), torch.arange(size + 1, dtype=rows.dtype, device=rows.device))
        if offsets is not None:
            runs = np.diff(offsets.numpy())
            if _exact_counts(*torch.aminmax(values), values.numel(), int(runs.max())):
                occupied = runs > 0
                total = np.zeros(size, dtype=np.float64)
                total[occupied] = np.add.reduceat(values.numpy(), offsets.numpy()[:-1][occupied], dtype=np.float64)
                return torch.from_numpy(total)
    return _added((size,), rows.long(), values.double())


def _segment_totals(terms: Tensor, offsets: Tensor) -> Tensor:
    """Sum contiguous runs in the same dyadic integer units as _added.

    A prefix has magnitude at most 2**62 plus half the number of terms
    from rounding, so the signed integers also cover mixed-sign inputs.
    The offset list includes the final size and may repeat for empty runs.
    Only a temporary double array is consumed.
    """
    if not terms.numel():
        return terms.new_zeros((len(offsets) - 1, *terms.shape[1:]), dtype=torch.float64)
    lo, hi = torch.aminmax(terms)
    unit = _unit(torch.stack((lo, hi)), len(terms))
    values = terms.div_(unit).round_().long().movedim(0, -1).contiguous()
    values.cumsum_(-1)
    at = values.movedim(-1, 0)[(offsets - 1).clamp_min_(0)]
    at[offsets == 0] = 0
    return at.diff(dim=0).double() * unit




# One summation grid for the whole input, local storage for the prefix only.
_PREFIX_TILE = 4_000_000


def _ordered_totals(terms: Tensor, offsets: Tensor) -> Tensor:
    """Exact ordered scalar sums without allocating two copies of every value.

    Quantize only once conceptually: all tiles use one unit. Sum their integer
    prefixes without leaving the integer lattice, including rows crossing tiles.
    Offsets are ordered, start at zero, and end at the size of the input.
    """
    if not terms.numel():
        return terms.new_zeros((len(offsets) - 1,), dtype=torch.float64)
    lo, hi = torch.aminmax(terms)
    unit = _unit(torch.stack((lo, hi)), len(terms))
    cuts = torch.arange(0, len(terms), _PREFIX_TILE, dtype=offsets.dtype, device=terms.device)
    ranges = torch.searchsorted(offsets.contiguous(), cuts, right=True).tolist() + [len(offsets)]
    out = torch.zeros(len(offsets), dtype=torch.long, device=terms.device)
    carry = torch.zeros((), dtype=torch.long, device=terms.device)
    for j, start in enumerate(range(0, len(terms), _PREFIX_TILE)):
        tile = terms[start:start + _PREFIX_TILE].to(dtype=torch.float64, copy=True)
        prefix = tile.div_(unit).round_().long()
        del tile
        prefix.cumsum_(0)
        group = slice(ranges[j], ranges[j+1])
        out[group] = prefix[offsets[group] - (start+1)] + carry
        carry.add_(prefix[-1])
        del prefix
    return out.diff().double() * unit


def _added(shape: tuple[int, ...], index: Tensor, value: Tensor, dim: int = 0) -> Tensor:
    """Zeros of this shape with ``value`` added at ``index`` along ``dim``.  A graphics card adds in random order; sums of integers are exact in any."""
    value = value.double()
    unit = _unit(value, value.shape[dim])
    index = index.reshape([-1 if d == dim else 1 for d in range(value.dim())]) if index.dim() < value.dim() else index
    return torch.zeros(shape, dtype=torch.long, device=value.device).scatter_add_(dim, index.expand_as(value), torch.round(value / unit).long()).double() * unit


def _read(table: Tensor, position: Tensor) -> Tensor:
    """Values of table [..., K] at real positions along its last axis (linear in between)."""
    p = position.clamp(0, table.shape[-1] - 1.0001)
    k = p.long()
    v = (p - k).to(table.dtype)
    return torch.gather(table, -1, k) * (1 - v) + torch.gather(table, -1, k + 1) * v


def _upper(table: Tensor) -> Tensor:
    """Sum of every entry and all entries to its right."""
    return torch.flip(torch.cumsum(torch.flip(table, [-1]), -1), [-1])


def _pieces(first: float, count: int, width: float, device: torch.device) -> Tensor:
    """Pieces [B, count] that a density on a log grid without sharp features is made of: normals of this width."""
    x = first + STEP * np.arange(count)
    centre = np.arange(x[0], x[-1] + SMOOTH, 1.5 * SMOOTH)                     # so close that their sum can be flat to 0.1 %
    k = np.exp(-0.5 * ((x[None] - centre[:, None]) / width) ** 2)
    return torch.as_tensor(k / k.sum(1, keepdims=True), dtype=torch.float32, device=device)


def _blur(size: int, kernel: Tensor, replicate: bool = False) -> Tensor:
    """Matrix B such that x @ B applies a centred symmetric filter to x.

    Columns are the output positions. For constant extension all probability
    beyond either end belongs to the endpoint, not to a ghost grid point.
    """
    half = kernel.numel() // 2
    pos = torch.arange(size, device=kernel.device)
    shift = pos[:, None] - pos[None, :]
    b = torch.where(shift.abs() <= half, kernel[(shift + half).clamp(0, 2 * half)], 0.)
    if replicate and half > 0:
        d = torch.arange(-half, half + 1, device=kernel.device)
        j_plus_d = pos[None, :] + d[:, None]
        b[0] = b[0] + (kernel[:, None] * (j_plus_d < 0).to(kernel.dtype)).sum(0)
        b[-1] = b[-1] + (kernel[:, None] * (j_plus_d >= size).to(kernel.dtype)).sum(0)
    return b


def _likelihood(y: Tensor, step: Tensor, mean: Tensor, size: float | Tensor) -> Tensor:
    """P(y | mean) for a sum of counts whose mean is only claimed up to a relative error of 1 / sqrt(size), relative to the highest value it could have if the mean were claimed as far as EXACT.  Uses minority-class Bernoulli-KL parameterization (weight <= 0.5) so binary32 never cancels at atlas count scales."""
    sz = size if torch.is_tensor(size) else y.new_tensor(size)
    v = torch.minimum(y, sz)
    step_fin = torch.isfinite(step)
    step_s = torch.where(step_fin, step, torch.zeros_like(step))
    z = torch.where(y > sz, -step_s, step_s)
    q = v / (sz + y).clamp(min=1e-30)
    term = torch.where(step_fin, v * z - (sz + y) * torch.log1p(q * torch.expm1(z)), torch.full_like(z, -math.inf))
    below = torch.where(y > 0, term, -sz * torch.log1p(mean / sz))
    return torch.exp(below) * torch.sqrt((1 + y * EXACT ** 2) / (1 + y / sz))          # the peak of such a law is 1 / sqrt(2 pi y (1 + y / size)) high


def _claim(gain: float) -> float:
    """How far a claim counts, given its log evidence against the alternative: by how much the data raise even odds.  Without evidence nothing is claimed."""
    return max(math.tanh(gain / 2), 0.0)


def _bell(x: Tensor, width: float) -> Tensor:
    k = torch.exp(-0.5 * (x / width) ** 2)
    return k / k.sum()


# --------------------------------------------------------------------------- what the droplets of every type show
FINE = 0.02                                 # step of the exponents: well measured genes tell 0.98 (a little soup) from 1.00 (none)
EXPONENTS = np.arange(-100, 181) * FINE     # grid of exponents with which a gene may follow depth: 0 for soup, 1 for all RNA together
SHARES_OF_SOUP = np.r_[np.exp(-STEP * np.arange(90)), 0.0]             # grid of the share of what a type shows of a gene that is soup


def _count_bin(x: Tensor) -> Tensor:
    k = torch.round(x).long().clamp(min=1)
    return torch.where(k < 64, k, 64 + (16 * torch.log2(k.double() / 64)).long()).clamp(max=511)


def _count_table(blocks: Blocks, cell: Tensor, genes: int, weight: Tensor):
    """Replace repeated sorting of the same bins by a ragged table on CPU.

    Range per (type, depth bin, gene) includes only observed endpoints and
    their gaps. Use the direct table only when the two offsets per group and
    two int64 accumulators plus one byte per slot fit the sparse workspace:
    the key, two values, inverse, two quantized terms and two destinations
    are eight 8-byte words per occupied bin. Each distinct endpoint certifies
    one occupied bin, even when its weight ultimately rounds to zero.
    """
    groups = (int(cell.max()) + 1) * genes if cell.numel() else 0
    lo = hi = None
    for row, gene, x in blocks():
        if not x.numel():
            continue
        if lo is None:
            # Check before allocating even the two int16 endpoints. The
            # largest group-only scratch is an endpoint plus two offsets.
            # The existing sparse pass holds key, inverse, two values and
            # two pairs of double temporaries for every incoming event.
            if 18 * groups > 64 * len(x):
                return None
            lo = torch.full((groups,), 512, dtype=torch.int16, device=cell.device)
            hi = torch.zeros_like(lo)
        group = cell[row] * genes + gene
        digit = _count_bin(x).short()
        hi.scatter_reduce_(0, group, digit, reduce="amax")
        lo.scatter_reduce_(0, group, digit, reduce="amin")
    if lo is None:
        return None
    occupied = int(torch.count_nonzero(hi >= lo) + torch.count_nonzero(hi > lo))
    ends = (hi - lo).add_(1).clamp_min_(0).long().cumsum_(0)
    del lo
    slots = int(ends[-1])
    if 16 * groups + 17 * slots > 64 * occupied:
        return None
    shift = hi.long().neg_().add_(ends).sub_(1)
    del hi, group, digit
    table = torch.zeros((2, slots), dtype=torch.long, device=cell.device)
    used = torch.zeros(slots, dtype=torch.bool, device=cell.device)
    unit, count, peak = 1., 0, 0
    for row, gene, x in blocks():
        w = weight[row].double()
        y = w * x.double()
        bound = w.new_tensor([float(peak) * unit])
        if w.numel():
            bound = torch.stack((bound[0], w.abs().max(), y.abs().max()))
        now = _unit(bound, count + len(x))
        # _added returns doubles between blocks. Only avoid that round trip
        # when every integer fits in their significand and the unit is fixed.
        if now != unit or peak > (1 << 53):
            for part in table.flatten().split(CHUNK):
                part.copy_(part.double().mul_(unit).div_(now).round_())
        unit = now
        at = shift[cell[row] * genes + gene] + _count_bin(x)
        used.index_fill_(0, at, True)
        count = int(torch.count_nonzero(used))
        table[0].index_add_(0, at, w.div_(unit).round_().long())
        table[1].index_add_(0, at, y.div_(unit).round_().long())
        low, high = torch.aminmax(table)
        peak = max(-int(low), int(high))
    del at, w, y
    loc = used.nonzero().flatten()
    del used
    group = torch.searchsorted(ends, loc, right=True)
    keys = loc - shift[group]
    keys.add_(group.mul_(512))
    del group, shift, ends
    picked = table.index_select(1, loc)
    del table, loc
    parts = picked.T.contiguous().double().mul_(unit)
    return keys, parts


class _Types:
    """Counts of one sample by type, depth and gene, and the part of them that the type's typical droplet shows.

    ``n`` droplets and mean ``depth`` per type, ``rel`` depth of every droplet relative to its type, ``Y`` typical counts
    [types, genes] (``by_bin`` split over depth bins), ``odd`` share of droplets that show the gene on no particular scale.
    """

    def __init__(self, blocks: Blocks, type_of: Tensor, weight: Tensor, depth: Tensor, n_types: int, theta: Tensor):
        dev, M, G = depth.device, n_types, len(theta)
        self.device, self.M, self.G, self.type_of, self.theta = dev, M, G, type_of, theta
        self.n = _added((M,), type_of, weight)
        self.depth = _added((M,), type_of, weight * depth) / self.n.clamp(min=1e-12)
        self.rel = depth / self.depth[type_of].clamp(min=1e-12)
        log_rel = torch.log(self.rel.clamp(min=1e-6))
        centre = _added((M,), type_of, weight * log_rel) / self.n.clamp(min=1e-12)
        self.log_depth_var = _added((M,), type_of, weight * (log_rel - centre[type_of]) ** 2) / self.n.clamp(min=1e-12)
        self.depth_var = _added((M,), type_of, weight * (depth - self.depth[type_of]) ** 2) / self.n.clamp(min=1e-12)

        # depth bins of equal weight; droplets of equal depth share a bin, whatever their order
        _, rank = torch.unique(depth, return_inverse=True)
        group, member = torch.unique(type_of * (int(rank.max()) + 1) + rank, return_inverse=True)
        share = _added((len(group),), member, weight)
        owner = group // (int(rank.max()) + 1)
        unit = _unit(share, len(share))
        ends = torch.cumsum(torch.round(share / unit).long(), 0)               # integers: exact
        first = torch.nn.functional.pad(ends, (1, 0))[torch.searchsorted(owner, owner)]
        before = (ends - first).double() * unit - share
        bin_of = ((before + share / 2) / self.n[owner].clamp(min=1e-12) * DEPTH_BINS).long().clamp(0, DEPTH_BINS - 1)
        cell = type_of * DEPTH_BINS + bin_of[member]
        self._droplets = depth, weight, cell
        self.n_bin = _added((M * DEPTH_BINS,), cell, weight)
        self.rel_bin = _added((M * DEPTH_BINS,), cell, weight * self.rel) / self.n_bin.clamp(min=1e-12)
        powers = torch.as_tensor(EXPONENTS, dtype=F64, device=dev)
        grown = torch.zeros((M * DEPTH_BINS, len(powers)), dtype=F64, device=dev)
        for a in range(0, len(depth), CHUNK // 50):
            q = slice(a, a + CHUNK // 50)
            grown += _added(grown.shape, cell[q], weight[q, None] * torch.exp(log_rel[q, None] * powers))
        grown = grown.reshape(M, DEPTH_BINS, -1).clamp(min=1e-12)
        self._log_share = torch.log(grown / grown.sum(1, keepdim=True))        # of a gene's counts in every bin, by exponent

        self._histogram(blocks, cell, weight)
        self._typical()

    def _histogram(self, blocks: Blocks, cell: Tensor, weight: Tensor) -> None:
        """Weight and mean of the counts of every size (exact up to 64, then in steps of 4 %) by bin and gene."""
        direct = _count_table(blocks, cell, self.G, weight) if self.device.type == "cpu" else None
        if direct is not None:
            keys, parts = direct
        else:
            keys, parts = torch.zeros(0, dtype=torch.long, device=self.device), torch.zeros((0, 2), dtype=F64, device=self.device)
            for row, gene, x in blocks():
                k = _count_bin(x)
                w = weight[row]
                k = torch.cat([keys, (cell[row] * self.G + gene) * 512 + k])
                v = torch.cat([parts, torch.stack([w, w * x.double()], 1)])
                keys, to = torch.unique(k, return_inverse=True)
                parts = _added((len(keys), 2), to, v)
        self._w, self._x = parts[:, 0], parts[:, 1] / parts[:, 0].clamp(min=1e-300)
        self._cell = keys // 512 // self.G
        self._gene = keys // 512 % self.G
        self._pair = self._cell // DEPTH_BINS * self.G + self._gene

    def _typical(self, rounds: int = 12) -> None:
        """Rates without the droplets that show a gene far above their type: from ODD_FOLD times the typical rate (and two molecules) on, on no particular scale, h(x) = x0 / x^2."""
        x, w, pair, size = self._x, self._w, self._pair, self.M * self.G
        n = self.n[:, None].clamp(min=1e-12)
        th = self.theta[self._gene]
        rel = self.rel_bin[self._cell].clamp(min=1.0)                          # soup does not shrink with depth
        const = torch.lgamma(x + th) - torch.lgamma(th) - torch.lgamma(x + 1)
        rate = _added((size,), pair, w * x).reshape(self.M, self.G) / n
        odd = torch.full((self.M, self.G), 0.01, dtype=F64, device=self.device)
        for _ in range(rounds):
            m = (rate.reshape(-1)[pair] * rel).clamp(min=1e-12)
            usual = torch.exp(const + x * torch.log(m / (th + m)) - th * torch.log1p(m / th))
            start = (ODD_FOLD * m).clamp(min=1.5)
            h = torch.where(x > start, start / x ** 2, torch.zeros_like(x))
            e = odd.reshape(-1)[pair]
            p = e * h / (e * h + (1 - e) * usual + 1e-300)
            odd = ((_added((size,), pair, w * p).reshape(self.M, self.G) + 1e-3) / (n + 1)).clamp(max=0.5)
            rate = _added((size,), pair, w * x * (1 - p)).reshape(self.M, self.G) / n
        self.odd = odd
        self.by_bin = _added((self.M * DEPTH_BINS * self.G,), self._cell * self.G + self._gene, w * x * (1 - p))
        self.by_bin = self.by_bin.reshape(self.M, DEPTH_BINS, self.G)
        self.Y = self.by_bin.sum(1)
        self.rate = self.Y / n
        del self._w, self._x, self._cell, self._gene, self._pair

    def measured(self, which: list[int]) -> tuple[Tensor, Tensor]:
        """Exponents [types, genes] with which the genes' counts follow depth in these types, and the variances of their errors: mean and variance of what the counts by depth bin say, any exponent on the grid being as likely as any other."""
        e, found = torch.as_tensor(EXPONENTS, dtype=F64, device=self.device), []
        for c in which:
            p = torch.softmax(self.by_bin[c].T @ self._log_share[c] / (1 + self.rate[c] / self.theta)[:, None], 1)
            centre = p @ e
            found.append((centre, p @ e ** 2 - centre ** 2 + FINE ** 2 / 12))
        return torch.stack([v for v, _ in found]), torch.stack([v for _, v in found])

    def flattened(self) -> Tensor:
        """Exponent [types, genes] of a gene's own RNA relative to that of the type's typical gene: the counting noise of the depth itself flattens every gene."""
        p = self.Y / self.Y.sum(1, keepdim=True).clamp(min=1e-12)
        noise = (p ** 2 / self.theta).sum(1, keepdim=True)
        var = self.log_depth_var[:, None].clamp(min=1e-9)
        return torch.where(var > 4 * noise, 1 - (noise - p / self.theta) / var, torch.ones_like(p))

    def mixing(self, load: float) -> tuple[Tensor, Tensor, Tensor]:
        """How genes follow depth if droplets hold ``load`` soup molecules.

        Returns the exponent [types, SHARES_OF_SOUP] of a gene of which this share is soup and the rest own RNA, relative to
        that of own RNA; the exponent [types] of all own RNA together; and the exponent [types, SHARES_OF_SOUP] of a gene of
        which this share is soup and the rest was swapped in, in proportion to depth.  The soup is a part of the depth and
        differs from droplet to droplet, so deeper droplets hold a little more of it: where they hold little else it grows
        almost as the depth does.  A mixture does not follow a power of the depth exactly; the exponent is the one its counts
        by depth bin would be taken for.
        """
        depth, weight, cell = self._droplets
        slope = torch.minimum((load * SOUP_SPREAD ** 2 + 1) / self.depth_var.clamp(min=1e-6),
                              torch.sqrt((SOUP_SPREAD ** 2 + 1 / max(load, 1.0)) / self.depth_var.clamp(min=1e-6)))
        amount = (1 + slope[self.type_of] * (depth - self.depth[self.type_of])).clamp(min=0.1)
        amount = torch.minimum(amount, 0.9 * depth / max(load, 1e-9))
        f, exponents = torch.as_tensor(SHARES_OF_SOUP, dtype=F64, device=self.device)[None, :, None], []
        soup, own, swapped = (_added((self.M * DEPTH_BINS,), cell, weight * v).reshape(self.M, DEPTH_BINS) for v in (amount, depth - load * amount, depth))
        soup, own, swapped = (v / v.sum(1, keepdim=True).clamp(min=1e-300) for v in (soup, own, swapped))
        for rest in (own, swapped):
            ll = torch.bmm(f * soup[:, None] + (1 - f) * rest[:, None], self._log_share)          # [types, shares, exponents]
            k = ll.argmax(2, keepdim=True).clamp(1, ll.shape[2] - 2)
            a, b, c = (torch.gather(ll, 2, k + d)[..., 0] for d in (-1, 0, 1))
            e = EXPONENTS[0] + FINE * (k[..., 0] + (0.5 * (a - c) / (a - 2 * b + c).clamp(max=-1e-300)).clamp(-1, 1))
            exponents.append(torch.where(self.n[:, None] > 0, e, 1 - f[..., 0]))
        together = exponents[0][:, -1].clamp(min=0.2)
        return exponents[0] / together[:, None], together, exponents[1]


# --------------------------------------------------------------------------- the empty droplets
ERROR = np.arange(-60, 21) * STEP           # grid of log(true share of a gene in the soup / its estimate from the empties)
DIFFER = (0.0, 0.2, 0.7)                    # how far the soup in the cells' droplets may differ from what it is thought to be, gene by gene (log units); how many genes do by how much, is learned


def summarise_empties(blocks: Blocks, n_genes: int, n_droplets: int, device: torch.device, rounds: int = 12) -> np.ndarray:
    """[2 readings, 3, genes]: counts and squared counts of every gene in the empty droplets, and the depth of a true empty one (0 for reading 2, where there is no typical depth).

    Barcodes without a cell are of three kinds: true empty droplets, which all hold about the same number of soup molecules;
    barcodes that only collect stray reads; and pieces of broken cells.  Reading 1 is the soup of the true empties: barcodes
    within a factor e of the most common depth (weighted by molecules), without those that show a gene far above their share
    (the rule used for the cells).  Reading 2 is everything: the soup in the cells' droplets may contain the pieces too.
    """
    depth, everything = torch.zeros(n_droplets, dtype=F64, device=device), torch.zeros((2, n_genes), dtype=F64, device=device)
    for row, gene, x in blocks():
        x = x.double()
        depth += _added((n_droplets,), row, x)
        everything += torch.stack([_added((n_genes,), gene, x), _added((n_genes,), gene, x * x)])
    log_depth = torch.log(depth.clamp(min=1.0))
    grid = torch.arange(0.0, float(log_depth.max()) + STEP, STEP, dtype=F64, device=device)
    mass = _added((len(grid),), torch.round(log_depth / STEP).long(), depth)
    density = torch.exp(-0.5 * ((grid[:, None] - grid[None]) / (SMOOTH / 2)) ** 2) @ mass
    typical = grid[density.argmax()]
    true_empty = (log_depth - typical).abs() <= 1.0

    rows, genes, sizes, single = [], [], [], torch.zeros(n_genes, dtype=F64, device=device)
    for row, gene, x in blocks():
        keep = true_empty[row]
        row, gene, x = row[keep], gene[keep], x[keep].double()
        many = x > 1.5
        single += _added((n_genes,), gene[~many], x[~many])
        rows.append(row[many]), genes.append(gene[many]), sizes.append(x[many])
    row, gene, x = torch.cat(rows), torch.cat(genes), torch.cat(sizes)
    p, odd, const, n = torch.zeros_like(x), torch.full((n_genes,), 1e-3, dtype=F64, device=device), torch.lgamma(x + 1), int(true_empty.sum())
    for _ in range(rounds):
        total = single + _added((n_genes,), gene, x * (1 - p))
        usual_depth = (depth - _added((n_droplets,), row, x * p)).clamp(min=1)
        m = (total[gene] / total.sum() * usual_depth[row]).clamp(min=1e-12)
        usual = torch.exp(x * torch.log(m) - m - const)
        start = (ODD_FOLD * m).clamp(min=1.5)
        h = torch.where(x > start, start / x ** 2, torch.zeros_like(x))
        e = odd[gene]
        p = e * h / (e * h + (1 - e) * usual + 1e-300)
        odd = ((_added((n_genes,), gene, p) + 1e-3) / (n + 1)).clamp(max=0.5)
    soup = torch.stack([single + _added((n_genes,), gene, x * (1 - p)), single + _added((n_genes,), gene, x * x * (1 - p))])
    row = torch.ones((1, n_genes), dtype=F64, device=device)
    return torch.stack([torch.cat([soup, row * torch.exp(typical)]), torch.cat([everything, row * 0])]).cpu().numpy()


def _soup_profile(n: Tensor, squares: Tensor, bulk: Tensor) -> tuple[Tensor, list[Tensor]]:
    """The soup's profile from the empties' counts: share of every gene, and laws [genes, ERROR] of its error.

    Molecules spilled together count once.  Shares are posterior means under a free law of log(soup / bulk) over all genes;
    the law of the error is what a second, equal look at the empties would show, times a possible difference between the
    soup in cells and in empties: one law for every spread in DIFFER.
    """
    dev, G, total = n.device, len(n), n.sum().clamp(min=1e-9)
    enough = n >= 10
    base = (squares[enough] / n[enough]).median() if int(enough.sum()) >= 10 else torch.ones((), dtype=F64, device=dev)
    burst = ((squares + base) / (n + 1)).clamp(min=1.0)                         # molecules per droplet that shows the gene
    grid = torch.as_tensor(np.arange(-120, 91) * STEP, dtype=F64, device=dev)
    log_mean = torch.log(total * bulk / burst)[:, None] + grid                 # independent looks expected
    ll = (n / burst)[:, None] * log_mean - torch.exp(log_mean)
    like = torch.exp(ll - ll.max(1, keepdim=True).values)
    law = torch.full((len(grid),), 1.0 / len(grid), dtype=F64, device=dev)
    smooth = _blur(len(grid), _bell(torch.arange(-6, 7, device=dev, dtype=F64) * STEP, 0.2))
    for _ in range(300):
        r = like * law
        h = (r / r.sum(1, keepdim=True)).sum(0) @ smooth + 1e-3
        change, law = (h / h.sum() - law).abs().sum(), h / h.sum()
        if change < 1e-6:
            break
    r = like * law
    r = r / r.sum(1, keepdim=True)
    share = bulk * (r @ torch.exp(grid))
    centre = torch.log(share.clamp(min=1e-300) * total / burst)

    # law of the outcome of a second look, on a grid of log counts
    looks = torch.arange(math.log(1e-4), math.log(3e6), STEP, dtype=F64, device=dev)
    K, m = len(looks), torch.exp(looks)
    k = torch.arange(0, 1201, dtype=F64, device=dev)
    few = m <= 250
    pois = torch.exp(k[None] * looks[few][:, None] - m[few][:, None] - torch.lgamma(k + 1)[None])
    at = torch.where(k > 0, (torch.log(k.clamp(min=1)) - looks[0]) / STEP, torch.zeros_like(k))
    lo = at.long().clamp(0, K - 2)
    second = torch.zeros((K, K), dtype=F64, device=dev)
    first = (int(few.sum()), K)
    second[few] = _added(first, lo, pois * (1 - (at - lo)), 1) + _added(first, lo + 1, pois * (at - lo), 1)
    spread = torch.sqrt(1 / m[~few] + STEP ** 2 / 12)[:, None]
    second[~few] = torch.exp(-0.5 * ((looks[None] - looks[~few][:, None]) / spread) ** 2)
    second = second / second.sum(1, keepdim=True)

    eta = torch.as_tensor(ERROR, dtype=F64, device=dev)
    error = torch.empty((G, len(eta)), dtype=F64, device=dev)
    for a in range(0, G, 4096):
        q = slice(a, min(G, a + 4096))
        at = ((log_mean[q] - looks[0]) / STEP).clamp(0, K - 1.000001)
        lo = at.long()
        then = (_added((q.stop - a, K), lo, r[q] * (1 - (at - lo)), 1) + _added((q.stop - a, K), lo + 1, r[q] * (at - lo), 1)) @ second
        at = (eta[None] + centre[q, None] - looks[0]) / STEP
        e = torch.where((at >= 0) & (at <= K - 1), _read(then, at), torch.zeros_like(at))
        e[:, 0] += torch.where(torch.arange(K, device=dev)[None] < at[:, :1], then, torch.zeros_like(then)).sum(1)
        e[:, 0] += (e.sum(1) <= 0)                                             # so rare that no look at the empties would show it
        error[q] = e / e.sum(1, keepdim=True)
    return share / share.sum(), _differing(error)


def _differing(error: Tensor) -> list[Tensor]:
    """Laws [genes, ERROR] of the error of a profile, if the soup differs from it by every spread in DIFFER besides."""
    eta, laws = torch.as_tensor(ERROR, dtype=F64, device=error.device), []
    for width in DIFFER:
        k = torch.exp(-0.5 * ((eta[:, None] - eta[None]) / max(width, STEP / 10)) ** 2)
        k = k / k.sum(1, keepdim=True)
        k[0] = 0.0
        k[0, 0] = 1.0
        laws.append(error @ k)
    return laws


def _placed(law: Tensor, shift: Tensor, first: float, size: int) -> Tensor:
    """The laws [genes, ERROR] of e_g as laws of e_g + shift_g, on another grid of ``size`` steps from ``first`` on."""
    at = (torch.arange(len(ERROR), dtype=F64, device=law.device)[None] + (ERROR[0] - first + shift[:, None]) / STEP).clamp(0, size - 1.0001)
    lo = at.long()
    return _added((len(law), size), lo, law * (1 - (at - lo)), 1) + _added((len(law), size), lo + 1, law * (at - lo), 1)


class _Growth(NamedTuple):
    """How genes follow depth in every type (or every variant of one) [B]: what was measured, and what is expected of soup, swapped molecules and own RNA (see ``_Types``)."""
    exponent: Tensor                # [B, G] measured
    error: Tensor                   # [B, G] variance of its error
    flat: Tensor                    # [B, G] what the noise of the depth itself makes of an exponent
    with_own: Tensor                # [B, shares] exponent of a mixture of soup and own RNA, relative to that of own RNA
    together: Tensor                # [B] exponent of all own RNA together
    with_swapped: Tensor            # [B, shares] exponent of a mixture of soup and swapped molecules


class _Tables(NamedTuple):
    """What a type (or a variant of one) [B] is expected to show at every level [E] of the soup."""
    level: Tensor                   # [B, G, E] log likelihood if it is silent
    where: Tensor                   # [B, G, E] where on the grid of rates the silent type lies
    slope: Tensor                   # [B, G, E] exponent of the gene, relative to that of own RNA, if the type makes it
    exponent: Tensor                # [B, G, 1] measured
    error: Tensor                   # [B, G, 1] variance of its error
    together: Tensor                # [B] exponent of all own RNA together
    stray: float                    # how far the silent type strays from where it is expected
    grows: bool                     # the level is no soup but own RNA

    def genes(self, g: slice) -> "_Tables":
        return self._replace(**{k: getattr(self, k)[:, g] for k in ("level", "where", "slope", "exponent", "error")})


class _State(NamedTuple):
    """What is learned while an explanation is fitted."""
    silent: Tensor                  # [types, kinds] share of the genes of every kind that the type does not make
    own: Tensor                     # [types, kinds, pieces] density of own rates
    nobody: float                   # share of genes that no type makes, among those that no type can judge alone
    load: Tensor                    # [E] law of the soup's share of an average droplet
    agree: Tensor                   # [readings] share of genes that follow every reading of the soup's profile
    pace: Tensor                    # [types] exponent with which the typical own gene follows depth
    spread: Tensor                  # [types] how far own genes stray from it in this type only
    common: Tensor                  # [] and how far in all types alike
    deviation: Tensor               # [G, E] by how much a gene strays in all types alike, for every level of the soup


# --------------------------------------------------------------------------- the soup's level of every gene
ETA = np.arange(-120, 11) * STEP            # grid of log(soup / average count) of a gene; its lower end stands for no soup
RATIO = np.arange(-120, 91) * STEP          # grid of log(share of a gene in the soup / share in the profile it is measured against)


def _curvature(bend, weight, storage=None):
    """Compute the same weighted pair products as ``einsum('age,bge,ge->ab')``.

    Without a path optimizer PyTorch multiplies the two bends first and
    then reduces the columns in (level, gene) order. Keep exactly that batch
    shape, down to one gene, but put the operands in that memory order once.
    A view into the fit-local buffer holds the outer products for all types.
    """
    if storage is None:
        return torch.einsum('age,bge,ge->ab', bend, bend, weight)
    m, g, e = bend.shape
    x = bend.transpose(1, 2).contiguous()
    pairs = storage[:m * m * e * g].view(m, m, e, g)
    torch.mul(x[:, None], x[None], out=pairs)
    return torch.bmm(pairs.view(1, m * m, e * g), weight.T.contiguous().view(1, e * g, 1)).view(m, m)


def _upper_positions(where: Tensor, width: int, dtype: torch.dtype):
    """Locate both neighbors on a right-to-left cumulative grid.

    Levels of a silent type are shared across genes. Keep that stride zero
    until the gathers: this saves both integer index arrays over all genes.
    The interpolation weights still refer to the original (forward) axis.
    """
    at = where[:, :1] if where.stride(1) == 0 else where
    at = at.clamp(0, width - 1.0001)
    i = at.long()
    fraction = (at - i).to(dtype)
    left = width - 1 - i
    return left.expand_as(where), (left - 1).expand_as(where), 1 - fraction, fraction


def _apply_upper(reversed_table: Tensor, positions, kernel: Tensor) -> tuple[Tensor, Tensor]:
    """Consume a temporary in reverse order; retain the norm and the filtered values."""
    left, right, a, b = positions
    up = reversed_table.cumsum_(-1)
    read = up.gather(-1, left).mul_(a)
    read.add_(up.gather(-1, right).mul_(b))
    return read @ kernel, up[..., -1].clone()


def _upper_map(levels, rate: Tensor, kind: Tensor, where: Tensor, stray: float, work=None):
    """Compile one fixed grid for repeated evaluations of the mixture weights.

    Reverse the small density basis once per evaluation, not the expanded
    gene-by-level table. Multiplication and each cumulative sum are unchanged.
    """
    n, g = kind.shape
    types, _, j = rate.shape
    positions = _upper_positions(where, j, rate.dtype)
    index = (kind + len(levels.pieces) * torch.arange(n, device=rate.device)[:, None]).flatten()
    reverse = rate.flip([-1])
    kernel = levels._filter(stray, rate.dtype)

    scan = rate.new_empty((n, g, j)) if work is None else work
    lower = rate.new_empty(where.shape)
    upper = torch.empty_like(lower)
    left, right, a, b = positions

    def read(basis: Tensor) -> tuple[Tensor, Tensor]:
        # Only the current iteration consumes this grid. Both interpolation
        # buffers retain the original size and contiguous order throughout.
        torch.index_select(basis.flip([-1]).reshape(-1, j), 0, index, out=scan.view(-1, j))
        # Every candidate of a type sees the same rates. Broadcast the
        # original type-by-gene bank, not n copies of it.
        scan.view(types, -1, g, j).mul_(reverse[:, None]).cumsum_(-1)
        torch.gather(scan, -1, left, out=lower).mul_(a)
        torch.gather(scan, -1, right, out=upper).mul_(b)
        lower.add_(upper)
        return torch.matmul(lower, kernel, out=upper), scan[..., -1].clone()

    return read


def _read_upper(levels, table: Tensor, where: Tensor, stray: float, return_norm: bool = False):
    positions = _upper_positions(where, table.shape[-1], table.dtype)
    value, norm = _apply_upper(table.flip([-1]), positions, levels._filter(stray, table.dtype))
    return (value, norm) if return_norm else value


def _growth_terms(table: _Tables, pace: Tensor, spread: Tensor, deviation: Tensor):
    """Growth penalty, score and curvature shared by all foreign-share updates."""
    square = spread.float()[:, None, None] ** 2
    variance = table.error + square
    left = table.exponent - table.slope * (pace.float()[:, None, None] + deviation)
    z = left.square().div_(variance)
    bend = (TAIL + 1) / (TAIL + z)
    bend.mul_(table.slope).div_(variance)
    pull = bend * left
    bend.mul_(table.slope)
    far = z.div_(TAIL).log1p_().mul_(-(TAIL + 1) / 2).sub_(0.5 * torch.log1p(square / table.error))
    return far, pull, bend


def _variant_block(levels, rate, table, kind, pace, spread, deviation, rest, nobody, common, variants, work=None):
    """Fix the other types' evidence while updating this block of candidate shares.

    A gene has either its own switch (``tell``), or one switch shared with
    peers. Its independent low/high odds apply in the first case, the joint
    low/high odds in the second. Cache all terms independent of the weights.
    """
    batch, genes, steps = table.level.shape
    shape = (len(rest[0]), variants, genes, steps)
    tell = (kind > 0).view(*shape[:3], 1)
    far, pull, bend = (v.view(shape) for v in _growth_terms(table, pace, spread, deviation))
    level = table.level.view(shape)
    read = _upper_map(levels, rate, kind, table.where, table.stray, work)
    base, first, second, low_other, high_other, pull_other, bend_other = rest.unsqueeze(2)
    low_prior, high_prior = math.log(nobody), math.log(1 - nobody)
    shared_low = low_other + low_prior
    # Preserve the original vector length even for the term independent
    # of this variant. Some transcendental kernels use a different scalar tail.
    shared_odds = ((high_other + high_prior) - shared_low).expand(shape).contiguous()
    shared = torch.sigmoid(shared_odds)
    log_shared = torch.nn.functional.softplus(shared_odds)
    score_other = torch.where(tell, shared * pull_other, 0.)
    curvature_other = torch.where(tell, shared * bend_other, 0.)
    score = torch.where(tell, pull, pull_other + pull)
    curvature = torch.where(tell, bend, bend_other + bend)
    c2 = common.float() ** 2
    held = (TAIL + 1) / (TAIL * c2 + deviation ** 2)
    anchor = held * deviation

    # The likelihood uses one original-size grid for each of low, high,
    # joint low and odds. Reuse them as score, curvature and move only after
    # preserving the evidence that can be needed by subsequent types.
    low = rate.new_empty(shape)
    lo, odds = shared, shared_odds
    zero = rate.new_zeros(())

    def apply(silent: Tensor, basis: Tensor, keep: bool):
        p = silent.gather(1, kind).view(*shape[:3], 1)
        response, norm = read(basis)
        torch.add(level, torch.where(tell, torch.log(p), 0.), out=low)
        high = response.clamp_(min=1e-30).log_().view(shape)
        high.add_(torch.where(tell, torch.log1p(-p), 0.)).add_(far)
        torch.add(low_other, low, out=lo).add_(low_prior)
        torch.add(high_other, high, out=odds).add_(high_prior)
        torch.where(tell, low, lo, out=lo)
        torch.where(tell, high, odds, out=odds).sub_(lo)
        made = torch.sigmoid(odds)
        soft = torch.nn.functional.softplus(odds)
        mine = None
        if keep:
            mine = rate.new_empty((7, *shape))
            torch.add(low, soft, out=mine[0])
            torch.mul(made, pull, out=mine[1])
            torch.mul(made, bend, out=mine[2])
            for plane in mine[:3]:
                torch.where(tell, plane, zero, out=plane)
            for plane, value in zip(mine[3:], (low, high, pull, bend)):
                torch.where(tell, zero, value, out=plane)
            mine = mine.view(7, batch, genes, steps)
        alone = torch.add(lo, soft, out=odds).add_(base).add_(shared_low).add_(log_shared)
        seen = torch.where(tell, alone, lo.add_(base).add_(soft))
        p_all = torch.mul(made, score, out=odds).add_(first).add_(score_other)
        b_all = torch.mul(made, curvature, out=lo).add_(second).add_(curvature_other)
        move = torch.add(b_all, held, out=low).reciprocal_().mul_(torch.sub(p_all, anchor, out=high))
        seen.add_(p_all.sub_(torch.mul(move, 0.5, out=high).mul_(b_all)).mul_(move))
        seen.sub_(move.add_(deviation).square_().div_(c2 * TAIL).log1p_().mul_((TAIL + 1) / 2))
        seen.sub_(b_all.mul_(c2).log1p_().mul_(0.5))
        return mine, made.view(batch, genes, steps), norm, seen.view(batch, genes, steps)

    return apply


def _peer_sum(levels, rate, t, kind, state, dev):
    """Sum the original seven masked contributions one at a time instead of stacking them."""
    tell = (kind > 0)[..., None]
    p = state.silent.gather(1, kind)[..., None]
    tab = levels.density(state.own, kind).mul_(rate)
    # `count` uses the forward sum here, not the right-to-left cumulative sum
    # returned by the foreign-share likelihood. They need not round alike.
    norm = tab.sum(-1)
    seen = _read_upper(levels, tab, t.where, t.stray)
    del tab
    far, pull, bend = _growth_terms(t, state.pace, state.spread, dev)
    low = t.level + torch.where(tell, torch.log(p), 0.)
    low.add_(far if t.grows else 0.)
    high = seen.clamp_(min=1e-30).log_().add_(torch.where(tell, torch.log1p(-p), 0.)).add_(far)
    del far, seen
    odds = high - low
    m = torch.sigmoid(odds)
    work = torch.empty_like(low)
    zero = low.new_zeros(())

    def reduce(value, native=True):
        if native:
            torch.where(tell, value, zero, out=work)
        else:
            torch.where(tell, zero, value, out=work)
        return work.sum(0)

    native = reduce(torch.nn.functional.softplus(odds).add_(low))
    silent, shared = reduce(low, False), reduce(high, False)
    del low, high, odds
    x = reduce(pull if t.grows else m * pull)
    y = reduce(bend if t.grows else m * bend)
    parts = native, x, y, silent, shared, reduce(pull, False), reduce(bend, False)
    seen, every, move, doubt = levels.together(parts, state.nobody, state.common, dev, t.grows)
    made = torch.where(tell, m, every)
    if not t.grows:
        pull.mul_(made)
        bend.mul_(made)
    # Adding the masked +0 restores the sign of zero after a zero posterior.
    pull.add_(0.)
    bend.add_(0.)
    return seen, every, move, doubt, made, pull, bend, norm


class _Levels:
    """The level s_g = reference_g * exp(eta_g) at which the soup shows gene g, from everything all types show; the reference is what the average droplet shows.

    A type that does not make the gene shows the level, and on top of it the molecules swapped in from other droplets; one
    that does shows any rate above, on a density without sharp features.  A type can be read as silent on its own only for
    genes that another type clearly makes (``kind`` 1) or that only the soup holds (2); for other genes (0) either no type
    makes it or all do.  What is constant in depth is soup, what grows is own RNA or swapped, and a mixture grows with an
    exponent in between.  Every gene follows depth in its own way: it deviates from the typical own gene in all types alike,
    and in every type a little more; by how much is learned.  So a gene that grows less than others is no proof of soup, but
    one that grows less where it shows less is.

    eta_g = d + z_g: d is the soup's share of an average droplet; z_g is log(soup / bulk), with a known law for every gene if
    there are empty droplets.  Then d is one number for all genes, and its law H says how well it is known.  Without them z_g
    is left to H, the law of eta over all genes, which is as wide as soup and bulk differ.
    """

    def __init__(self, reach: float, device: torch.device):
        self.device, self.first, self.E = device, float(ETA[0]), len(ETA)
        self.J = self.E + int(round((reach - ETA[-1]) / STEP))
        self.eta = torch.as_tensor(ETA, dtype=torch.float32, device=device)
        self.x = (self.first + STEP * torch.arange(self.J, dtype=F64, device=device)).float()
        self.pieces = torch.stack([_pieces(self.first, self.J, width, device) for width in (SMOOTH, SMOOTH, STRANGE)])          # by kind
        self._kernels = {}
        self._size, self._zero = 360, int(round(-RATIO[0] / STEP))             # of the convolutions: at least len(ETA) + len(RATIO)

    def spectrum(self, ratio: Tensor) -> Tensor:
        """What ``fit`` needs to know of the law of z_g [G, RATIO]."""
        return torch.fft.rfft(ratio.float(), self._size)

    def _law(self, H: Tensor, share: Tensor, spectra: list[Tensor] | None, G: int) -> Tensor:
        """Log law [G, E] of eta, given the law H of d and the shares of the readings of the empty droplets."""
        if spectra is None:
            return torch.log(H.clamp(min=1e-30))[None].expand(G, -1)
        h, law = torch.fft.rfft(H, self._size), LAWLESS / self.E
        for w, spectrum in zip(share, spectra):
            one = torch.fft.irfft(h * spectrum, self._size)[:, self._zero:self._zero + self.E].clamp(min=0)
            law = law + (1 - LAWLESS) * w * one / one.sum(1, keepdim=True).clamp(min=1e-30)
        return torch.log(law)

    def _loads(self, like: Tensor, spectra: list[Tensor] | None) -> Tensor:
        """Likelihood [readings, G, E] of every d, given that of every eta."""
        if spectra is None:
            return like[None]
        if not len(like):
            return like.new_zeros((len(spectra), 0, self.E))
        f, out = torch.fft.rfft(like, self._size), []                          # up to rounding errors of 1e-7 of its highest value
        for spectrum in spectra:
            fits = torch.fft.irfft(f * torch.conj(spectrum), self._size).clamp(min=0)
            out.append(torch.cat([fits[:, self._size - self._zero:], fits[:, :self.E - self._zero]], 1))
        return torch.stack(out)

    def _filter(self, stray: float, dtype: torch.dtype) -> Tensor:
        key = (stray, dtype)
        if key not in self._kernels:
            half = int(3 * stray / STEP)
            if half < 1:
                self._kernels[key] = torch.eye(self.E, dtype=dtype, device=self.device)
            else:
                kernel = _bell(torch.arange(-half, half + 1, dtype=dtype, device=self.device) * STEP, stray)
                self._kernels[key] = _blur(self.E, kernel, replicate=True)
        return self._kernels[key]

    def _from(self, table: Tensor, where: Tensor, stray: float, return_norm: bool = False):
        """Unnormalised upper-tail likelihood on the level grid, averaged over type-level scatter."""
        if table.device.type == "cpu":
            return _read_upper(self, table, where, stray, return_norm)
        up = _upper(table)
        res = _read(up, where) @ self._filter(stray, table.dtype)
        return (res, up[..., 0]) if return_norm else res

    def rates(self, count: Tensor, n: Tensor, reference: Tensor) -> tuple[Tensor, ...]:
        """Likelihood of every rate [B, G, J] given the counts [B, G] of ``n`` droplets [B], and what ``tables`` needs besides."""
        y, mean = torch.round(count), (n[:, None] * reference).clamp(min=1e-300)
        step = torch.log(mean) - torch.log(y.clamp(min=1e-300))
        y, step, mean, seen = (v.float()[..., None] for v in (y, step, mean, count / mean))
        return _likelihood(y, step + self.x, mean * torch.exp(self.x), EXACT ** -2) + 1e-12, y, step, mean, seen

    @staticmethod
    def strays(residual: Tensor, error: Tensor, width: Tensor) -> Tensor:
        """Log likelihood that an exponent measured with this error strays that far from what is expected, if it does by about ``width``; relative to the highest it could be."""
        return -(TAIL + 1) / 2 * torch.log1p(residual ** 2 / ((error + width ** 2) * TAIL)) - 0.5 * torch.log1p(width ** 2 / error)

    def tables(self, rates: tuple, stray: float, growth: _Growth, more: Tensor, vague: Tensor, grows: Tensor | None = None) -> _Tables:
        """What every type is expected to show.

        ``stray``: how far a gene's level may differ from type to type (relative).
        ``more`` [B, G]: what a silent type shows on top of the soup, in proportion to depth (relative to the reference); ``vague`` [G]: how well it is known (relative).
        ``grows`` [B]: the level is no soup but own RNA and grows like it; in this type it is that many times higher than on average.
        """
        _, y, step, mean, seen = rates
        shape, soup = growth.flat.shape, torch.exp(self.eta)
        at = lambda table, share: _read(table.float()[:, None].expand(*shape, -1), (-torch.log(share.clamp(min=1e-30)) / STEP).clamp(0, len(SHARES_OF_SOUP) - 1.0001).expand(*shape, -1))
        exponent, error, flat = (v.float()[..., None] for v in (growth.exponent, growth.error, growth.flat))
        if grows is None:
            shown = soup + more.float()[..., None]
            swapped = 1 - soup / shown
            width = torch.hypot(torch.full_like(growth.together, PRECISE), growth.with_swapped[:, 0].clamp(0, 2) / 2).float()[:, None, None]          # where the soup itself grows with depth, by how much is known to within half of it
            silent = self.strays(exponent - at(growth.with_swapped, 1 - swapped) * flat, error, width)
            slope = at(growth.with_own, soup / torch.maximum(seen, shown)) * flat
        else:
            shown, swapped, silent, slope = grows.float()[:, None, None] * soup, 0.0, 0.0, flat.expand(*shape, self.E)
        level = _likelihood(y, step + torch.log(shown), mean * shown, 1 / (EXACT ** 2 + stray ** 2 + (swapped * vague[..., None]) ** 2))
        return _Tables(torch.log(level + 1e-12) + silent, ((torch.log(shown) - self.first) / STEP).expand(*shape, -1), slope, exponent, error, growth.together, stray, grows is not None)

    def density(self, own: Tensor, kind: Tensor) -> Tensor:
        """Density of own rates [B, G, J], from the weights of its pieces."""
        return torch.einsum("bkp,kpj->bkj", own, self.pieces)[torch.arange(len(kind), device=self.device)[:, None], kind]

    def seen(self, rate: Tensor, t: _Tables, kind: Tensor, silent: Tensor, own: Tensor, pace: Tensor, spread: Tensor, deviation: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """What every type (or variant) says about every level [B, G, E], in parts [7, B, G, E] that add up over types (``together``); the chance that it makes the gene, judged by itself; and the density of own rates."""
        tell, p, density = (kind > 0)[..., None], torch.gather(silent, 1, kind)[..., None], self.density(own, kind)
        pace, square = pace.float()[:, None, None], spread.float()[:, None, None] ** 2
        left = t.exponent - t.slope * (pace + deviation)
        z = left ** 2 / (t.error + square)
        far = -(TAIL + 1) / 2 * torch.log1p(z / TAIL) - 0.5 * torch.log1p(square / t.error)
        bend = (TAIL + 1) / (TAIL + z) * t.slope / (t.error + square)
        pull, bend = bend * left, bend * t.slope
        low = t.level + torch.where(tell, torch.log(p), 0.0) + (far if t.grows else 0.0)
        high = torch.log(self._from(rate * density, t.where, t.stray).clamp(min=1e-30)) + torch.where(tell, torch.log1p(-p), 0.0) + far
        makes = torch.sigmoid(high - low)
        weight = 1.0 if t.grows else makes
        alone = (low + torch.nn.functional.softplus(high - low), weight * pull, weight * bend)
        return torch.stack([torch.where(tell, v, 0.0) for v in alone] + [torch.where(tell, 0.0, v) for v in (low, high, pull, bend)]), makes, density

    def seen_together_contracted(
        self,
        rate: Tensor,
        t: _Tables,
        kind: Tensor,
        silent: Tensor,
        own: Tensor,
        pace: Tensor,
        spread: Tensor,
        deviation: Tensor,
        rest: Tensor,
        nobody: float,
        common: Tensor,
        V: int,
        keep: bool = False,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        """Contracted pure-PyTorch peer-sum evaluation for _by_type without replicating [7, T*V, G, E] peer buffers."""
        assert not t.grows, "seen_together_contracted requires t.grows == False"
        T = rest.shape[1]
        tell = (kind > 0)[..., None]
        p = torch.gather(silent, 1, kind)[..., None]
        density = self.density(own, kind)
        pace_f, square = pace.float()[:, None, None], spread.float()[:, None, None] ** 2
        left = t.exponent - t.slope * (pace_f + deviation)
        z = left ** 2 / (t.error + square)
        far = -(TAIL + 1) / 2 * torch.log1p(z / TAIL) - 0.5 * torch.log1p(square / t.error)
        bend = (TAIL + 1) / (TAIL + z) * t.slope / (t.error + square)
        pull, bend = bend * left, bend * t.slope
        low = t.level + torch.where(tell, torch.log(p), 0.0)
        from_val, norm2d = self._from(rate * density, t.where, t.stray, return_norm=True)
        high = torch.log(from_val.clamp(min=1e-30)) + torch.where(tell, torch.log1p(-p), 0.0) + far
        makes = torch.sigmoid(high - low)
        alone0 = low + torch.nn.functional.softplus(high - low)
        G_s, E_s = low.shape[1], low.shape[2]
        tell_v = tell.view(T, V, G_s, 1)
        r_v = rest.unsqueeze(2)
        base_tot = r_v[0] + torch.where(tell_v, alone0.view(T, V, G_s, E_s), 0.0)
        pull_tot = r_v[1] + torch.where(tell_v, (makes * pull).view(T, V, G_s, E_s), 0.0)
        bend_tot = r_v[2] + torch.where(tell_v, (makes * bend).view(T, V, G_s, E_s), 0.0)
        low_tot = r_v[3] + torch.where(tell_v, 0.0, low.view(T, V, G_s, E_s)) + math.log(nobody)
        high_tot = r_v[4] + torch.where(tell_v, 0.0, high.view(T, V, G_s, E_s)) + math.log(1 - nobody)
        pull_e = r_v[5] + torch.where(tell_v, 0.0, pull.view(T, V, G_s, E_s))
        bend_e = r_v[6] + torch.where(tell_v, 0.0, bend.view(T, V, G_s, E_s))
        c2 = common.float() ** 2
        every = torch.sigmoid(high_tot - low_tot)
        p_all = pull_tot + every * pull_e
        b_all = bend_tot + every * bend_e
        held = (TAIL + 1) / (TAIL * c2 + deviation ** 2)
        doubt = 1 / (b_all + held)
        move = doubt * (p_all - held * deviation)
        seen = (
            base_tot
            + low_tot
            + torch.nn.functional.softplus(high_tot - low_tot)
            + move * (p_all - 0.5 * move * b_all)
            - (TAIL + 1) / 2 * torch.log1p((deviation + move) ** 2 / (c2 * TAIL))
            - 0.5 * torch.log1p(c2 * b_all)
        ).view(T * V, G_s, E_s)
        made_prob = torch.where(tell, makes, every.view(T * V, G_s, E_s))
        mine = (
            torch.stack([torch.where(tell, v, 0.0) for v in (alone0, makes * pull, makes * bend)] + [torch.where(tell, 0.0, v) for v in (low, high, pull, bend)])
            if keep
            else None
        )
        return mine, made_prob, norm2d, seen

    @staticmethod
    def together(parts: Tensor, nobody: float, common: Tensor, deviation: Tensor, grows: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """All types together: log likelihood [..., G, E] of every level; the chance that everybody makes the gene; the change of the gene's deviation, and the variance of its error."""
        base, pull, bend, low, high, pull_, bend_ = parts
        low, high, c2 = low + math.log(nobody), high + math.log(1 - nobody), common.float() ** 2
        every = torch.sigmoid(high - low)
        weight = 1.0 if grows else every
        pull, bend, held = pull + weight * pull_, bend + weight * bend_, (TAIL + 1) / (TAIL * c2 + deviation ** 2)
        doubt = 1 / (bend + held)
        move = doubt * (pull - held * deviation)
        seen = base + low + torch.nn.functional.softplus(high - low) + move * (pull - 0.5 * move * bend) - (TAIL + 1) / 2 * torch.log1p((deviation + move) ** 2 / (c2 * TAIL)) - 0.5 * torch.log1p(c2 * bend)
        return seen, every, move, doubt

    @staticmethod
    def own_growth(pull: Tensor, bend: Tensor, made: Tensor, post: Tensor, move: Tensor, doubt: Tensor, k: Tensor, storage: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What the genes that a type makes say about its pace and spread, the genes' deviations fitted along: matrix [B, B] and vector [B] of the best change of all paces, and sum and weight [B] of the squares, relative to the present spread, that own genes stray by.  ``k``: how much of what is left over is straying, not error."""
        matrix = torch.diag((bend * post).double().sum((1, 2))) - _curvature(bend, post * doubt, storage).double()
        squares = k ** 2 * (pull ** 2 / bend.clamp(min=1e-30) - 2 * move * pull + (move ** 2 + doubt) * bend) + k * (1 - k) * made
        return matrix, ((pull - bend * move) * post).double().sum((1, 2)), (squares * post).double().sum((1, 2)), (k * made * post).double().sum((1, 2))

    @staticmethod
    def even(squares: Tensor, weight: Tensor) -> Tensor:
        """Spread, from the sum and weight of squares and what is thought beforehand."""
        width, genes = EVEN
        return torch.sqrt((squares + genes * width ** 2) / (weight + genes)).clamp(0.02, 0.5)

    @staticmethod
    def prior(pace: Tensor, spread: Tensor, together: Tensor) -> Tensor:
        """Log prior of paces and spreads, relative to the highest."""
        width, genes = EVEN
        return -0.5 * ((pace - together) / PACE_SPREAD) ** 2 - genes * (torch.log(spread / width) + 0.5 * ((width / spread) ** 2 - 1))

    def count(
        self,
        rate: Tensor,
        density: Tensor | None,
        made: Tensor,
        kind: Tensor,
        norm: Tensor | None = None,
        of: Tensor | None = None,
        of_sum: Tensor | None = None,
        work: Tensor | None = None,
    ) -> Tensor:
        """Of the genes of every kind [B, kinds, 2 + pieces]: how many there are, how many of them the type makes, and how these speak for the pieces of the density of own rates."""
        if of is None:
            of = torch.nn.functional.one_hot(kind, len(self.pieces)).to(rate.dtype)
        if of_sum is None:
            of_sum = of.sum(1)[..., None]
        denom = (norm[..., None] if norm is not None else (rate * density).sum(-1, keepdim=True)).clamp(min=1e-30)
        if work is None:
            r = rate * (made[..., None] / denom)
        else:
            # The upward scan is dead after computing the likelihood and
            # its norm. Reuse it for the same full-width mixture update.
            t, g, j = rate.shape
            torch.mul(rate[:, None], (made[..., None] / denom).view(t, -1, g, 1), out=work.view(t, -1, g, j))
            r = work
        speak = torch.einsum("bkj,kpj->bkp", torch.einsum("bgk,bgj->bkj", of, r), self.pieces)
        return torch.cat([of_sum, (of * made[..., None]).sum(1)[..., None], speak], 2)

    @staticmethod
    def update(own: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
        """Share of silent genes of every kind, and density of own rates."""
        genes, made, times = count[..., 0], count[..., 1], count[..., 2:]
        n = (own * times).sum(-1, keepdim=True).clamp(min=1e-30)
        g = n * own * (times / n) ** 1.5 + 1e-3                                # one and a half times the usual step: the same end in half the rounds
        return ((genes - made + 0.5) / (genes + 1)).clamp(1e-4, 0.9999), g / g.sum(-1, keepdim=True)

    def begin(self, load: Tensor, readings: int, t: _Tables) -> _State:
        """A state that prefers nothing, but for this law of the load."""
        M, G = t.slope.shape[:2]
        kinds, pieces = self.pieces.shape[:2]
        full = lambda shape, value: torch.full(shape, value, device=self.device)
        return _State(full((M, kinds), 0.5), full((M, kinds, pieces), 1.0 / pieces), 0.5, load, full((readings,), 1.0 / readings), t.together.clone(), full((M,), EVEN[0]).double(), full((), 2 * EVEN[0]).double(), full((G, self.E), 0.0))

    def fit(self, rate: Tensor, t: _Tables, kind: Tensor, spectra: list[Tensor] | None, rounds: int, state: _State | Tensor, learn: bool = True) -> dict:
        """Posterior of eta for every gene, from all types [M, G].  Learned besides (``state``, or a law of the load to begin with): what own RNA is like, and (``learn``) from the genes that can tell the law of the load and how many genes follow which reading of the empty droplets (``spectra``)."""
        M, G = kind.shape
        state = state if isinstance(state, _State) else self.begin(state, 1 if spectra is None else len(spectra), t)
        if spectra is None:
            state = state._replace(nobody=1e-6)
        law, eye = self._law(state.load, state.agree, spectra, G), torch.eye(M, dtype=F64, device=self.device) / PACE_SPREAD ** 2
        storage = None
        if rate.device.type == 'cpu':
            import torch.backends.opt_einsum as oe
            if not oe.enabled:
                storage = rate.new_empty(M * M * min(G, GENES) * self.E)
        for it in range(rounds + 1):
            sums, found = None, []
            for a in range(0, G, GENES):                                       # genes that are handled at once
                g = slice(a, a + GENES)
                part, k, deviation = t.genes(g), kind[:, g], state.deviation[g]
                tell = k > 0
                if rate.device.type == "cpu":
                    seen, every, move, doubt, made, pull, bend, norm = _peer_sum(self, rate[:, g], part, k, state, deviation)
                    density = None
                else:
                    parts, makes, density = self.seen(rate[:, g], part, k, state.silent, state.own, state.pace, state.spread, deviation)
                    seen, every, move, doubt = self.together(parts.sum(1), state.nobody, state.common, deviation, t.grows)
                    norm = None
                if learn and it < rounds:
                    told = tell.any(0)
                    state = state._replace(**self._learn(seen[told], state, None if spectra is None else [v[g][told] for v in spectra]))
                    law = self._law(state.load, state.agree, spectra, G)       # genes that decide about the load are never more than one block
                score = torch.logsumexp(law[g] + seen, 1).double().sum()
                post = torch.softmax(law[g] + seen, 1)
                found.append((post, ((1 - every) * post).sum(1), deviation + move, doubt))
                if it < rounds:
                    if rate.device.type != "cpu":
                        made = torch.where(tell[..., None], makes, every)
                        pull, bend = parts[1] + every * parts[5], parts[2] + every * parts[6]
                        if t.grows:
                            pull, bend = parts[1] + parts[5], parts[2] + parts[6]
                    s2, c2, new = state.spread.float()[:, None, None] ** 2, state.common.float() ** 2, deviation + move
                    known = post * (1 - doubt * (TAIL + 1) / (TAIL * c2 + deviation ** 2)).clamp(min=0)          # how much is known of a gene's deviation
                    now = (*self.own_growth(pull, bend, torch.ones_like(made) if t.grows else made, post, move, doubt, s2 / (part.error + s2), storage),
                           self.count(rate[:, g], density, (made * post).sum(-1), k, norm=norm), found[-1][1][~tell.all(0)].double().sum(), (~tell.all(0)).double().sum(),
                           (known * ((TAIL + 1) / (TAIL + new ** 2 / c2) * new ** 2 + doubt)).double().sum(), known.double().sum(), score)
                    sums = now if sums is None else tuple(x + y for x, y in zip(sums, now))
                else:
                    sums = (score,) if sums is None else (sums[0] + score,)
            post, nobody, deviation, doubt = (torch.cat(v) for v in zip(*found))
            if it == rounds:
                break
            matrix, vector, squares, weight, count, silent, open_, common, known, _ = sums
            _A64 = (matrix + eye).double()
            _b64 = (vector + (t.together - state.pace) / PACE_SPREAD ** 2).double()
            if bool(torch.isfinite(_A64).all().item()) and bool(torch.isfinite(_b64).all().item()):
                _dp, _info = torch.linalg.solve_ex(_A64, _b64)
                if int(_info.item()) != 0 or not bool(torch.isfinite(_dp).all().item()):
                    _ridge = torch.eye(_A64.shape[0], dtype=torch.float64, device=_A64.device) * max(1.0, float(_A64.abs().max().item()) * 1e-6)
                    _dp, _info2 = torch.linalg.solve_ex(_A64.T @ _A64 + _ridge, _A64.T @ _b64)
                    if int(_info2.item()) != 0 or not bool(torch.isfinite(_dp).all().item()):
                        _dp = torch.zeros_like(_b64)
            else:
                _dp = torch.zeros_like(_b64)
            pace = state.pace + _dp.to(state.pace.dtype)
            nob_new = 1e-6 if spectra is None else min(max(float((silent + 0.5) / (open_ + 1)), 1e-4), 0.9999)
            state = state._replace(**dict(zip(("silent", "own"), self.update(state.own, count))), nobody=nob_new, pace=pace.clamp(0.3, 3),
                                   spread=self.even(squares * state.spread ** 2, weight), common=self.even(common, known), deviation=deviation)
        score = sums[0] + self.prior(state.pace, state.spread, t.together).sum() + self.prior(t.together[:1], state.common[None], t.together[:1]).sum()
        return dict(post=post, score=float(score), state=state, nobody=nobody, deviation=(deviation * post).sum(1), doubt=(doubt * post).sum(1))

    def _learn(self, seen: Tensor, state: _State, spectra: list[Tensor] | None) -> dict:
        """Law of the load and shares of the readings, given what every gene says about its eta [G, E].  Before that every load is as likely as any other."""
        like, now, share = torch.exp(seen - seen.max(1, keepdim=True).values), state.load, state.agree
        if spectra is None:
            for _ in range(10):
                r = like * now
                now = (r / r.sum(1, keepdim=True).clamp(min=1e-30)).sum(0) + 1 / self.E
                now = now / now.sum()
            return dict(load=now)
        fits, stray = self._loads(like, spectra), LAWLESS * like.mean(1)
        for _ in range(5):
            total = (torch.log((1 - LAWLESS) * torch.einsum("r,rge->ge", share, fits) + stray[:, None])).double().sum(0)
            now = torch.softmax(total, 0)
            r = share[:, None] * (fits @ now.float())
            share = (r / r.sum(0).clamp(min=1e-30)).sum(1) + 1.0
            share = share / share.sum()
        k = int(total.argmax())                                                # the load between two points of the grid
        if 0 < k < self.E - 1:
            a, b, c = (float(total[k + d]) for d in (-1, 0, 1))
            off = k + 0.5 * (a - c) / min(a - 2 * b + c, -1e-9) - float(now @ torch.arange(self.E, dtype=F64, device=self.device))
            off = max(min(off, 1.0), -1.0)
            now = (1 - abs(off)) * now + abs(off) * torch.roll(now, 1 if off > 0 else -1)
        return dict(load=now.float(), agree=share)

    def judge(self, rate: Tensor, t: _Tables, kind: Tensor, post: Tensor, nobody: Tensor, pace: Tensor, spread: Tensor, deviation: Tensor, doubt: Tensor, parent: Tensor | None = None, rounds: int = 12) -> tuple[Tensor, Tensor]:
        """More types [B, G] against known levels: chance that they do not make the gene, and the part of their rate that is foreign.

        ``deviation`` [G] of every gene's exponent in all types alike, and the variance of its error (``doubt``).
        ``parent``: the same chance for the lineage a state belongs to.  A state does as its lineage does, except for a
        share of genes that is learned.
        """
        q, (K, B) = post, self.pieces.shape[:2]
        silent, own = torch.full((len(kind), K), 0.5, device=self.device), torch.full((len(kind), K, B), 1.0 / B, device=self.device)
        copied = torch.full((len(kind), 1), 0.9 if parent is not None else 0.0, device=self.device)
        s = (torch.exp(t.level) * q).sum(-1)
        grown = torch.exp(self.strays(t.exponent - t.slope * (pace.float()[:, None, None] + deviation.float()[:, None]), t.error + t.slope ** 2 * doubt.float()[:, None], spread.float()[:, None, None]))
        of_j = torch.nn.functional.one_hot(kind, K).to(rate.dtype)
        of_j_sum = of_j.sum(1)[..., None]
        k_pos = kind > 0
        work = torch.empty_like(rate, memory_format=torch.contiguous_format) if rate.device.type == "cpu" else None
        read = _upper_map(self, rate, kind, t.where, t.stray, work) if work is not None else None
        for it in range(rounds + 1):
            if read is not None:
                basis = torch.einsum("bkp,kpj->bkj", own, self.pieces)
                made_raw, norm2d = read(basis)
            else:
                density = self.density(own, kind)
                table = rate * density
                made_raw, norm2d = self._from(table, t.where, t.stray, return_norm=True)
            made = made_raw.clamp(min=1e-30)
            o = (made * grown * q).sum(-1)
            alone = torch.where(k_pos, torch.gather(silent, 1, kind), nobody)
            prior = (alone if parent is None else copied * parent + (1 - copied) * alone).clamp(0, 1)
            total = (prior * s + (1 - prior) * o).clamp(min=1e-30)
            p = prior * s / total
            if it == rounds:
                break
            silent, own = self.update(own, self.count(rate, None, 1 - p, kind, norm=norm2d, of=of_j, of_sum=of_j_sum, work=work))
            if parent is not None:
                copied = (copied * (parent * s + (1 - parent) * o) / total).mean(1, keepdim=True).clamp(0.01, 0.99)
        if read is not None:
            table = rate * basis[torch.arange(len(kind), device=kind.device)[:, None], kind]
        part = self._from(table * torch.exp(-self.x), t.where, t.stray) * torch.exp(self.first + STEP * t.where) / made
        part = (part.clamp(0, 1) * made * grown * q).sum(-1) / o.clamp(min=1e-30)
        return p.double(), (p + (1 - p) * part).double().clamp(0, 1)


# --------------------------------------------------------------------------- single droplets
SHARES = np.exp(np.linspace(math.log(0.004), math.log(0.8), 11))       # share of a droplet that a second lineage may hold
AMOUNTS = np.exp(np.linspace(math.log(0.25), math.log(4.0), 9))        # soup in a droplet, relative to the average one


def _makers(types: _Types, main: list[int]) -> tuple[Tensor, Tensor]:
    """Highest rate of every gene among the main types, per droplet and per molecule of the droplet (one standard deviation on the safe side)."""
    rate = ((types.Y[main] - torch.sqrt(types.Y[main])) / types.n[main][:, None]).clamp(min=0)
    return rate.max(0).values, (rate / types.depth[main][:, None]).max(0).values


def _second_lineages(blocks: Blocks, types: _Types, main: list[int], depth: Tensor, level: Tensor, exchange: Tensor, silent: Tensor, rest: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """RNA of a second lineage in single droplets: a second cell, a cell between two states, a cell filed under the wrong type.

    Judged on the genes the droplet's type does not make (at the soup's level, or e^PROOF times below another type), all
    together: do they show what the type's droplets show, more or less of the soup, or on top of it m molecules with the
    profile of another type?  Second lineages of which fewer than PROOF molecules would be seen cannot be told from none.
    ``rest``: what every type shows besides the soup (``level``) and the molecules swapped in (``exchange`` [types, genes], per molecule of the droplet).
    Returns per droplet the chance of a second lineage, its molecules by type, and the amount of soup.
    """
    dev, n = types.device, len(depth)
    K, F, A = len(main), len(SHARES), len(AMOUNTS)
    per_molecule = types.rate / types.depth[:, None].clamp(min=1e-12)
    unmade = torch.where(per_molecule <= math.exp(-PROOF) * _makers(types, main)[1], torch.ones_like(silent), silent)
    unmade = torch.where(unmade > 0.02, unmade, torch.zeros_like(unmade))
    profile = (rest[main] / types.depth[main][:, None]).float()
    soup_total = (unmade @ level)[types.type_of]
    second_total = (unmade.float() @ profile.T).double()[types.type_of]
    share = torch.as_tensor(SHARES, dtype=torch.float32, device=dev)
    amount = torch.as_tensor(AMOUNTS, dtype=torch.float32, device=dev)

    score = torch.zeros((n, A + K * F), dtype=F64, device=dev)
    for row, gene, x in blocks():
        for a in range(0, len(x), CHUNK // 10):
            r, g, y = row[a:a + CHUNK // 10], gene[a:a + CHUNK // 10], x[a:a + CHUNK // 10]
            keep = unmade[types.type_of[r], g] > 0
            r, g, y = r[keep], g[keep], y[keep].double()
            c = types.type_of[r]
            m = (level[g] + exchange[c, g] * depth[r] + rest[c, g] * types.rel[r]).clamp(min=1e-9)
            th, e = types.theta[g], types.odd[c, g]
            usual = torch.exp(torch.lgamma(y + th) - torch.lgamma(th) - torch.lgamma(y + 1) + y * torch.log(m / (th + m)) - th * torch.log1p(m / th))
            start = (ODD_FOLD * m).clamp(min=1.5)
            stray = (e * torch.where(y > start, start / y ** 2, torch.zeros_like(y))).float()[:, None]
            usual = ((1 - e) * usual).float()[:, None]
            more = (profile[:, g].T[:, :, None] * (share[None] * depth[r].float()[:, None])[:, None]).reshape(len(r), K * F)
            more = torch.cat([level[g].float()[:, None] * (amount[None] - 1), more], 1)
            m, y, th = m.float()[:, None], y.float()[:, None], th.float()[:, None]
            gain = y * torch.log1p(more / m) - (y + th) * torch.log1p(more / (th + m))
            gain = torch.log((usual * torch.exp(gain.clamp(max=60)) + stray + 1e-30) / (usual + stray + 1e-30)) + more
            if len(r):
                part = slice(int(r.min()), int(r.max()) + 1)
                score[part] += _added(score[part].shape, r - part.start, gain.double() * unmade[c, g][:, None])
    extra = (second_total[:, :, None] * (share.double()[None] * depth[:, None])[:, None]).reshape(n, K * F)
    score -= torch.cat([soup_total[:, None] * (amount.double()[None] - 1), extra], 1)
    visible = extra >= PROOF
    score[:, A:] = torch.where(visible, score[:, A:], torch.full_like(extra, -math.inf))
    each = -torch.log(visible.sum(1).clamp(min=1).double())[:, None]

    prior, two = _bell(torch.log(amount.double()), 0.3), 0.1
    informed = soup_total >= PROOF
    for _ in range(20):
        p = torch.softmax(torch.cat([score[:, :A] + torch.log(prior) + math.log(1 - two), score[:, A:] + math.log(two) + each], 1), 1)
        chance = p[:, A:].sum(1)
        two = min(max(float(chance.mean()), 1e-4), 0.9)
        prior = p[:, :A][informed].sum(0) + 1.0
        prior = prior / prior.sum()
    molecules = (p[:, A:].reshape(n, K, F) * share.double()).sum(2) * depth[:, None] / chance[:, None].clamp(min=1e-12)
    return chance, molecules, (p[:, :A] * amount.double()).sum(1) + chance


# --------------------------------------------------------------------------- molecules swapped between droplets
def _given_swapped() -> tuple[np.ndarray, np.ndarray]:
    """Law of a type's share of other cells' RNA [swapped share r, share of the type]: if it is swapped molecules only, up to SWAP_DIFFER, and if there is anything on top of them (r + m, any m on the grid)."""
    K, x = len(FOREIGN), np.log(FOREIGN[1:])
    only = np.zeros((K, K))
    only[0, 0] = 1.0
    only[1:, 1:] = np.exp(-0.5 * ((x[None] - x[:, None]) / SWAP_DIFFER) ** 2)
    at = np.interp(FOREIGN[:, None] + FOREIGN[None, 1:], FOREIGN, np.arange(K))
    more = np.stack([(np.clip(1 - np.abs(at - k), 0, 1)).mean(1) for k in range(K)], 1)
    return only / only.sum(1, keepdims=True), more


def _swapped_shares(curves: np.ndarray, soup: np.ndarray, proof: float) -> tuple[list[float], float, float]:
    """Share of swapped molecules in every main type and in the average one, times how far they have to be believed; and the log evidence for them.  Where there is soup they are as likely as not, else they need some ``proof``.

    ``curves``: what every type says about its share of other cells' RNA (log likelihood [types, FOREIGN]); it is a sum over
    genes whose errors are not independent, and counts half.  ``soup``: share of soup in the droplets of every type.  Its
    amount differs from type to type by SOUP_SPREAD, which passes for a share of other cells' RNA.
    All types hold the same swapped share r, and nothing else or, some of them, anything on top of it; how many do is learned
    (``MORE``).  One type in ten holds anything, whatever r is.
    """
    only, more = _given_swapped()
    z = np.linspace(-2.5, 2.5, 21)
    bell = np.exp(-0.5 * z ** 2) / np.exp(-0.5 * z ** 2).sum()
    like = np.stack([bell @ np.exp(0.5 * np.interp(FOREIGN + z[:, None] * SOUP_SPREAD * s, FOREIGN, c - c.max())) for c, s in zip(curves, soup)])
    alone, above, odd, share = 0.9 * like @ only.T, 0.9 * like @ more.T, 0.1 * like.mean(1, keepdims=True), MORE[:, None, None]
    each = (1 - share) * alone + share * above + odd + 1e-300                  # [MORE, types, r]
    law = np.log(each).sum(1)
    none, law = np.logaddexp.reduce(law[:, 0]), law[:, 1:] + np.log(_swap_law()[1:])
    evidence = float(np.logaddexp.reduce(law, None) - none)
    p = np.exp(law - np.logaddexp.reduce(law, None))                           # of every r, if there is any, and of how many types hold more
    swapped = ((1 - share) * 0.9 * (like * FOREIGN) @ only.T + (share * above + odd) * FOREIGN) / each
    claim = _claim(evidence - proof)
    return (claim * np.einsum("mtr,mr->t", swapped[:, :, 1:], p)).tolist(), float(claim * p.sum(0) @ FOREIGN[1:]), evidence


# --------------------------------------------------------------------------- one sample
STRAY = [0.05, 0.1, 0.2, 0.3]               # how far a gene's level may differ from type to type; the likeliest is taken
FOREIGN = np.r_[0.0, 0.0005 * np.exp(0.25 * np.arange(27))]            # share of a type's depth that is other cells' RNA: 0, or 0.05 to 33 %
COARSE = [0, *range(3, 28, 3)]              # every third of them: steps of a factor 2
MORE = (np.arange(10) + 0.5) / 10           # share of the types that hold second or misfiled cells besides swapped molecules: anything is as likely
LAWLESS = 0.001                 # share of genes whose level has nothing to do with the empty droplets
LAST = 15                       # rounds of fitting that every explanation gets before they are compared


def _swap_law() -> np.ndarray:
    """Law on FOREIGN of the share of swapped molecules."""
    p = np.exp(-0.5 * (np.log(FOREIGN[1:] / SWAP_CENTRE) / SWAP_SPREAD) ** 2)
    return np.r_[0.0, p / p.sum()]


def _shifted(H: Tensor, steps: int) -> Tensor:
    """The law of the load, moved."""
    if steps == 0:
        return H
    H = torch.roll(H, steps)
    (H[:steps] if steps > 0 else H[steps:]).zero_()
    return (H + 1e-9) / (H + 1e-9).sum()


def _shares_law(foreign: list[int], i: int | None = None) -> np.ndarray:
    """Log prior of the types' shares of other cells' RNA, whether molecules were swapped or not (even odds).  With ``i``: of every share that type i may hold, the others given.

    The best point of a type's curve stands for all of it: a type that holds swapped molecules only pays nothing for its share.
    """
    only, more = _given_swapped()
    share = MORE[:, None, None]
    each = np.log(0.9 * ((1 - share) * only / only.max(1, keepdims=True) + share * more) + 0.1 / len(FOREIGN))          # [MORE, swapped share, share of a type]
    total = np.log(0.5 * np.eye(1, len(FOREIGN))[0] + 0.5 * _swap_law() + 1e-300) - math.log(len(MORE)) + each[:, :, foreign].sum(2)
    return np.logaddexp.reduce(total if i is None else total[..., None] - each[:, :, [foreign[i]]] + each, (0, 1))


class _Search:
    """The search for the soup in one set of types: how much of every gene, and what differs from type to type.

    An explanation (``model``) holds, for every type, the share of ``foreign`` RNA that grows with its droplets' depth (index
    into FOREIGN), which is molecules swapped between droplets, at the same share in all types, and on top of them second and
    misfiled cells; for the sample, how far levels ``stray`` from type to type, and whether the level ``grows`` with depth
    and so is no soup ("everywhere": from type to type and within types, or "within" types only); and the ``state`` it was fitted to.

    ``readings`` of the empty droplets, None if there are none: the soup's profile and laws of its error; ``share``: the
    soup's profile as far as it is known.  RNA of other cells has the profile of all droplets, and that of the soup for genes
    of cells that were not given (``outside``).
    """

    def __init__(self, types: _Types, main: list[int], kind: Tensor, bulk: Tensor, bulk_depth: float, readings: list[tuple[Tensor, list[Tensor]]] | None, share: Tensor, outside: Tensor, genes: int):
        self.types, self.main, self.kind, self.bulk_depth = types, main, kind, bulk_depth
        self.profile = torch.where(outside, share, bulk)                       # of other cells' RNA; everything is measured against it
        self.levels, self.reference, self.share = _Levels(9.0, types.device), bulk_depth * self.profile, share
        self.laws = readings and [_placed(error, torch.log(soup.clamp(min=1e-300) / self.profile), RATIO[0], len(RATIO)) for soup, errors in readings for error in errors]
        self.foreign = torch.as_tensor(FOREIGN, dtype=F64, device=types.device)
        self.vague = torch.where(outside, SWAP_VAGUE, SWAP_KNOWN).float()      # how well this profile is known, gene by gene
        self.measured = (*types.measured(main), types.flattened()[main])
        count = types.Y[main].sum(0)
        value = share * ((kind > 0) * types.n[main][:, None]).sum(0)           # soup molecules that types show which may not make the gene
        best = torch.zeros_like(count, dtype=torch.bool)
        best[torch.argsort(-value)[:genes // 2]] = True                        # half of them tell most about the soup, half about how own RNA grows
        best[torch.argsort(-(count * ~best))[:genes - genes // 2]] = True
        self.best_genes = torch.nonzero(best & (count > 0))[:, 0]
        self.informative = int((count[self.best_genes] >= 10).sum())
        self._known = {}
        self._use(self.best_genes)

    def _use(self, g: Tensor | slice) -> None:
        """Which genes the following steps are about."""
        self.g = g
        self.rates = self.levels.rates(self.types.Y[self.main][:, g], self.types.n[self.main], self.reference[g])
        self.spectra = None if self.laws is None else [self.levels.spectrum(law[g]) for law in self.laws]

    def _follow(self, load: float) -> _Growth:
        """How genes follow depth if droplets hold ``load`` soup molecules."""
        if load not in self._known:
            self._known[load] = tuple(v[self.main] for v in self.types.mixing(load))
        return _Growth(*(v[:, self.g] for v in self.measured), *self._known[load])

    def _more(self, i: Tensor, foreign: Tensor) -> Tensor:
        """RNA of other cells in droplets of the types ``i`` [B], relative to the reference [B, 1]."""
        return (self.types.depth[self.main][i] * self.foreign[foreign] / self.bulk_depth)[:, None]

    def _tables(self, load: float, model: dict) -> _Tables:
        depth = self.types.depth[self.main]
        every, foreign = torch.arange(len(depth), device=depth.device), torch.as_tensor(model["foreign"], device=depth.device)
        times = {"": None, "within": torch.ones_like(depth), "everywhere": depth / self.bulk_depth}[model["grows"]]
        return self.levels.tables(self.rates, model["stray"], self._follow(load), self._more(every, foreign), self.vague[self.g], times)

    def _fit(self, model: dict, rounds: int, load: float, state: _State | Tensor, learn: bool = True) -> dict:
        return model | self.levels.fit(self.rates[0], self._tables(load, model), self.kind[:, self.g], self.spectra, rounds, state, learn)

    def _settled(self, model: dict, load: float, state: _State, learn: bool = True) -> dict:
        """An explanation once more rounds of fitting add nothing."""
        before = -math.inf
        while True:
            fit = self._fit(model, LAST, load, state, learn)
            if fit["score"] <= before + 1:
                return fit
            before, state = fit["score"], fit["state"]

    @staticmethod
    def _score(model: dict) -> float:
        """Log likelihood and log prior."""
        return model["score"] + float(_shares_law(model["foreign"]))

    def _by_type(self, model: dict, load: float, wide: bool = False, curves: bool = False) -> dict | np.ndarray:
        """The share of other cells' RNA, a few types at a time, the others held: small steps from where it is, or (``wide``) first any share.

        Returns the model, or (``curves``) without changing it what every type says about every share: log likelihood [types, FOREIGN].
        """
        levels, kind, state, K = self.levels, self.kind[:, self.g], model["state"], len(FOREIGN)
        shares, silent, own, growth = np.array(model["foreign"]), state.silent.clone(), state.own.clone(), self._follow(load)
        law, found = levels._law(state.load, state.agree, self.spectra, kind.shape[1]), []
        parts = levels.seen(self.rates[0], self._tables(load, model), kind, silent, own, state.pace, state.spread, state.deviation)[0]

        def attempt(types: Tensor, variants: np.ndarray, s: Tensor, o: Tensor, rounds: int, keep: bool = False) -> tuple:
            """How good the shares ``variants`` [types, V] are after so many rounds of fitting from one state."""
            V = variants.shape[1]
            of = types.repeat_interleave(V)
            rest = parts.sum(1, keepdim=True) - parts[:, types]
            k, s, o = kind[of], s.repeat_interleave(V, 0), o.repeat_interleave(V, 0)
            ids = types if of.device.type == "cpu" else of
            rates = (self.rates[0][ids], *(v[of] for v in self.rates[1:]))
            t = levels.tables(rates, model["stray"], _Growth(*(v[of] for v in growth)), self._more(of, torch.as_tensor(variants.ravel(), device=of.device)), self.vague[self.g])
            pace_of, spread_of = state.pace[of], state.spread[of]
            of_k = torch.nn.functional.one_hot(k, len(levels.pieces)).to(rates[0].dtype)
            of_k_sum = of_k.sum(1)[..., None]
            apply, work = None, None
            if rates[0].device.type == "cpu":
                work = rates[0].new_empty((*k.shape, levels.J))
                apply = _variant_block(levels, rates[0], t, k, pace_of, spread_of, state.deviation,
                                       rest, state.nobody, state.common, V, work)
            for it in range(rounds + 1):
                if apply is not None:
                    basis = torch.einsum("bkp,kpj->bkj", o, levels.pieces)
                    mine, made_prob, norm2d, seen = apply(s, basis, keep and it == rounds)
                else:
                    mine, made_prob, norm2d, seen = levels.seen_together_contracted(
                        rates[0], t, k, s, o, pace_of, spread_of, state.deviation, rest, state.nobody, state.common, V, keep=(keep and it == rounds)
                    )
                if it < rounds:
                    made = (made_prob * torch.softmax(law + seen, -1)).sum(-1)
                    s, o = levels.update(o, levels.count(rates[0], None, made, k, norm=norm2d, of=of_k, of_sum=of_k_sum, work=work))
            fits = torch.logsumexp(law + seen, -1).double().sum(-1).reshape(-1, V).cpu().numpy()
            prior = np.stack([_shares_law(shares, i)[v] for i, v in zip(types.tolist(), variants)])
            best = np.arange(len(fits)) * V + np.argmax(fits + prior, 1)
            at = torch.as_tensor(best, device=of.device)
            return fits, variants.ravel()[best], s[at], o[at], (mine[:, at] if keep and mine is not None else None)

        for types in torch.arange(len(shares), device=kind.device).split(1 if curves else TOGETHER):
            i, s, o = types.cpu().numpy(), silent[types], own[types]
            open_ = torch.full_like(s, 0.5), 0.5 * o + 0.5 / o.shape[2]
            if curves:
                found.append(attempt(types, np.arange(K)[None], *open_, 8, False)[0][0])
                continue
            if wide:
                _, share, s_, o_, _ = attempt(types, np.tile(sorted({*COARSE, *shares.tolist()}), (len(i), 1)), *open_, 5, False)
                moved = torch.as_tensor(share != shares[i], device=types.device)[:, None]
                shares[i], s, o = share, torch.where(moved, s_, s), torch.where(moved[..., None], o_, o)
            near = np.clip(shares[i][:, None] + np.array([[0, -1, 1]]), 0, K - 1)
            _, shares[i], silent[types], own[types], parts[:, types] = attempt(types, near, s, o, 3, True)
        return np.stack(found) if curves else model | dict(foreign=shares.tolist(), state=state._replace(silent=silent, own=own))

    def _load(self, model: dict) -> float:
        return float((self.reference[self.g] * (model["post"] @ torch.exp(self.levels.eta)).double()).sum() / self.share[self.g].sum())

    def _settle(self, model: dict, wide: bool = False, hold: bool = False) -> dict:
        """Everything but the load, and unless it is held the load."""
        load = self._load(model)
        model = self._by_type(model, load, wide)
        model = self._fit(model, 6, load, model["state"], learn=not hold)
        return model if hold else self._fit(model, 4, self._load(model), model["state"])

    def _held(self, model: dict, H: Tensor, load: float) -> dict:
        """This explanation with another amount of soup, all else fitted anew."""
        return self._settle(self._fit(model, 8, load, H, learn=False), True, True)

    def start(self, empty_depth: float) -> dict:
        """A first explanation with soup.  ``empty_depth``: molecules in an empty droplet, if known."""
        eta, width, tried = self.levels.eta, 0.7 if self.laws is None else 0.2, []
        for centre in [*range(-7, 0)] + [max(math.log(max(empty_depth, 1e-9) / self.bulk_depth), ETA[0])] * (empty_depth > 0):          # an empty droplet holds as much soup as one with a cell
            H = torch.exp(-0.5 * ((eta - centre) / width) ** 2) + 1e-4 / len(eta)
            model = self._fit(dict(stray=STRAY[2], foreign=[0] * len(self.main), grows=""), 8, self.bulk_depth * float(torch.exp(eta) @ H / H.sum()), H / H.sum(), learn=False)
            tried.append(self._fit(model, 4, self._load(model), model["state"]))
        while len(tried) > 1:                                                  # the better half goes on
            tried = [self._settle(m, len(tried) <= 4) for m in sorted(tried, key=self._score)[-(len(tried) // 2):]]
        return tried[0] | dict(load=self._load(tried[0]))

    def refine(self, best: dict) -> dict:
        """The best explanation in reach of this one."""
        best = self._fit(best, 12, best["load"], best["state"].load)
        best = max(best, self._settle(best, True), key=self._score)
        while True:
            before = self._score(best)
            best = max(best, self._settle(best), key=self._score)
            load, at = self._load(best), STRAY.index(best["stray"])
            best = max((self._fit(best | dict(stray=stray), 5, load, best["state"]) for stray in STRAY[max(at - 1, 0):at + 2]), key=self._score)
            if self._score(best) > before + 1:
                continue
            now, usual = best, int(np.argmin(np.abs(FOREIGN - SWAP_CENTRE)))   # nothing near is better: with half or twice the soup, or with swapped molecules in all types or in none?
            for steps, foreign in ((-7, now["foreign"]), (7, now["foreign"])):
                other = self._held(now | dict(foreign=foreign), _shifted(now["state"].load, steps), load * math.exp(steps * STEP))
                best = max(best, self._settle(other), key=self._score)
            if self._score(best) <= before + 1:
                return best

    def claims(self, best: dict) -> list[dict]:
        """The explanations that have to be believed, soup or none, each with its ``chance`` and with what every type says about its foreign share if it is true (``curves``).

        A level that all types have in common is soup only if it does not grow with depth.  The alternatives are a level that
        grows, from type to type and within types or within types only, and none at all.  Soup pays for its parameters, each
        half the log of the number of genes (BIC): amount and swapped share, and what is known of its profile, which is the
        share of every reading of the empty droplets, or without them the width of its law.  Own RNA that looks just like the
        empty droplets is unlikely (one in twenty).
        """
        cost = 0.5 * (3 if self.laws is None else 1 + len(self.laws)) * math.log(max(self.informative, 2))
        nothing = torch.full((self.levels.E,), 1e-12, device=self.types.device)
        nothing[0] = 1.0
        zeros_f = [0] * len(self.main)

        def _eval_cand(cand_in: dict) -> tuple[dict, float, np.ndarray, list[dict]]:
            c_load = self._load(cand_in)
            c_shares = cand_in["score"] - self._score(cand_in)
            c_fit = self._fit(cand_in, LAST, c_load, cand_in["state"])
            c_grown = [self._settled(c_fit | dict(grows=grows), 0.0, c_fit["state"]) for grows in ("everywhere", "within")]
            f_list = [zeros_f] if c_fit["foreign"] == zeros_f else [zeros_f, c_fit["foreign"]]
            c_abs = [self._settled(c_fit | dict(foreign=f), 0.0, c_fit["state"]._replace(load=nothing), learn=False) for f in f_list]
            g_sc = float(np.logaddexp(*(m["score"] for m in c_grown))) - c_shares
            a_sc = float(c_abs[0]["score"]) if len(c_abs) == 1 else float(np.logaddexp(c_abs[0]["score"], c_abs[1]["score"] - c_shares))
            c_gain = c_fit["score"] - c_shares - np.array([a_sc + cost, g_sc + cost if self.laws is None else g_sc - math.log(19)])
            return c_fit, c_load, c_gain, c_abs

        best, load, gain, absent = _eval_cand(best)
        if best["foreign"] != zeros_f:
            # Also evaluate pure-soup (zero-swap) hypothesis freshly from a clean prior so basal expression
            # misattributed to foreign cannot suppress genuine soup evidence against grown.
            fresh_load = torch.full((self.levels.E,), 1.0 / self.levels.E, device=self.types.device)
            b0_init = self._fit(dict(foreign=zeros_f, stray=best["stray"], grows=""), LAST, 0.0, fresh_load)
            b0, l0, g0, a0 = _eval_cand(b0_init)
            if float(np.min(g0)) > float(np.min(gain)):
                best, load, gain, absent = b0, l0, g0, a0
        chance = _claim(-float(np.logaddexp(*-gain)))
        found = [best | dict(load=load, chance=chance), max(absent, key=lambda m: m["score"]) | dict(load=0.0, chance=1 - chance)]
        return [m | dict(gain=gain.tolist(), curves=self._by_type(m, m["load"], curves=True)) for m in found if m["chance"] > 1e-3]

    def finish(self, best: dict) -> dict:
        """This explanation for all genes."""
        self._use(slice(None))
        deviation = torch.zeros((self.types.G, self.levels.E), device=self.types.device)
        deviation[self.best_genes] = best["state"].deviation
        found = self._fit(best, 10, best["load"], best["state"]._replace(deviation=deviation), learn=False)
        self.rates = self.spectra = None
        found |= dict(reference=self.reference, level=self.reference * (found["post"] @ torch.exp(self.levels.eta)).double(), pace=found["state"].pace / self._known[best["load"]][1])
        if best["load"] > 0:
            return found
        none = torch.zeros_like(found["post"])                                 # without soup every gene that is seen is made by somebody
        none[:, 0] = 1.0
        return found | dict(post=none, level=torch.zeros_like(found["level"]), nobody=torch.zeros_like(found["nobody"]))


def _fit_sample(blocks: Blocks, lineage: Tensor, state: Tensor, weight: Tensor, depth: Tensor, theta: Tensor, empties: Tensor | None) -> dict:
    """Everything that is known about the foreign RNA of one sample.  blocks: (droplet, gene, molecules)."""
    dev, G, M = depth.device, len(theta), int(lineage.max()) + 1
    floor = torch.stack([weight[lineage == c].max() for c in range(M)])
    weight = weight / torch.where(_added((M,), lineage, weight) >= 1, torch.ones_like(floor), floor)[lineage]          # a type of doublet-like droplets only is still a type
    types = _Types(blocks, lineage, weight, depth, M, theta)
    main = [int(c) for c in torch.argsort(-types.n)[:MAIN_TYPES] if types.n[c] >= ENOUGH]
    if not main:
        warnings.warn(f"A sample of {len(depth)} droplets holds no cell type with {ENOUGH} of them: its ambient RNA is judged on the largest type alone and may be missed.", UserWarning, stacklevel=4)
        main = [int(types.n.argmax())]
    bulk = types.Y.sum(0) + 1e-3 / G
    bulk = bulk / bulk.sum()
    share, readings, empty_depth = bulk, None, 0.0
    if empties is not None:
        empty_depth = float(empties[0, 2].max())
        readings = [_soup_profile(counts, squares, bulk) for counts, squares, _ in empties]
        share = sum(share for share, _ in readings) / len(readings)

    def explain(types: _Types, genes: int, first: dict | None) -> tuple[dict, list[dict]]:
        """Foreign RNA in these types, and which droplets hold a second lineage: all explanations that have to be believed; ``first``: one to start from."""
        depth_ = float((types.n[main] * types.depth[main]).sum() / types.n[main].sum())
        top, made_out = _makers(types, main)[0] * (len(main) > 1), share * depth_ * (empties is not None)          # a droplet of nothing but soup shows what cells that are not in the sample make
        witness = lambda rate: _kind(rate, top, made_out)
        outside = _makers(types, main)[1] <= math.exp(-WITNESS) * share * (empties is not None)  # only the soup clearly holds the gene: it is from cells that were not given
        search = _Search(types, main, torch.stack([witness(types.rate[c]) for c in main]), bulk, depth_, readings, share, outside, genes)
        by_type = lambda values, other: torch.full((M,), other, dtype=F64, device=dev).index_put((torch.as_tensor(main, device=dev),), torch.as_tensor(values, dtype=F64, device=dev))
        if first is None:
            first = search.start(empty_depth)
            found = [first | dict(chance=1.0, curves=np.log(np.eye(len(FOREIGN))[first["foreign"]] + 1e-300))]
        else:
            found = search.claims(search.refine(first))
        fits = []
        for fit in map(search.finish, found):
            shares, usual, evidence = _swapped_shares(fit["curves"], fit["load"] / types.depth[main].cpu().numpy(), 0.0 if fit["load"] > 0 else PROOF)
            fit |= dict(swapped=usual, swap=evidence, exchange=by_type(shares, usual)[:, None] * search.profile,          # [types, genes]: molecules swapped in per molecule of a droplet
                        levels=search.levels, vague=search.vague, witness=witness, pace=by_type(fit["pace"], 1.0), spread=by_type(fit["state"].spread, float(fit["state"].spread.median())))
            silent, own = _judge_all(types, fit)
            rest = (1 - silent) * own                                          # what every type shows besides foreign RNA
            second, molecules, amount = _second_lineages(blocks, types, main, depth, fit["level"], fit["exchange"], silent, rest)
            fits.append(fit | dict(silent=silent, second=second, molecules=molecules, amount=amount, profile=rest[main] / types.depth[main][:, None]))
        return first, fits

    average = lambda name: sum(fit["chance"] * fit[name] for fit in fits) / sum(fit["chance"] for fit in fits)
    first, fits = explain(types, ROUGH_GENES, None)
    first, fits = explain(_Types(blocks, lineage, (weight * (1 - average("second"))).clamp(min=1e-6), depth, M, theta), SEARCH_GENES, first)          # droplets that hold two lineages are set aside

    # what the droplet's own state makes (states are finer than the types that agreed on the soup)
    S = int(state.max()) + 1
    parent = torch.zeros(S, dtype=torch.long, device=dev).index_put_((state,), lineage)                      # every state lies in one type
    states = _Types(blocks, state, (weight * (1 - average("second"))).clamp(min=1e-6), depth, S, theta)
    for fit in fits:
        fit["silent"], fit["own"] = _judge_all(states, fit, parent, fit["silent"])
        fit["exchange"] = fit["exchange"][parent]
    needed = ("chance", "load", "swapped", "level", "exchange", "silent", "own", "second", "molecules", "amount", "profile")
    return dict(fits=[{name: fit[name] for name in needed} for fit in fits], odd=states.odd, rel=states.rel, state=state, theta=theta, depth=depth, chance=sum(fit["chance"] for fit in fits if fit["load"] > 0), level=average("level"), load=average("load"), swap_share=average("swapped"),
                soup=sum(fit["chance"] * fit["load"] * fit["amount"] for fit in fits), evidence=[*fits[0]["gain"], fits[0]["swap"]], stray=fits[0]["stray"], foreign=[float(FOREIGN[f]) for f in fits[0]["foreign"]], empty_depth=empty_depth, n_types=M)


def _kind(rate: Tensor, top: Tensor, outside: Tensor) -> Tensor:
    """What can prove a type silent, gene by gene: 1 another type clearly makes the gene, 2 only the soup clearly holds more of it, 0 nothing."""
    clearly = lambda t: (rate <= math.exp(-WITNESS) * t) & (t > 0)
    return torch.where(clearly(top), 1, torch.where(clearly(outside), 2, 0))


def _judge_all(types: _Types, fit: dict, parent: Tensor | None = None, of_parent: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """For every type and gene: chance that the type does not make it and shows foreign RNA only, and the rate of its own RNA if it does.  States follow their type: ``parent`` [states], and what was found for the types."""
    levels, witness, of = fit["levels"], fit["witness"], slice(None) if parent is None else parent
    pace, spread, flat, (with_own, together, with_swapped) = fit["pace"][of], fit["spread"][of], types.flattened(), types.mixing(fit["load"])
    silent, own = torch.ones((types.M, types.G), dtype=F64, device=types.device), torch.zeros((types.M, types.G), dtype=F64, device=types.device)
    foreign = types.depth[:, None] * fit["exchange"][of]
    for part in torch.split(torch.argsort(-types.n)[:int((types.n > 0).sum())], 4):
        shows = (types.Y[part] > 0) | (types.n[part][:, None] * (fit["level"] + foreign[part]) >= 0.1)
        g = torch.nonzero(shows.any(0))[:, 0]                                  # the other genes say nothing
        rates = levels.rates(types.Y[part][:, g], types.n[part], fit["reference"][g])
        exponent, error = types.measured(part.tolist())
        growth = _Growth(exponent[:, g], error[:, g], flat[part][:, g], with_own[part], together[part], with_swapped[part])
        t = levels.tables(rates, fit["stray"], growth, foreign[part][:, g] / fit["reference"][g], fit["vague"][g])
        kind = torch.stack([witness(types.rate[c])[g] for c in part.tolist()])
        none, other = levels.judge(rates[0], t, kind, fit["post"][g], fit["nobody"][g], together[part] * pace[part], spread[part], fit["deviation"][g], fit["doubt"][g], None if parent is None else of_parent[parent[part]][:, g].float())
        silent[part[:, None], g] = none
        own[part[:, None], g] = torch.where(none > 0.999, torch.zeros_like(none), types.rate[part][:, g] * (1 - other) / (1 - none).clamp(min=1e-6))
    return silent, own


def _own_share(F: dict, row: Tensor, gene: Tensor, x: Tensor, with_second: bool) -> Tensor:
    """Expected share of a count that belongs to the cell (or cells) of its droplet, if there is soup."""
    c, th = F["state"][row], F["theta"][gene]
    foreign = (F["amount"][row] * F["level"][gene] + F["depth"][row] * F["exchange"][c, gene]).clamp(min=1e-12)
    silent, own, odd = F["silent"][c, gene], F["own"][c, gene] * F["rel"][row], F["odd"][c, gene]
    more = (F["molecules"][row] * F["profile"][:, gene].T).sum(1) if with_second else torch.zeros_like(x)
    const = torch.lgamma(x + th) - torch.lgamma(th) - torch.lgamma(x + 1)
    seen = lambda m: torch.exp(const + x * torch.log(m / (th + m)) - th * torch.log1p(m / th))
    start = (ODD_FOLD * (foreign + (1 - silent) * own)).clamp(min=1.5)
    stray = odd * torch.where(x > start, start / x ** 2, torch.zeros_like(x))
    not_made = (1 - odd) * silent * seen(foreign + more)
    made = (1 - odd) * (1 - silent) * seen(foreign + own + more)
    cells = own * (th + x) / (th + foreign + own + more) + more                # the cell's own rate, given what it shows
    kept = not_made * more / (foreign + more) + made * cells / (cells + foreign) + stray * (1 - foreign / x).clamp(min=0)
    return kept / (not_made + made + stray + 1e-300)


def _clean(F: dict, row: Tensor, gene: Tensor, x: Tensor) -> Tensor:
    """Share of every count that stays, on average over the explanations that have to be believed."""
    total, all_ = torch.zeros_like(x), sum(fit["chance"] for fit in F["fits"])
    for fit in F["fits"]:
        keep = torch.ones_like(x)
        if fit["load"] > 0 or fit["swapped"] > 0:
            keep, w = _own_share(F | fit, row, gene, x, False), fit["second"][row]
            two = torch.nonzero(w > 1e-3)[:, 0]
            keep[two] = (1 - w[two]) * keep[two] + w[two] * _own_share(F | fit, row[two], gene[two], x[two], True)
        total += fit["chance"] / all_ * keep
    return total


# --------------------------------------------------------------------------- cell types: micro-states merged where their profiles agree
def _merge_from_counts_matrix(Y_mg_f64: torch.Tensor, state_idx: torch.Tensor, M: int) -> tuple[torch.Tensor, int]:
    """Cached O(M^2 * G) merge via exact unequal-depth harmonic JSD null + 0.025 nats floor."""
    device = state_idx.device
    g_tot = Y_mg_f64.sum(dim=0)
    act_g = torch.nonzero(g_tot >= 5.0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return torch.zeros_like(state_idx), 1
    Y_sub = Y_mg_f64[:, act_g].cpu().numpy().astype(np.float64)
    totals = Y_sub.sum(axis=1)
    active = [m for m in range(M) if totals[m] > 1.0]
    if len(active) <= 1:
        return torch.zeros_like(state_idx), 1

    groups = [[m] for m in active]
    g_counts = [Y_sub[m].copy() for m in active]
    n_g = len(groups)

    def excess_jsd(c1: np.ndarray, c2: np.ndarray) -> float:
        L1 = float(c1.sum())
        L2 = float(c2.sum())
        p1 = (c1 + 1e-6) / (L1 + 1e-6 * len(c1))
        p2 = (c2 + 1e-6) / (L2 + 1e-6 * len(c2))
        mid = 0.5 * (p1 + p2)
        d = float(0.5 * (np.sum(p1 * np.log(p1 / mid)) + np.sum(p2 * np.log(p2 / mid))))
        df = max(float(np.sum((c1 + c2) >= 5.0)) - 1.0, 1.0)
        # Exact finite-sample null for equal-weight JSD at unequal cluster depths L1, L2:
        #   E[JSD] = (df / 8) * (1/L1 + 1/L2),  SD[JSD] = (sqrt(2*df) / 8) * (1/L1 + 1/L2)
        harm = (1.0 / max(L1, 1.0) + 1.0 / max(L2, 1.0)) / 8.0
        jsd_null = (df + 3.0 * math.sqrt(2.0 * df)) * harm
        return d if d < (jsd_null + 0.025) else float("inf")

    # Certified single-GEMM Hellinger lower bound JSD(p, q) >= log(2) * (1 - <sqrt(p), sqrt(q)>)
    # with exact binary64 forward-error envelope: evaluates exact JSD lazily ONLY for candidate pairs
    # that could win the minimum or touch a merge threshold (exact identical merges & tie-breaking).
    g_len = Y_sub.shape[1]
    C = np.stack(g_counts, axis=0)
    L_arr = C.sum(axis=1)
    P_arr = (C + 1e-6) / (L_arr[:, None] + 1e-6 * g_len)
    R_arr = np.sqrt(P_arr)
    f64 = np.finfo(np.float64)
    cost = (g_len + f64.nmant + 1) * f64.eps
    delta_env = 2.0 * (1.0 + math.log(2.0) + 1.0 / math.e) * cost / (1.0 - cost)
    max_df = max(float(g_len) - 1.0, 1.0)
    max_coeff = (max_df + 3.0 * math.sqrt(2.0 * max_df)) / 8.0

    lb_mat = math.log(2.0) * np.maximum(0.0, 1.0 - (R_arr @ R_arr.T)) - delta_env
    np.fill_diagonal(lb_mat, np.inf)
    ex_mat = lb_mat.copy()
    exact_flag = np.zeros((n_g, n_g), dtype=bool)
    np.fill_diagonal(exact_flag, True)
    inv_L = 1.0 / np.maximum(L_arr, 1.0)
    max_cut = max_coeff * (inv_L[:, None] + inv_L[None, :]) + 0.025
    impossible = lb_mat >= max_cut
    ex_mat[impossible] = np.inf
    exact_flag[impossible] = True

    alive = np.ones(n_g, dtype=bool)
    n_alive = n_g
    while n_alive > 1:
        while True:
            flat_idx = int(np.argmin(ex_mat))
            i, j = divmod(flat_idx, n_g)
            best_ex = float(ex_mat[i, j])
            if (not math.isfinite(best_ex)) or not (alive[i] and alive[j]) or i == j:
                best_ex = float("inf")
                break
            if exact_flag[i, j]:
                break
            v = excess_jsd(C[i], C[j])
            ex_mat[i, j] = ex_mat[j, i] = v
            exact_flag[i, j] = exact_flag[j, i] = True
        if not math.isfinite(best_ex):
            break
        if i > j:
            i, j = j, i
        groups[i] = groups[i] + groups[j]
        C[i] = C[i] + C[j]
        L_arr[i] = float(C[i].sum())
        P_arr[i] = (C[i] + 1e-6) / (L_arr[i] + 1e-6 * g_len)
        R_arr[i] = np.sqrt(P_arr[i])
        inv_L[i] = 1.0 / max(L_arr[i], 1.0)
        alive[j] = False
        n_alive -= 1
        ex_mat[j, :] = ex_mat[:, j] = np.inf
        exact_flag[j, :] = exact_flag[:, j] = True
        lb_row = math.log(2.0) * np.maximum(0.0, 1.0 - (R_arr @ R_arr[i])) - delta_env
        cut_row = max_coeff * (inv_L[i] + inv_L) + 0.025
        imp_row = (~alive) | (lb_row >= cut_row)
        imp_row[i] = True
        lb_row[imp_row] = np.inf
        ex_mat[i, :] = ex_mat[:, i] = lb_row
        exact_flag[i, :] = exact_flag[:, i] = imp_row

    map_arr = np.zeros(M, dtype=np.int64)
    new_id = 0
    for idx_g in range(n_g):
        if alive[idx_g]:
            for m in groups[idx_g]:
                map_arr[m] = new_id
            new_id += 1
    map_t = torch.as_tensor(map_arr, dtype=torch.long, device=device)
    return map_t[state_idx], new_id


def _shard_sum(row: Tensor, values: Tensor, scale: Tensor, destination: Tensor,
               columns: Tensor | None = None, states: Tensor | None = None,
               weights: Tensor | None = None):
    """Accumulate one complete CPU shard in the exact units of ``_added``.

    Only one intermediate, the de-amplified count, has shard length. All
    terms in the shard see the *same* unit, even across split rows. Reduce
    the quantized integers first and convert back to double only once.
    """
    if not len(values):
        return
    terms = values.to(dtype=F64, copy=True)
    for i in range(0, len(row), CHUNK):
        q = slice(i, i + CHUNK)
        terms[q].div_(scale.index_select(0, row[q]))
        if weights is not None:
            terms[q].mul_(weights.index_select(0, row[q]))
    unit = _unit(torch.stack(torch.aminmax(terms)), len(terms))
    sums = torch.zeros_like(destination, dtype=torch.long).flatten()
    for i in range(0, len(row), CHUNK):
        q = slice(i, i + CHUNK)
        index = row[q].long() if states is None else (
            states.index_select(0, row[q]) * destination.shape[1] + columns[q].long()
        )
        sums.scatter_add_(0, index, terms[q].div_(unit).round_().long())
    destination.add_(sums.view_as(destination).double() * unit)


def merge_states_by_chi2_jsd(
    mat_or_row,
    col_or_phi,
    val_or_state,
    state_or_sw,
    sw_or_M,
    M_or_G: int,
    G: int | None = None,
):
    """Merge micro-states via cached O(M^2*G) exact unequal-depth harmonic JSD null + 0.025 nats floor.

    Supports both RowBlockMatrix (streamed, float64) and legacy COO tensor arguments.
    """
    if isinstance(mat_or_row, RowBlockMatrix):
        mat: RowBlockMatrix = mat_or_row
        phi_cell: torch.Tensor = col_or_phi
        state_idx: torch.Tensor = val_or_state
        singlet_w: torch.Tensor = state_or_sw
        M = int(sw_or_M)
        G_use = int(M_or_G)
        Y_mg = torch.zeros((M, G_use), dtype=torch.float64, device=mat.device)
        for r0, r1, rl, cl, vl in mat.iter_blocks():
            if rl.numel() == 0:
                continue
            if mat.device.type == "cpu":
                _shard_sum(rl, vl, phi_cell[r0:r1].double(), Y_mg, cl,
                           state_idx[r0:r1], singlet_w[r0:r1].double())
                continue
            r_g = rl.long() + r0
            ve = (vl.double() / phi_cell[r_g].double()) * singlet_w[r_g].double()
            Y_mg += _added((M * G_use,), state_idx[r_g] * G_use + cl.long(), ve).view(M, G_use)
        return _merge_from_counts_matrix(Y_mg, state_idx, M)

    row, col, val_eff, state_idx, singlet_w = mat_or_row, col_or_phi, val_or_state, state_or_sw, sw_or_M
    M = int(M_or_G)
    assert G is not None
    device = val_eff.device
    nnz = row.numel()
    chunk = 16_000_000
    Y_mg = torch.zeros((M, G), dtype=torch.float64, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        Y_mg += _added((M * G,), state_idx[r_s] * G + c_s, val_eff[s0:e0].double() * singlet_w[r_s].double()).view(M, G)
    return _merge_from_counts_matrix(Y_mg, state_idx, M)


# Backward-compatible alias
merge_states_by_bic_jsd = merge_states_by_chi2_jsd


# --------------------------------------------------------------------------- all samples
class _CleanCSR:
    """Emit the retained nonzeros directly, in shard and row order.

    An in-memory sparse input gives an upper bound on the number of
    survivors. Use it once, rather than storing one CSR matrix per shard
    plus their concatenation. Drop unused trailing capacity at the end.
    """
    def __init__(self, mat, genes, active):
        self.shape = (mat.n_obs, genes)
        self.ptr = np.zeros(mat.n_obs + 1, dtype=np.int64)
        self.data = np.empty(mat.total_nnz, dtype=np.float32)
        dtype = np.int64 if max(*self.shape, mat.total_nnz) > np.iinfo(np.int32).max else np.int32
        self.col = np.empty(mat.total_nnz, dtype=dtype)
        self.active = active.astype(dtype, copy=False)

    def write(self, start, end, row, gene, counts):
        keep = counts > 0
        if keep.all():
            size = len(counts)
            keep = slice(None)
        else:
            size = int(keep.sum())
        first = int(self.ptr[start])
        part = slice(first, first + size)
        self.data[part] = counts[keep]
        self.col[part] = self.active[gene[keep]]
        ends = np.arange(1, end - start + 1, dtype=row.dtype)
        self.ptr[start + 1:end + 1] = first + np.searchsorted(row[keep], ends)

    def finish(self):
        size = int(self.ptr[-1])
        self.data.resize(size)
        self.col.resize(size)
        return sp.csr_matrix((self.data, self.col, self.ptr), shape=self.shape)


def remove_ambient_rna(
    mat: RowBlockMatrix,
    phi_cell: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_starts: np.ndarray,
    theta_g: Tensor,
    M: int,
    G_full: int,
    active_idx_np: np.ndarray,
    empties: np.ndarray | None = None,
    materialize_clean: bool = True,
) -> dict:
    """Expected native counts of every droplet, sample by sample (each capture channel has its own soup).

    ``empties``: [samples, 2, 3, genes] summaries of the empty droplets (``summarise_empties``), or None.
    """
    device, N, S, G = mat.device, mat.n_obs, len(sample_starts) - 1, mat.n_vars
    lineage, n_lineages = merge_states_by_chi2_jsd(mat, phi_cell, state_idx, torch.ones_like(singlet_w), M, G)
    theta = theta_g.double().clamp(0.1, 1e3)
    removed_share, soup_molecules, endo_molecules = (torch.zeros(N, dtype=torch.float32, device=device) for _ in range(3))
    profile = torch.full((S, G), 1.0 / max(G, 1), dtype=torch.float32, device=device)          # where there is no soup, no gene is preferred
    chance = np.zeros(S)
    parts: list[sp.csr_matrix] = []
    output = (_CleanCSR(mat, G_full, active_idx_np)
              if materialize_clean and device.type == "cpu" and mat.total_nnz >= 0 else None)
    for s in range(S):
        a, b = int(sample_starts[s]), int(sample_starts[s + 1])
        if b == a:
            continue
        phi = phi_cell[a:b].double()

        def blocks() -> Iterator[tuple[Tensor, Tensor, Tensor]]:
            for r0, _, row, gene, x in mat.iter_row_range(a, b):
                for i in range(0, row.numel(), CHUNK):
                    r = row[i:i + CHUNK].long() + (r0 - a)
                    yield r, gene[i:i + CHUNK].long(), x[i:i + CHUNK].double() / phi[r]

        depth, left, fit = torch.zeros(b - a, dtype=F64, device=device), torch.zeros(b - a, dtype=F64, device=device), None
        for row, _, x in blocks():
            depth += _added((b - a,), row, x)
        if bool((depth > 0).any()):
            _, state = torch.unique(state_idx[a:b], return_inverse=True)
            _, line = torch.unique(lineage[a:b], return_inverse=True)
            given = None if empties is None else torch.as_tensor(np.array(empties[s]), dtype=F64, device=device)
            fit = _fit_sample(blocks, line, state, singlet_w[a:b].double().clamp(min=1e-4), depth.clamp(min=1.0), theta, given)
            chance[s] = fit["chance"]
            if float(fit["level"].sum()) > 0:
                profile[s] = (fit["level"] / fit["level"].sum()).float()
            soup_molecules[a:b] = fit["soup"].float()
            endo_molecules[a:b] = (depth - soup_molecules[a:b]).clamp(min=0).float()
        for r0, r1, row, gene, x in mat.iter_row_range(a, b):
            kept = x.clone()
            for i in range(0, row.numel() * (fit is not None), CHUNK):
                q = slice(i, i + CHUNK)
                rows = row[q].long() + (r0 - a)
                kept[q] = (x[q].double() * _clean(fit, rows, gene[q].long(), x[q].double() / phi[rows])).float()
            if device.type == "cpu":
                local = slice(r0 - a, r1 - a)
                _shard_sum(row, kept, phi[local], left[local])
            else:
                rows = row.long() + (r0 - a)
                left += _added((b - a,), rows, kept.double() / phi[rows])
            if output is not None:
                output.write(r0, r1, row.numpy(), gene.numpy(), kept.numpy())
            elif materialize_clean:
                keep = kept > 0
                r_np, g_np = row[keep].cpu().numpy(), active_idx_np[gene[keep].cpu().numpy()].astype(np.int32)
                indptr = np.r_[0, np.cumsum(np.bincount(r_np, minlength=r1 - r0))]
                parts.append(sp.csr_matrix((kept[keep].cpu().numpy(), g_np, indptr), shape=(r1 - r0, G_full)))
        removed_share[a:b] = (1 - left / depth.clamp(min=1e-300)).clamp(0, 1).float() * (depth > 0)
    clean = None
    if output is not None:
        clean = output.finish()
    elif materialize_clean:
        clean = sp.vstack(parts, format="csr") if parts else sp.csr_matrix((N, G_full), dtype=np.float32)
    return {
        "X_clean": clean,
        "ambient_fraction": removed_share,
        "a": soup_molecules,
        "s": endo_molecules,
        "p_amb": profile,
        "soup_chance": chance,
        "M_lin": n_lineages,
    }


def empties_from_profile(profile: np.ndarray | Tensor, samples: int) -> np.ndarray:
    """A given soup profile [genes] or [samples, genes] in the form of ``summarise_empties``: a profile carries no counts and is taken at the precision of 100,000 molecules; the depth of the empty droplets is not known (0)."""
    p = np.atleast_2d(profile.detach().cpu().numpy() if isinstance(profile, Tensor) else np.asarray(profile)).astype(np.float64)
    p = np.broadcast_to(p / np.maximum(p.sum(1, keepdims=True), 1e-300) * 1e5, (samples, p.shape[1]))
    return np.stack([np.stack([p, p, np.zeros_like(p)], 1)] * 2, 1)


def decontaminate_ambient_spike_slab_streamed(
    mat: RowBlockMatrix,
    phi_cell: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_starts: np.ndarray,
    L_eff: Tensor,
    theta_g: Tensor,
    M: int,
    S: int,
    G_act: int,
    G_full: int,
    active_idx_np: np.ndarray,
    empty_profile: np.ndarray | Tensor | None = None,
    materialize_clean: bool = True,
    empties: np.ndarray | None = None,
) -> dict:
    """Backward-compatible entry point delegating to ``remove_ambient_rna``."""
    del L_eff, G_act
    if empties is None and empty_profile is not None:
        empties = empties_from_profile(empty_profile, S)
    return remove_ambient_rna(
        mat, phi_cell, state_idx, singlet_w, sample_starts, theta_g, M, G_full, active_idx_np,
        empties=empties, materialize_clean=materialize_clean,
    )


def decontaminate_ambient_spike_slab(
    row: Tensor,
    col: Tensor,
    val_eff: Tensor,
    state_idx: Tensor,
    singlet_w: Tensor,
    sample_idx: Tensor,
    L_eff: Tensor,
    theta_g: Tensor,
    M: int,
    B: int,
    G: int,
    empty_profile: np.ndarray | Tensor | None = None,
    materialize_clean: bool = True,
) -> dict:
    """Backward-compatible COO entry point delegating to ``remove_ambient_rna``."""
    device = val_eff.device
    N = int(state_idx.shape[0])
    X_csr = sp.csr_matrix(
        (val_eff.detach().cpu().numpy().astype(np.float32), (row.detach().cpu().numpy(), col.detach().cpu().numpy())),
        shape=(N, G),
    )
    s_np = sample_idx.detach().cpu().numpy().astype(np.int64)
    order = np.argsort(s_np, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(N)
    counts = np.bincount(s_np, minlength=B)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    mat = RowBlockMatrix(X_csr, device=device, row_order=order)
    ord_t = torch.as_tensor(order, dtype=torch.long, device=device)
    inv_t = torch.as_tensor(inv_order, dtype=torch.long, device=device)
    res = decontaminate_ambient_spike_slab_streamed(
        mat,
        torch.ones(N, dtype=torch.float32, device=device),
        state_idx[ord_t],
        singlet_w[ord_t],
        starts,
        L_eff[ord_t],
        theta_g,
        M,
        B,
        G,
        G,
        np.arange(G, dtype=np.int64),
        empty_profile=empty_profile,
        materialize_clean=materialize_clean,
    )
    res["ambient_fraction"] = res["ambient_fraction"][inv_t]
    res["a"] = res["a"][inv_t]
    res["s"] = res["s"][inv_t]
    if res["X_clean"] is not None:
        res["X_clean"] = res["X_clean"][inv_order].tocsr()
        r_np = np.array(row.detach().cpu().numpy(), dtype=np.int64, copy=True)
        c_np = np.array(col.detach().cpu().numpy(), dtype=np.int64, copy=True)
        res["x_cell_nz"] = torch.as_tensor(
            np.asarray(res["X_clean"][r_np, c_np]).ravel(), dtype=torch.float32, device=device
        )
    return res
