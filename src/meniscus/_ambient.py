"""Ambient RNA of one physical sample (capture channel).

A droplet of depth L that holds a cell of type c shows of gene g, on average,

    soup       s_g * (1 + kappa * (L / L_c - 1))      dissolved RNA: the same in every droplet, whatever cell it holds, but for how
                                   much the droplet captures; kappa is the share of the spread of L within a type that is capture
    swapped    r * L * b_g         molecules exchanged between droplets while the library is made and read: the same share of
                                   every droplet, with the profile b of all cells together
    own        o_cg * L / L_c      what the type makes, in proportion to depth; zero for genes it does not make
    second     m_i * P_kg          another cell, or a second state, in the same droplet: many genes of one other type at once

Soup and swapped molecules are foreign and are removed; everything else stays.  Three facts tell soup from own RNA:
no type can lie below the soup; types that do not make a gene all meet exactly at the soup; soup grows less with depth than
own RNA does: only as far as deeper droplets are those that capture more of everything.  How much soup there is, the cells
say themselves; empty droplets, if there are any, tell what is in it that no cell of the sample makes.

The droplets' counts are summed by cell type and depth (``_Types``).  An explanation of a sample (``_Search``) holds the
soup's level of every gene, every type's share of swapped molecules, and how much own RNA types show and how it grows with
depth.  Levels lie on a grid and are averaged over; everything else is fitted to them by expectation maximisation
(``_Levels.fit``).  The best explanation is searched from several first guesses and compared with the best one without
soup; how much better it is decides how much is removed.  Then every type, every state of it, and every count is judged.
"""
from __future__ import annotations

import math
import warnings
from functools import cache
from typing import Callable, Iterator, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaincinv, ndtri
import torch
from torch import Tensor

from ._matrix import RowBlockMatrix

F64 = torch.float64
Blocks = Callable[[], Iterator[tuple[Tensor, Tensor, Tensor]]]

# Resolution of the numerical grids: results do not depend on them once they are fine enough.
STEP, WIDE = 0.1, 2             # step of every grid of log rates; leaks, which stray far from type to type, are looked at in steps so many times as wide
CHUNK, GENES = 2_000_000, 4000  # counts, and genes, handled at once
DEPTH_BINS = 8                  # depth bins per type (equal weight)
CHI2_MEDIAN = 2 * float(gammaincinv(DEPTH_BINS / 2 - 1, 0.5))        # of chi squared with DEPTH_BINS - 2 degrees of freedom
FEW = 10                        # states that no more genes than this tell apart, or the amount of soup, are not asked one by one how genes grow with depth
MAIN_TYPES, ENOUGH = 12, 10     # types whose RNA lies in at least 10 droplets decide about the soup, and if there are more than 12 those are joined of which least is lost; all types are cleaned
TOGETHER = 6                    # types whose share of foreign RNA is improved at once
ABREAST = 4                     # explanations that a graphics card fits at once
ROUGH_GENES, SEARCH_GENES = 1000, 2000      # genes that decide which explanation is the best, at first and later; it is then fitted to all genes

# Statistical constants.
SMOOTH = 0.6                    # own expression has no features sharper than this (log units), relative to that of the other cells; a sharper pile is foreign RNA
WITNESS = 1.0                   # a gene can prove a type silent if another type shows it more than e^WITNESS times higher
PROOF = 3.0                     # log likelihood that a claim needs (one in twenty); as much as the empty droplets say for soup
ODD_FOLD = 10.0                 # a droplet is odd for a gene from this many times the type's typical rate on
EXACT = 0.03                    # relative accuracy that is claimed for any mean of counts
SWAP_CENTRE, SWAP_SPREAD = 0.006, 0.4       # share of a droplet's molecules that were swapped in, where it can be measured: 0.3 to 1.3 % (log-normal)
SWAP_DIFFER = 0.3               # by how much it differs from type to type (log units)
SWAP_KNOWN = 0.2                # swapped molecules have the profile of all cells, gene by gene up to this much
KAPPA = np.arange(11) / 10      # grid of the share of the depth variance inside a type that is capture efficiency, which multiplies soup and own RNA alike
SOUP_SPREAD = 0.2               # besides that the amount of soup differs from droplet to droplet, and from type to type, by this much (relative), as the depth of empty droplets does
REACH = 3.5                     # levels that their law makes e^REACH times rarer than the commonest are not looked at
LIFT = 0.2                      # all leaks of one sort in a type may be so much more or less than its depth says (log units)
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


def _read(table: Tensor, position: Tensor) -> Tensor:
    """Values of table [..., K] at real positions along its last axis (linear in between)."""
    p = position.clamp(0, table.shape[-1] - 1.0001)
    k = p.long()
    v = (p - k).to(table.dtype)
    return torch.gather(table, -1, k) * (1 - v) + torch.gather(table, -1, k + 1) * v


def _read_prep(position: Tensor, size: int, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Precompute linear interpolation indices and weights for fixed grid positions."""
    p = position.clamp(0, size - 1.0001)
    k = p.long()
    v = (p - k).to(dtype)
    return k, k + 1, 1 - v, v


def _read_prepared(table: Tensor, left: Tensor, right: Tensor, w0: Tensor, w1: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """In-place linear interpolation into reusable scratch buffers."""
    torch.gather(table, -1, left, out=lo).mul_(w0)
    torch.gather(table, -1, right, out=hi).mul_(w1)
    return lo.add_(hi)


def _pieces(first: float, count: int, width: float, device: torch.device) -> Tensor:
    """Pieces [B, count] that a density on a log grid without sharp features is made of: normals of this width."""
    x = first + STEP * np.arange(count)
    centre = np.arange(x[0], x[-1] + SMOOTH, 1.5 * SMOOTH)                     # so close that their sum can be flat to 0.1 %
    k = np.exp(-0.5 * ((x[None] - centre[:, None]) / width) ** 2)
    return torch.as_tensor(k / k.sum(1, keepdims=True), dtype=torch.float32, device=device)


def _log_likelihood(y: Tensor, step: Tensor, mean: Tensor, size: float | Tensor) -> Tensor:
    """Log P(y | mean) for a sum of counts whose mean is only claimed up to a relative error of 1 / sqrt(size), relative to the highest value it could have if the mean were claimed as far as EXACT.  Exact enough in single precision.  ``step``: log(mean / y), read where y > 0 only."""
    size = torch.as_tensor(size, dtype=y.dtype, device=y.device)
    less, z = torch.minimum(y, size), torch.where(y > size, -step, step)       # the law is written with the smaller of y and size: the share of the larger rounds to one if y is a hundred million
    below = torch.where(y > 0, less * z - (size + y) * torch.log1p(less / (size + y) * torch.expm1(z)), -size * torch.log1p(mean / size))
    return below + 0.5 * torch.log((1 + y * EXACT ** 2) / (1 + y / size))          # the peak of such a law is 1 / sqrt(2 pi y (1 + y / size)) high


def _likelihood(y: Tensor, step: Tensor, mean: Tensor, size: float | Tensor) -> Tensor:
    """The same, not its logarithm."""
    return torch.exp(_log_likelihood(y, step, mean, size)).nan_to_num(0.0)


def _claim(gain: float, told: Tensor) -> float:
    """How far a claim counts, given its log evidence against the alternative: by how much the data raise even odds.  Without evidence nothing is claimed.

    Neither of two explanations is true to the letter, so genes say different things (``told``: how much each of them), and the evidence, their sum,
    has an error.  It counts as far as it holds in all but one of twenty draws of the genes (Vuong 1989).
    """
    doubt = ndtri(1 - math.exp(-PROOF)) * math.sqrt(len(told)) * float(told.double().std(correction=0))
    return max(math.tanh((gain - doubt) / 2), 0.0)


def _molecules(counts: Iterator[tuple[Tensor, Tensor, Tensor]], type_of: Tensor, M: int, G: int) -> float:
    """Log evidence that the values of droplets are counts of molecules, and not numbers that differ less from droplet to droplet, as zeros and ones, logarithms or means over neighbours do.

    Molecules fall into droplets one by one: of all pairs of molecules of a gene in a type of n droplets at least one in n is in the same droplet.
    Every gene in every type shows, at even odds, so many pairs or more, or any smaller part of them.
    """
    n = torch.bincount(type_of, minlength=M).double().clamp(min=1)[:, None]
    total, pairs = (torch.zeros(M * G, dtype=F64, device=type_of.device) for _ in range(2))
    for row, gene, x in counts:
        i = type_of[row] * G + gene
        total += _added((M * G,), i, x)
        pairs += _added((M * G,), i, x * (x - 1) / 2)
    total, pairs = total.view(M, G), pairs.view(M, G).clamp(min=0)
    usual = (total * (total - 1) / (2 * n)).clamp(min=1e-12)
    more = (pairs / usual).clamp(min=1)
    fewer = torch.lgamma(pairs + 1) + torch.log(torch.special.gammainc(pairs + 1, usual).clamp(min=1e-300)) - (pairs + 1) * torch.log(usual) + more * usual - pairs * torch.log(more)          # any part of them, against all of them or more (Poisson)
    return -float((torch.logaddexp(torch.zeros_like(fewer), fewer) - math.log(2)).sum())


def _bell(x: Tensor, width: float) -> Tensor:
    k = torch.exp(-0.5 * (x / width) ** 2)
    return k / k.sum()


def _blur(size: int, law: Tensor, replicate: bool = False) -> Tensor:
    """Matrix [size, size] that blurs a grid: x @ it is x averaged under a ``law`` over steps, centred on every point; beyond the grid there is nothing, or (``replicate``) the same as at its end."""
    half = len(law) // 2
    to = torch.arange(size, device=law.device) + torch.arange(-half, half + 1, device=law.device)[:, None]
    inside = (to >= 0) & (to < size)
    return torch.zeros((size, size), dtype=law.dtype, device=law.device).scatter_add_(0, to.clamp(0, size - 1), law[:, None] * (inside | replicate))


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

    ``n`` droplets and mean ``depth`` per type, ``many`` of them that hold its RNA, ``rel`` depth of every droplet relative to its type, ``Y`` typical counts
    [types, genes] (``by_bin`` split over depth bins of every state), ``odd`` share of droplets that show the gene on no particular scale, far above the others.
    How genes grow with depth is asked inside the states (``part``) that make up a type: across them, a gene that shallow states make would seem to fall with depth, as soup does.
    """

    def __init__(self, blocks: Blocks, type_of: Tensor, part: Tensor, weight: Tensor, depth: Tensor, n_types: int, theta: Tensor):
        dev, M, P, G = depth.device, n_types, int(part.max()) + 1, len(theta)
        self.device, self.M, self.G, self.type_of, self.theta = dev, M, G, type_of, theta
        self.n = _added((M,), type_of, weight)
        self.depth = _added((M,), type_of, weight * depth) / self.n.clamp(min=1e-12)
        self.rel = depth / self.depth[type_of].clamp(min=1e-12)
        self.many = self.n ** 2 / _added((M,), type_of, weight * self.rel ** 2).clamp(min=1e-12)          # droplets in which the RNA of the type effectively lies: fewer than it has if a few deep ones hold most of it
        size = _added((P,), part, weight).clamp(min=1e-12)
        self.type_of_part = torch.zeros(P, dtype=torch.long, device=dev).index_put_((part,), type_of)
        self.usual = (_added((P,), part, weight * depth) / size)[part].clamp(min=1e-12)          # depth of the droplet's state
        log_rel = torch.log((depth / self.usual).clamp(min=1e-6))
        centre = _added((P,), part, weight * log_rel) / size
        self.log_depth_var = _added((M,), type_of, weight * (log_rel - centre[part]) ** 2) / self.n.clamp(min=1e-12)
        self.rel_var = _added((M,), type_of, weight * (depth / self.usual - 1) ** 2) / self.n.clamp(min=1e-12)

        # depth bins of equal weight; droplets of equal depth share a bin, whatever their order
        _, rank = torch.unique(depth, return_inverse=True)
        group, member = torch.unique(part * (int(rank.max()) + 1) + rank, return_inverse=True)
        share = _added((len(group),), member, weight)
        owner = group // (int(rank.max()) + 1)
        unit = _unit(share, len(share))
        ends = torch.cumsum(torch.round(share / unit).long(), 0)               # integers: exact
        first = torch.nn.functional.pad(ends, (1, 0))[torch.searchsorted(owner, owner)]
        before = (ends - first).double() * unit - share
        bin_of = ((before + share / 2) / size[owner] * DEPTH_BINS).long().clamp(0, DEPTH_BINS - 1)
        cell = part * DEPTH_BINS + bin_of[member]
        self._droplets = depth, weight, cell
        self._bins = torch.stack([_added((P * DEPTH_BINS,), cell, v).view(P, DEPTH_BINS) for v in (weight, weight * depth)])          # droplets, and their molecules
        powers = torch.as_tensor(EXPONENTS, dtype=F64, device=dev)
        grown = torch.zeros((P * DEPTH_BINS, len(powers)), dtype=F64, device=dev)
        for a in range(0, len(depth), CHUNK // 50):
            q = slice(a, a + CHUNK // 50)
            grown += _added(grown.shape, cell[q], weight[q, None] * torch.exp(log_rel[q, None] * powers))
        grown = grown.reshape(P, DEPTH_BINS, -1).clamp(min=1e-12)
        self._log_share = torch.log(grown / grown.sum(1, keepdim=True))        # of a gene's counts in a state in every bin, by exponent

        self._histogram(blocks, cell, weight)
        self.odd, far = self._odd(self.type_of_part, M)
        by_part = lambda v, bins=1: _added((P * bins * G,), torch.div(self._cell * bins, DEPTH_BINS, rounding_mode="floor") * G + self._gene, self._w * v)
        usual = (1 - by_part(far).view(P, G) / size[:, None]).clamp(min=1e-6)          # share of a state that is not odd in its type: a state of misfiled or second cells is left out as a whole, not only its deepest droplets
        self.by_bin = by_part(self._x * (1 - self._odd(torch.arange(P, device=dev), P)[1]), DEPTH_BINS).view(P, DEPTH_BINS, G) * usual[:, None]
        self.rate = _added((M, G), self.type_of_part, self.by_bin.sum(1)) / _added((M, G), self.type_of_part, size[:, None] * usual).clamp(min=1e-12)
        self.Y = self.rate * self.n[:, None]
        del self._w, self._x, self._cell, self._gene, self._bins

    def _histogram(self, blocks: Blocks, cell: Tensor, weight: Tensor) -> None:
        """Weight and mean of the counts of every size (exact up to 64, then in steps of 4 %) by bin and gene."""
        direct = _count_table(blocks, cell, self.G, weight) if self.device.type == "cpu" else None
        keys, parts = [], []

        def merged(keys: list[Tensor], parts: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
            found, to = torch.unique(torch.cat(keys), return_inverse=True)
            return [found], [_added((len(found), 2), to, torch.cat(parts))]

        for row, gene, x in blocks() if direct is None else ():
            w = weight[row]
            (k,), (v,) = merged([(cell[row] * self.G + gene) * 512 + _count_bin(x)], [torch.stack([w, w * x.double()], 1)])
            keys.append(k)
            parts.append(v)
            if sum(map(len, keys[1:])) > len(keys[0]):                         # as much is waiting as was put together before: so every count is sorted a few times only
                keys, parts = merged(keys, parts)
        (keys,), (parts,) = ([direct[0]], [direct[1]]) if direct else merged(keys, parts) if len(keys) > 1 else (keys, parts)
        self._w, self._x = parts[:, 0], parts[:, 1] / parts[:, 0].clamp(min=1e-300)
        self._cell = keys // 512 // self.G
        self._gene = keys // 512 % self.G

    def _odd(self, group: Tensor, count: int, rounds: int = 12) -> tuple[Tensor, Tensor]:
        """Droplets that show a gene far above their group (``group`` of every part): from ODD_FOLD times the typical rate (and two molecules) on, on no particular scale, h(x) = x0 / x^2.  Their share [groups, genes], and the chance that a count of the histogram is one of them."""
        size, two = count * self.G, self._x > 1.5
        part, gene = self._cell // DEPTH_BINS, self._gene
        pair = group[part] * self.G + gene
        n, depth = (_added((count,), group, v) for v in (self._bins[0].sum(1), self._bins[1].sum(1)))
        n = n[:, None].clamp(min=1e-12)
        rel = (self._bins[1] / self._bins[0].clamp(min=1e-12)).view(-1)[self._cell] / (depth[:, None] / n)[group[part], 0].clamp(min=1e-12)
        ones = _added((size,), pair[~two], (self._w * self._x)[~two])          # single molecules are never odd
        x, w, pair, th, rel = self._x[two], self._w[two], pair[two], self.theta[gene[two]], rel[two].clamp(min=1.0)          # soup does not shrink with depth
        const = torch.lgamma(x + th) - torch.lgamma(th) - torch.lgamma(x + 1)
        rate = (ones + _added((size,), pair, w * x)).reshape(count, self.G) / n
        odd = torch.full((count, self.G), 0.01, dtype=F64, device=self.device)
        for _ in range(rounds):
            m = (rate.reshape(-1)[pair] * rel).clamp(min=1e-12)
            usual = torch.exp(const + x * torch.log(m / (th + m)) - th * torch.log1p(m / th))
            start = (ODD_FOLD * m).clamp(min=1.5)
            h = torch.where(x > start, start / x ** 2, torch.zeros_like(x))
            e = odd.reshape(-1)[pair]
            p = e * h / (e * h + (1 - e) * usual + 1e-300)
            odd = ((_added((size,), pair, w * p).reshape(count, self.G) + 1e-3) / (n + 1)).clamp(max=0.5)
            rate = (ones + _added((size,), pair, w * x * (1 - p))).reshape(count, self.G) / n
        return odd, torch.zeros_like(self._x).masked_scatter_(two, p)

    def measured(self, which: list[int]) -> tuple[Tensor, Tensor]:
        """Exponents [types, genes] with which the genes' counts follow depth in these types, and the variances of their errors: mean and variance of what the counts by depth bin say, without what the bounds of the grid add to it (nothing is known of a gene whose counts leave all of the grid open).

        They say as much less as the typical gene strays more from its best exponent than counting allows (chi squared, as if a
        hundred genes had said that it does not): so nothing depends on how well the counts were turned into molecules.
        """
        e, found = torch.as_tensor(EXPONENTS, dtype=F64, device=self.device), []
        middle, open_ = e.mean(), e.var(correction=0)
        for c in which:
            part, more = torch.nonzero(self.type_of_part == c)[:, 0], (1 + self.rate[c] / self.theta)[:, None]
            counts, shares = self.by_bin[part], self._log_share[part]          # [states, bins, genes], [states, bins, exponents]
            says = torch.tensordot(counts, shares, ([0, 1], [0, 1])) / more
            mean = (counts.sum(1, keepdim=True) * torch.exp(shares[..., says.argmax(1)])).sum(0).T
            strays = ((counts.sum(0).T - mean) ** 2 / (mean * more).clamp(min=1e-9)).sum(1)[self.Y[c] >= 2 * DEPTH_BINS]
            excess = (strays.nanmedian() / CHI2_MEDIAN).nan_to_num(1.0) if len(strays) else 1.0
            p = torch.softmax(says / ((len(strays) * excess + 100) / (len(strays) + 100)), 1)
            centre = p @ e
            var = p @ e ** 2 - centre ** 2 + FINE ** 2 / 12
            known = (1 / var - 1 / open_).clamp(min=1e-6)
            found.append((((centre / var - middle / open_) / known).clamp(e[0], e[-1]), 1 / known))
        return torch.stack([v for v, _ in found]), torch.stack([v for _, v in found])

    def flattened(self) -> Tensor:
        """Exponent [types, genes] of a gene's own RNA relative to that of the type's typical gene: the counting noise of the depth itself flattens every gene."""
        p = self.Y / self.Y.sum(1, keepdim=True).clamp(min=1e-12)
        noise = (p ** 2 / self.theta).sum(1, keepdim=True)
        var = torch.maximum(self.log_depth_var, 1 / self.depth.clamp(min=1.0))[:, None]
        return 1 - (noise - p / self.theta) / torch.maximum(var, noise + 1 / self.depth.clamp(min=1.0)[:, None])          # the depth varies at least as much as counting and these genes make it

    def expected(self, load: float, kappa: float) -> Tensor:
        """Amount of soup in every droplet, relative to the average one, given its depth: a droplet that captures more shows more of everything."""
        depth, spread = self._droplets[0], self.rel_var
        rank = torch.argsort(spread)
        usual = spread[rank][int(torch.searchsorted(torch.cumsum(self.n[rank], 0), self.n.sum() / 2))]
        kappa = (kappa * usual / spread.clamp(min=1e-12)).clamp(max=1)          # droplets differ alike in what they capture, whatever cell they hold: a smaller part of the depth's variance in a type whose cells differ much in size
        kappa, spread = kappa[self.type_of], spread[self.type_of].clamp(min=1e-12)
        noise = torch.minimum((load * SOUP_SPREAD ** 2 + 1) / (spread * self.usual), torch.sqrt((SOUP_SPREAD ** 2 + 1 / max(load, 1.0)) / spread))
        amount = (1 + (kappa + (1 - kappa) * noise) * (depth / self.usual - 1)).clamp(min=0.1)
        return torch.minimum(amount, 0.9 * depth / max(load, 1e-9))

    def mixing(self, load: float, kappa: float) -> tuple[Tensor, Tensor, Tensor]:
        """How genes follow depth if droplets hold ``load`` soup molecules, and ``kappa`` of the depth's variance is capture efficiency.

        Returns the exponent [types, SHARES_OF_SOUP] of a gene of which this share is soup and the rest own RNA, relative to
        that of own RNA; the exponent [types] of all own RNA together; and the exponent [types, SHARES_OF_SOUP] of a gene of
        which this share is soup and the rest was swapped in, in proportion to depth.  The soup is a part of the depth and
        differs from droplet to droplet, so deeper droplets hold a little more of it: where they hold little else it grows
        almost as the depth does.  A mixture does not follow a power of the depth exactly; the exponent is the one its counts
        by depth bin would be taken for.
        """
        depth, weight, cell = self._droplets
        amount = self.expected(load, kappa)
        f, exponents = torch.as_tensor(SHARES_OF_SOUP, dtype=F64, device=self.device)[None, :, None], []
        soup, own, swapped = (_added((len(self.type_of_part) * DEPTH_BINS,), cell, weight * v).reshape(-1, DEPTH_BINS) for v in (amount, depth - load * amount, depth))
        soup, own, swapped = (v / _added((self.M,), self.type_of_part, v.sum(1)).clamp(min=1e-300)[self.type_of_part, None] for v in (soup, own, swapped))
        for rest in (own, swapped):
            ll = torch.bmm(f * soup[:, None] + (1 - f) * rest[:, None], self._log_share)          # [states, shares, exponents]
            ll = _added((self.M, *ll.shape[1:]), self.type_of_part, ll)
            k = ll.argmax(2, keepdim=True).clamp(1, ll.shape[2] - 2)
            a, b, c = (torch.gather(ll, 2, k + d)[..., 0] for d in (-1, 0, 1))
            e = EXPONENTS[0] + FINE * (k[..., 0] + (0.5 * (a - c) / (a - 2 * b + c).clamp(max=-1e-300)).clamp(-1, 1))
            exponents.append(torch.where(self.n[:, None] > 0, e, 1 - f[..., 0]))
        together = exponents[0][:, -1].clamp(min=0.2)
        return exponents[0] / together[:, None], together, exponents[1]


# --------------------------------------------------------------------------- the empty droplets
def summarise_empties(blocks: Blocks, n_genes: int, device: torch.device) -> np.ndarray:
    """[2, genes]: counts and squared counts of every gene in all barcodes without a cell together: empty droplets, and pieces of broken cells, which the droplets of cells hold, too."""
    found = torch.zeros((2, n_genes), dtype=F64, device=device)
    for _, gene, x in blocks():
        x = x.double()
        found += torch.stack([_added((n_genes,), gene, x), _added((n_genes,), gene, x * x)])
    return found.cpu().numpy()


def _soup_profile(n: Tensor, squares: Tensor, bulk: Tensor) -> Tensor:
    """Share of every gene in the soup, from the empties' counts: posterior means under a free law of log(soup / bulk) over all genes.  Molecules spilled together count once."""
    dev, total = n.device, n.sum().clamp(min=1e-9)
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
    share = bulk * ((r / r.sum(1, keepdim=True)) @ torch.exp(grid))
    return share / share.sum()


class _Growth(NamedTuple):
    """How genes follow depth in every type (or every variant of one) [B]: what was measured, and what is expected of soup, swapped molecules and own RNA (see ``_Types``)."""
    exponent: Tensor                # [B, G] measured
    error: Tensor                   # [B, G] variance of its error
    flat: Tensor                    # [B, G] what the noise of the depth itself makes of an exponent
    with_own: Tensor                # [V, B, shares] in explanations side by side, or in one: exponent of a mixture of soup and own RNA, relative to that of own RNA
    together: Tensor                # [V, B] exponent of all own RNA together
    with_swapped: Tensor            # [V, B, shares] exponent of a mixture of soup and swapped molecules


class _Asked(NamedTuple):
    """The levels at which genes are looked at [E] in explanations side by side [V], or in one: first those of soup (or if there is none, of leaks of another sort), then nothing at all, then leaks."""
    soup: Tensor                    # [V, G, E] what of the level is soup, relative to the reference
    leak: Tensor                    # [V, G or 1, E] what of it is the cells' own, in the average droplet
    at: Tensor                      # [V, E] where in the law of the levels they are
    shift: Tensor                   # [G] by how many steps the gene's soup lies above that of the typical gene
    own: Tensor                     # [V, E] how likely leaks at this level are own RNA, not swapped molecules
    S: int                          # how many are of the first sort
    constant: bool                  # whether that is soup

    @property
    def held(self) -> int:
        """How many levels are of soup."""
        return self.S * self.constant

    @property
    def foreign(self) -> Tensor:
        """[E] at which levels a gene's RNA may all be that of other cells, so that no type needs to make it: those of soup, and nothing."""
        i = torch.arange(self.leak.shape[-1], device=self.leak.device)
        return (i < self.held) | (i == self.S)

    def genes(self, g: slice | Tensor) -> "_Asked":
        return self._replace(soup=self.soup[..., g, :], shift=self.shift[g], leak=self.leak if self.leak.shape[-2] == 1 else self.leak[..., g, :])

    def nearest(self, chance: Tensor) -> "tuple[_Asked, Tensor]":
        """Of soup and of leaks the levels next to every gene's likeliest in one explanation, given their ``chance`` [G, E]; and the chance of each of them."""
        S = self.S
        soup, leak = (part.argmax(1).clamp(n, part.shape[1] - 1 - n)[:, None] + torch.arange(-n, n + 1, device=chance.device) for part, n in ((chance[:, :S], 12), (chance[:, S + 1:], 24 // WIDE)))
        i = torch.cat([soup, torch.full_like(soup[:, :1], S), leak + S + 1], 1)
        chance = torch.gather(chance, 1, i)
        return _Asked(torch.gather(self.soup, 1, i), torch.gather(self.leak.expand(len(i), -1), 1, i), self.at, self.shift, self.own, soup.shape[1], self.constant), chance / chance.sum(1, keepdim=True).clamp(min=1e-30)


class _Tables(NamedTuple):
    """What a type (or a variant of one) [B] is expected to show at every level [E], in explanations side by side [V], or in one."""
    level: Tensor                   # [V, B, G, E] log likelihood if it is silent
    where: Tensor                   # [V, B, G, E] where on the grid of rates the silent type lies
    slope: Tensor                   # [V, B, G, E] exponent of the gene, relative to that of own RNA, if the type makes it
    flat: Tensor                    # [B, G, 1] the same if there is no soup
    exponent: Tensor                # [B, G, 1] measured
    error: Tensor                   # [B, G, 1] variance of its error
    together: Tensor                # [V, B] exponent of all own RNA together
    pull: Tensor                    # [V, B, G, E] slope of the log likelihood if it is silent, if all leaks of the type are more
    bend: Tensor                    # [V, B, G, E] and its bend
    part: Tensor                    # [V, B, G, E] part of what a silent type shows that is leaks
    blur: tuple[Tensor, Tensor]     # [V, 1, E, E] what averages over how far silent types stray from the levels of soup, and of leaks
    asked: _Asked                   # the levels

    def genes(self, g: slice) -> "_Tables":
        return self._replace(asked=self.asked.genes(g), **{k: getattr(self, k)[..., g, :] for k in ("level", "where", "slope", "flat", "exponent", "error", "pull", "bend", "part")})


class _State(NamedTuple):
    """What is learned while an explanation is fitted; of explanations side by side every part has one dimension more, the first."""
    silent: Tensor                  # [types, kinds, 2] share of the genes of every kind that the type does not make, of those that its nearest relative makes, and of those that it does not
    own: Tensor                     # [types, kinds, pieces] density of own rates
    nobody: Tensor                  # [] share of genes that no type makes, among those that no type can judge alone, whose RNA is all from other cells
    load: Tensor                    # law of the levels on the whole grid: of soup, if there is any, and of leaks
    seats: Tensor                   # and how many genes would have their soup, if they had any, at every level of the grid: these levels are looked at, too
    pace: Tensor                    # [types] exponent with which the typical own gene follows depth
    spread: Tensor                  # [types] how far own genes stray from it in this type only
    common: Tensor                  # [] and how far in all types alike
    deviation: Tensor               # [G, levels] by how much a gene strays in all types alike, if it lies at this level (first of soup, then of leaks)
    drift: Tensor                   # [G] and if all types make it, whatever its level
    others: Tensor                  # [sorts] share of genes of the other sorts: that all types make alike, or that every type makes at a rate of its own
    lift: Tensor                    # [2, types] by how much (log) all leaks of the type are more than expected: those that look like soup, and the others


class _Alike(NamedTuple):
    """Genes that all types make alike: every type its typical multiple of the average, more or less."""
    offset: Tensor                  # [types] steps by which the type lies above the average droplet
    rest: Tensor                    # [types] and the part of a step that is left over
    spread: Tensor                  # [ALIKE] how many genes stray how far
    law: Tensor                     # [E] of the gene's level


class _Kin(NamedTuple):
    """The types as a tree, in which every type is next to its nearest relative."""
    root: int
    steps: list[list[tuple[int, int]]]          # one step farther from the root each time: types, each with the relative that is one step nearer


def _alikeness(rate: Tensor) -> np.ndarray:
    """How much types tell about each other [types, types]: squared correlation, over genes, of how near they come to the type that shows most of it.  rate: [types, genes], per molecule of the type."""
    x = torch.sqrt(rate / rate.amax(0).clamp(min=1e-300))
    x = x - x.mean(1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return ((x @ x.T) ** 2).cpu().numpy()


def _relatives(alike: np.ndarray) -> _Kin:
    """The tree of types whose pairs tell most about each other (Chow and Liu)."""
    far, left, steps = {0: 0}, list(range(1, len(alike))), {}
    while left:
        inside = list(far)
        near = alike[np.ix_(left, inside)]
        i, j = np.unravel_index(near.argmax(), near.shape)
        b, a = left.pop(i), inside[j]
        far[b] = far[a] + 1
        steps.setdefault(far[b], []).append((b, a))
    return _Kin(0, [steps[n] for n in sorted(steps)])


# --------------------------------------------------------------------------- the soup's level of every gene
ETA = np.arange(-120, 11) * STEP            # grid of log(level / average count) of a gene; its lower end stands for nothing
OF_LEAKS = (np.arange(len(ETA)) % WIDE == 0) & (np.arange(len(ETA)) > 0)        # at which of them leaks are looked at


def _bump(count: np.ndarray, eta: np.ndarray, some: np.ndarray | float) -> np.ndarray:
    """How many genes lie at every level of ETA [V, L], of those that are looked at (``some``), given how many lie at some of these (``eta``) [V, E]: genes of one sort are about alike, times a factor that strays from gene to gene (t law: single genes may stray far)."""
    centre, width = _middle(count, eta)
    law = (1 + ((ETA - centre) / width) ** 2 / TAIL) ** (-(TAIL + 1) / 2) * some
    return law / law.sum(1, keepdims=True) * (count.sum(1, keepdims=True) + 0.5)


def _middle(count: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and width [V, 1] of the t law that so many genes at every level (``eta``) follow [V, E]."""
    total, u = lambda v: v.sum(1, keepdims=True), count + 1e-9
    for _ in range(4):
        centre = total(u * eta) / total(u)
        width = np.sqrt((total(u * (eta - centre) ** 2) + 0.25) / (total(count) + 1))
        u = count * (TAIL + 1) / (TAIL + ((eta - centre) / width) ** 2) + 1e-9
    return centre, width


class _Levels:
    """The level reference_g * exp(eta_g) at which types that do not make gene g show it, from everything all types show; the reference is what the average droplet shows.

    The level is one of two sorts: soup, the same in every type; or a little RNA of the cells' own, which every type makes in
    proportion to its depth (``leak``).  On top of it a silent type shows the molecules swapped in from other droplets.  One
    that makes the gene shows any rate above, on a density without sharp features.  A type can be read as silent on its own
    only for genes that another type clearly makes (``kind`` 1) or that only the soup holds (2); it makes other genes (0) if any
    type does.  Which genes a type makes depends on which ones its nearest relative makes (``kin``).  What is constant in depth is soup, what grows is own RNA or swapped, and a mixture grows with an
    exponent in between.  Every gene follows depth in its own way: it deviates from the typical own gene in all types alike,
    and in every type a little more; by how much is learned.  So a gene that grows less than others is no proof of soup, but
    one that grows less where it shows less is.

    How far levels lie apart, relative to the reference, is learned: the law H of eta over all genes, one bump for soup, and one for leaks besides genes that do not leak.
    """

    def __init__(self, reach: float, device: torch.device):
        self.device, self.first, self.L = device, float(ETA[0]), len(ETA)
        self.J = self.L + int(round((reach - ETA[-1]) / STEP))
        self.eta = torch.as_tensor(ETA, dtype=torch.float32, device=device)
        self.last = self.first + STEP * (self.J - 1)
        self.x = (self.last - STEP * torch.arange(self.J, dtype=F64, device=device)).float()          # rates in falling order: sums over all above one are running sums
        self.pieces = _pieces(self.first, self.J, SMOOTH, device).flip(1).expand(3, -1, -1)    # the same for genes of every kind
        near = torch.stack([(1 + (self.x / s) ** 2 / TAIL) ** (-(TAIL + 1) / 2) for s in ALIKE])          # and of that of own rates relative to those of the type, for its states
        self.near = (near / near.sum(1, keepdim=True)).expand(len(self.pieces), -1, -1)
        self.kin, self.kernels = None, {}                                      # the types as a tree; and how levels stray

    def law(self, *parts: Tensor) -> Tensor:
        """Law of the levels, from one of the soup's, if there is any, and one of the leak's: as likely one as the other."""
        *soup, leak = [part / part.sum() + 1 / self.L for part in parts]
        leak = leak * (torch.arange(self.L, device=self.device) % WIDE == 0)
        law = torch.cat([part / part.sum() for part in (*soup, leak)])
        return law / law.sum()

    def asked(self, H: Tensor, shift: Tensor, constant: bool, seats: Tensor, loose: Tensor) -> _Asked:
        """The levels at which explanations side by side are looked at, as many for one as for the other: where their laws ``H`` [V, grid] are more than e^-REACH of their peaks, at least 12 steps either side of those, and above them those next to which half a gene or more would have its soup (``seats`` [V, L]).  The soup's are moved by ``shift`` [G] steps, gene by gene: its profile.  ``loose`` [V]: whether leaks stray far from type to type; else they are not less than what may be swapped, which is the same share everywhere, too."""
        S, level, spans = H.shape[1] - self.L, torch.exp(self.eta), []
        near = 5 * torch.nn.functional.avg_pool1d(seats[:, None], 5, 1, 2)[:, 0] >= 0.5
        for law, at, side, more in [(H[:, :S], np.arange(S), 12, near)][:S] + [(H[:, S:], np.flatnonzero(OF_LEAKS), 24 // WIDE, False)]:
            at, n = torch.as_tensor(at, device=self.device), len(at)
            law, step = law[:, at], torch.arange(n, device=self.device)
            peak, held = law.argmax(1), law >= law.amax(1, keepdim=True) * math.exp(-REACH)
            first = torch.minimum(torch.where(held, step, n).amin(1), peak - side).clamp(0, n - 2 * side - 1)
            last = torch.maximum(torch.where(held, step, 0).amax(1), peak + side).clamp(2 * side, n - 1)
            wanted = (step >= first[:, None]) & (more | (step <= last[:, None]))
            nearest = n * wanted - (step - peak[:, None]).abs()                # first those that are wanted, then those next to the peak
            spans.append(at[nearest.topk(int(wanted.sum(1).max())).indices.sort(1).values])
        leak = torch.cat([0 * spans[-1][:, :1], spans[-1]], 1)
        soup = spans[0] if S else leak[:, :0]
        profile = torch.exp(shift.float() * STEP)[:, None]
        first = torch.cat([level[soup][:, None] * profile, torch.zeros((len(H), len(shift), leak.shape[1]), device=self.device)], 2)
        leaks = torch.cat([0 * level[soup], level[leak]], 1)[:, None] + (not constant) * first
        own = torch.special.ndtr((self.eta[leak] - math.log(SWAP_CENTRE)) / SWAP_SPREAD)
        own = torch.cat([torch.ones_like(level[soup]), torch.where(loose[:, None] | (leak == 0), torch.ones_like(own), own)], 1)
        return _Asked(constant * first, leaks, torch.cat([soup, leak + S], 1), shift.long(), own, soup.shape[1], constant)

    def _law(self, H: Tensor, asked: _Asked, told: Tensor | None = None) -> Tensor:
        """Log law of the levels [V, G, E], given that on the whole grid [V, grid].  The soup is in every droplet: a gene that leaks shows more than its soup, in the average droplet."""
        S, law = asked.S, (H.gather(1, asked.at) * asked.own)[:, None].expand(asked.soup.shape)
        if S and told is not None:                                             # soup may also be from cells that broke and are not among the droplets: genes that no type can judge alone (not ``told``) have it at any level, with half of their chance
            law = torch.cat([torch.where(told[:, None], law[..., :S], (law[..., :S] + H[:, None, None, :self.L].sum(3) / self.L) / 2), law[..., S:]], 2)
        S = asked.held
        if S:
            soup = H[:, :self.L]
            below, leak = torch.cumsum(soup, 1) / soup.sum(1, keepdim=True), (asked.at[:, None, S:] - self.L - asked.shift[:, None]).clamp(0, self.L - 1)
            law = torch.cat([law[..., :S], law[..., S:] * below.gather(1, leak.flatten(1)).view(leak.shape)], 2)
        return torch.log(law.clamp(min=1e-30))

    @staticmethod
    def _from(table: Tensor, where: Tensor, blur: tuple[Tensor, Tensor], S: int) -> Tensor:
        """Sum of tables [..., J] over all rates above each of the positions ``where`` [..., E], ``S`` of them of soup, which stray from type to type (``blur``)."""
        return _Levels._strayed(_read(torch.cumsum(table, -1), where), blur, S)

    @staticmethod
    def _strayed(value: Tensor, blur: tuple[Tensor, Tensor], S: int) -> Tensor:
        """Values at every level [..., E] averaged over how far types stray from it."""
        soup, nothing, leak = torch.split(value, [S, 1, value.shape[-1] - S - 1], -1)
        return torch.cat([soup @ blur[0], nothing, leak @ blur[1]], -1)

    @staticmethod
    def _edge(table: Tensor, t: _Tables) -> Tensor:
        """Slope of the log likelihood that a type makes a gene [V, B, G, E], from its table of rates [..., J], if all leaks of the type are more: fewer rates are above them."""
        lost = torch.gather(table, -1, t.where.clamp(0, table.shape[-1] - 1.0001).long() + 1) * t.part / STEP
        return -_Levels._strayed(lost, t.blur, t.asked.S) / _Levels._from(table, t.where, t.blur, t.asked.S).clamp(min=1e-30)

    def blurs(self, stray: tuple[float, ...], asked: _Asked) -> tuple[Tensor, Tensor]:
        """What averages over levels of soup, and of leaks, that stray that far from type to type; what lies beyond the grid is as at its end."""
        sizes = (stray[0], STEP, asked.S), (stray[1], WIDE * STEP, asked.leak.shape[-1] - asked.S - 1)
        for far, step, E in sizes:
            if (far, step, E) not in self.kernels:
                half = int(3 * far / step)
                self.kernels[far, step, E] = _blur(E, _bell(torch.arange(-half, half + 1, dtype=torch.float32, device=self.device) * step, far), True)
        return self.kernels[sizes[0]], self.kernels[sizes[1]]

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

    def tables(self, rates: tuple, stray: tuple, blur: tuple[Tensor, Tensor], growth: _Growth, more: tuple[Tensor, Tensor], vague: Tensor, pace: Tensor, spread: Tensor, asked: _Asked, rise: Tensor, amount: Tensor | float = 1.0) -> _Tables:
        """What every type is expected to show, in explanations side by side [V], or in one.

        ``stray``: how far a gene's level may differ from type to type (relative), if it is soup and if it is leak (``blur``: see ``blurs``), and the RNA of misfiled cells from what is expected.
        ``more`` [V, B, G]: what a silent type shows on top of the level, in proportion to depth (relative to the reference): molecules swapped in, and what second and misfiled cells bring.  ``vague`` [G]: how well the former is known (relative).
        ``pace`` [V, B]: exponent with which the typical own gene follows depth; what grows by capture alone cannot be faster.  ``spread`` [V, B]: how far own genes stray from it, leaks as well.
        ``asked``: the levels.  ``rise`` [V, 2, B]: how much more leaks of either sort the type shows than the average droplet, and ``amount`` [B, 1, 1] how much more soup.
        """
        _, y, step, mean, seen = rates
        shape = (*growth.together.shape, y.shape[1])
        at = lambda table, share: _read(table.float()[..., None, :].expand(*shape, -1), (-torch.log(share.clamp(min=1e-30)) / STEP).clamp(0, len(SHARES_OF_SOUP) - 1.0001).expand(*shape, -1))
        exponent, error, flat, swapped, brought = (v.float()[..., None] for v in (growth.exponent, growth.error, growth.flat, *more))
        soup, leak = amount * asked.soup[..., None, :, :], self.risen(rise, asked) * asked.leak[..., None, :, :]
        shown = soup + leak + swapped + brought
        share, odd = soup / shown, brought / shown
        width = torch.sqrt(PRECISE ** 2 + (share * growth.with_swapped[..., 0].clamp(0, 2).float()[..., None, None] / 2) ** 2 + (leak / shown * spread.float()[..., None, None]) ** 2 + (stray[2] * odd) ** 2)          # where the soup itself grows with depth, by how much is known to within half of it
        silent = self.strays(exponent - pace.float()[..., None, None] * at(growth.with_swapped, share) * flat, error, width)
        slope = at(growth.with_own, soup / torch.maximum(seen, shown)) * flat
        far = torch.where(torch.arange(shown.shape[-1], device=self.device) > asked.S, stray[1], stray[0])
        size, mean, leak = 1 / (EXACT ** 2 + far ** 2 + (swapped / shown * vague[..., None]) ** 2 + (stray[2] * odd) ** 2), mean * shown, leak / shown
        level, told = _log_likelihood(y, step + torch.log(shown), mean, size), leak / (1 + mean / size)
        return _Tables(level + silent, ((self.last - torch.log(shown)) / STEP).expand(*shape, -1), slope, flat, exponent, error, growth.together, told * (y - mean), told * leak * mean, leak, blur, asked)

    def risen(self, rise: Tensor, asked: _Asked) -> Tensor:
        """``rise`` of both sorts of leaks [V, 2, B] at every level [V, B, 1, E]."""
        return rise.float()[..., (torch.arange(asked.leak.shape[-1], device=self.device) >= asked.S).long(), :].mT[..., None, :]

    @staticmethod
    def density(own: Tensor, kind: Tensor, pieces: Tensor) -> Tensor:
        """Density of own rates [V, B, G, J], from the weights of its pieces."""
        return torch.einsum("...bkp,kpj->...bkj", own, pieces)[..., torch.arange(len(kind), device=kind.device)[:, None], kind, :]

    def seen(self, rate: Tensor, t: _Tables, slope: Tensor, kind: Tensor, own: Tensor, pace: Tensor, spread: Tensor, deviation: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """What every type (or variant) says about every level [V, B, G, E]: log likelihood if it makes the gene, and if it does not [2, ...]; and what the gene's growth is of the former (``follows``, of as many levels as have a ``slope``), with its slope and bend.  And the density of own rates."""
        density = self.density(own, kind, self.pieces)
        far, pull, bend = self.follows(t, slope, pace, spread, deviation)
        return torch.stack([torch.log(self._from(rate * density, t.where, t.blur, t.asked.S).clamp(min=1e-30)) + far[..., :t.level.shape[-1]], t.level]), far, pull, bend, density

    @staticmethod
    def chances(silent: Tensor, kind: Tensor) -> Tensor:
        """Log chance [2, 2, V, B, G, 1] that a type makes a gene, or (first index 1) does not, if its nearest relative makes it, or (second index 1) does not."""
        p = silent.gather(2, kind[..., None].expand(len(silent), -1, -1, 2)) * (kind > 0)[..., None] + 1e-26
        return torch.stack([torch.log1p(-p), torch.log(p)]).movedim(-1, 1)[..., None]

    def heard(self, seen: Tensor, chances: Tensor) -> Tensor:
        """What every type hears from all others, given what they see [2, V, B, G, E]: log likelihood of all that lies on the side of its nearest relative, if that makes the gene and if it does not; and of all on its other side, if it makes the gene itself and if it does not [4, V, B, G, E]."""
        chance, below, up = chances.unbind(3), list(seen.unbind(2)), {}
        side = {self.kin.root: torch.zeros_like(below[0]).index_fill_(0, torch.ones(1, dtype=torch.long, device=self.device), -60.0)}          # beyond the root nothing is known: as if a relative made everything
        some = lambda parts, which, dim=2: torch.stack([parts[i] for i in which], dim)
        for pairs in reversed(self.kin.steps):
            b, _ = zip(*pairs)
            said = torch.logaddexp(*(some(chance, b, 3) + some(below, b)[:, None]))
            for i, (one, relative) in enumerate(pairs):
                up[one] = said[:, :, i]
                below[relative] = below[relative] + up[one]
        for pairs in self.kin.steps:
            b, a = zip(*pairs)
            said = torch.logaddexp(*(some(chance, a, 3) + some(side, a)).unbind(1)) + some(below, a) - some(up, b)
            side |= zip(b, said.unbind(2))
        return torch.cat([some(side, range(len(below))), torch.stack(below, 2) - seen])

    def together(self, seen: Tensor, heard: Tensor, rest: Tensor, chances: Tensor, nobody: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """All types together, from the side of each [V, B, G, E]: log likelihood of every level; chance that the type makes the gene, or not, and its relative too, or not [2, 2, ...]; chance that nobody makes it; and the chance that the type does not, given only what the others say.

        ``rest``: log likelihood of what all others see if nobody makes the gene, which holds for a share ``nobody`` of the genes [V, 1, G, E].
        """
        said = chances + heard[:2][None]
        said.add_(heard[2:][:, None]).add_(torch.log1p(-nobody))
        none = rest + torch.log(nobody.clamp(min=1e-30))
        made = torch.logaddexp(said[0, 0], said[0, 1])
        silent = torch.logaddexp(torch.logaddexp(said[1, 0], said[1, 1]), none)
        total = torch.logaddexp(made + seen[0], silent + seen[1])
        pairs = (said + seen[:, None]).sub_(total).exp_()
        none_p = (none + seen[1]).sub_(total).exp_()
        return total, pairs, none_p, torch.sigmoid(silent - made)

    @staticmethod
    def follows(t: _Tables, slope: Tensor, pace: Tensor, spread: Tensor, deviation: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """What the exponents measured in every type say about genes that it makes [V, B, G, E]: log likelihood at this ``deviation`` [V, G, E], its slope, and its bend (for the t law a bound)."""
        square = spread.float()[..., None, None].square()
        var = t.error + square
        left = t.exponent - slope * (pace.float()[..., None, None] + deviation[..., None, :, :])
        z = left.square().div_(var)
        bend = (TAIL + 1) / (TAIL + z)
        bend.mul_(slope).div_(var)
        pull = bend * left
        bend.mul_(slope)
        far = z.div_(TAIL).log1p_().mul_(-(TAIL + 1) / 2).sub_(0.5 * torch.log1p(square / t.error))
        return far, pull, bend

    @staticmethod
    def deviates(seen: Tensor, pull: Tensor, bend: Tensor, common: Tensor, deviation: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """A gene's own deviation from how the typical gene grows, in all types alike, moved to where the data want it: log likelihood, the change, and the variance of its error."""
        c2 = common.float().square()
        held = (TAIL + 1) / (TAIL * c2 + deviation.square())
        doubt = (bend + held).reciprocal_()
        move = (pull - held * deviation).mul_(doubt)
        ll = seen + move * (pull - 0.5 * move * bend)
        ll.sub_((deviation + move).square_().div_(c2 * TAIL).log1p_().mul_((TAIL + 1) / 2))
        ll.sub_(torch.log1p(c2 * bend).mul_(0.5))
        return ll, move, doubt

    def grows(self, t: _Tables, state: _State) -> Tensor:
        """Log likelihood of how genes follow depth at every level [V, G, E], if all types make them."""
        found, deviations = [], state.deviation.gather(2, (t.asked.at + 2 * self.L - state.load.shape[1])[:, None].expand(-1, state.deviation.shape[1], -1))
        for a in range(0, deviations.shape[1], GENES):
            part, deviation = t.genes(slice(a, a + GENES)), deviations[:, a:a + GENES]
            found.append(self.deviates(*(v.sum(1) for v in self.follows(part, part.slope, state.pace, state.spread, deviation)), state.common[:, None, None], deviation)[0])
        return torch.cat(found, 1)

    def alike(self, rate: Tensor, known: _Alike, wanted: Tensor | None = None, counts: Tensor | None = None, depth: Tensor | None = None) -> tuple[Tensor, _Alike | None]:
        """Log likelihood of the rates of every gene [G] if all types make it alike, given the likelihood of every rate [B, G, J]; and, for genes that are of this sort with the chance ``wanted``, what is typical of them.

        A gene has a level m; the type shows it at m plus the type's ``offset``, up to a spread that is the gene's own (t law:
        single types may stray far).  The type's ``depth`` [B] (log, relative to the average) says something about the offset,
        too: as much as so many genes of the widest spread as effectively make it up, given their ``counts`` [B, G].
        """
        reach, found, sums = int(8.0 / STEP), [], None
        distance = torch.arange(-reach, reach + 1, dtype=torch.float32, device=self.device) * STEP
        smear = torch.cat([_blur(self.J, (lambda k: k / k.sum())((1 + (distance / s) ** 2 / TAIL) ** (-(TAIL + 1) / 2))) for s in ALIKE], 1)
        moves, level = torch.arange(-40, 41, device=self.device), torch.arange(self.L, device=self.device)                    # offsets up to four log units either way
        at = lambda move: (self.J - 1 - level[:, None] - move).clamp(0, self.J - 1)          # where on the grid of rates a level lies, moved
        for a in range(0, rate.shape[1], GENES):
            r = rate[:, a:a + GENES]
            shows = torch.log((r @ smear).clamp(min=1e-30)).reshape(*r.shape[:2], len(ALIKE), self.J)
            each = sum(show[..., at(move)[:, 0]] for show, move in zip(shows, known.offset))                   # [G, spreads, E]
            joint = each + torch.log(known.spread.float())[:, None] + torch.log(known.law.float())
            found.append(torch.logsumexp(joint.double(), (1, 2)))
            if wanted is not None:
                q = torch.softmax(joint.reshape(len(joint), -1), 1).reshape(joint.shape) * wanted[a:a + GENES].float()[:, None, None]
                fits = torch.stack([(q.flatten(0, 1).T @ show.flatten(0, 1)).gather(1, at(moves)).sum(0) for show in shows]).double()          # [types, moves]
                now = fits, q.sum((0, 2)).double(), q.sum((0, 1)).double()
                sums = now if sums is None else tuple(x + y for x, y in zip(sums, now))
        if wanted is None:
            return torch.cat(found), None
        fits, spread, law = sums
        many = counts.sum(1) ** 2 / (counts ** 2).sum(1)
        fits = fits - many[:, None] * (TAIL + 1) / 2 * torch.log1p(((moves * STEP - depth[:, None]) / ALIKE[-1]) ** 2 / TAIL)
        law, best = law + 1 / self.L, fits.argmax(1).clamp(1, len(moves) - 2)
        left, peak, right = (fits.gather(1, best[:, None] + step)[:, 0] for step in (-1, 0, 1))
        return torch.cat(found), _Alike(moves[best], (0.5 * (left - right) / (left - 2 * peak + right).clamp(max=-1e-9)).clamp(-0.5, 0.5), (spread + 1) / (spread + 1).sum(), law / law.sum())

    @staticmethod
    def own_growth(pull: Tensor, bend: Tensor, made: Tensor, post: Tensor, move: Tensor, doubt: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What the genes that a type makes say about its pace and spread, the genes' deviations fitted along: matrix [V, B, B] and vector [V, B] of the best change of all paces, and sum and weight [V, B] of the squares, relative to the present spread, that own genes stray by.  ``k``: how much of what is left over is straying, not error."""
        all_ = lambda v: v.sum((2, 3), dtype=F64)
        shared = (bend * torch.sqrt(post * doubt)).flatten(2)
        squares = k ** 2 * (pull ** 2 / bend.clamp(min=1e-30) - 2 * move * pull + (move ** 2 + doubt) * bend) + k * (1 - k) * made
        return torch.diag_embed(all_(bend * post)) - (shared @ shared.mT).double(), all_((pull - bend * move) * post), all_(squares * post), all_(k * made * post)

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

    def of_kind(self, kind: Tensor, weight: Tensor) -> Tensor:
        """Which genes are of which kind [B, G, kinds], each counted with its ``weight``."""
        return torch.nn.functional.one_hot(kind, len(self.pieces)).to(weight.dtype) * weight[..., None]

    @staticmethod
    def speak(rate: Tensor, density: Tensor, of: Tensor, pieces: Tensor) -> Tensor:
        """How the genes of every kind (``of_kind``) that a type makes speak for the pieces of the density of own rates [V, B, kinds, pieces]."""
        return torch.einsum("...bkj,kpj->...bkp", torch.einsum("...bgk,...bgj->...bkj", of, rate / (rate * density).sum(-1, keepdim=True).clamp(min=1e-30)), pieces)

    @staticmethod
    def silence(pairs: Tensor, of: Tensor) -> Tensor:
        """Share of silent genes [V, B, kinds, 2], from the chance that a type makes a gene, or not, and its relative too, or not [2, 2, V, B, G]."""
        # Pure BLAS sgemm: [V, B, 2, G] @ [1, B, G, K] -> [V, B, 2, K] -> transpose(-1, -2) = [V, B, K, 2]
        p1 = pairs[1].permute(1, 2, 0, 3)
        p_all = pairs.sum(0).permute(1, 2, 0, 3)
        silent = torch.matmul(p1, of[None]).transpose(-1, -2)
        all_ = torch.matmul(p_all, of[None]).transpose(-1, -2)
        return ((silent + 0.5) / (all_ + 1)).clamp(1e-4, 0.9999)

    @staticmethod
    def update(own: Tensor, times: Tensor) -> Tensor:
        """Density of own rates, from how genes speak for its pieces."""
        n = (own * times).sum(-1, keepdim=True).clamp(min=1e-30)
        g = n * own * (times / n) ** 1.5 + 1e-3                                # one and a half times the usual step: the same end in half the rounds
        return g / g.sum(-1, keepdim=True)

    def begin(self, load: Tensor, together: Tensor, genes: int) -> _State:
        """A state for so many genes that prefers nothing, but for this law of the load, and that own RNA grows as it does ``together`` [types]."""
        M = len(together)
        kinds, pieces = self.pieces.shape[:2]
        full = lambda shape, value: torch.full(shape, value, device=self.device)
        return _State(full((M, kinds, 2), 0.5), full((M, kinds, pieces), 1.0 / pieces), full((), 0.5), load, full((self.L,), 0.0).to(load.dtype), together.clone(), full((M,), EVEN[0]).double(), full((), 2 * EVEN[0]).double(), full((genes, 2 * self.L), 0.0), full((genes,), 0.0), full((SORTS,), 0.75 / SORTS).double(), full((2, M), 0.0).double())

    @staticmethod
    def either(mine: Tensor, others: Tensor, shares: Tensor) -> tuple[Tensor, Tensor]:
        """Log likelihood of genes [V, ..., G] of which these ``shares`` [V, sorts] are of other sorts, given what is said if a gene is not (``mine``) and if it is of either (``others`` [sorts, V, ..., G]); and the chance of every other sort [sorts, V, ..., G]."""
        shares = shares.T.reshape(*shares.T.shape, *[1] * (mine.dim() - 1))
        each = torch.cat([(mine.double() + torch.log1p(-shares.sum(0)))[None], (others + torch.log(shares)).expand(-1, *mine.shape)])
        both = torch.logsumexp(each, 0)
        return both, torch.exp(each[1:] - both)

    def fit(self, rate: Tensor, t: _Tables, kind: Tensor, rounds: int, state: _State, alike: Tensor, learn: bool = True, rate_basis: Tensor | None = None) -> dict:
        """Posterior of eta for every gene, from all types [M, G], in explanations side by side [V].  ``alike`` [G]: log likelihood of the gene's rates if all types make it alike; if every type makes it at a rate of its own that is one of its own rates.  Learned besides, from this ``state`` on: what own RNA is like, and (``learn``) from the genes that can tell the law of the load."""
        (M, G), asked, told = kind.shape, t.asked, (kind > 0).any(0)
        V = state.load.shape[0]
        where, E = (asked.at + 2 * self.L - state.load.shape[1])[:, None].expand(-1, G, -1), asked.at.shape[1]
        slope = torch.cat([t.slope, t.flat.expand(*t.slope.shape[:3], 1)], 3)  # at every level; and last if every type makes the gene, whatever its level
        deviations = torch.cat([state.deviation.gather(2, where), state.drift[..., None]], 2)
        law, eye, best = self._law(state.load, asked, told), torch.eye(M, dtype=F64, device=self.device) / PACE_SPREAD ** 2, None
        pieces0, K_kinds, P_pieces, J_grid = self.pieces[0], self.pieces.shape[0], self.pieces.shape[1], self.pieces.shape[2]
        r_tot_all = rate @ pieces0.T if rate_basis is None else rate_basis
        # Precompute per-chunk loop-invariant interpolation indices, kind maps, and reusable scratch buffers
        chunks = []
        v_off = (torch.arange(V, device=self.device)[:, None, None] * (M * K_kinds))
        b_off = (torch.arange(M, device=self.device)[None, :, None] * K_kinds)
        max_gc = min(G, GENES)
        scan_buf = rate.new_empty((V, M, max_gc, J_grid))
        lo_buf = rate.new_empty((V, M, max_gc, E))
        hi_buf = rate.new_empty((V, M, max_gc, E))
        for a in range(0, G, GENES):
            g = slice(a, a + GENES)
            part, k = t.genes(g), kind[:, g]
            gc = k.shape[1]
            asks = (k == 0).any(0).float()[:, None]
            prep = _read_prep(part.where, J_grid, rate.dtype)
            flat_idx = (v_off + b_off + k[None]).reshape(-1)
            one_hot_k = torch.nn.functional.one_hot(k, K_kinds).to(rate.dtype)
            chunks.append((g, gc, part, k, asks, prep, flat_idx, one_hot_k, rate[:, g], r_tot_all[:, g], slope[:, :, g]))
        of_ones_all = torch.nn.functional.one_hot(kind, K_kinds).to(rate.dtype)
        for it in range(rounds + 1):
            sums, found, pairs_ = None, [], []
            basis_j = torch.matmul(state.own, pieces0)                         # [V, M, K, J]
            basis_j_flat = basis_j.reshape(-1, J_grid)
            own_flat = state.own.reshape(-1, P_pieces)
            for g, gc, part, k, asks, (left, right, w0, w1), flat_idx, one_hot_k, rg, rtg, slg in chunks:
                deviation, chances = deviations[:, g], self.chances(state.silent, k)
                scan = scan_buf.view(-1)[:V * M * gc * J_grid].view(V, M, gc, J_grid)
                lo = lo_buf.view(-1)[:V * M * gc * E].view(V, M, gc, E)
                hi = hi_buf.view(-1)[:V * M * gc * E].view(V, M, gc, E)
                torch.index_select(basis_j_flat, 0, flat_idx, out=scan.view(-1, J_grid))
                scan.mul_(rg[None])
                if it == rounds:
                    lost = torch.gather(scan, -1, right) * part.part / STEP
                scan.cumsum_(-1)
                from_val = self._strayed(_read_prepared(scan, left, right, w0, w1, lo, hi), part.blur, part.asked.S).clamp(min=1e-30)
                far, pull, bend = self.follows(part, slg, state.pace, state.spread, deviation)
                says = torch.stack([torch.log(from_val) + far[..., :E], part.level])
                seen, pairs, none, expected = self.together(says, self.heard(says, chances), says[1].sum(1, keepdim=True) - says[1], chances, state.nobody[:, None, None, None] * asks * asked.foreign)
                makes = pairs[0].sum(0)
                made = torch.cat([makes, torch.ones_like(makes[..., :1])], 3)
                pull, bend = made * pull, made * bend
                seen, move, doubt = self.deviates(torch.cat([seen[:, 0], far[..., E:].sum(1)], 2), pull.sum(1), bend.sum(1), state.common[:, None, None], deviation)
                seen, grown = seen[..., :E], seen[..., E].double()
                own_bg = torch.index_select(own_flat, 0, flat_idx).view(V, M, gc, P_pieces)
                norm_bg = (rtg[None] * own_bg).sum(-1).clamp(min=1e-30)
                rivals = torch.stack([alike[g].expand_as(grown), torch.log(norm_bg).double().sum(1)]) + grown
                own, post = torch.logsumexp(law[:, g] + seen, 2).double(), torch.softmax(law[:, g] + seen, 2)
                both, other = self.either(own, rivals, state.others)
                chance, quiet = (1 - other.sum(0)).clamp(min=0), (1 - makes) * post[:, None]
                found.append((both, post, deviation + move, doubt, chance, own, other.transpose(0, 1), rivals.transpose(0, 1), grown, (expected * post[:, None]).sum(3), quiet.sum(3)))
                if it < rounds:
                    weight, s2, c2 = torch.cat([post * chance.float()[..., None], other.sum(0).float()[..., None]], 2), state.spread.float()[..., None, None] ** 2, state.common.float()[:, None, None] ** 2
                    known, new = weight * (1 - doubt * (TAIL + 1) / (TAIL * c2 + deviation ** 2)).clamp(min=0), deviation + move          # how much is known of a gene's deviation
                    w_sp = ((makes * weight[:, None, :, :E]).sum(3) + other[1][:, None].float()) / norm_bg
                    times_c = torch.matmul((w_sp[..., None] * one_hot_k[None]).transpose(2, 3), rtg[None])
                    now = (*self.own_growth(pull, bend, made, weight[:, None], move[:, None], doubt[:, None], s2 / (part.error + s2)), (known * ((TAIL + 1) / (TAIL + new ** 2 / c2) * new ** 2 + doubt)).double().sum((1, 2)), known.double().sum((1, 2)),
                           times_c, ((none[:, 0] * weight[..., :E]).sum(2, keepdim=True) * asks).sum((1, 2), dtype=F64), (chance[..., None] * asks).sum((1, 2)), other.sum(2).T)
                    pairs_.append((pairs * weight[:, None, :, :E]).sum(-1))
                    if learn:                                                  # genes that decide about the load are never more than one block
                        load, seats = self._learn(seen, state.load, asked, chance, told)
                else:
                    edge, loud = -self._strayed(lost, part.blur, part.asked.S) / from_val, makes * post[:, None]
                    now = tuple(torch.stack([torch.einsum("vbg,vg->vb", v[..., sort].sum(3), chance.float()) for sort in (slice(asked.S), slice(asked.S, None))], 1).double() for v in (quiet * part.pull + loud * edge, quiet * part.bend + loud * edge ** 2))
                sums = now if sums is None else tuple(x + y for x, y in zip(sums, now))
            found = tuple(torch.cat(v, d) for v, d in zip(zip(*found), (1, 1, 1, 1, 1, 1, 2, 2, 1, 2, 2)))
            deviations, score = found[2], found[0].sum(1) + self.prior(state.pace, state.spread, t.together).sum(1) + self.prior(t.together[:, 0], state.common, t.together[:, 0])
            now = score, *found, *state
            best = now if best is None else tuple(torch.where((score > best[0]).view(-1, *[1] * (new.dim() - 1)), new, old) for new, old in zip(now, best))          # a round may make it worse, too
            if it == rounds:
                break
            if learn:
                state, law = state._replace(load=load, seats=seats), self._law(load, asked, told)
            matrix, vector, squares, weight, common, known, times, silent, open_, shared = sums
            equations = torch.cat([matrix + eye, (vector + (t.together - state.pace) / PACE_SPREAD ** 2)[..., None]], 2).cpu().numpy()          # so few are solved faster on the processor
            pace, pairs_ = state.pace + torch.as_tensor(np.linalg.solve(equations[..., :-1], equations[..., -1:])[..., 0], device=self.device), torch.cat(pairs_, -1)
            state = state._replace(silent=self.silence(pairs_, of_ones_all), own=self.update(state.own, times), nobody=((silent + 0.5) / (open_ + 1)).clamp(1e-4, 0.9999).float(), pace=pace.clamp(0.3, 3),
                                   spread=self.even(squares * state.spread ** 2, weight), common=self.even(common, known), others=(shared + 0.5) / (G + (SORTS + 1) / 2))
        (pull, bend), (score, both, post, deviations, doubt, chance, own, other, rivals, grown, expected, quiet, *state) = sums, best
        state = _State(*state)
        score, levels = score - 0.5 * (state.lift / LIFT).square().sum((1, 2)), deviations[..., :E]
        deviation = (levels * post).sum(2)
        kept = deviation[..., None].repeat(1, 1, 2 * self.L).scatter_(2, where, levels)          # for levels that were not looked at that of the others
        return dict(post=post, level=(asked.soup * post).sum(2), score=score, each=both, state=state._replace(deviation=kept, drift=deviations[..., E], lift=state.lift + (pull - state.lift / LIFT ** 2) / (bend + 1 / LIFT ** 2)), deviation=deviation, doubt=(doubt[..., :E] * post).sum(2), alone=chance, own=own, other=other, rivals=rivals, grown=grown, expected=expected * chance[:, None], quiet=quiet * chance[:, None])

    def _learn(self, seen: Tensor, now: Tensor, asked: _Asked, chance: Tensor, told: Tensor) -> tuple[Tensor, Tensor]:
        """Law of the levels over genes [V, grid], each counted with its ``chance`` [V, G], given what every gene says about its own level [V, G, E]: one bump of soup, and of own RNA either nothing or another bump, of leaks; from genes that a type can judge alone (``told`` [G]).  And how many of all would have their soup at every level of the grid, if they had any."""
        S, where = asked.S, asked.at.cpu().numpy() % self.L
        for _ in range(2):
            post = torch.softmax(seen + self._law(now, asked, told), 2)
            count, found = torch.einsum("svg,vge->sve", torch.stack([chance * told, torch.where(told, chance, 1.0)]).to(seen.dtype), post).double().cpu().numpy()
            soup, leak = [_bump(count[:, :S], ETA[where[:, :S]], 1.0)] if S else [], _bump(count[:, S + 1:], ETA[where[:, S + 1:]], OF_LEAKS)
            leak[:, 0] = count[:, S] + 0.5
            law = np.concatenate([*soup, leak], 1)
            now = torch.as_tensor(law / law.sum(1, keepdims=True), dtype=now.dtype, device=self.device)
        seats = np.zeros((len(count), self.L))
        np.put_along_axis(seats, where[:, :S], found[:, :S], 1)
        return now, torch.as_tensor(seats, dtype=now.dtype, device=self.device)

    def judge(self, rate: Tensor, t: _Tables, more: Tensor, rise: Tensor, amount: Tensor | float, kind: Tensor, post: Tensor, under: Tensor, expected: Tensor, usual: tuple[Tensor, Tensor] | None, pace: Tensor, spread: Tensor, deviation: Tensor, doubt: Tensor, rounds: int = 3) -> tuple[Tensor, Tensor, Tensor]:
        """More types [B, G] against known levels: chance that they do not make the gene; that they show foreign RNA only; and the part of their rate that is foreign.

        ``more``, ``rise``, ``amount``: as for ``tables``.  ``under`` [G]: soup under leaks, relative to the reference.  ``deviation`` [G] of every gene's exponent in all types alike, and the variance of its error (``doubt``).
        ``expected`` [B, G]: the first of these chances, as far as others tell: relatives, or for a state its type.  How far
        that can be relied on is learned.  ``usual``, for states: what they would show if they made as much of the gene, for
        their depth, as their type does (log, relative to the reference [B, G]), and the likelihood of every rate relative to
        that [B, G, J].  A state that makes what its type makes makes about as much of it; how nearly is learned, too.
        """
        K, S, q, more = len(self.pieces), t.asked.S, post, more.float()[..., None]
        begin = torch.tensor([0.05, 0.95], device=self.device)
        silent, others = begin.expand(len(kind), K, 2), torch.stack([1 - expected, expected])
        grown = torch.exp(self.strays(t.exponent - t.slope * (pace.float()[:, None, None] + deviation.float()[:, None]), t.error + t.slope ** 2 * doubt.float()[:, None], spread.float()[:, None, None]))
        soup, leak = amount * (t.asked.soup + (t.asked.leak > 0) * under[:, None]), self.risen(rise, t.asked) * t.asked.leak
        foreign = (soup + more) / (torch.maximum(soup, leak) + more)           # part of what a silent type shows
        shows = torch.exp(t.level) * q
        s, of = shows.sum(-1), self.of_kind(kind, torch.ones_like(expected))
        ways = [(rate, t.where, self.pieces)] if usual is None else [(usual[1], t.where + usual[0][..., None] / STEP, self.near), (rate, t.where, self.pieces)]          # own RNA if the type makes the gene, and if it does not
        weights = [torch.full((len(kind), K, pieces.shape[1]), 1.0 / pieces.shape[1], device=self.device) for *_, pieces in ways]
        for it in range(rounds + 1):
            densities = [self.density(w, kind, pieces) for w, (*_, pieces) in zip(weights, ways)]
            above = [self._from(r * density, where, t.blur, S).clamp(min=1e-30) for (r, where, _), density in zip(ways, densities)]
            o = torch.stack([(a * grown * q).sum(-1) for a in above]).expand(2, -1, -1)          # [others, B, G]
            chance = torch.gather(silent, 1, kind[..., None].expand(-1, -1, 2)).permute(2, 0, 1) * others
            makes = (others - chance) * o
            total = (chance.sum(0) * s + makes.sum(0)).clamp(min=1e-30)
            p = chance.sum(0) * s / total
            if it == rounds:
                break
            silent, every = (torch.einsum("bgk,rbg->bkr", of, v) for v in (chance * s / total, (chance * s + makes) / total))
            silent = ((silent + begin) / (every + 1)).clamp(1e-4, 0.9999)
            weights = [self.update(w, self.speak(r, density, self.of_kind(kind, m / total), pieces)) for w, (r, _, pieces), density, m in zip(weights, ways, densities, makes if len(ways) == 2 else [makes.sum(0)])]
        parts = [(self._from(r * density * torch.exp(-self.x), where, t.blur, S) * torch.exp(self.last - STEP * where) / a).clamp(0, 1) for (r, where, _), density, a in zip(ways, densities, above)]          # level over all that is shown
        parts = torch.stack([(part * foreign * a * grown * q).sum(-1) for part, a in zip(parts, above)]).expand(2, -1, -1) / o.clamp(min=1e-30)
        only, leaks = p * shows[..., :S].sum(-1) / s.clamp(min=1e-30), p * (shows * foreign)[..., S:].sum(-1) / s.clamp(min=1e-30)
        return p.double(), only.double(), (only + leaks + (makes / total * parts).sum(0)).double().clamp(0, 1)


# --------------------------------------------------------------------------- single droplets
SHARES = np.exp(np.linspace(math.log(0.004), math.log(0.8), 11))       # share of a droplet that a second lineage may hold
AMOUNTS = np.exp(np.linspace(math.log(0.25), math.log(4.0), 9))        # soup in a droplet, relative to the average one


def _makers(types: _Types, main: list[int]) -> tuple[Tensor, Tensor]:
    """Highest rate of every gene among these types, per droplet and per molecule of the droplet (one standard deviation on the safe side)."""
    rate = ((types.Y[main] - torch.sqrt(types.Y[main])) / types.n[main][:, None]).clamp(min=0)
    return rate.max(0).values, (rate / types.depth[main][:, None]).max(0).values


def _second_lineages(blocks: Blocks, types: _Types, main: list[int], depth: Tensor, level: Tensor, exchange: Tensor, silent: Tensor, rest: Tensor, expected: Tensor) -> tuple[Tensor, Tensor, Tensor]:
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
    soup_total = (unmade @ level)[types.type_of] * expected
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
            soup = level[g] * expected[r]
            m = (soup + exchange[c, g] * depth[r] + rest[c, g] * types.rel[r]).clamp(min=1e-9)
            th, e = types.theta[g], types.odd[c, g]
            usual = torch.exp(torch.lgamma(y + th) - torch.lgamma(th) - torch.lgamma(y + 1) + y * torch.log(m / (th + m)) - th * torch.log1p(m / th))
            start = (ODD_FOLD * m).clamp(min=1.5)
            stray = (e * torch.where(y > start, start / y ** 2, torch.zeros_like(y))).float()[:, None]
            usual = ((1 - e) * usual).float()[:, None]
            more = (profile[:, g].T[:, :, None] * (share[None] * depth[r].float()[:, None])[:, None]).reshape(len(r), K * F)
            more = torch.cat([soup.float()[:, None] * (amount[None] - 1), more], 1)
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
    return chance, molecules, ((p[:, :A] * amount.double()).sum(1) + chance) * expected


# --------------------------------------------------------------------------- molecules swapped between droplets
@cache
def _given_swapped() -> tuple[np.ndarray, np.ndarray]:
    """Law of a type's share of other cells' RNA [swapped share r, share of the type]: if it is swapped molecules only, up to SWAP_DIFFER, and if there is anything on top of them (r + m, any m on the grid)."""
    K, x = len(FOREIGN), np.log(FOREIGN[1:])
    only = np.zeros((K, K))
    only[0, 0] = 1.0
    only[1:, 1:] = np.exp(-0.5 * ((x[None] - x[:, None]) / SWAP_DIFFER) ** 2)
    at = np.interp(FOREIGN[:, None] + FOREIGN[None, 1:], FOREIGN, np.arange(K))
    low = np.minimum(at.astype(int), K - 2)
    more = np.stack([np.bincount(i, 1 - (v - i), K) + np.bincount(i + 1, v - i, K) for i, v in zip(low, at)]) / (K - 1)
    return only / only.sum(1, keepdims=True), more


def _swapped_shares(curves: np.ndarray, soup: np.ndarray) -> tuple[list[float], float]:
    """Share of swapped molecules in every main type and in the average one.  Where there is soup they are as likely as not; without soup nothing tells them from leaks, and there are none.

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
    law = law[:, 1:] + np.log(_swap_law()[1:])
    p = np.exp(law - np.logaddexp.reduce(law, None))                           # of every r, if there is any, and of how many types hold more
    swapped = ((1 - share) * 0.9 * (like * FOREIGN) @ only.T + (share * above + odd) * FOREIGN) / each
    claim = float(soup.max() > 0)
    return (claim * np.einsum("mtr,mr->t", swapped[:, :, 1:], p)).tolist(), float(claim * p.sum(0) @ FOREIGN[1:])


# --------------------------------------------------------------------------- one sample
STRAY = 0.05, 0.1, 0.2, 0.3                 # how far a gene's soup may differ from type to type; the likeliest is taken
FINER = 8                       # steps of the next grid in a quarter (log), which is about how well a type can tell its share
FOREIGN = np.r_[0.0, 0.0005 * np.exp(0.25 / FINER * np.arange(30 * FINER + 1))]            # share of a type's depth that is other cells' RNA: 0, or 0.05 to 90 %
COARSE = [0, *range(3 * FINER, len(FOREIGN), 3 * FINER)]     # every so many of them: steps of a factor 2
MORE = (np.arange(10) + 0.5) / 10           # share of the types that hold second or misfiled cells besides swapped molecules: anything is as likely
ROUNDS = 5                      # of fitting at once; what is compared at last is fitted until that many more add less than half a unit of log likelihood
LOOSE = 0.4, 0.6, 0.8              # grid of how far leaks stray from type to type (log units): own expression differs from type to type; what is the same share of a gene everywhere is foreign
MISFILED = 0.0, 0.25, 0.5, 1.0              # grid of how far the RNA that second and misfiled cells bring into a type strays from the profile of all cells, and from its growth with depth: not at all if all types hold the same, much where types are cut out of a continuum
SORTS = 2                       # of own RNA, besides that which only some types make
ALIKE = 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8      # grid of how far types stray (log units) in genes that all of them make alike


def _swap_law() -> np.ndarray:
    """Law on FOREIGN of the share of swapped molecules."""
    p = np.exp(-0.5 * (np.log(FOREIGN[1:] / SWAP_CENTRE) / SWAP_SPREAD) ** 2)
    return np.r_[0.0, p / p.sum()]


def _shifted(H: Tensor, steps: int) -> Tensor:
    """The law of the soup's levels, moved."""
    there, H = H.sum(), torch.nn.functional.pad(H, (steps, -steps)) + 1e-9
    return H / H.sum() * there


def _shares_law(foreign: list[int], i: int | None = None, shares: np.ndarray | None = None) -> np.ndarray:
    """Log prior of the types' shares of other cells' RNA, whether molecules were swapped or not (even odds).  With ``i``: if type i held each of these ``shares`` instead."""
    total, each = _with_swapped(foreign), _law_of_a_share()
    return np.logaddexp.reduce(total if i is None else total[..., None] - each[:, :, [foreign[i]]] + each[:, :, shares], (0, 1))


def _peak(near: np.ndarray, good: np.ndarray) -> np.ndarray:
    """The best share [V, types], given how ``good`` three are [V, types, 3], the present one and one on each side (``near``): where the parabola through them has its peak, at most twice as far away; if it has none, or there is nothing on one side, the best of the three."""
    (now, below, above), (at, low, high) = np.moveaxis(good, 2, 0), np.moveaxis(near, 2, 0)
    bend = np.minimum(below - 2 * now + above, -1e-9)
    peak = at + np.round(FINER * np.clip(0.5 * (below - above) / bend, -2, 2)).astype(int)
    inside = (below - 2 * now + above < -1e-9) & (low > 0) & (low < at) & (at < high)
    return np.where(inside, np.clip(peak, 1, len(FOREIGN) - 1), np.take_along_axis(near, good.argmax(2)[..., None], 2)[..., 0])


@cache
def _law_of_a_share() -> np.ndarray:
    """Log prior of a type's share, given how many of the types hold MORE than swapped molecules, and every share of those [MORE, r, share].

    The best point of a type's curve stands for all of it, FINER steps: a type that holds swapped molecules only pays nothing for its share.
    """
    (only, more), share = _given_swapped(), MORE[:, None, None]
    return np.log(0.9 * ((1 - share) * only / only.max(1, keepdims=True) + FINER * share * more) + 0.1 * FINER / len(FOREIGN))


def _with_swapped(foreign: list[int]) -> np.ndarray:
    """Log prior of these shares together with how many of the types hold MORE than swapped molecules, and every share of those [MORE, r]."""
    return np.log(0.5 * np.eye(1, len(FOREIGN))[0] + 0.5 * _swap_law() + 1e-300) - math.log(len(MORE)) + _law_of_a_share()[:, :, foreign].sum(2)


def _beyond(foreign: list[int], shares: Tensor) -> Tensor:
    """What part of these ``shares`` [B] of other cells' RNA is more than the swapped molecules that all types hold, given the types' shares, if molecules were swapped."""
    p = np.exp(_with_swapped(foreign)[:, 1:])
    return (1 - float(p.sum(0) @ FOREIGN[1:] / p.sum()) / shares.clamp(min=1e-9)).clamp(min=0)


def _mean_profile(share: Tensor, bulk: Tensor, Y: Tensor) -> Tensor:
    """The profile ``bulk`` of all cells, or the mean over types (rows of molecules ``Y``) each of which counts by a power of its RNA, 0 (all alike) to 3/4: that which is nearest to the profile ``share``."""
    part, P = Y.sum(1) / Y.sum(), Y / Y.sum(1, keepdim=True).clamp(min=1e-12)
    weight = part ** (torch.arange(4, dtype=F64, device=Y.device)[:, None] / 4)
    means = torch.cat([bulk[None], weight / weight.sum(1, keepdim=True) @ P]).clamp(min=1e-30)
    return means[(torch.log(means) @ share).argmax()]


def _held_share(says: Tensor) -> float:
    """Share of the genes that the soup holds, given how much better each of them is explained if it does (log likelihood ratio)."""
    share = (torch.arange(100, dtype=F64, device=says.device) + 0.5)[:, None] / 100
    law = torch.logaddexp(torch.log1p(-share), torch.log(share) + says.double()).sum(1)
    return float(torch.softmax(law, 0) @ share[:, 0])


class _Given(NamedTuple):
    """What explanations side by side [V] expect, all with soup or all without."""
    asked: _Asked
    stray: tuple[Tensor, ...]       # three of [V, 1, 1, 1]
    blur: tuple[Tensor, Tensor]     # [V, 1, E, E] of soup and of leaks
    mixed: tuple[Tensor, ...]       # [V, B, shares], [V, B], [V, B, shares]: how genes follow depth (see ``_Growth``)
    more: tuple[Tensor, Tensor]     # [V, B, G] RNA of other cells: swapped, and brought by second and misfiled cells
    rise: Tensor                    # [V, 2, B]
    state: _State


class _Search:
    """The search for the soup in one set of types: how much of every gene, and what differs from type to type.

    An explanation (``model``) holds, for every type, the share of ``foreign`` RNA that grows with its droplets' depth (index
    into FOREIGN), which is molecules swapped between droplets, at the same share in all types, and on top of them second and
    misfiled cells; for the sample, how far the levels of soup, and of leaks, ``stray`` from type to type; ``kappa``; and the ``state`` it was fitted to.

    Every gene may instead be of another sort, that of own RNA which no type lacks: every type makes it at a rate of its own, or
    all of them make it alike.  What is ``typical`` of the latter is learned once, without soup, and holds for all explanations:
    such genes would else be taken for a lot of soup.

    ``before``: an earlier search in the same types, whose explanations are where this one starts.
    ``kind``: which (type, gene) pairs may prove soup (``_kind``), of all ``kinds``.  The soup has the profile ``share``: that of
    the empty droplets, if there are any (``empties``: if they were counted).  Swapped RNA has the profile of all cells (``bulk``); of genes that
    only the soup clearly holds (``outside``) it may have more.  ``counted``: evidence that the values are counts of molecules.
    """

    def __init__(self, types: _Types, main: list[int], kinds: Tensor, kind: Tensor, bulk: Tensor, bulk_depth: float, share: Tensor, outside: Tensor, genes: int, empties: bool, counted: float, before: "_Search | None" = None):
        self.types, self.main, self.kinds, self.kind, self.bulk_depth, self.outside = types, main, kinds, kind, bulk_depth, outside
        self.empties, self.counted = empties, counted
        self.profile = torch.where(outside, share, bulk)                       # everything is measured against it
        self.others = (types.Y.sum(0) - types.Y[main]) / types.Y.sum()         # [types, genes]: RNA of all other types, by its share of all RNA: what is foreign to a type and can be told from its own
        self.swapped = torch.where(outside, torch.sqrt(share * bulk), bulk)    # of RNA of other cells.  What only the soup clearly holds is from cells that were not given, whose molecules are swapped, too, or was lost by those that were: its share is between that of the soup and that of the cells
        self.shift = torch.round(torch.log(share.clamp(min=1e-30) / self.profile) / STEP).long()          # by how many steps the profile of the soup lies above that of all cells
        self.cells = torch.round(torch.log(_mean_profile(share, bulk, types.Y[main]) / self.profile) / STEP).long()          # without soup, RNA in proportion to depth is the cells' own, which knows nothing of the empty droplets: of their profile it may have what a plain mean over the types has, not that of one rare type which itself is mostly soup
        self.levels, self.reference = _Levels(9.0, types.device), bulk_depth * self.profile
        self.foreign = torch.as_tensor(FOREIGN, dtype=F64, device=types.device)
        self.vague = torch.where(outside, 0.5 * torch.log(share / bulk), SWAP_KNOWN).float()          # how well this profile is known, gene by gene
        self.measured = (*types.measured(main), types.flattened()[main])
        tells = ~outside | (kind == 2).any(0)                                  # what only the soup clearly holds may still be made by every cell, as mitochondrial RNA: how much soup there is, other genes say
        if not bool((types.Y[main].sum(0) * tells > 0).any()):
            tells = torch.ones_like(tells)
        count = types.Y[main].sum(0) * tells
        value = share * tells * ((self.kind > 0) * types.n[main][:, None]).sum(0)           # soup molecules that types show which may not make the gene
        best = torch.zeros_like(count, dtype=torch.bool)
        best[torch.argsort(-value)[:genes // 2]] = True                        # half of them tell most about the soup, half about how own RNA grows
        best[torch.argsort(-(count * ~best))[:genes - genes // 2]] = True
        self.best_genes = torch.nonzero(best & (count > 0))[:, 0]
        self.levels.kin = before.levels.kin if before else _relatives(_alikeness(types.rate[main] / types.depth[main][:, None]))
        self._known, self.paid, self.shallowest, self.abreast = {}, {}, float(types.depth[main].min()), ABREAST if types.device.type == "cuda" else 1
        self._use(self.best_genes)
        self._without(before)

    def _use(self, g: Tensor | slice) -> None:
        """Which genes the following steps are about."""
        self.g, reference = g, self.reference[g]
        self.rates = self.levels.rates(self.types.Y[self.main][:, g], self.types.n[self.main], reference)
        self.rate_basis = self.rates[0] @ self.levels.pieces[0].T
        self.follow = tuple(v[:, g] for v in self.measured)
        self.foreign_rna = self.swapped[g] / reference, self.others[:, g] / reference          # what one molecule of other cells adds to every gene, relative to the reference: swapped, or brought by whole cells

    @property
    def rise(self) -> Tensor:
        """How much more of the typical gene a type shows than the average droplet [types]: a few genes that make up much of its RNA do not count."""
        rise, n = torch.exp((self.typical.offset + self.typical.rest).double() * STEP), self.types.n[self.main]
        return rise * n.sum() / (rise @ n)

    def _anew(self, state: _State) -> _State:
        """A state for other genes than those it was fitted to."""
        G = len(self.reference[self.g])
        return state._replace(deviation=torch.zeros((G, 2 * self.levels.L), device=self.types.device), drift=torch.zeros(G, device=self.types.device), seats=torch.ones_like(state.seats))

    def _without(self, first: "_Search | None") -> None:
        """The best explanation without soup (``none``), and with it what is typical of the genes that all types make alike."""
        levels, depth, rate = self.levels, self.types.depth[self.main], self.rates[0]
        flat = lambda n, sum_=1.0: torch.full((n,), sum_ / n, dtype=F64, device=depth.device)
        if first is None:
            self.typical = _Alike(torch.round(torch.log(depth / self.bulk_depth) / STEP).long(), 0 * depth, flat(len(ALIKE)), _bell(levels.eta.double(), 0.5))
            state = levels.begin(levels.law(_bell(levels.eta + 4.0, 1.5)), self._follow(0.0, 0.0)[1], len(self.best_genes))
            none = dict(stray=(STRAY[2], LOOSE[0], MISFILED[1]), kappa=0.0, foreign=[0] * len(self.main), state=state)
        else:
            self.typical, none = first.typical, first.none | dict(state=self._anew(first.none["state"]))
        self.alike = levels.alike(rate, self.typical)[0]
        for wide in (True, False)[first is not None:]:
            none, = self._by_type(self._fit([none | dict(state=none["state"]._replace(others=flat(SORTS, 0.75)))], 8, [0.0]), [0.0], wide)
            before = -math.inf
            while True:                                                        # what is typical of genes is learned along
                none, = self._fit([none], ROUNDS, [0.0])
                if not self._score(none) > before + 1:
                    break
                before, self.typical = self._score(none), levels.alike(rate, self.typical, none["other"][0], self.types.Y[self.main], torch.log(depth / self.bulk_depth))[1]
                self.alike = levels.alike(rate, self.typical)[0]
            self.none = none = self._loosened(none, 0.0)

    def _follow(self, load: float, kappa: float) -> tuple[Tensor, ...]:
        """How genes follow depth if droplets hold ``load`` soup molecules, and ``kappa`` of the depth's variance is capture efficiency."""
        if (load, kappa) not in self._known:
            self._known[load, kappa] = tuple(v[self.main] for v in self.types.mixing(load, kappa))
        return self._known[load, kappa]

    def _more(self, i: Tensor, foreign: np.ndarray, all_: np.ndarray) -> tuple[Tensor, Tensor]:
        """RNA of other cells in droplets of the types ``i`` [B] that hold the share ``foreign`` [V, B] of it, relative to the reference [V, B, G]: molecules swapped in, as ``all_`` types' shares [V, types] tell, and what second and misfiled cells bring, which has the profile of the cells."""
        share, (swapped, others) = self.foreign[torch.as_tensor(foreign, device=i.device)], self.foreign_rna
        amount, brought = self.types.depth[self.main][i] * share, torch.stack([_beyond(one, v) for one, v in zip(all_.tolist(), share)])
        return (amount * (1 - brought))[..., None] * swapped, (amount * brought)[..., None] * others[i]

    def _given(self, models: list[dict], loads: list[float]) -> _Given:
        """What these explanations expect, all with soup or all without; and the levels at which all of them are looked at."""
        side = lambda parts: tuple(torch.stack(v) for v in zip(*parts))
        state, foreign, soup = _State(*side(model["state"] for model in models)), np.array([model["foreign"] for model in models]), loads[0] > 0
        asked = self.levels.asked(state.load, (self.shift if soup else self.cells)[self.g], soup, state.seats, torch.tensor([model["stray"][1] == LOOSE[-1] for model in models], device=state.load.device))
        stray = torch.tensor([model["stray"] for model in models], dtype=torch.float32, device=asked.at.device).T[..., None, None, None]
        return _Given(asked, tuple(stray), tuple(v[:, None] for v in side(self.levels.blurs(model["stray"], asked) for model in models)), side(self._follow(load, model["kappa"]) for model, load in zip(models, loads)),
                      self._more(torch.arange(len(self.main), device=asked.at.device), foreign, foreign), self.rise * torch.exp(state.lift), state)

    def _tables(self, given: _Given, of: Tensor | slice = slice(None), rates: tuple | None = None) -> _Tables:
        """What these explanations expect every type to show, or these types."""
        growth = _Growth(*(v[of] for v in self.follow), *(v[:, of] for v in given.mixed))
        return self.levels.tables(rates or self.rates, given.stray, given.blur, growth, given.more, self.vague[self.g], given.state.pace[:, of], given.state.spread[:, of], given.asked, given.rise[..., of])

    def _abreast(self, work: Callable, models: list[dict], loads: list[float], size: int) -> list:
        """What ``work`` makes of these explanations, done at once for ``size`` of them if their levels are of the same sorts."""
        done, sorts = [None] * len(models), {}
        for v, model in enumerate(models):
            sorts.setdefault(len(model["state"].load), []).append(v)
        for group in (same[i:i + size] for same in sorts.values() for i in range(0, len(same), size)):
            for v, one in zip(group, work([models[v] for v in group], [loads[v] for v in group])):
                done[v] = one
        return done

    def _fit(self, models: list[dict], rounds: int, loads: list[float], learn: bool = True) -> list[dict]:
        """These explanations fitted, each from its ``state`` on, and the ``total`` of soup molecules in an average droplet that they come to."""
        def work(models: list[dict], loads: list[float]) -> list[dict]:
            given = self._given(models, loads)
            found, asked = self.levels.fit(self.rates[0], self._tables(given), self.kind[:, self.g], rounds, given.state, self.alike, learn, rate_basis=self.rate_basis), given.asked
            total, score, state = self._total(asked, found), found.pop("score").tolist(), found.pop("state")
            return [model | {name: value[v] for name, value in found.items()} | dict(score=score[v], total=total[v], state=_State(*(value[v] for value in state)), asked=asked._replace(soup=asked.soup[v], leak=asked.leak[v], at=asked.at[v], own=asked.own[v])) for v, model in enumerate(models)]

        return self._abreast(work, models, loads, self.abreast)

    def _total(self, asked: _Asked, found: dict) -> list[float]:
        """Soup molecules in an average droplet: those that genes show which tell; and of all others as many as the typical gene has for its share of the soup's profile.  A few genes may hold most of the soup."""
        S, alone, g = asked.held, found["alone"], self.g
        if not S:
            return [0.0] * len(alone)
        count = torch.einsum("vg,vge->ve", alone * (self.kind[:, g] > 0).any(0), found["post"][..., :S].double())
        centre, width = _middle(count.cpu().numpy(), ETA[asked.at[:, :S].cpu().numpy()])
        usual = self.reference * torch.exp(self.shift * STEP)
        shown, rest = (self.reference[g] * (alone * found["level"]).double()).sum(1), usual.sum() - (usual[g] * alone).sum(1)
        return (shown.cpu().numpy() + rest.cpu().numpy() * np.exp(centre + width ** 2 / 2)[:, 0]).tolist()

    def _settled(self, models: list[dict], loads: list[float], learn: bool = True, before: list[float] | None = None) -> list[dict]:
        """Explanations once more rounds of fitting add nothing to what they had ``before``."""
        models, before, left = [*models], before or [-math.inf] * len(models), [*range(len(models))]
        while left:
            fits, once = self._fit([models[v] for v in left], ROUNDS, [loads[v] for v in left], learn), []
            for v, fit in zip(left, fits):
                once += [v] * (fit["score"] > before[v] + 0.5)
                if fit["score"] > before[v]:
                    models[v], before[v] = fit, fit["score"]
            left = once
        return models

    def _score(self, model: dict) -> float:
        """Log likelihood and log prior.  No droplet holds more soup than molecules, so there is no more of it than the shallowest type is deep."""
        return model["score"] + float(_shares_law(model["foreign"])) - 1e4 * max(math.log(max(model["total"], 1e-9) / self.shallowest), 0.0)

    def _by_type(self, models: list[dict], loads: list[float], wide: bool = False, curves: bool = False) -> list[dict] | list[np.ndarray]:
        """The share of other cells' RNA in every explanation, a few types at a time, the others held: small steps from where it is, or (``wide``) first any share.

        Returns the explanations, or (``curves``) without changing them what every type says about every share: log likelihood [types, FOREIGN].
        """
        return self._abreast(lambda *some: self._shares(*some, wide, curves), models, loads, 1 if wide or curves else self.abreast)

    def _shares(self, models: list[dict], loads: list[float], wide: bool, curves: bool) -> list:
        """The same, for all of them at once."""
        levels, kind, V, K, given = self.levels, self.kind[:, self.g], len(models), len(FOREIGN), self._given(models, loads)
        shares, rivals, every = np.array([model["foreign"] for model in models]), torch.stack([model["rivals"] for model in models], 1)[:, :, None], torch.arange(V, device=kind.device)[:, None]
        state, asked, t, silent, own = given.state, given.asked, self._tables(given), given.state.silent.clone(), given.state.own.clone()
        law, deviation = levels._law(state.load, asked, (kind > 0).any(0))[:, None], state.deviation.gather(2, (asked.at + 2 * levels.L - state.load.shape[1])[:, None].expand(-1, kind.shape[1], -1))
        nobody, chances = state.nobody[:, None, None, None] * (kind == 0).any(0).float()[:, None] * asked.foreign, levels.chances(silent, kind)
        says, _, pull, bend, _ = levels.seen(self.rates[0], t, t.slope, kind, own, state.pace, state.spread, deviation)
        makes = levels.together(says, levels.heard(says, chances), says[1].sum(1, keepdim=True) - says[1], chances, nobody)[1][0].sum(0)
        pull, bend = makes * pull, makes * bend

        pieces0, K_kinds, P_pieces, J_grid = levels.pieces[0], levels.pieces.shape[0], levels.pieces.shape[1], levels.pieces.shape[2]

        def attempt(types: Tensor, variants: np.ndarray, s: Tensor, o: Tensor, rounds: int) -> tuple:
            """How good the shares ``variants`` [V, types, n] are after so many rounds of fitting from one state, and for every type the best one, its state, and what it says.  They are only compared with each other: a state that was fitted longer is always the better one."""
            T, n = variants.shape[1:]
            B_v, G_v = T * n, kind.shape[1]
            row = torch.arange(T, device=types.device).repeat_interleave(n)
            of, share = types[row], variants.reshape(V, -1)
            k, s, o = kind[of], s[:, row], o[:, row]
            rates_t = (None, *(v[of] for v in self.rates[1:]))
            rate_base_t = self.rates[0][types]                                 # [T, G, J] zero-copy across n!
            rtot_t = self.rate_basis[types]                                    # [T, G, P] zero-copy across n!
            heard, rest, pulls, bends = levels.heard(says, levels.chances(silent, kind))[:, :, of], says[1].sum(1, keepdim=True) - says[1][:, of], pull.sum(1, keepdim=True) - pull[:, of], bend.sum(1, keepdim=True) - bend[:, of]
            t = self._tables(given._replace(more=self._more(of, share, shares)), of, rates_t)
            # Loop-invariant across all rounds+1 iterations: follows, where-prep, one-hot kind, and scratch buffers!
            far_inv, pull_inv, bend_inv = levels.follows(t, t.slope, state.pace[:, of], state.spread[:, of], deviation)
            far_E = far_inv[..., :t.level.shape[-1]]
            left, right, w0, w1 = _read_prep(t.where, J_grid, rate_base_t.dtype)
            one_hot_k = torch.nn.functional.one_hot(k, K_kinds).to(rate_base_t.dtype)
            flat_idx = (torch.arange(V, device=types.device)[:, None, None] * (B_v * K_kinds)
                        + torch.arange(B_v, device=types.device)[None, :, None] * K_kinds
                        + k[None]).reshape(-1)
            scan = rate_base_t.new_empty((V, B_v, G_v, J_grid))
            lo = rate_base_t.new_empty(t.where.shape)
            hi = rate_base_t.new_empty(t.where.shape)
            for it in range(rounds + 1):
                basis_j = torch.matmul(o, pieces0).reshape(-1, J_grid)
                torch.index_select(basis_j, 0, flat_idx, out=scan.view(-1, J_grid))
                scan.view(V, T, n, G_v, J_grid).mul_(rate_base_t[None, :, None, :, :]).cumsum_(-1)
                from_val = levels._strayed(_read_prepared(scan, left, right, w0, w1, lo, hi), t.blur, t.asked.S).clamp(min=1e-30)
                mine = torch.stack([torch.log(from_val) + far_E, t.level])
                seen, pairs, *_ = levels.together(mine, heard, rest, levels.chances(s, k), nobody)
                makes = pairs[0].sum(0)
                pull_, bend_ = makes * pull_inv, makes * bend_inv
                seen = levels.deviates(seen, pulls + pull_, bends + bend_, state.common[:, None, None, None], deviation[:, None])[0]
                both, other = levels.either(torch.logsumexp(law + seen, 3), rivals, state.others)
                if it < rounds:
                    pairs = (pairs * (torch.softmax(law + seen, 3) * (1 - other.sum(0)).clamp(min=0).to(seen.dtype)[..., None])).sum(-1)
                    own_bg = torch.index_select(o.reshape(-1, P_pieces), 0, flat_idx).view(V, T, n, G_v, P_pieces)
                    norm_bg = (rtot_t[None, :, None, :, :] * own_bg).sum(-1).clamp(min=1e-30).view(V, B_v, G_v)
                    w_sp = (pairs[0].sum(0) / norm_bg).view(V, T, n, G_v)
                    times_c = torch.matmul((w_sp[..., None] * one_hot_k.view(T, n, G_v, K_kinds)[None]).transpose(3, 4), rtot_t[None, :, None, :, :]).reshape(V, B_v, K_kinds, P_pieces)
                    s, o = levels.silence(pairs, one_hot_k), levels.update(o, times_c)
            fits = both.sum(2).view(V, T, n).cpu().numpy()
            prior = np.stack([[_shares_law(now, i, v) for i, v in zip(types.tolist(), one)] for now, one in zip(shares.tolist(), variants)])
            at = np.argmax(fits + prior, 2) + n * np.arange(T)
            best = torch.as_tensor(at, device=of.device)
            return fits, fits + prior, np.take_along_axis(share, at, 1), s[every, best], o[every, best], mine[:, every, best], pull_[every, best], bend_[every, best]

        found = []
        for types in torch.arange(len(self.main), device=kind.device).split(1 if curves else TOGETHER):
            i, s, o = types.cpu().numpy(), silent[:, types], own[:, types]
            open_ = torch.full_like(s, 0.5), 0.5 * o + 0.5 / o.shape[3]        # neither for silence nor against it: a type that is thought to make all genes would never find out that it makes none
            if curves:                                                         # every other share, and those next to the likeliest
                at = np.unique(np.r_[0:K:2 * FINER, (shares[0, i[0]] + FINER * np.arange(-1, 2)).clip(0, K - 1)])
                found.append(np.interp(np.arange(K), at, attempt(types, at[None, None], *open_, 5)[0][0, 0]))
                continue
            if wide:
                _, _, share, s_, o_, *_ = attempt(types, np.concatenate([np.tile(COARSE, (V, len(i), 1)), shares[:, i, None]], 2), *open_, 5)
                moved = torch.as_tensor(share != shares[:, i], device=types.device)[..., None, None]
                shares[:, i], s, o = share, torch.where(moved, s_, s), torch.where(moved, o_, o)
            near = np.clip(shares[:, i, None] + FINER * np.array([0, -1, 1]), 0, K - 1)
            _, good, _, silent[:, types], own[:, types], says[:, :, types], pull[:, types], bend[:, types] = attempt(types, near, s, o, 3)
            shares[:, i] = _peak(near, good)
        return [np.stack(found)] if curves else [model | dict(foreign=shares[v].tolist(), state=model["state"]._replace(silent=silent[v], own=own[v])) for v, model in enumerate(models)]

    def _loosened(self, best: dict, load: float) -> dict:
        """The best of this explanation and those whose leaks, or misfiled cells, stray a little less or more."""
        (first, leak, mixed), two = best["stray"], load == 0 and len(best["state"].load) > self.levels.L
        near = lambda grid, now: [far for far in grid[max(int(np.abs(np.array(grid) - now).argmin()) - 1, 0):][:3] if far != now]
        other = [(first, far, mixed) for far in near(LOOSE, leak)] + [(first, leak, far) for far in near(MISFILED, mixed)] + [(far, leak, mixed) for far in near(LOOSE, first)] * two
        return max([best, *self._fit([best | dict(stray=stray) for stray in other], 5, [load] * len(other))], key=self._score)

    def _settle(self, models: list[dict], wide: bool = False, hold: bool = False) -> list[dict]:
        """Everything but the load, and unless it is held the load."""
        return self._after(self._by_type(models, [model["total"] for model in models], wide), hold)

    def _after(self, models: list[dict], hold: bool = False) -> list[dict]:
        """Explanations fitted once the types' shares of other cells' RNA have changed."""
        models = self._fit(models, 6, [model["total"] for model in models], learn=not hold)
        return models if hold else self._fit(models, 4, [model["total"] for model in models])

    def _turned(self, model: dict, load: float, kappas: list[float]) -> tuple[list[dict], list[float]]:
        """This explanation with other ``kappas``, and as much of the soup traded for swapped molecules that foreign RNA is as much as now in every type, and grows as fast with depth: only the soup's part 1 - kappa does not grow.  Where to start from, and the amounts of soup."""
        turned, loads, (H, leak) = [], [], model["state"].load.reshape(2, -1)
        for kappa in kappas:
            steps = round(math.log((1.05 - model["kappa"]) / (1.05 - kappa)) / STEP)
            shares = FOREIGN[model["foreign"]] - load * math.expm1(steps * STEP) / self.types.depth[self.main].cpu().numpy()
            foreign = np.abs(np.log(shares.clip(min=1e-9))[:, None] - np.log(FOREIGN.clip(min=FOREIGN[1] / 2))).argmin(1).tolist()
            turned.append(model | dict(kappa=kappa, foreign=foreign, state=model["state"]._replace(load=torch.cat([_shifted(H, steps), leak]))))
            loads.append(load * math.exp(steps * STEP))
        return turned, loads

    def start(self) -> dict:
        """A first explanation with soup: own RNA as it is without, but every type may lack any gene; little soup or much, that follows the capture of droplets or not; or with any share of other cells' RNA that all types hold alike: in one type alone it often helps only if the others hold it, too."""
        state, stray = self.none["state"], (STRAY[2], *self.none["stray"][1:])
        state = state._replace(silent=torch.full_like(state.silent, 0.5), nobody=torch.full_like(state.nobody, 0.5), seats=torch.ones_like(state.seats), others=torch.full_like(state.others, 0.75 / SORTS))
        law = lambda centre: self.levels.law(_bell(self.levels.eta - centre, 1.0), self.none["state"].load)
        first = [(kappa, centre, 0) for kappa in (0.0, 0.5) for centre in (-5.5, -3.0)] + [(0.0, -3.0, share) for share in range(2 * FINER, len(FOREIGN), 2 * FINER)]
        tried = self._fit([dict(stray=stray, kappa=kappa, foreign=[share] * len(self.main), state=state._replace(load=law(centre))) for kappa, centre, share in first], 8, [self.bulk_depth * math.exp(centre) for _, centre, _ in first], learn=False)
        tried = self._fit(tried, 4, [model["total"] for model in tried])
        best = max(self._settle(sorted(tried, key=self._score)[-2:], True), key=self._score)
        return best | dict(load=best["total"])

    def _best_of(self, name: str, options: int, models: list[dict]) -> dict:
        """The best of explanations that differ in one parameter, and what soup has to pay for it (``paid``): the share of all its ``options`` that the data leave open."""
        scores = np.array([self._score(m) for m in models])
        self.paid[name] = math.log(options) - float(np.logaddexp.reduce(scores - scores.max()))
        return models[int(scores.argmax())]

    def refine(self, best: dict) -> dict:
        """The best explanation in reach of this one."""
        best = self._fit([best | dict(state=self._anew(best["state"]))], 5, [best["load"]])
        best = max(self._after([one for wide in (False, True) for one in self._by_type(best, [best[0]["total"]], wide)]), key=self._score)
        near = KAPPA[::2].tolist()                                             # at first any, then those next to the best
        while True:
            before = self._score(best)
            while True:                                                        # settled first, then compared with what is next to it
                again, = self._settle([best])
                done, best = self._score(again) <= self._score(best) + 1, max(best, again, key=self._score)
                if done:
                    break
            load, (soup, *others) = best["total"], best["stray"]
            strays = [best | dict(stray=(far, *others)) for far in STRAY if 0.45 < far / soup < 2.1]
            best = self._best_of("stray", len(STRAY), self._fit(strays, 5, [load] * len(strays)))
            best = self._loosened(best, load)
            kappas = [best | dict(kappa=kappa) for kappa in {*near, best["kappa"]}]
            turned, loads = self._turned(best, load, [kappa for kappa in near if kappa != best["kappa"]])
            best = self._best_of("kappa", len(KAPPA), self._fit(kappas + turned, ROUNDS, [load] * len(kappas) + loads))
            near = KAPPA[np.abs(KAPPA - best["kappa"]) < 0.15].tolist()
            if self._score(best) > before + 1:
                continue
            (H, leak), steps = best["state"].load.reshape(2, -1), (-7, 7)      # nothing near is better: with half or twice the soup, all else fitted anew?
            loads = [load * math.exp(step * STEP) for step in steps]
            held = [best | dict(state=self.levels.begin(torch.cat([_shifted(H, step), leak]), self._follow(there, best["kappa"])[1], len(self.best_genes))._replace(seats=best["state"].seats)) for step, there in zip(steps, loads)]
            held = self._settle(self._fit(held, 8, loads, learn=False), True, True)
            lost = [max(self._score(best) - self._score(model), 0.01) for model in held]                  # as in a normal law, whose width is what the data leave open of all amounts
            self.paid["amount"] = max(math.log(-float(self.levels.eta[0]) / (7 * STEP * math.sqrt(math.pi) / 2 * sum(v ** -0.5 for v in lost))), 0.0)
            turned = self._fit(*(lambda models, loads: (models, 5, loads))(*self._turned(best, load, [kappa for kappa in KAPPA[::2].tolist() if abs(kappa - best["kappa"]) > 0.15])))
            again = self._fit([best | dict(state=best["state"]._replace(seats=torch.ones_like(best["state"].seats)))], ROUNDS, [load])          # or with soup where none was looked for?
            best = max([best, *self._settle(again + held + sorted(turned, key=self._score)[-2:])], key=self._score)
            if not self._score(best) > before + 1:
                return best

    def _ended(self, tried: list[dict], soup: bool, worth: Callable[[dict], float]) -> dict:
        """The best of the explanations ``tried``, once settling it and other ``stray`` add nothing."""
        load = lambda model: model["total"] if soup else 0.0
        best = sorted(self._settled(tried, [load(model) for model in tried]), key=worth)[-2:]
        best = max(best + self._settle(best), key=worth)
        while True:
            before = self._score(best)
            best = self._loosened(max(best, *self._settle([best]), key=self._score), load(best))
            if not self._score(best) > before + 1:
                return self._settled([best], [load(best)], before=[best["score"]])[0]

    def claims(self, best: dict) -> list[dict]:
        """The explanations that have to be believed, soup or none, each with its ``chance`` and with what every type says about its foreign share if it is true (``curves``).

        Every explanation pays for its parameters what they cost (``paid``): for a first sort of levels how far they stray
        and their amount, twice, once for the width of their law; and soup for how it grows.  Each is tried with the RNA of other
        cells that the other found in the types, too.
        """
        sort = self.paid["stray"] + 2 * self.paid["amount"]
        cost = sum(self.paid.values()) - self.paid["stray"] - self.paid["amount"]
        worth = lambda model: self._score(model) - sort * (len(model["state"].load) > self.levels.L)
        shares = {(tuple(model["foreign"]), model["stray"][2]) for model in (self.none, best)}
        given = lambda model, law: [model | dict(foreign=list(foreign), stray=(*model["stray"][:2], mixed), state=model["state"]._replace(load=law)) for foreign, mixed in shares]
        best = self._ended(given(best, best["state"].load), True, worth)
        soup, leak = best["state"].load.reshape(2, -1)
        bare = leak + soup.sum() * (torch.arange(len(leak), device=leak.device) == 0)
        rivals = (self.none, self.none["state"].load), (best, bare / bare.sum()), (best, best["state"].load)          # as without soup; as with it, but where there was soup there is nothing; and all as with it, but what looks like soup is in proportion to depth
        none = self._ended([tried for model, law in rivals for tried in given(model, law)], False, worth)
        gain = worth(best) - worth(none) - cost + min(self.counted, 0.0)          # soup is molecules; without it the values may be anything
        chance = _claim(gain + (PROOF if self.empties else -PROOF), best["each"] - none["each"])          # soup has to be proved; but where empty droplets hold some it has to be disproved: the others were filled from the same drop
        found = [best | dict(load=best["total"], chance=chance), none | dict(load=0.0, chance=1 - chance)]
        return [m | dict(gain=gain, curves=self._by_type([m], [m["load"]], curves=True)[0]) for m in found if m["chance"] > 1e-3]

    def finish(self, best: dict) -> dict:
        """This explanation for all genes: the ``level`` of their soup, and what else it takes to clean droplets."""
        self.kind = self.kinds
        self._use(slice(None))
        state = self._anew(best["state"])._replace(seats=best["state"].seats)
        state.deviation[self.best_genes], state.drift[self.best_genes] = best["state"].deviation, best["state"].drift
        self.alike = self.levels.alike(self.rates[0], self.typical)[0]
        found, = self._fit([best | dict(state=state)], ROUNDS, [best["load"]], learn=False)
        asked, post, S = found["asked"], found["post"], found["asked"].held
        if S:
            given = self._given([found], [best["load"]])
            soup, alone, law, leaks = asked.soup[:, :S], found["alone"].float()[:, None], self.levels._law(given.state.load, given.asked)[0], post[:, S + 1:].sum(1)
            says = (torch.log(v[:, :S].sum(1).clamp(min=1e-30)) - torch.log(v[:, S].clamp(min=1e-30)) for v in (post, torch.exp(law)))
            says = torch.logaddexp(torch.log(leaks), torch.log1p(-leaks.clamp(max=1 - 1e-6)) + next(says) - next(says))          # how much better a gene is explained if it has soup; what leaks may have some or none
            held = _held_share(says[(self.kind > 0).any(0)])
            hidden = law[:, :S]                                                # where every type has RNA of its own the soup is what the other genes say, as far as it lies below what every type shows
            for rate in self.rates[0]:
                above = torch.cumsum(rate, 1)
                hidden = hidden + torch.log((_read(above, (self.levels.last - torch.log(soup)) / STEP) / above[:, -1:]).clamp(min=1e-30))
            hidden, grows = torch.softmax(hidden, 1), self.levels.grows(self._tables(given), given.state)[0]
            hidden = hidden * torch.sigmoid(math.log(held / (1 - held)) + torch.log((hidden * torch.exp((grows[:, :S] - grows[:, S:S + 1]).clamp(max=50))).sum(1).clamp(min=1e-30)))[:, None]          # and as far as its growth allows
            under, post = (hidden * soup).sum(1), alone * post
            post[:, :S] += (1 - alone) * hidden
            post[:, S] = (1 - post[:, :S].sum(1) - post[:, S + 1:].sum(1)).clamp(min=0)
            level = (post[:, :S] * soup).sum(1) + post[:, S + 1:].sum(1) * under
            asked, post = asked.nearest(post)
        else:                                                                  # every gene that is seen is made by somebody
            asked, post, under = asked._replace(soup=asked.soup[:, asked.S:][:, :1], leak=asked.leak[:, asked.S:][:, :1], S=0), torch.ones_like(post[:, :1]), torch.zeros_like(post[:, 0])
            level = under
        self.rates = None
        return found | dict(levels=self.levels, reference=self.reference, average=self.bulk_depth, asked=asked, post=post, under=under, level=self.reference * level.double(), soup=float((self.reference * level.double()).sum()), pace=found["state"].pace / self._known[best["load"], best["kappa"]][1])


def _fit_sample(blocks: Blocks, lineage: Tensor, state: Tensor, weight: Tensor, depth: Tensor, theta: Tensor, empties: Tensor | None, counted: float = math.inf) -> dict:
    """Everything that is known about the foreign RNA of one sample.  blocks: (droplet, gene, molecules); ``counted``: evidence that these are counts of molecules."""
    dev, G, M = depth.device, len(theta), int(lineage.max()) + 1
    floor = torch.stack([weight[lineage == c].max() for c in range(M)])
    weight = weight / torch.where(_added((M,), lineage, weight) >= 1, torch.ones_like(floor), floor)[lineage]          # a type of doublet-like droplets only is still a type
    S = int(state.max()) + 1
    parent, count = torch.zeros(S, dtype=torch.long, device=dev).index_put_((state,), lineage), torch.zeros(S * G, dtype=F64, device=dev)          # every state lies in one type
    for row, gene, x in blocks():
        count += _added((S * G,), state[row] * G + gene, weight[row] * x)
    count, n = count.view(S, G), _added((S,), state, weight)
    if int((_added((M,), parent, n) >= ENOUGH).sum()) > MAIN_TYPES:
        parent = _joined(_added((M, G), parent, count), _added((M,), parent, n), MAIN_TYPES)[parent]
        lineage = parent[state]
    part = torch.unique(_parts(count, n, parent)[state], return_inverse=True)[1]
    types = _Types(blocks, lineage, part, weight, depth, M, theta)
    main = [int(c) for c in torch.argsort(-types.n) if types.many[c] >= ENOUGH]
    if not main:
        warnings.warn(f"A sample of {len(depth)} droplets holds no cell type whose RNA lies in {ENOUGH} of them: its ambient RNA is judged on the largest type alone and may be missed.", UserWarning, stacklevel=4)
        main = [int(types.Y.sum(1).argmax())]
    bulk = types.Y.sum(0) + 1e-3 / G
    bulk = bulk / bulk.sum()
    share = bulk if empties is None else _soup_profile(*empties, bulk)

    def explain(types: _Types, genes: int, before: tuple[_Search, dict] | None) -> tuple[tuple[_Search, dict], list[dict]]:
        """Foreign RNA in these types, and which droplets hold a second lineage: all explanations that have to be believed; ``before``: an earlier search and what it found, to start from."""
        depth_ = float((types.n[main] * types.depth[main]).sum() / types.n[main].sum())
        top, made_out = _makers(types, main)[0] * (len(main) > 1), share * depth_ * (empties is not None)          # a droplet of nothing but soup shows what cells that are not in the sample make
        witness = lambda rate: _kind(rate, top, made_out)
        outside = _makers(types, main)[1] < math.exp(-WITNESS) * share * (empties is not None)  # only the soup clearly holds the gene: it is from cells that were not given
        kinds = torch.stack([witness(types.rate[c]) for c in main])
        nearest = torch.as_tensor(_alikeness(types.rate / types.depth.clamp(min=1e-300)[:, None])[:, main].argmax(1), device=dev)
        own = torch.where(kinds == 1, kinds, torch.zeros_like(kinds))          # RNA that another type of the sample makes proves soup.  What only the empties hold may be the cells' own, as the cytoplasm of nuclei: it is asked if there is no other type
        search = _Search(types, main, kinds, own if bool(own.any()) else kinds, bulk, depth_, share, outside, genes, empties is not None and bool(empties[1].any()), counted, before and before[0])
        by_type = lambda values, other: torch.full((M,), other, dtype=F64, device=dev).index_put((torch.as_tensor(main, device=dev),), torch.as_tensor(values, dtype=F64, device=dev))
        if before is None:
            first = search.start()
            before = search, first
            found = [first | dict(chance=1.0, curves=np.log(np.eye(len(FOREIGN))[first["foreign"]] + 1e-300))]
        else:
            found = search.claims(search.refine(before[1]))
        fits = []
        for fit in map(search.finish, found):
            shares, usual = _swapped_shares(fit["curves"], fit["load"] / types.depth[main].cpu().numpy())
            fit |= dict(swapped=usual, exchange=by_type(shares, usual)[:, None] * search.swapped,          # [types, genes]: molecules swapped in per molecule of a droplet
                        vague=search.vague, witness=witness, rise=(search.rise * torch.exp(fit["state"].lift) / types.depth[main])[:, nearest], pace=by_type(fit["pace"], 1.0), spread=by_type(fit["state"].spread, float(fit["state"].spread.median())))
            expected = fit["quiet"][nearest]
            expected[main] = fit["expected"]
            unmade, silent, own = _judge_all(types, fit, expected)
            rest = (1 - silent) * own                                          # what every type shows besides foreign RNA
            second, molecules, amount = _second_lineages(blocks, types, main, depth, fit["level"], fit["exchange"], silent, rest, types.expected(fit["load"], fit["kappa"]))
            fits.append(fit | dict(unmade=unmade, silent=silent, makes=own / types.depth.clamp(min=1e-12)[:, None], second=second, molecules=molecules, amount=amount, profile=rest[main] / types.depth[main][:, None]))
        return before, fits

    average = lambda name: sum(fit["chance"] * fit[name] for fit in fits) / sum(fit["chance"] for fit in fits)
    before, fits = explain(types, ROUGH_GENES, None)
    before, fits = explain(_Types(blocks, lineage, part, (weight * (1 - average("second"))).clamp(min=1e-6), depth, M, theta), SEARCH_GENES, before)          # droplets that hold two lineages are set aside

    # what the droplet's own state makes (states are finer than the types that agreed on the soup)
    states = _Types(blocks, state, state, (weight * (1 - average("second"))).clamp(min=1e-6), depth, S, theta)
    for fit in fits:
        amount = _added((S,), state, weight * types.expected(fit["load"], fit["kappa"])) / _added((S,), state, weight).clamp(min=1e-12)
        _, fit["silent"], fit["own"] = _judge_all(states, fit, fit["unmade"][parent], parent, amount)
        fit["exchange"] = fit["exchange"][parent]
    needed = ("chance", "load", "swapped", "level", "exchange", "silent", "own", "second", "molecules", "amount", "profile")
    return dict(fits=[{name: fit[name] for name in needed} for fit in fits], odd=states.odd, rel=states.rel, state=state, theta=theta, depth=depth, chance=sum(fit["chance"] for fit in fits if fit["load"] > 0), level=average("level"), load=average("soup"), swap_share=average("swapped"),
                soup=sum(fit["chance"] * fit["soup"] * fit["amount"] for fit in fits), evidence=fits[0]["gain"], stray=fits[0]["stray"], foreign=[float(FOREIGN[f]) for f in fits[0]["foreign"]], n_types=M, kappa=fits[0]["kappa"])


def _parts(count: Tensor, n: Tensor, type_of: Tensor) -> Tensor:
    """The part of its type to which every state belongs [states], given counts [states, genes] and droplets: it is asked inside parts how genes grow with depth.  States that no more than a FEW things tell apart are one part: how much there is of all RNA that another type clearly makes, and the share of single genes in it, and in the rest.  States made by the amount of soup, or of one gene, hold about the same share of it: it would seem to grow with depth like own RNA."""
    count, n, part = count.clone(), n.clone().clamp(min=1e-12), torch.arange(len(count), device=count.device)

    def apart(a: Tensor, others: Tensor, top: Tensor) -> Tensor:
        """How many things, effectively, tell a state from others: by what each adds to the log likelihood that they differ, without what chance does."""
        x, y = count[a].expand(len(others), -1), count[others]
        foreign = torch.maximum(x / n[a], y / n[others][:, None]) <= math.exp(-WITNESS) * top
        differ = lambda *states: sum(torch.special.xlogy(z, z / z.sum(1, keepdim=True).clamp(min=1e-300)) * sign for z, sign in zip((*states, sum(states)), (1, 1, -1)))
        tells = torch.cat([differ(x * foreign, y * foreign) + differ(x * ~foreign, y * ~foreign), differ(*(torch.stack([(z * foreign).sum(1), (z * ~foreign).sum(1)], 1) for z in (x, y))).sum(1, keepdim=True)], 1)
        tells = (tells - 0.5).clamp(min=0)
        return tells.sum(1) ** 2 / (tells ** 2).sum(1).clamp(min=1e-300)

    rate = ((count - torch.sqrt(count)) / n[:, None]).clamp(min=0)             # one standard deviation on the safe side
    for t in torch.unique(type_of):
        mine = torch.nonzero(type_of == t)[:, 0]
        top = torch.where((type_of == t)[:, None], 0.0, rate).amax(0)          # what a state of another type makes
        things = torch.stack([apart(a, mine, top) for a in mine]).fill_diagonal_(math.inf)
        while float(things.min()) <= FEW:
            i, j = sorted(divmod(int(things.argmin()), len(mine)))
            count[mine[i]] += count[mine[j]]
            n[mine[i]] += n[mine[j]]
            part[part == mine[j]] = mine[i].clone()
            things[j], things[:, j] = math.inf, math.inf
            left = torch.isfinite(things[i])
            left[i] = False
            things[i, left] = things[left, i] = apart(mine[i], mine[left], top)
    return part


def _joined(Y: Tensor, n: Tensor, most: int) -> Tensor:
    """For every type the one it is joined to [types], given their molecules ``Y`` [types, genes] and droplets, so that at most so many have ENOUGH droplets: first those of which least is lost (Ward: Kullback-Leibler divergence from the common profile, over all droplets)."""
    to, n = torch.arange(len(n), device=n.device), n.clone()
    p = Y / Y.sum(1, keepdim=True).clamp(min=1e-300)
    entropy = lambda v: -torch.special.xlogy(v, v).sum(-1)
    left = torch.nonzero(n >= ENOUGH)[:, 0].tolist()

    def lost(a: int) -> Tensor:
        """What is lost if the type is joined to each of those that are left."""
        both = n[a] + n[left]
        return both * entropy((n[a] * p[a] + n[left, None] * p[left]) / both[:, None]) - n[a] * entropy(p[a]) - n[left] * entropy(p[left])

    loss = torch.stack([lost(a) for a in left]).fill_diagonal_(math.inf)
    while len(left) > most:
        i, j = sorted(divmod(int(loss.argmin()), len(left)))
        a, b = left[i], left.pop(j)
        p[a], n[a], to[to == b] = (n[a] * p[a] + n[b] * p[b]) / (n[a] + n[b]), n[a] + n[b], a
        rest = torch.arange(len(left) + 1, device=n.device) != j
        loss = loss[rest][:, rest]
        loss[i] = loss[:, i] = lost(a)
        loss[i, i] = math.inf
    return to


def _kind(rate: Tensor, top: Tensor, outside: Tensor) -> Tensor:
    """What can prove a type silent, gene by gene: 1 another type clearly makes the gene, 2 only the soup clearly holds more of it, 0 nothing."""
    clearly = lambda t: (rate <= math.exp(-WITNESS) * t) & (t > 0)
    return torch.where(clearly(top), 1, torch.where(clearly(outside), 2, 0))


def _judge_all(types: _Types, fit: dict, expected: Tensor, parent: Tensor | None = None, amount: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """For every type and gene: chance that the type does not make it (more than every type does), that it shows foreign RNA only, and the rate of its own RNA if it does not.  ``expected``: the first, as far as others tell.  States belong to a type (``parent``), and hold an ``amount`` of soup, relative to its average droplet."""
    levels, witness, of = fit["levels"], fit["witness"], slice(None) if parent is None else parent
    pace, spread, flat, (with_own, together, with_swapped) = fit["pace"][of], fit["spread"][of], types.flattened(), types.mixing(fit["load"], fit["kappa"])
    (unmade, silent), own = torch.ones((2, types.M, types.G), dtype=F64, device=types.device), torch.zeros((types.M, types.G), dtype=F64, device=types.device)
    foreign = types.depth[:, None] * fit["exchange"][of]
    for part in torch.split(torch.argsort(-types.n)[:int((types.n > 0).sum())], 4):
        shows = (types.Y[part] > 0) | (types.n[part][:, None] * (fit["level"] + foreign[part]) >= 0.1)
        g = torch.nonzero(shows.any(0))[:, 0]                                  # the other genes say nothing
        rates = levels.rates(types.Y[part][:, g], types.n[part], fit["reference"][g])
        exponent, error = types.measured(part.tolist())
        growth = _Growth(exponent[:, g], error[:, g], flat[part][:, g], with_own[part], together[part], with_swapped[part])
        more, rise, held, usual = foreign[part][:, g] / fit["reference"][g], types.depth[part] * fit["rise"][:, of][:, part], 1.0, None
        if parent is not None:
            held = amount[part].float()[:, None, None]
            shown = (amount[part][:, None] * fit["level"][g] + foreign[part][:, g] + types.depth[part][:, None] * fit["makes"][of][part][:, g]).clamp(min=1e-12)
            usual = torch.log(shown / fit["reference"][g]).float(), levels.rates(types.Y[part][:, g], types.n[part], shown)[0]
        t = levels.tables(rates, fit["stray"], levels.blurs(fit["stray"], fit["asked"]), growth, (more, 0 * more), fit["vague"][g], together[part] * pace[part], spread[part], fit["asked"].genes(g), rise, held)
        kind = torch.stack([witness(types.rate[c])[g] for c in part.tolist()])
        not_made, none, other = levels.judge(rates[0], t, more, rise, held, kind, fit["post"][g], fit["under"][g], expected[part][:, g].float(), usual, together[part] * pace[part], spread[part], fit["deviation"][g], fit["doubt"][g])
        unmade[part[:, None], g], silent[part[:, None], g] = not_made, none
        own[part[:, None], g] = torch.where(none > 0.999, torch.zeros_like(none), types.rate[part][:, g] * (1 - other) / (1 - none).clamp(min=1e-6))
    return unmade, silent, own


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
def _merge_from_counts_matrix(Y_mg_f64: torch.Tensor, state_idx: torch.Tensor, M: int, variance: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """Cached O(M^2 * G) merge via exact unequal-depth harmonic JSD null + 0.025 nats floor.

    ``variance`` [M, G] of these counts, if droplets may differ by more than chance: the null then expects of two states that are alike as much as their own droplets make.
    """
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
    V = None if variance is None else variance[:, act_g].cpu().numpy().astype(np.float64)[active]

    def null(c: np.ndarray, v: np.ndarray, seen: np.ndarray | slice = slice(None)) -> float:
        """What a state adds to eight times the JSD of two that are alike: its mean, and three standard deviations."""
        each = np.maximum(np.divide(v[seen], c[seen], out=np.ones_like(c[seen]), where=c[seen] > 0), 1.0) / max(float(c.sum()), 1.0)
        return float(each.sum() + 3.0 * math.sqrt(2.0 * float(each @ each)))

    def excess_jsd(c1: np.ndarray, c2: np.ndarray, *v: np.ndarray) -> float:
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
        jsd_null = (null(c1, v[0], c1 + c2 >= 5.0) + null(c2, v[1], c1 + c2 >= 5.0)) / 8.0 if v else (df + 3.0 * math.sqrt(2.0 * df)) * harm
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
    most = max_coeff * inv_L if V is None else np.array([null(c, v) / 8.0 for c, v in zip(C, V)])
    max_cut = most[:, None] + most[None, :] + 0.025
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
            v = excess_jsd(C[i], C[j]) if V is None else excess_jsd(C[i], C[j], V[i], V[j])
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
        if V is not None:
            V[i] = V[i] + V[j]
        most[i] = max_coeff * inv_L[i] if V is None else null(C[i], V[i]) / 8.0
        alive[j] = False
        n_alive -= 1
        ex_mat[j, :] = ex_mat[:, j] = np.inf
        exact_flag[j, :] = exact_flag[:, j] = True
        lb_row = math.log(2.0) * np.maximum(0.0, 1.0 - (R_arr @ R_arr[i])) - delta_env
        cut_row = most[i] + most + 0.025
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


def _blocks_of(mat: RowBlockMatrix, phi_cell: Tensor) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """All counts, in molecules: (droplet, gene, molecules)."""
    for r0, _, row, gene, x in mat.iter_blocks():
        for i in range(0, row.numel(), CHUNK):
            r = row[i:i + CHUNK].long() + r0
            yield r, gene[i:i + CHUNK].long(), x[i:i + CHUNK].double() / phi_cell[r].double()


def _scatter(blocks: Blocks, state: Tensor, M: int, G: int) -> tuple[Tensor, Tensor, Tensor]:
    """Counts of every state [M, G], their variance as its droplets tell it, and the share of a state's RNA that its typical molecule finds in its droplet [M].

    Every droplet is compared with what the others of its state lead one to expect, given its depth (jackknife); one that holds more than all others together, with their sum.
    """
    count, depth = torch.zeros(M * G, dtype=F64, device=state.device), torch.zeros(len(state), dtype=F64, device=state.device)
    for row, gene, x in blocks():
        count += _added(count.shape, state[row] * G + gene, x)
        depth += _added(depth.shape, row, x)
    held = _added((M,), state, depth)
    part = depth / torch.maximum(held[state] - depth, depth).clamp(min=1e-12)  # of what the others show, a droplet is expected to show so much
    near, far = torch.zeros((2, M * G), dtype=F64, device=state.device)
    for row, gene, x in blocks():
        more = x * (1 + part[row])
        near += _added(near.shape, state[row] * G + gene, more * part[row])
        far += _added(far.shape, state[row] * G + gene, more ** 2)
    variance = _added((M,), state, part ** 2)[:, None] * count.view(M, G) ** 2 + (far - 2 * count * near).view(M, G)
    return count.view(M, G), variance.clamp(min=0), _added((M,), state, depth ** 2) / held.clamp(min=1e-12) ** 2


def _noise(blocks: Blocks, state: Tensor, M: int, theta: Tensor) -> Tensor:
    """Size of the negative binomial with which own RNA differs from droplet to droplet [genes]: ``theta``, whose estimate ends at one, or less if the droplets of a state differ by more."""
    count, variance, single = _scatter(blocks, state, M, len(theta))
    return torch.minimum(theta, 1 / ((variance - count).sum(0) / (count ** 2 * single[:, None]).sum(0).clamp(min=1e-12)).clamp(min=1e-3))


def merge_states_by_chi2_jsd(
    mat_or_row,
    col_or_phi,
    val_or_state,
    state_or_sw,
    sw_or_M,
    M_or_G: int,
    G: int | None = None,
):
    """Merge micro-states via cached O(M^2*G) exact unequal-depth harmonic JSD null + 0.025 nats floor: a lineage of its own is what differs from others by more than its own droplets do.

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
        return _merge_from_counts_matrix(Y_mg, state_idx, M, _scatter(lambda: _blocks_of(mat, phi_cell), state_idx, M, G_use)[1])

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


SHARED = 0.02, 0.1, 0.3, 0.6, 0.9          # grid of the share of RNA of all cells together in a droplet, when droplets are sorted


def _sparse(start: Tensor, column: Tensor, value: Tensor, width: int) -> Tensor:
    """A sparse matrix, row by row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                           # torch says once that such matrices are new to it
        return torch.sparse_csr_tensor(start, column, value, (len(start) - 1, width))


def sorted_droplets(mat: RowBlockMatrix, phi_cell: Tensor, state: Tensor) -> Tensor:
    """Every droplet in the state that explains its counts best: RNA of that state, and of all cells together in a SHARED part.  States and droplets take turns until hardly any droplet moves.

    States are made in an embedding in which shallow droplets lie near the middle, whatever they hold.  They would form states of
    droplets of all types, which look like soup.
    """
    G, W = mat.n_vars, torch.tensor(SHARED, dtype=torch.float32, device=mat.device)
    state = torch.unique(state, return_inverse=True)[1]
    M, before = int(state.max()) + 1, 1.0
    counts = torch.zeros((M, G), dtype=F64, device=mat.device)
    for r0, _, row, gene, x in mat.iter_blocks():
        row = row.long() + r0
        counts += _added((M * G,), state[row] * G + gene.long(), x / phi_cell[row].double()).view(M, G)
    while True:
        total, common, now, best = counts.sum(1).clamp(min=1e-300), (counts.sum(0) / counts.sum()).clamp(min=1e-300), counts, []
        logs = torch.log(torch.lerp((now / total[:, None] / common).float()[None], torch.ones((), device=W.device), W[:, None, None])).view(-1, G).T.contiguous()          # [G, shares * states], relative to all cells together
        counts = torch.zeros_like(now)
        empty_m = (now.sum(1) == 0)
        one_w = torch.ones((), device=W.device)
        for r0, r1, row_raw, gene_raw, x_raw in mat.iter_blocks():
            n_blk = r1 - r0
            own_blk = state[r0:r1]
            cnt_r = torch.bincount(row_raw.long(), minlength=n_blk)
            ptr_r = torch.nn.functional.pad(torch.cumsum(cnt_r, 0), (1, 0))
            best_blk = torch.empty(n_blk, dtype=torch.long, device=mat.device)
            rs = 0
            while rs < n_blk:
                p0 = int(ptr_r[rs].item())
                re_ = int(torch.searchsorted(ptr_r, p0 + 8_000_000, right=True).item()) - 1
                re_ = max(rs + 1, min(n_blk, re_))
                p1 = int(ptr_r[re_].item())
                n_s = re_ - rs
                own_s = own_blk[rs:re_]
                if p1 == p0:
                    best_blk[rs:re_] = own_s
                    rs = re_
                    continue
                rc = row_raw[p0:p1].long() - rs
                gc = gene_raw[p0:p1].long()
                yc = x_raw[p0:p1].double() / phi_cell[rc + (r0 + rs)].double()
                st_s = ptr_r[rs:re_ + 1] - p0
                fits = (_sparse(st_s, gc, yc.float(), G) @ logs).view(n_s, len(W), M).amax(1).masked_fill(empty_m, -math.inf)
                denom_own = (total[own_s] - _added((n_s,), rc, yc)).clamp(min=1e-9)
                rest_c = ((now[own_s[rc], gc] - yc) / (denom_own[rc] * common[gc])).clamp(min=0).float()
                alone = _added((n_s, len(W)), rc, yc.float()[:, None] * torch.log(torch.lerp(rest_c[:, None], one_w, W))).float()
                b_s = fits.scatter_(1, own_s[:, None], alone.amax(1, keepdim=True)).argmax(1)
                best_blk[rs:re_] = b_s
                counts += _added((M * G,), b_s[rc] * G + gc, yc).view(M, G)
                del rc, gc, yc, st_s, fits, denom_own, rest_c, alone, b_s
                rs = re_
            best.append(best_blk)
            del cnt_r, ptr_r
        best = torch.cat(best)
        moved, state = float((best != state).double().mean()), best
        if moved < 0.01 or moved >= before:
            del counts, now, logs, total, common
            if mat.device.type == "cuda":
                torch.cuda.empty_cache()
            return torch.unique(state, return_inverse=True)[1]
        before = moved


# --------------------------------------------------------------------------- all samples
def _copies(counts: Iterator[Tensor]) -> int:
    """How many copies of every molecule were counted at least: the greatest common divisor of all counts; 1 if they are not whole."""
    found = 0
    for x in counts:
        if bool((x == 1).any()) or bool((x != x.round()).any()):
            return 1
        found = int(np.gcd.reduce(torch.unique(x).long().cpu().numpy(), initial=found))
    return max(found, 1)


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

    ``empties``: [samples, 2, genes] summaries of the empty droplets (``summarise_empties``), or None.
    """
    device, N, S, G = mat.device, mat.n_obs, len(sample_starts) - 1, mat.n_vars
    lineage, n_lineages = merge_states_by_chi2_jsd(mat, phi_cell, state_idx, torch.ones_like(singlet_w), M, G)
    theta = _noise(lambda: _blocks_of(mat, phi_cell), state_idx, M, theta_g.double()).clamp(0.1, 1e3)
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
        phi = phi_cell[a:b].double().clamp(min=_copies(x for *_, x in mat.iter_row_range(a, b)))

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
            counted = _molecules(((row, gene, x * phi[row]) for row, gene, x in blocks()), line, int(line.max()) + 1, G)
            if counted < 0:
                warnings.warn(f"The values of a sample of {b - a} droplets differ less from droplet to droplet than counts of molecules can: ambient evidence is penalized accordingly.", UserWarning, stacklevel=3)
            fit = _fit_sample(blocks, line, state, singlet_w[a:b].double().clamp(min=1e-4), depth.clamp(min=1.0), theta, given, counted)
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
    """A given soup profile [genes] or [samples, genes] in the form of ``summarise_empties`` [samples, 2, genes], at the precision of 100,000 molecules.  Squares of 0 say that nothing was counted."""
    p = np.atleast_2d(profile.detach().cpu().numpy() if isinstance(profile, Tensor) else np.asarray(profile)).astype(np.float64)
    p = np.broadcast_to(p / np.maximum(p.sum(1, keepdims=True), 1e-300) * 1e5, (samples, p.shape[1]))
    return np.stack([p, 0 * p], 1)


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
