"""Constructive (tree plus explicit route) algorithms and universal lower bounds for the tree design problem.

Everything is polynomial time and uses exact integer or Fraction arithmetic. Each algorithm returns Design(H, edges, schedule): the backlog H of the explicit periodic schedule (one period) on the tree with the given edges. Vertex labels are the indices of the input weight vector.

Algorithms
  path_sweep   path with the heaviest vertex in the middle and weights alternating outward, swept end to end.
  star_pow2    star centred on a heaviest vertex, leaf periods rounded down to powers of two.
  star_base    same star, leaf periods rounded down to b * 2^j for the best base b (single-number reduction).
  two_hub      double star on the two heaviest vertices h1, h2. One cycle is h1 (l h1)^k1 h2 (l' h2)^k2, of length L = 2 (k1 + k2 + 1). Leaf i is served once every p_i cycles, p_i a power of two. Hub gaps are 2 k2 + 2 and 2 k1 + 2, leaf gaps are p_i L.

Universal lower bounds (valid for every tree on the weights, n >= 3): see lower_bounds().
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from math import lcm


@dataclass
class Design:
    H: int
    edges: list
    schedule: list
    info: dict


def pow2floor(x: int) -> int:
    return 1 << (x.bit_length() - 1)


def gaps(schedule, n):
    L = len(schedule)
    last = {}
    first = {}
    g = [0] * n
    for t, v in enumerate(schedule):
        if v in last:
            g[v] = max(g[v], t - last[v])
        else:
            first[v] = t
        last[v] = t
    for v in range(n):
        if v not in first:
            return None
        g[v] = max(g[v], first[v] + L - last[v])
    return g


def backlog(schedule, w):
    g = gaps(schedule, len(w))
    return max(wi * gi for wi, gi in zip(w, g))


def is_walk(edges, schedule):
    es = {frozenset(e) for e in edges}
    L = len(schedule)
    return all(frozenset((schedule[t], schedule[(t + 1) % L])) in es for t in range(L))


# ---------------------------------------------------------------- path


def path_order(w):
    """Heaviest in the middle, then alternating outward."""
    idx = sorted(range(len(w)), key=lambda i: -w[i])
    left, right = [], []
    for r, i in enumerate(idx):
        (right if r % 2 == 0 else left).append(i)
    return left[::-1] + right


def path_value(w, order):
    n = len(order)
    return 2 * max(w[v] * max(p, n - 1 - p) for p, v in enumerate(order))


def path_sweep(w) -> Design:
    order = path_order(w)
    n = len(w)
    sched = order + order[-2:0:-1]
    edges = [(order[i], order[i + 1]) for i in range(n - 1)]
    return Design(path_value(w, order), edges, sched, {"order": order})


def path_bruteforce(w) -> int:
    return min(path_value(w, p) for p in permutations(range(len(w))))


# ---------------------------------------------------------------- pinwheel with periods b * 2^j


def pinwheel_offsets(periods, base=1):
    """Offsets o_i so that item i owns the slots t = o_i mod periods[i]. Periods are base * 2^j and have density at most 1."""
    free = [(r, base) for r in range(base)]
    out = [None] * len(periods)
    for i in sorted(range(len(periods)), key=lambda i: periods[i]):
        a = periods[i]
        k = max(range(len(free)), key=lambda k: free[k][1])
        o, m = free.pop(k)
        assert m <= a and a % m == 0, (periods, base)
        while m < a:
            free.append((o + m, 2 * m))
            m *= 2
        out[i] = o
    return out


def pinwheel_sequence(items, periods, base=1):
    offs = pinwheel_offsets(periods, base)
    P = max(periods)
    seq = [items[0]] * P  # idle slots are given to the first item
    for it, a, o in zip(items, periods, offs):
        for t in range(o, P, a):
            seq[t] = it
    return seq


# ---------------------------------------------------------------- star


def _bsearch(feasible, hi):
    while not feasible(hi):
        hi *= 2
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _star_periods(w, c, H, mode):
    """Leaf periods at target H, or None if infeasible. mode 'pow2' or 'base'."""
    if 2 * w[c] > H:
        return None
    leaves = [i for i in range(len(w)) if i != c]
    q = [H // (2 * w[i]) for i in leaves]
    if min(q) < 1:
        return None
    if mode == "pow2":
        a = [pow2floor(x) for x in q]
        return (leaves, a, 1) if sum(Fraction(1, x) for x in a) <= 1 else None
    qmin = min(q)
    cands = set()
    for x in q:
        while x > qmin:
            x >>= 1
        if 2 * x > qmin:
            cands.add(x)
    for b in sorted(cands, reverse=True):
        a = [b * pow2floor(x // b) for x in q]
        if sum(Fraction(1, x) for x in a) <= 1:
            return leaves, a, b
    return None


def _star(w, mode, c=None) -> Design:
    n = len(w)
    if c is None:
        c = max(range(n), key=lambda i: w[i])
    H = _bsearch(lambda h: _star_periods(w, c, h, mode) is not None, 4 * sum(w))
    leaves, a, b = _star_periods(w, c, H, mode)
    seq = pinwheel_sequence(leaves, a, b)
    sched = [x for l in seq for x in (c, l)]
    val = max(2 * w[c], max(2 * w[i] * ai for i, ai in zip(leaves, a)))
    assert val == H, (w, val, H)
    return Design(H, [(c, l) for l in leaves], sched, {"centre": c, "periods": dict(zip(leaves, a)), "base": b})


def star_pow2(w, c=None) -> Design:
    return _star(w, "pow2", c)


def star_base(w, c=None) -> Design:
    return _star(w, "base", c)


def star_density(w, c=None) -> int:
    """Density relaxation D of the max-centred star: least H with 2 w_c <= H and sum over leaves of 1 / floor(H / (2 w_i)) <= 1. A lower bound on the star optimum."""
    n = len(w)
    if c is None:
        c = max(range(n), key=lambda i: w[i])

    def ok(H):
        if 2 * w[c] > H:
            return False
        q = [H // (2 * w[i]) for i in range(n) if i != c]
        return min(q) >= 1 and sum(Fraction(1, x) for x in q) <= 1

    return _bsearch(ok, 4 * sum(w))


# ---------------------------------------------------------------- two hubs


def _two_hub_periods(w, h1, h2, leaves, k1, k2, H):
    L = 2 * (k1 + k2 + 1)
    if w[h1] * (2 * k2 + 2) > H or w[h2] * (2 * k1 + 2) > H:
        return None
    q = [H // (w[i] * L) for i in leaves]
    if min(q) < 1:
        return None
    p = [pow2floor(x) for x in q]
    if sum(Fraction(1, x) for x in p) > k1 + k2:
        return None
    return p


def two_hub(w, hubs=None, kmax=None) -> Design:
    n = len(w)
    idx = sorted(range(n), key=lambda i: -w[i])
    h1, h2 = hubs if hubs else (idx[0], idx[1])
    leaves = [i for i in range(n) if i not in (h1, h2)]
    kmax = kmax if kmax is not None else len(leaves)
    best = None
    for k1 in range(0, kmax + 1):
        for k2 in range(0, kmax + 1 - k1):
            if k1 + k2 == 0:
                continue
            L = 2 * (k1 + k2 + 1)
            floor_val = max(w[h1] * (2 * k2 + 2), w[h2] * (2 * k1 + 2), L * w[leaves[0]])
            if best is not None and floor_val >= best[0]:
                continue
            H = _bsearch(lambda h: _two_hub_periods(w, h1, h2, leaves, k1, k2, h) is not None, 4 * L * sum(w))
            if best is not None and H >= best[0]:
                continue
            p = _two_hub_periods(w, h1, h2, leaves, k1, k2, H)
            # Fill the k1 slots of h1 first, in order of increasing period, then the slots of h2.
            order = sorted(range(len(leaves)), key=lambda j: p[j])
            bins = [[] for _ in range(k1 + k2)]
            load = [Fraction(0)] * (k1 + k2)
            b = 0
            for j in order:
                while load[b] + Fraction(1, p[j]) > 1:
                    b += 1
                bins[b].append(j)
                load[b] += Fraction(1, p[j])
            side1 = [j for bb in bins[:k1] for j in bb]
            side2 = [j for bb in bins[k1:] for j in bb]
            if (k1 > 0 and not side1) or (k2 > 0 and not side2):
                continue  # dominated by a smaller (k1, k2)
            best = (H, k1, k2, p, bins, side1, side2)
    H, k1, k2, p, bins, side1, side2 = best
    L = 2 * (k1 + k2 + 1)
    P = max(p)
    seqs = []
    for s, bb in enumerate(bins):
        if bb:
            seqs.append(pinwheel_sequence([leaves[j] for j in bb], [p[j] for j in bb]))
        else:
            filler = side1 if s < k1 else side2
            seqs.append([leaves[filler[0]]])
    sched = []
    for c in range(P):
        sched.append(h1)
        for s in range(k1):
            sched += [seqs[s][c % len(seqs[s])], h1]
        sched.append(h2)
        for s in range(k1, k1 + k2):
            sched += [seqs[s][c % len(seqs[s])], h2]
    edges = [(h1, h2)] + [(h1, leaves[j]) for j in side1] + [(h2, leaves[j]) for j in side2]
    val = max(w[h1] * (2 * k2 + 2), w[h2] * (2 * k1 + 2), max(w[leaves[j]] * p[j] * L for j in range(len(leaves))))
    assert val == H, (w, val, H)
    return Design(H, edges, sched, {"k1": k1, "k2": k2, "hubs": (h1, h2), "periods_in_cycles": {leaves[j]: p[j] for j in range(len(leaves))}})


ALGS = {"path": path_sweep, "star_pow2": star_pow2, "star_base": star_base, "two_hub": two_hub}
COMBOS = {
    "path+star_pow2": ("path", "star_pow2"),
    "path+star_pow2+two_hub": ("path", "star_pow2", "two_hub"),
    "path+star_base": ("path", "star_base"),
    "path+star_base+two_hub": ("path", "star_base", "two_hub"),
}


# ---------------------------------------------------------------- universal lower bounds


def _split_ok(d):
    """d: list of Fractions. Is there a split into two parts, each of sum at most 1?"""
    tot = sum(d)
    if tot > 2:
        return False
    if tot <= 1:
        return True
    D = 1
    for x in d:
        D = lcm(D, x.denominator)
    vals = sorted((int(x * D) for x in d), reverse=True)
    T = sum(vals)
    need = T - D  # one part must have sum in [T - D, D]
    sums = {0}
    for v in vals:
        new = {s + v for s in sums if s + v <= D}
        sums |= new
        if any(s >= need for s in new):
            return True
    return False


def lower_bounds(w, split=True) -> dict:
    """Lower bounds on OPT(T, w) valid for every tree T on these weights (n >= 3).

    sum      W.
    max      2 w_(1): every gap is at least 2.
    second   4 w_(2): at most one vertex has all gaps equal to 2.
    cover    max_k 2 (k - 1) w_(k): the k heaviest vertices all have gap at most H / w_(k), and a set of k vertices of a tree with all gaps at most g forces g >= 2 (k - 1).
    bip      2 min over bipartitions of the heavier side.
    rdens    least H with sum_v 1 / (2 floor(H / (2 w_v))) <= 1 (gaps on a tree are even).
    split    least H for which the vertices split into two classes, each with sum of 1 / floor(H / (2 w_v)) at most 1 (each colour class is visited at half speed).
    """
    n = len(w)
    ws = sorted(w, reverse=True)
    W = sum(ws)
    out = {"sum": W, "max": 2 * ws[0], "second": 4 * ws[1], "cover": max(2 * k * ws[k] for k in range(n))}
    sums = {0}
    for x in ws:
        sums |= {s + x for s in sums if 2 * (s + x) <= W}
    out["bip"] = 2 * (W - max(sums))

    def rd(H):
        q = [H // (2 * x) for x in ws]
        return q[0] >= 1 and sum(Fraction(1, 2 * x) for x in q) <= 1

    out["rdens"] = _bsearch(rd, 2 * W)
    if split:

        def sp(H):
            q = [H // (2 * x) for x in ws]
            return q[0] >= 1 and _split_ok([Fraction(1, x) for x in q])

        out["split"] = _bsearch(sp, 2 * W)
    best = max(out.values())
    # OPT is w_v times an even gap for some v: round up to the next such value.
    out["best"] = min(-(-best // (2 * x)) * 2 * x for x in set(ws))
    return out
