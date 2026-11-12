"""How much does adjacency coupling cost on trees?

A walk on a tree alternates between the two colour classes P and Q, so each class gets exactly half the rounds. Restricted to one class the walk is a pinwheel schedule (repeats allowed) where vertex i must appear at least once every floor(H / (2 w_i)) turns. Dropping the requirement that consecutive picks share a neighbour gives the decoupled bound

    DEC(T) = max(PW(P), PW(Q)),   PW(S) = min H such that the half-speed pinwheel on S is schedulable,

which depends only on the bipartition of T. Since DEC(T) <= OPT(T), the ratio OPT / DEC measures the cost of coupling. We also report the combined bound max(DEC, centrality).

Usage: uv run python coupling.py N5 N6   (max total weight for n = 5 and n = 6)
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations
from multiprocessing import Pool

import numpy as np

from gbt.solver import _feasible, candidates, opt
from gbt.trees import labeled_trees
from search import partitions


def pinwheel_feasible(periods) -> bool:
    """Is there an infinite sequence (repeats allowed) containing each i at least once every periods[i] slots?"""
    k = len(periods)
    nbr_ptr = np.arange(0, k * k + 1, k, dtype=np.int64)
    nbr_idx = np.tile(np.arange(k, dtype=np.int64), k)
    dist = np.ones((k, k), np.int64) - np.eye(k, dtype=np.int64)
    status, _ = _feasible(nbr_ptr, nbr_idx, dist, np.asarray(periods, np.int64), 0, 50_000_000)
    assert status != -1
    return status == 1


def pinwheel_opt(ws) -> int:
    """Min H with periods floor(H / (2 w_i)) schedulable."""
    ws = np.asarray(ws, np.int64)
    lo = int(2 * ws.sum())
    hi = int(2 * len(ws) * ws.max())  # round robin
    cand = [h for h in candidates(2 * ws, lo, hi)]
    a, b = 0, len(cand) - 1
    while a < b:
        m = (a + b) // 2
        if pinwheel_feasible(cand[m] // (2 * ws)):
            b = m
        else:
            a = m + 1
    return cand[a]


def bipartition(g):
    side = [-1] * g.n
    side[0] = 0
    stack = [0]
    while stack:
        v = stack.pop()
        for u in g.nbr_idx[g.nbr_ptr[v]:g.nbr_ptr[v + 1]]:
            if side[u] < 0:
                side[u] = 1 - side[v]
                stack.append(int(u))
    return frozenset(i for i in range(g.n) if side[i] == 0)


def work(w):
    w = np.array(w, np.int64)
    n = len(w)
    pw = {}
    for k in range(1, n):
        for S in combinations(range(n), k):
            pw[frozenset(S)] = pinwheel_opt(w[list(S)])
    rows = []
    for shape, g in labeled_trees(n):
        P = bipartition(g)
        Q = frozenset(range(n)) - P
        dec = max(pw[P], pw[Q])
        cen = int(2 * np.max(w * g.dist.max(axis=1)))
        rows.append((shape, opt(g, w).H, dec, cen))
    return tuple(int(x) for x in w), rows


if __name__ == "__main__":
    for n, Nmax in zip((5, 6), map(int, sys.argv[1:] or ["24", "14"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=2)
        print(f"\nn = {n}, total weight up to {Nmax}: {len(out)} weight vectors, {len(out) * len(out[0][1])} (tree, weights) pairs")
        per = defaultdict(list)
        per_comb = defaultdict(list)
        for _, rows in out:
            for s, H, dec, cen in rows:
                per[s].append(H / dec)
                per_comb[s].append(H / max(dec, cen))
        print("  per tree: OPT / DEC and OPT / max(DEC, centrality)")
        print(f"    {'shape':18s} {'OPT=DEC':>9s} {'mean':>6s} {'max':>6s}   {'OPT=comb':>9s} {'mean':>6s} {'max':>6s}")
        for s in per:
            a, b = np.array(per[s]), np.array(per_comb[s])
            print(f"    {s:18s} {100 * np.mean(a == 1):8.1f}% {a.mean():6.3f} {a.max():6.3f}   {100 * np.mean(b == 1):8.1f}% {b.mean():6.3f} {b.max():6.3f}")
        # Design level: best tree versus best bipartition.
        d_dec, d_comb = [], []
        for w, rows in out:
            best = min(r[1] for r in rows)
            d_dec.append(best / min(r[2] for r in rows))
            d_comb.append(best / min(max(r[2], r[3]) for r in rows))
        d_dec, d_comb = np.array(d_dec), np.array(d_comb)
        print("  design: best tree OPT / min over trees of bound")
        print(f"    DEC only     : equal {100 * np.mean(d_dec == 1):5.1f}%, mean {d_dec.mean():.3f}, max {d_dec.max():.3f}")
        print(f"    DEC + centr. : equal {100 * np.mean(d_comb == 1):5.1f}%, mean {d_comb.mean():.3f}, max {d_comb.max():.3f}")
        worst = sorted(((min(r[1] for r in rows) / min(max(r[2], r[3]) for r in rows), w) for w, rows in out), reverse=True)[:5]
        for ratio, w in worst:
            print(f"      loosest: w = {w}, ratio {ratio:.3f}")
