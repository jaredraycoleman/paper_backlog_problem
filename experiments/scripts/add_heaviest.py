"""Adding a heaviest vertex: is an optimal tree for w an optimal tree for w minus its heaviest vertex with one vertex "split"?

Splitting a vertex o of a tree T' means: add the new vertex r next to o and move any subset of o's other neighbours from o to r. Contracting the edge (r, o) undoes it. For each weight vector w with heaviest vertex r, take every optimal tree T, contract each edge at r, and ask whether the result is an optimal tree for the remaining weights.

Special splits: "leaf" (r is a leaf hanging from o), "takeover" (r takes all of o's neighbours, o becomes a leaf of r), and o being the heaviest remaining vertex.
"""

import math
import sys
from collections import Counter
from functools import reduce
from multiprocessing import Pool

import numpy as np

from gbt.report import best_per_shape
from search import partitions


def optimal_trees(w):
    res = best_per_shape(w)
    best = min(b for b, _ in res.values())
    return best, [g.edges for s, (b, wins) in res.items() if b == best for g, _ in wins]


def key(edges):
    return frozenset((min(a, b), max(a, b)) for a, b in edges)


def work(w):
    w = np.array(w, np.int64)
    n = len(w)
    r = int(w.argmax())
    idx = {u: i for i, u in enumerate(u for u in range(n) if u != r)}
    w_sub = np.delete(w, r)
    best, trees = optimal_trees(w)
    sub_best, sub_trees = optimal_trees(w_sub)
    sub_set = {key(e) for e in sub_trees}
    second = w_sub.max()
    hits, reached = Counter(), set()
    for edges in trees:
        nb = [b if a == r else a for a, b in edges if r in (a, b)]
        for o in nb:
            contracted = key((idx[o if a == r else a], idx[o if b == r else b]) for a, b in edges if {a, b} != {r, o})
            if contracted not in sub_set:
                continue
            reached.add(contracted)
            deg_o = sum(o in e for e in edges)
            hits["any"] += 1
            if w[o] == second:
                hits["o is the heaviest remaining"] += 1
                if len(nb) == 1:
                    hits["leaf on the heaviest remaining"] += 1
                if deg_o == 1:
                    hits["takeover of the heaviest remaining"] += 1
            if len(nb) == 1:
                hits["leaf"] += 1
            if deg_o == 1:
                hits["takeover"] += 1
    return tuple(int(x) for x in w), int(best), int(sub_best), dict(hits), len(reached), len(sub_set)


if __name__ == "__main__":
    for n, Nmax in zip((5, 6), map(int, sys.argv[1:] or ["30", "16"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=4)
        print(f"\nn = {n}, total weight up to {Nmax}: {len(out)} weight vectors")
        for k in ("any", "o is the heaviest remaining", "leaf", "leaf on the heaviest remaining", "takeover", "takeover of the heaviest remaining"):
            print(f"  some optimal tree is a split of an optimal smaller tree ({k}): {sum(1 for o in out if o[3].get(k))}/{len(out)}")
        print(f"  every optimal smaller tree can be split into an optimal tree: {sum(1 for o in out if o[4] == o[5])}/{len(out)}; share of optimal smaller trees that can: {sum(o[4] for o in out) / sum(o[5] for o in out):.3f}")
        print(f"  OPT / OPT of smaller instance: min {min(o[1] / o[2] for o in out):.3f}, mean {np.mean([o[1] / o[2] for o in out]):.3f}, max {max(o[1] / o[2] for o in out):.3f}")
        for w, best, sub, hits, a, b in [o for o in out if not o[3].get("any")][:8]:
            print(f"    FAIL w = {w}: OPT {best}, smaller OPT {sub}")
