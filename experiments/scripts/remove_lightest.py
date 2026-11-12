"""Does deleting the lightest vertex from an optimal tree leave an optimal tree for the remaining weights?

For each weight vector w on n vertices, take every optimal labeled tree T. Let v be a lightest vertex that is a leaf of T (if the lightest vertices are all internal, deletion disconnects T and the test fails). Compare OPT(T - v, w - v) with the best tree value for w - v.

Reported per weight vector:
  some : at least one optimal tree passes (equivalently, an optimal n-tree is an optimal (n-1)-tree plus one leaf)
  all  : every optimal tree passes
"""

import math
import sys
from functools import reduce
from multiprocessing import Pool

import numpy as np

from gbt.report import best_per_shape
from gbt.solver import Graph, opt
from search import partitions


def delete_vertex(g, v):
    keep = [u for u in range(g.n) if u != v]
    idx = {u: i for i, u in enumerate(keep)}
    return Graph.from_edges(g.n - 1, [(idx[a], idx[b]) for a, b in g.edges if v not in (a, b)])


def work(w):
    w = np.array(w, np.int64)
    n = len(w)
    res = best_per_shape(w)
    best = min(b for b, _ in res.values())
    trees = [(s, g) for s, (b, wins) in res.items() if b == best for g, _ in wins]
    lightest = [v for v in range(n) if w[v] == w.min()]
    v0 = lightest[0]
    w_sub = np.delete(w, v0)  # the reduced weight vector does not depend on which lightest vertex is removed
    sub_best = min(b for b, _ in best_per_shape(w_sub).values())
    verdicts = []
    for s, g in trees:
        deg = np.bincount(np.array(g.edges).ravel(), minlength=n)
        leaves = [v for v in lightest if deg[v] == 1]
        if not leaves:
            verdicts.append((s, g.edges, None, "lightest is internal"))
            continue
        vals = [opt(delete_vertex(g, v), np.delete(w, v)).H for v in leaves]
        verdicts.append((s, g.edges, min(vals), "ok" if min(vals) == sub_best else "worse"))
    return tuple(int(x) for x in w), int(best), int(sub_best), verdicts


if __name__ == "__main__":
    distinct = "--distinct" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for n, Nmax in zip((5, 6), map(int, args or ["30", "16"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1 and (not distinct or len(set(w)) == n)]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=4)
        some = [o for o in out if any(v[3] == "ok" for v in o[3])]
        allp = [o for o in out if all(v[3] == "ok" for v in o[3])]
        print(f"\nn = {n}, total weight up to {Nmax}{', all weights distinct' if distinct else ''}: {len(out)} weight vectors")
        print(f"  some optimal tree minus its lightest leaf is optimal: {len(some)}/{len(out)}")
        print(f"  every optimal tree minus its lightest leaf is optimal: {len(allp)}/{len(out)}")
        fails = [o for o in out if o not in some]
        for w, best, sub, verdicts in fails[:6]:
            s, e, val, why = verdicts[0]
            print(f"    FAIL w = {w}: OPT {best}; best for w minus lightest {sub}; e.g. {s} {e} gives {val} ({why})")
        partial = [o for o in some if o not in allp]
        for w, best, sub, verdicts in partial[:4]:
            bad = next(v for v in verdicts if v[3] != "ok")
            print(f"    some-not-all w = {w}: optimal tree {bad[0]} {bad[1]} leaves {bad[2]} vs best {sub} ({bad[3]})")
