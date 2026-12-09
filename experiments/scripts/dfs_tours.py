"""Is a single depth-first (Euler) tour always an optimal route?

A DFS tour of a tree crosses every edge once in each direction per period (period 2(n-1)). Every such tour comes from a choice of child order at each vertex. For each weight vector we compute
  tour_best : the best DFS tour over all labeled trees and all child orders
  opt       : the true optimum over all trees and all routes (from the exhaustive search)
and, on an optimal tree itself, whether some DFS tour attains its OPT.
"""

import json
from itertools import permutations, product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.solver import backlog
from gbt.trees import labeled_trees

ROOT = Path(__file__).resolve().parent.parent / "results"


def tours(g):
    """All DFS tours of the tree from vertex 0 (one period each, as vertex lists)."""
    nbrs = [list(g.nbr_idx[g.nbr_ptr[v]:g.nbr_ptr[v + 1]]) for v in range(g.n)]
    par = {0: -1}
    order = [0]
    for v in order:
        for u in nbrs[v]:
            if u != par[v]:
                par[int(u)] = v
                order.append(int(u))
    kids = [[int(u) for u in nbrs[v] if u != par[v]] for v in range(g.n)]
    choices = [list(permutations(k)) for k in kids]
    for pick in product(*choices):
        walk = []

        def rec(v):
            walk.append(v)
            for u in pick[v]:
                rec(u)
                walk.append(v)

        rec(0)
        yield walk[:-1]


def best_tour(g, w):
    return min(backlog(t, w) for t in tours(g))


def work(r):
    w = np.array(r["w"], np.int64)
    n = len(w)
    tb = min(best_tour(g, w) for _, g in labeled_trees(n))
    return r["w"], r["best"], tb, r["optimal_shapes"]


if __name__ == "__main__":
    for n, cap in ((5, 30), (6, 22)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        with Pool() as pool:
            out = pool.map(work, rows, chunksize=8)
        ratio = np.array([tb / b for _, b, tb, _ in out])
        print(f"n = {n}: {len(out)} weight vectors")
        print(f"  best DFS tour (any tree) equals the true optimum: {int(np.sum(ratio == 1))} ({100 * np.mean(ratio == 1):.1f}%)")
        print(f"  ratio best DFS tour / optimum: mean {ratio.mean():.3f}, max {ratio.max():.3f}")
        by = {}
        for _, b, tb, shapes in out:
            for s in shapes:
                a = by.setdefault(s, [0, 0])
                a[0] += tb == b
                a[1] += 1
        for s, (a, b) in by.items():
            print(f"    when {s} is optimal: DFS tour optimal in {a}/{b}")
        worst = sorted(out, key=lambda o: -o[2] / o[1])[:3]
        for w, b, tb, shapes in worst:
            print(f"    worst: w = {w}, optimum {b} ({shapes}), best DFS tour {tb}")
        small = min((o for o in out if o[2] != o[1]), key=lambda o: sum(o[0]))
        print(f"    smallest failure: w = {small[0]}, optimum {small[1]}, best DFS tour {small[2]}")
