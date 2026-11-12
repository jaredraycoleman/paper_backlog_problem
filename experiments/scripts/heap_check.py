"""Is some optimal tree always heap-ordered?

A labeled tree is heap-ordered for weights w if some root r makes w non-increasing along every root-to-leaf path (ties allowed). For each weight vector we find every optimal labeled tree (all shapes, all tied labelings) and check whether at least one is heap-ordered.

Usage: uv run python scripts/heap_check.py N5 N6   (max total weight for n = 5 and n = 6)
"""

import math
import sys
from collections import Counter
from functools import reduce
from multiprocessing import Pool

import networkx as nx
import numpy as np

from gbt.report import best_per_shape
from search import partitions


def heap_ordered(g, w):
    G = g.nx()
    for r in G:
        if all(w[v] <= w[u] for u, v in nx.bfs_edges(G, r)):
            return True
    return False


def work(w):
    w = np.array(w, np.int64)
    res = best_per_shape(w)
    best = min(b for b, _ in res.values())
    opt_trees = [(s, g) for s, (b, wins) in res.items() if b == best for g, _ in wins]
    heap = [(s, g) for s, g in opt_trees if heap_ordered(g, w)]
    return tuple(w), len(opt_trees), len(heap), [s for s, _ in heap], [(s, g.edges) for s, g in opt_trees]


if __name__ == "__main__":
    for n, Nmax in zip((5, 6), map(int, sys.argv[1:] or ["30", "16"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=4)
        none = [o for o in out if o[2] == 0]
        all_heap = sum(o[1] == o[2] for o in out)
        print(f"n = {n}, total weight up to {Nmax}: {len(out)} weight vectors")
        print(f"  some optimal tree is heap-ordered: {len(out) - len(none)}")
        print(f"  every optimal tree is heap-ordered: {all_heap}")
        print(f"  no optimal tree is heap-ordered: {len(none)}")
        for w, k, _, _, trees in none[:8]:
            print(f"    w = {w}: {k} optimal trees, e.g. {trees[0][0]} {trees[0][1]}")
