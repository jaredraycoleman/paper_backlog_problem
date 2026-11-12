"""Degree structure of optimal trees.

For each weight vector, find every optimal labeled tree, then ask whether SOME optimal tree has each property:
  heap      : rooted somewhere with weights non-increasing away from the root
  degmono   : heavier vertex never has smaller degree (w_u > w_v implies deg u >= deg v)
  heavyhub  : a heaviest vertex has maximum degree
  lightleaf : every leaf weighs at most every internal vertex
  all       : heap and degmono and lightleaf together
Also records the smallest max degree among optimal trees and the number of internal vertices.

Usage: uv run python branching.py N5 N6
"""

import math
import sys
from collections import Counter
from functools import reduce
from multiprocessing import Pool

import networkx as nx
import numpy as np

from gbt.report import best_per_shape
from heap_check import heap_ordered
from search import partitions


def props(g, w):
    G = g.nx()
    deg = np.array([G.degree(v) for v in range(len(w))])
    n = len(w)
    degmono = all(deg[u] >= deg[v] for u in range(n) for v in range(n) if w[u] > w[v])
    heavyhub = any(deg[v] == deg.max() for v in range(n) if w[v] == w.max())
    leaves = [v for v in range(n) if deg[v] == 1]
    internal = [v for v in range(n) if deg[v] > 1]
    lightleaf = max(w[leaves]) <= min(w[internal])
    heap = heap_ordered(g, w)
    return {"heap": heap, "degmono": degmono, "heavyhub": heavyhub, "lightleaf": lightleaf,
            "all": heap and degmono and lightleaf}, int(deg.max()), len(internal)


def work(w):
    w = np.array(w, np.int64)
    res = best_per_shape(w)
    best = min(b for b, _ in res.values())
    trees = [g for s, (b, wins) in res.items() if b == best for g, _ in wins]
    P = [props(g, w) for g in trees]
    any_prop = {k: any(p[0][k] for p in P) for k in P[0][0]}
    return tuple(int(x) for x in w), any_prop, min(p[1] for p in P), sorted({p[2] for p in P}), [g.edges for g, p in zip(trees, P) if not p[0]["degmono"]][:1]


if __name__ == "__main__":
    for n, Nmax in zip((5, 6), map(int, sys.argv[1:] or ["30", "16"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=4)
        print(f"\nn = {n}, total weight up to {Nmax}: {len(out)} weight vectors")
        for k in out[0][1]:
            fails = [o for o in out if not o[1][k]]
            print(f"  some optimal tree satisfies {k:9s}: {len(out) - len(fails)}/{len(out)}" + (f"   e.g. fails for w = {fails[0][0]}" if fails else ""))
        print("  smallest max degree among optimal trees:", dict(sorted(Counter(o[2] for o in out).items())))
        # How does the hub count relate to the weights? Group by the number of internal vertices of the leanest optimal tree.
        print("  internal-vertex counts achievable by optimal trees (min):", dict(sorted(Counter(o[3][0] for o in out).items())))
        # Max degree versus largest weight share.
        by = {}
        for o in out:
            share = max(o[0]) / sum(o[0])
            by.setdefault(o[2], []).append(share)
        for d in sorted(by):
            s = np.array(by[d])
            print(f"    min max-degree {d}: largest weight share in [{s.min():.2f}, {s.max():.2f}], mean {s.mean():.2f}  ({len(s)} vectors)")
