"""Divide and conquer: can an optimal tree be built by joining optimal trees of two parts with one edge?

For weights w and a split of the vertices into parts A and B, take every optimal tree on A and every optimal tree on B, join them with one edge in every possible way, and solve the result exactly. M(A, B) is the best value obtained. Compared with the true optimum from the exhaustive search.

Join rules: any (any vertex of A to any vertex of B), heap (the heaviest vertex of one part attached to a vertex at least as heavy in the other), roots (heaviest to heaviest).
Split rules reported: any split, any split with both parts of size at least 2, and three fixed rules (by sorted rank).
"""

import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.report import best_per_shape
from gbt.solver import Graph, opt

ROOT = Path(__file__).resolve().parent.parent / "results"
_cache = {}


def optimal_trees(ws):
    """(OPT, list of edge lists) for a weight tuple; vertices are 0..k-1."""
    if ws not in _cache:
        if len(ws) == 1:
            _cache[ws] = (0, [[]])
        else:
            res = best_per_shape(list(ws))
            best = min(b for b, _ in res.values())
            _cache[ws] = (best, [list(g.edges) for b, wins in res.values() if b == best for g, _ in wins])
    return _cache[ws]


def work(r):
    w = np.array(r["w"], np.int64)  # sorted nonincreasing
    n, truth = len(w), r["best"]
    out = {}
    for k in range(1, n // 2 + 1):
        for A in combinations(range(n), k):
            B = tuple(i for i in range(n) if i not in A)
            if 2 * k == n and A > B:
                continue
            HA, TA = optimal_trees(tuple(int(w[i]) for i in A))
            HB, TB = optimal_trees(tuple(int(w[i]) for i in B))
            best = {"any": None, "heap": None, "roots": None}
            rA, rB = A[0], B[0]  # heaviest of each part
            for ea in TA:
                for eb in TB:
                    base = [(A[a], A[b]) for a, b in ea] + [(B[a], B[b]) for a, b in eb]
                    for u in A:
                        for v in B:
                            H = opt(Graph.from_edges(n, base + [(u, v)]), w).H
                            rules = ["any"]
                            if (u == rA and w[v] >= w[u]) or (v == rB and w[u] >= w[v]):
                                rules.append("heap")
                            if u == rA and v == rB:
                                rules.append("roots")
                            for rule in rules:
                                if best[rule] is None or H < best[rule]:
                                    best[rule] = H
            out[A] = (best, HA, HB)
    return r["w"], truth, out


if __name__ == "__main__":
    for n, cap in ((5, int(sys.argv[1]) if len(sys.argv) > 1 else 24), (6, int(sys.argv[2]) if len(sys.argv) > 2 else 16)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        with Pool() as pool:
            res = pool.map(work, rows, chunksize=2)
        N = len(res)
        print(f"\nn = {n}, total weight up to {cap}: {N} weight vectors")
        fixed = {
            "heaviest half | lightest half": tuple(range(n // 2)),
            "alternating ranks (1st, 3rd, ...)": tuple(range(0, n, 2))[: n // 2] if n % 2 == 0 else tuple(range(1, n, 2)),
            "heaviest two | rest": (0, 1),
        }
        for rule in ("any", "heap", "roots"):
            def ok(sel):
                return sum(any(v[0][rule] == truth for A, v in out.items() if sel(A)) for _, truth, out in res)
            print(f"  join rule '{rule}':")
            print(f"    some split reaches the optimum: {ok(lambda A: True)}/{N};  some split with both parts of size >= 2: {ok(lambda A: len(A) >= 2)}/{N}")
            for name, A0 in fixed.items():
                key = A0 if A0 in res[0][2] else tuple(i for i in range(n) if i not in A0)
                vals = np.array([out[key][0][rule] / truth for _, truth, out in res])
                print(f"    fixed split, {name}: optimal {100 * np.mean(vals == 1):.1f}%, mean ratio {vals.mean():.3f}, worst {vals.max():.3f}")
        pairs = [(v[0]["any"], v[1], v[2], truth) for _, truth, out in res for A, v in out.items() if len(A) >= 2]
        M, HA, HB, T = map(np.array, zip(*pairs))
        print(f"  all {len(pairs)} (weights, split) pairs with both parts >= 2, best merge M:")
        print(f"    M equals the optimum: {100 * np.mean(M == T):.1f}%;  M / (OPT_A + OPT_B): max {np.max(M / (HA + HB)):.3f};  M / max(OPT_A, OPT_B): min {np.min(M / np.maximum(HA, HB)):.3f}, max {np.max(M / np.maximum(HA, HB)):.3f}")
