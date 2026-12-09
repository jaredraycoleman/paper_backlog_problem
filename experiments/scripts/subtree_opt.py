"""Are the two sides of an edge of an optimal tree optimal trees for their own weights?

For every optimal tree T and every edge {u, v}, each side S (with at least 3 vertices, so that a choice exists) is compared with the best tree on S's weights. We also record the colour imbalance of each side: (weight at even distance from the cut endpoint) minus (weight at odd distance). Standing alone, a tree's two colour classes are visited equally often. As a side of a bigger tree, the class containing the cut endpoint must be visited more often than the other, by exactly the traffic on the cut edge.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.report import best_per_shape
from gbt.solver import Graph, opt

ROOT = Path(__file__).resolve().parent.parent / "results"
_best = {}


def best_value(ws):
    if ws not in _best:
        _best[ws] = min(b for b, _ in best_per_shape(list(ws)).values())
    return _best[ws]


def work(r):
    w = np.array(r["w"], np.int64)
    n = len(w)
    res = best_per_shape(w)
    best = min(b for b, _ in res.values())
    out = []
    for s, (b, wins) in res.items():
        if b != best:
            continue
        for g, _ in wins:
            tree_rows = []
            for u, v in g.edges:
                for root, other in ((u, v), (v, u)):
                    side = [y for y in range(n) if g.dist[y, root] < g.dist[y, other]]
                    if len(side) < 3:
                        continue
                    idx = {y: i for i, y in enumerate(side)}
                    sub = Graph.from_edges(len(side), [(idx[a], idx[b]) for a, b in g.edges if a in idx and b in idx])
                    ws = w[side]
                    alone = opt(sub, ws).H
                    ideal = best_value(tuple(sorted(map(int, ws), reverse=True)))
                    alt = int(sum(w[y] * (1 if g.dist[y, root] % 2 == 0 else -1) for y in side))
                    tree_rows.append((alone == ideal, alone / ideal, alt, int(w[root]) == int(ws.max())))
            out.append(tree_rows)
    return out


if __name__ == "__main__":
    for n, cap in ((5, 30), (6, 16)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        with Pool() as pool:
            res = pool.map(work, rows, chunksize=4)
        sides = [x for vec in res for tree in vec for x in tree]
        okv = np.array([x[0] for x in sides]); ratio = np.array([x[1] for x in sides]); alt = np.array([x[2] for x in sides]); rootmax = np.array([x[3] for x in sides])
        some = sum(any(all(x[0] for x in tree) for tree in vec) for vec in res)
        print(f"\nn = {n}, total weight up to {cap}: {len(res)} weight vectors, {len(sides)} sides of size >= 3 across all optimal trees")
        print(f"  side is an optimal tree for its own weights: {100 * okv.mean():.1f}%  (mean ratio {ratio.mean():.3f}, worst {ratio.max():.3f})")
        print(f"  some optimal tree has every side optimal: {some}/{len(res)}")
        print(f"  cut endpoint is the side's heaviest vertex: {100 * rootmax.mean():.1f}%")
        print(f"  colour imbalance of the side (cut endpoint's class minus the other): positive {100 * np.mean(alt > 0):.1f}%, zero {100 * np.mean(alt == 0):.1f}%, negative {100 * np.mean(alt < 0):.1f}%")
        for lab, m in (("positive", alt > 0), ("zero or negative", alt <= 0)):
            if m.any():
                print(f"    sides with {lab} imbalance: optimal alone {100 * okv[m].mean():.1f}%")
