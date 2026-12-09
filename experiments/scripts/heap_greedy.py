"""Greedy heap construction: add vertices heaviest first, commit to one attachment point each, no backtracking.

Two rules for choosing the parent of the next vertex:
  bound : minimize the cheap bound (balance, centrality) of the partial tree; ties go to the heavier parent
  exact : minimize the exact OPT of the partial tree; ties by cheap bound, then heavier parent
Compared with the true optimum from the exhaustive search.
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.design import cheap_bound
from gbt.solver import Graph, opt
from gbt.traffic import traffic_bound

ROOT = Path(__file__).resolve().parent.parent / "results"


def greedy(w, rule):
    ws = np.sort(np.asarray(w, np.int64))[::-1].copy()
    n = len(ws)
    parent = [-1, 0]
    for k in range(2, n):
        best = None
        for p in range(k):
            g = Graph.from_edges(k + 1, [(i, parent[i]) for i in range(1, k)] + [(k, p)])
            lb = cheap_bound(g, ws[: k + 1])
            if rule == "bound":
                key = (lb, p)
            elif rule == "traffic":
                key = (traffic_bound(g, ws[: k + 1]), lb, p)
            else:
                key = (opt(g, ws[: k + 1]).H, lb, p)
            if best is None or key < best[0]:
                best = (key, p)
        parent.append(best[1])
    return opt(Graph.from_edges(n, [(i, parent[i]) for i in range(1, n)]), ws).H


def work(r):
    return r["best"], greedy(r["w"], "bound"), greedy(r["w"], "exact"), r["per_shape"]["star"], r["w"], greedy(r["w"], "traffic")


if __name__ == "__main__":
    for n, cap in ((5, 30), (6, 22)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        with Pool() as pool:
            out = pool.map(work, rows, chunksize=4)
        print(f"n = {n}: {len(out)} weight vectors")
        for name, col in (("greedy by cheap bound", 1), ("greedy by traffic bound", 5), ("greedy by exact partial OPT", 2), ("always the max-centred star", 3)):
            ratio = np.array([o[col] / o[0] for o in out])
            worst = max(out, key=lambda o: o[col] / o[0])
            print(f"  {name:30s}: optimal {100 * np.mean(ratio == 1):5.1f}%, mean ratio {ratio.mean():.3f}, worst {ratio.max():.3f} at w = {worst[4]}")
