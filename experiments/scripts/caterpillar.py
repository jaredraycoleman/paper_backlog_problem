"""Is some optimal tree always a caterpillar (a path of internal vertices, the spine, with leaves attached)?

Every tree on at most 6 vertices is a caterpillar, so n = 7 is the first test. For each solved weight vector whose recorded optimal tree is not a caterpillar, search all heap-ordered caterpillars for one that attains the optimum. By the heap-order theorem the best labeling of any shape is heap-ordered, so this search is exhaustive over caterpillars.
"""

import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np

from gbt.solver import Graph, feasible, opt
from gbt.traffic import cheap_bound, traffic_bound

ROOT = Path(__file__).resolve().parent.parent / "results"


def is_caterpillar(n, edges):
    G = nx.Graph(edges)
    inner = [v for v in G if G.degree(v) > 1]
    if len(inner) <= 1:
        return True
    S = G.subgraph(inner)
    return nx.is_connected(S) and max(d for _, d in S.degree()) <= 2


def work(r):
    w = np.array(r["w"], np.int64)
    n, H = len(w), r["H_heap"]
    best = None
    for parents in product(*[range(k) for k in range(1, n)]):
        edges = [(k, parents[k - 1]) for k in range(1, n)]
        if not is_caterpillar(n, edges):
            continue
        g = Graph.from_edges(n, edges)
        if cheap_bound(g, w) > H or traffic_bound(g, w, upper=H + 1) > H:
            continue
        if feasible(g, w, H) is not None:
            return r["w"], H, H, edges
    # No caterpillar attains H: find the best caterpillar value.
    for parents in product(*[range(k) for k in range(1, n)]):
        edges = [(k, parents[k - 1]) for k in range(1, n)]
        if not is_caterpillar(n, edges):
            continue
        g = Graph.from_edges(n, edges)
        res = opt(g, w, below=best) if best is not None else opt(g, w)
        if res is not None:
            best = res.H
    return r["w"], H, best, None


if __name__ == "__main__":
    for n, f in ((7, "n7_conjectures_range8.jsonl"), (7, "n7_conjectures_random500x20.jsonl"), (8, "n8_conjectures_range6.jsonl")):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        todo = [r for r in rows if not is_caterpillar(n, r["heap_edges"])]
        with Pool(10) as pool:
            out = pool.map(work, todo, chunksize=1)
        fails = [o for o in out if o[3] is None]
        print(f"{f}: {len(rows)} vectors; recorded optimum not a caterpillar in {len(todo)}; of those, some caterpillar is optimal in {len(todo) - len(fails)}; no optimal caterpillar: {len(fails)}", flush=True)
        for w, H, best, _ in sorted(fails, key=lambda o: -o[2] / o[1])[:6]:
            print(f"    w = {w}: optimum {H}, best caterpillar {best} (ratio {best / H:.3f})")
