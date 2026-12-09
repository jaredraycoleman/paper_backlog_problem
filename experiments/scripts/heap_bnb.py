"""Validate heap-ordered branch and bound against the exhaustive search, then run it where exhaustive search is impractical.

Each run is done twice: pruning with the cheap bound (balance and centrality) and with the traffic bound.

Usage: uv run python scripts/heap_bnb.py
"""

import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.design import best_heap_tree
from gbt.solver import Graph, backlog, is_walk

ROOT = Path(__file__).resolve().parent.parent / "results"
BOUNDS = ("cheap", "traffic")


def run(args):
    w, bound = args
    t = time.time()
    r = best_heap_tree(w, bound=bound)
    g = Graph.from_edges(len(w), r.edges)
    assert is_walk(g, r.schedule) and backlog(r.schedule, w) == r.H
    return tuple(w), r.H, r.stats, time.time() - t


def report(out):
    full = np.array([s["exact_full"] for _, _, s, _ in out])
    part = np.array([s["exact_partial"] for _, _, s, _ in out])
    secs = np.array([t for *_, t in out])
    print(f"    exact solves per vector: full trees mean {full.mean():.1f} (max {full.max()}), partial trees mean {part.mean():.1f}; time mean {secs.mean():.2f}s, max {secs.max():.2f}s")


def validate(n, max_total):
    rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= max_total]
    truth = {tuple(r["w"]): r["best"] for r in rows}
    print(f"n = {n} (total weight up to {max_total}): {len(truth)} weight vectors; labeled trees {n ** (n - 2)}, heap-ordered {math_fact(n - 1)}")
    for bound in BOUNDS:
        with Pool() as pool:
            out = pool.map(run, [(w, bound) for w in truth], chunksize=4)
        match = sum(H == truth[w] for w, H, _, _ in out)
        print(f"  [{bound} bound] matches the exhaustive optimum: {match}/{len(out)}")
        report(out)


def explore(n, count, max_weight, seed=0):
    rng = random.Random(seed)
    ws = set()
    while len(ws) < count:
        ws.add(tuple(sorted((rng.randint(1, max_weight) for _ in range(n)), reverse=True)))
    print(f"n = {n}: {count} random weight vectors (weights 1..{max_weight}), no ground truth; labeled trees {n ** (n - 2)}, heap-ordered {math_fact(n - 1)}")
    results = {}
    for bound in BOUNDS:
        with Pool() as pool:
            out = pool.map(run, [(w, bound) for w in sorted(ws)], chunksize=1)
        results[bound] = {w: H for w, H, _, _ in out}
        print(f"  [{bound} bound]")
        report(out)
    print(f"  both bounds return the same value on every vector: {results['cheap'] == results['traffic']}")


def math_fact(k):
    return int(np.prod(range(1, k + 1)))


if __name__ == "__main__":
    validate(5, 30)
    validate(6, 22)
    explore(7, 40, 8)
    explore(8, 16, 6)
