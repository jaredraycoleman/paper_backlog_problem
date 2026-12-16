"""Evaluate the sweep-with-detours route on caterpillars.

(a) Route quality: on the recorded optimal tree (when it is a caterpillar), sweep backlog against the exact OPT of that tree.
(b) Design quality: best sweep value over heavy-spine caterpillars (spine = the k heaviest in the optimal path order, every assignment of the remaining vertices to spine vertices) against the true best tree.
Every reported sweep value is recomputed from the explicit schedule.
"""

import json
import random
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gbt.caterpillar import decompose, sweep
from gbt.design import best_heap_tree
from gbt.solver import backlog

ROOT = Path(__file__).resolve().parent.parent / "results"


def path_order(k):
    """Positions for ranks 0..k-1 along a path: heaviest in the middle, alternating outward."""
    order = []
    for r in range(k):
        if r % 2 == 0:
            order.append(r)
        else:
            order.insert(0, r)
    return order


def checked(w, spine, leaves_at):
    H, sch = sweep(w, spine, leaves_at)
    actual = backlog(sch, w)
    assert actual <= H, (w, spine, leaves_at, H, actual)
    return actual


def best_sweep_design(w):
    n = len(w)
    best = None
    for k in range(1, n):
        spine = path_order(k)
        rest = list(range(k, n))
        for assign in product(range(k), repeat=len(rest)):
            leaves_at = [[] for _ in range(k)]
            for v, j in zip(rest, assign):
                leaves_at[j].append(v)
            if k > 1 and (not leaves_at[0] or not leaves_at[-1]):
                continue  # spine ends must carry a leaf, otherwise they are leaves themselves
            H = checked(w, spine, leaves_at)
            if best is None or H < best[0]:
                best = (H, k)
    return best


def work(args):
    w, truth, edges = args
    n = len(w)
    if edges is None:
        r = best_heap_tree(w)
        truth, edges = r.H, r.edges
    dec = decompose(n, edges)
    route = checked(w, *dec) / truth if dec else None
    H, k = best_sweep_design(w)
    return w, truth, route, H / truth, k


def run(name, items):
    with Pool(10) as pool:
        out = pool.map(work, items, chunksize=2)
    route = np.array([o[2] for o in out if o[2] is not None])
    design = np.array([o[3] for o in out])
    print(f"{name}: {len(out)} weight vectors")
    print(f"  (a) route on the optimal caterpillar ({len(route)} trees): equals OPT {100 * np.mean(route == 1):.1f}%, mean ratio {route.mean():.3f}, worst {route.max():.3f}")
    print(f"  (b) best sweep design vs best tree: optimal {100 * np.mean(design == 1):.1f}%, mean ratio {design.mean():.3f}, worst {design.max():.3f}")
    worst = sorted(out, key=lambda o: -o[3])[:3]
    print("      worst:", [(o[0], round(o[3], 3)) for o in worst])
    print("      spine length of the best sweep design:", dict(sorted(__import__("collections").Counter(o[4] for o in out).items())))


if __name__ == "__main__":
    rng = random.Random(0)
    for n, cap in ((5, 30), (6, 22)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        run(f"n = {n} (total up to {cap})", [(r["w"], None, None) for r in rows])
    for n, f, m in ((7, "n7_conjectures_range8.jsonl", 600), (7, "n7_conjectures_random500x20.jsonl", 500), (8, "n8_conjectures_range6.jsonl", 400)):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        rows = rng.sample(rows, min(m, len(rows)))
        run(f"n = {n} ({f}, sample {len(rows)})", [(r["w"], r["H_heap"], r["heap_edges"]) for r in rows])
