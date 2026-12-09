"""End-to-end test of the heap-ordering theorem (results/heap_proof_notes.md).

For random integer weight vectors and EVERY labeled tree on n vertices: take the solver's optimal walk, compute its gaps T, root the tree at a minimizer of T, and move the weights so that heavier weights sit on smaller T (ties broken by depth). Check that the new labeling is heap-ordered and that the same walk has backlog at most OPT of the original labeling. Also records non-heap-ordered trees that are optimal for the design problem (so "every optimal tree is heap-ordered" is false) and optimal walks whose gap minimizer is not a heaviest vertex.

Usage: uv run python scripts/heapproof_relabel.py [--n 5] [--trials 40] [--wmax 12]
"""

from __future__ import annotations

import argparse
import random

import networkx as nx
import numpy as np

from gbt.solver import gaps, opt
from gbt.trees import labeled_trees


def heap_ordered(G: nx.Graph, w) -> bool:
    """Heap-ordered for some heaviest root."""
    n = len(w)
    for r in range(n):
        if w[r] != max(w):
            continue
        if all(w[b] <= w[a] for a, b in nx.bfs_edges(G, r)):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--wmax", type=int, default=12)
    args = ap.parse_args()
    n = args.n
    rng = random.Random(1)
    trees = labeled_trees(n)
    nonheap_opt = None
    min_not_heaviest = None
    checked = 0
    for _ in range(args.trials):
        w = np.array([rng.randint(1, args.wmax) for _ in range(n)], np.int64)
        best = None
        rows = []
        for name, g in trees:
            r = opt(g, w)
            G = g.nx()
            T = gaps(r.schedule, n)
            root = int(np.argmin(T))
            depth = nx.single_source_shortest_path_length(G, root)
            order = sorted(range(n), key=lambda v: (T[v], depth[v]))
            w2 = np.empty(n, np.int64)
            w2[order] = np.sort(w)[::-1]
            assert int(np.max(w2 * T)) <= r.H, (g.edges, w, r.schedule)
            assert all(w2[b] <= w2[a] for a, b in nx.bfs_edges(G, root)), (g.edges, w, r.schedule, T)
            assert w2[root] == w.max()
            checked += 1
            rows.append((r.H, name, g, r.schedule, T))
            if best is None or r.H < best:
                best = r.H
        for H, name, g, sched, T in rows:
            if H == best and not heap_ordered(g.nx(), w) and nonheap_opt is None:
                nonheap_opt = (w.tolist(), name, g.edges, H)
            if w[int(np.argmin(T))] != w.max() and T[int(np.argmax(w))] > T.min() and min_not_heaviest is None:
                min_not_heaviest = (w.tolist(), name, g.edges, sched, T.tolist(), H)
    print(f"n={n}: {checked} (tree, weights) pairs, relabeling always heap-ordered with backlog at most OPT")
    print("optimal design tree that is not heap-ordered (w, shape, edges, OPT):", nonheap_opt)
    print("optimal walk whose gap minimizer is not a heaviest vertex (w, shape, edges, walk, T, H):", min_not_heaviest)


if __name__ == "__main__":
    main()
