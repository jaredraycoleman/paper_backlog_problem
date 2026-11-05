"""Cross-check the exact solver against brute-force enumeration of closed walks."""

import random

import numpy as np

from gbt.solver import Graph, backlog, gaps, opt
from gbt.trees import labeled_trees


def brute_opt(graph: Graph, w, max_len: int) -> int:
    """Min backlog over closed walks through vertex 0 of length <= max_len."""
    n = graph.n
    nbrs = [list(graph.nbr_idx[graph.nbr_ptr[v]:graph.nbr_ptr[v + 1]]) for v in range(n)]
    best = None

    def rec(walk):
        nonlocal best
        L = len(walk)
        if L >= 2 and 0 in nbrs[walk[-1]] and len(set(walk)) == n:
            h = backlog(walk, w)
            if best is None or h < best:
                best = h
        if L == max_len:
            return
        for u in nbrs[walk[-1]]:
            rec(walk + [int(u)])

    rec([0])
    return best


def test_gaps_simple():
    assert list(gaps([0, 1, 2, 3, 2, 1], 4)) == [6, 4, 4, 6]


def test_against_brute_force():
    rng = random.Random(0)
    for n in (3, 4):
        trees = labeled_trees(n)
        for _ in range(40):
            _, g = rng.choice(trees)
            w = np.array([rng.randint(1, 5) for _ in range(n)])
            r = opt(g, w)
            b = brute_opt(g, w, 12 if n == 4 else 14)
            assert r.H <= b, (g.edges, w, r.H, b)
            assert r.H == b, (g.edges, w, r.H, b, r.schedule)
            assert backlog(r.schedule, w) == r.H


def test_cycle_and_complete_graph():
    # Cycle with uniform weights: OPT is n (gap n for everyone).
    g = Graph.from_edges(5, [(i, (i + 1) % 5) for i in range(5)])
    assert opt(g, [1] * 5).H == 5
    # Complete graph with uniform weights: round robin, OPT = n.
    g = Graph.from_edges(4, [(a, b) for a in range(4) for b in range(a + 1, 4)])
    assert opt(g, [1] * 4).H == 4
