"""Enumerate labeled trees on n vertices and classify them by shape."""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import networkx as nx

from .solver import Graph


def prufer_to_edges(seq, n):
    degree = [1] * n
    for x in seq:
        degree[x] += 1
    edges = []
    for x in seq:
        leaf = min(i for i in range(n) if degree[i] == 1)
        edges.append((leaf, x))
        degree[leaf] -= 1
        degree[x] -= 1
    u, v = [i for i in range(n) if degree[i] == 1]
    edges.append((u, v))
    return edges


def shape_name(T: nx.Graph) -> str:
    """Readable name for small unlabeled trees."""
    n = T.number_of_nodes()
    degs = sorted((d for _, d in T.degree()), reverse=True)
    if degs[0] <= 2:
        return "path"
    if degs[0] == n - 1:
        return "star"
    branch = [v for v in T if T.degree(v) >= 3]
    if len(branch) == 1:
        c = branch[0]
        legs = []
        for u in T.neighbors(c):
            length, prev, cur = 1, c, u
            while T.degree(cur) == 2:
                nxt = next(x for x in T.neighbors(cur) if x != prev)
                prev, cur = cur, nxt
                length += 1
            legs.append(length)
        return "spider(" + ",".join(map(str, sorted(legs, reverse=True))) + ")"
    # Two or more branch vertices.
    if len(branch) == 2 and T.has_edge(*branch) and all(T.degree(v) <= 1 or v in branch for v in T):
        a, b = branch
        return f"double-star({T.degree(a) - 1},{T.degree(b) - 1})"
    return "tree[" + "".join(map(str, degs)) + "]"


@lru_cache(maxsize=None)
def labeled_trees(n: int) -> tuple[tuple[str, Graph], ...]:
    """All n^(n-2) labeled trees on {0..n-1}, each with its shape name."""
    out = []
    for seq in product(range(n), repeat=n - 2):
        edges = prufer_to_edges(seq, n)
        g = Graph.from_edges(n, edges)
        out.append((shape_name(g.nx()), g))
    return tuple(out)


def shapes(n: int) -> list[str]:
    return sorted({s for s, _ in labeled_trees(n)}, key=lambda s: (s != "path", s != "star", s))
