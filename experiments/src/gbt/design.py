"""Heap-ordered branch and bound for the tree design problem.

Sort the weights from heaviest to lightest. A tree is heap-ordered (rooted at a heaviest vertex, weights never increasing away from the root) exactly when it can be built by adding the vertices in that order, each as a leaf of a vertex already placed. So the heap-ordered trees are the (n-1)! sequences of attachment choices.

Pruning is valid because OPT never decreases when a leaf is added: in any walk on the bigger tree, every visit to the new leaf l looks like (p, l, p) for its neighbour p, and replacing each such triple by p gives a walk on the smaller tree in which no gap grows. Hence both the exact OPT of a partial tree and its cheap bounds (balance and centrality) are lower bounds for every completion.

The search is exact over heap-ordered trees. It is exact for the design problem whenever some optimal tree is heap-ordered, which held in every case tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .solver import Graph, opt
from .traffic import traffic_bound


def cheap_bound(g: Graph, w: np.ndarray) -> int:
    """max(density, balance, centrality): all valid lower bounds on OPT(g, w)."""
    return max(int(w.sum()), int(2 * np.max(g.indep_masks @ w)), int(2 * np.max(w * g.dist.max(axis=1))))


@dataclass
class DesignResult:
    H: int
    edges: list[tuple[int, int]]  # in the caller's vertex labels
    schedule: list[int]  # in the caller's vertex labels
    stats: dict = field(default_factory=dict)


def best_heap_tree(w, partial_check: bool = True, bound: str = "traffic") -> DesignResult:
    """bound: "cheap" (balance and centrality) or "traffic" (the LP bound of gbt.traffic, which dominates it)."""
    w = np.asarray(w, np.int64)
    n = len(w)
    order = np.argsort(-w, kind="stable")  # sorted position -> original label
    ws = w[order]
    stats = {"nodes": 0, "exact_full": 0, "exact_partial": 0}

    def graph(parent, k):
        return Graph.from_edges(k, [(i, parent[i]) for i in range(1, k)])

    # Incumbent: the star centred on the heaviest vertex.
    star_parent = [-1] + [0] * (n - 1)
    r = opt(graph(star_parent, n), ws)
    best = {"H": r.H, "parent": star_parent, "schedule": r.schedule}

    parent = [-1] * n

    def rec(k):
        """Vertices 0..k-1 are placed; place vertex k."""
        if k == n:
            stats["exact_full"] += 1
            res = opt(graph(parent, n), ws, below=best["H"])
            if res is not None:
                best.update(H=res.H, parent=list(parent), schedule=res.schedule)
            return
        kids = []
        for p in range(k):
            parent[k] = p
            g = graph(parent, k + 1)
            stats["nodes"] += 1
            lb = cheap_bound(g, ws[: k + 1])
            if bound == "traffic" and lb < best["H"]:
                lb = traffic_bound(g, ws[: k + 1], upper=best["H"])
            if lb < best["H"]:
                kids.append((lb, p, g))
        kids.sort(key=lambda t: t[0])
        for lb, p, g in kids:
            if lb >= best["H"]:
                break
            parent[k] = p
            if partial_check and 3 <= k + 1 < n:
                stats["exact_partial"] += 1
                if opt(g, ws[: k + 1], below=best["H"]) is None:
                    continue
            rec(k + 1)
        parent[k] = -1

    rec(1)
    edges = [(int(order[i]), int(order[best["parent"][i]])) for i in range(1, n)]
    schedule = [int(order[v]) for v in best["schedule"]]
    return DesignResult(int(best["H"]), edges, schedule, stats)
