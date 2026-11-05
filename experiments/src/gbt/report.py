"""Helpers to compute and print the optimal tree for a weight vector."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np

from .solver import Graph, opt
from .trees import labeled_trees, shapes


def complete_graph(n: int) -> Graph:
    return Graph.from_edges(n, list(combinations(range(n), 2)))


def best_per_shape(w, n: int | None = None, prune: bool = True):
    """For each tree shape, the exact min over labelings of OPT(T, w), plus all labelings attaining it.

    Labelings are processed in order of their lower bound and skipped once LB exceeds the best found, so the per-shape optimum is exact.
    """
    w = np.asarray(w, np.int64)
    n = len(w)
    out = {}
    for s in shapes(n):
        trees = [g for name, g in labeled_trees(n) if name == s]
        trees.sort(key=lambda g: (2 * np.max(g.indep_masks @ w)))
        best, winners = None, []
        for g in trees:
            lb = max(int(w.sum()), int(2 * np.max(g.indep_masks @ w)))
            if prune and best is not None and lb > best:
                break
            r = opt(g, w, below=None if best is None else best + 1)
            if r is None:
                continue
            if best is None or r.H < best:
                best, winners = r.H, [(g, r)]
            elif r.H == best:
                winners.append((g, r))
        out[s] = (best, winners)
    return out


def fmt(H: int, denom: int) -> str:
    return str(Fraction(H, denom))


def describe(w, names=None, denom: int = 1, show_all: bool = False):
    w = np.asarray(w, np.int64)
    n = len(w)
    names = names or [chr(ord("A") + i) for i in range(n)]
    res = best_per_shape(w)
    kn = opt(complete_graph(n), w)
    print(f"weights: " + ", ".join(f"{a}={fmt(x, denom)}" for a, x in zip(names, w)))
    print(f"  OPT(K_{n}) = {fmt(kn.H, denom)}")
    overall = min(b for b, _ in res.values())
    for s, (b, winners) in res.items():
        tag = "  <-- optimal" if b == overall else ""
        print(f"  {s:16s} best OPT = {fmt(b, denom):6s}{tag}")
        for g, r in winners[: (None if show_all else 2)]:
            e = " ".join(f"{names[a]}-{names[b]}" for a, b in g.edges)
            sch = "".join(names[v] for v in r.schedule)
            print(f"      edges {e:28s} schedule (repeat) {sch}")
        if not show_all and len(winners) > 2:
            print(f"      ... {len(winners) - 2} more optimal labelings")
    return res
