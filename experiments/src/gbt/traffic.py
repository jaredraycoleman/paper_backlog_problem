"""Traffic bound: a lower bound on OPT(T, w) for trees, built from the edge-traffic law.

In a periodic walk on a tree let x_e be the rate at which edge e is crossed in each direction. Every visit to v enters along one edge, so the visit rate is f_v = sum of x_e over edges at v, and sum_e x_e = 1/2. For a target backlog H:

  vertex demand  Gaps on a tree are even, so the largest gap allowed at v is q_v = 2 floor(H / (2 w_v)) and f_v >= 1 / q_v.
  edge demand    For e = {u, v}, let a = min over y on u's side of q_y - 2 d(y, u), and b likewise on v's side. An excursion across e and back lasts at most a on one side and b on the other, so consecutive crossings are at most a + b - 2 apart and x_e >= 1 / (a + b - 2). If a < 2 or b < 2 the target is infeasible (this contains the centrality bound).

H is ruled out when no x meets these demands with sum_e x_e <= 1/2 (a small LP). Dropping the rounding and the edge demands gives the balance bound, and on a star the test is exactly leaf density <= 1.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .solver import Graph, candidates

TOL = 1e-9


def cheap_bound(g: Graph, w) -> int:
    return max(int(w.sum()), int(2 * np.max(g.indep_masks @ w)), int(2 * np.max(w * g.dist.max(axis=1))))


def lp_feasible(g: Graph, w, H: int) -> bool:
    q = 2 * (H // (2 * w))
    if np.any(q < 2):
        return False
    n, m = g.n, len(g.edges)
    low = np.empty(m)
    A = np.zeros((n, m))
    for k, (u, v) in enumerate(g.edges):
        u_side = g.dist[:, u] < g.dist[:, v]
        a = np.min((q - 2 * g.dist[:, u])[u_side])
        b = np.min((q - 2 * g.dist[:, v])[~u_side])
        if a < 2 or b < 2:
            return False
        low[k] = 1.0 / (a + b - 2)
        A[u, k] = A[v, k] = 1
    if low.sum() > 0.5 + TOL:
        return False
    res = linprog(np.ones(m), A_ub=-A, b_ub=-1.0 / q, bounds=[(l, None) for l in low], method="highs")
    return res.status == 0 and res.fun <= 0.5 + TOL


def traffic_bound(g: Graph, w, upper: int | None = None) -> int:
    """Smallest backlog value not ruled out. With `upper`, returns `upper` when every value below it is ruled out."""
    w = np.asarray(w, np.int64)
    lo = cheap_bound(g, w)
    hi = (upper - 1) if upper is not None else int(2 * (g.n - 1) * w.max())
    if lo > hi:
        return upper if upper is not None else lo
    cand = candidates(2 * w, lo, hi)  # tree backlogs are w_i times an even gap
    a, b = 0, len(cand)
    while a < b:
        mid = (a + b) // 2
        if lp_feasible(g, w, cand[mid]):
            b = mid
        else:
            a = mid + 1
    if a == len(cand):
        return upper if upper is not None else hi + 1
    return cand[a]
