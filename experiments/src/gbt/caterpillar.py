"""Sweep with detours: an explicit route on a caterpillar, with a closed-form backlog.

A caterpillar is a spine s_1 .. s_k (a path) with leaves attached to spine vertices. One cycle sweeps the spine forward and back. On the forward pass, at s_j, the gardener makes d_j detours (s_j, leaf, s_j). Leaf l is served once every p_l cycles, p_l a power of two, and the leaves at s_j share its d_j detour slots, which is possible exactly when sum_{l at j} 1/p_l <= d_j.

With D = sum_j d_j, a full cycle has length L = 2(k - 1) + 2D, and
    gap of leaf l          <= p_l * L
    gap of spine vertex j  <= max(2, 2(j - 1) + 2 sum_{i<j} d_i, 2(k - j) + 2 sum_{i>j} d_i).
So the spine behaves like a path in which vertex i has length 1 + d_i. For k = 1 this is the power-of-two star schedule, and with no detour choice (a path) it is the plain sweep.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from .solver import candidates


def pow2floor(x: int) -> int:
    return 1 << (int(x).bit_length() - 1)


def decompose(n, edges):
    """Return (spine, leaves_at) for a caterpillar, or None. spine is a list of vertices in path order; leaves_at[j] lists the leaves at spine[j]."""
    G = nx.Graph(edges)
    inner = [v for v in G if G.degree(v) > 1]
    if not inner:  # n == 2
        return None
    S = G.subgraph(inner)
    if len(inner) > 1 and (not nx.is_connected(S) or max(d for _, d in S.degree()) > 2):
        return None
    if len(inner) == 1:
        spine = inner
    else:
        ends = [v for v in S if S.degree(v) == 1]
        spine = nx.shortest_path(S, ends[0], ends[1])
    leaves_at = [[u for u in G.neighbors(v) if G.degree(u) == 1] for v in spine]
    return spine, leaves_at


def _plan(w, spine, leaves_at, H):
    """Periods and detour counts achieving backlog <= H by the formula, or None."""
    k = len(spine)
    nleaves = sum(map(len, leaves_at))
    for D in range(sum(1 for x in leaves_at if x), nleaves + 1):
        L = 2 * (k - 1) + 2 * D
        periods, d, ok = [], [], True
        for ls in leaves_at:
            ps = []
            for l in ls:
                q = H // (int(w[l]) * L)
                if q < 1:
                    ok = False
                    break
                ps.append(pow2floor(q))
            if not ok:
                break
            periods.append(ps)
            dens_num = sum((1 << 40) // p for p in ps)  # exact: periods are powers of two
            d.append(-(-dens_num // (1 << 40)))
        if not ok or sum(d) > D:
            continue
        left = 0
        total = sum(d)
        good = True
        for j, v in enumerate(spine):
            right = total - left - d[j]
            T = max(2, 2 * j + 2 * left, 2 * (k - 1 - j) + 2 * right)
            if int(w[v]) * T > H:
                good = False
                break
            left += d[j]
        if good:
            return periods, d
    return None


def _schedule(spine, leaves_at, periods, d, base=1):
    """One hyperperiod of the walk."""
    k = len(spine)
    slots = []  # per spine vertex: list of slots, each a list of (leaf, period, offset)
    P = 1
    for ls, ps, dj in zip(leaves_at, periods, d):
        free = [[(r, base) for r in range(base)] for _ in range(dj)]  # free residue classes per slot
        assigned = [[] for _ in range(dj)]
        for l, p in sorted(zip(ls, ps), key=lambda t: t[1]):
            P = max(P, p)
            for si in range(dj):
                cls = [c for c in free[si] if c[1] <= p]
                if cls:
                    o, m = max(cls, key=lambda c: c[1])
                    free[si].remove((o, m))
                    while m < p:
                        free[si].append((o + m, 2 * m))
                        m *= 2
                    assigned[si].append((l, p, o))
                    break
            else:
                raise AssertionError("packing failed")
        slots.append(assigned)
    walk = []
    for c in range(P):
        for j in range(k):
            walk.append(spine[j])
            for slot in slots[j]:
                for l, p, o in slot:
                    if c % p == o:
                        walk += [l, spine[j]]
        for j in range(k - 2, 0, -1):
            walk.append(spine[j])
    if k == 1:  # a star: drop the duplicated centre between cycles
        out = []
        for v in walk:
            if not out or out[-1] != v:
                out.append(v)
        if len(out) > 1 and out[0] == out[-1]:
            out.pop()
        walk = out
    return walk


def sweep(w, spine, leaves_at, lower: int | None = None):
    """Best backlog of the sweep-with-detours family on this caterpillar, with an explicit schedule. Returns (H, schedule)."""
    w = np.asarray(w, np.int64)
    lo = lower if lower is not None else int(w.sum())
    hi = int(2 * (len(w) - 1) * w.max())
    for H in candidates(2 * w, lo, hi):
        plan = _plan(w, spine, leaves_at, H)
        if plan is not None:
            return H, _schedule(spine, leaves_at, *plan)
    raise AssertionError("no plan found")


def path_order(k: int) -> list[int]:
    """Ranks 0..k-1 arranged along a path with the heaviest in the middle, alternating outward."""
    order = []
    for r in range(k):
        if r % 2 == 0:
            order.append(r)
        else:
            order.insert(0, r)
    return order


def _design_for(w, order, k, H, base=1):
    """Polynomial feasibility test: is there a heavy-spine sweep design with spine order[:k] and backlog <= H?

    For a cycle length L the period of each leaf is forced (p_l = largest power of two <= H / (w_l L)), wherever it hangs. Power-of-two densities fill unit detour slots exactly, so only the number of slots d_j per spine vertex matters, and the spine conditions are bounds on the prefix sums of d, checked greedily.
    """
    n = len(w)
    spine = [order[r] for r in path_order(k)]
    leaves = order[k:]
    c = [H // int(w[v]) for v in spine]
    if min(c) < 2:
        return None
    SCALE = 105 << 50  # exact for densities 1 / (base * 2^j), base in {1, 3, 5, 7}
    for D in range(1, len(leaves) + 1):
        L = 2 * (k - 1) + 2 * D
        ps = []
        for l in leaves:
            q = H // (int(w[l]) * L)
            if q < base:
                break
            ps.append(base * pow2floor(q // base))
        else:
            Dstar = -(-sum(SCALE // p for p in ps) // SCALE)
            if Dstar > D:
                continue
            # prefix sums P_0 = 0 <= P_1 <= ... <= P_k = Dstar; vertex j needs 2j + 2 P_j <= c_j and 2(k-1-j) + 2(Dstar - P_{j+1}) <= c_j.
            P, ok = [0], True
            for j in range(k):
                if 2 * j + 2 * P[j] > c[j]:
                    ok = False
                    break
                need = Dstar - (c[j] - 2 * (k - 1 - j)) // 2
                nxt = max(P[j], need) if j < k - 1 else Dstar
                if nxt > Dstar or (j == k - 1 and need > Dstar):
                    ok = False
                    break
                P.append(nxt)
            if not ok:
                continue
            d = [P[j + 1] - P[j] for j in range(k)]
            # fill slots in order with leaves sorted by decreasing density; each slot is filled exactly before the next opens
            slot_owner = [j for j in range(k) for _ in range(d[j])]
            leaves_at, periods = [[] for _ in range(k)], [[] for _ in range(k)]
            used, si = 0, 0
            for l, p in sorted(zip(leaves, ps), key=lambda t: t[1]):
                if used + SCALE // p > SCALE:
                    si, used = si + 1, 0
                used += SCALE // p
                leaves_at[slot_owner[si]].append(l)
                periods[slot_owner[si]].append(p)
            return spine, leaves_at, periods, d
    return None


def best_sweep(w, bases=(1, 3, 5, 7), verify_all=None):
    """Best heavy-spine sweep design in polynomial time. Returns (H, edges, schedule).

    For each spine length k and period base b (periods b * 2^j), binary search the smallest backlog the closed formula certifies. Cycles in which a detour slot is idle are shorter than the formula assumes, so for small n every (k, b) design is also scored by its explicit schedule and the best actual backlog is returned.
    """
    w = np.asarray(w, np.int64)
    n = len(w)
    verify_all = n <= 9 if verify_all is None else verify_all
    order = [int(i) for i in np.argsort(-w, kind="stable")]
    cand = candidates(2 * w, int(w.sum()), int(2 * (n - 1) * w.max()))
    found = []
    for k in range(1, n):
        for b in bases:
            lo, hi = 0, len(cand) - 1
            if _design_for(w, order, k, cand[hi], b) is None:
                continue
            while lo < hi:
                mid = (lo + hi) // 2
                if _design_for(w, order, k, cand[mid], b) is not None:
                    hi = mid
                else:
                    lo = mid + 1
            found.append((cand[lo], k, b))
    found.sort()
    best = None
    for H, k, b in (found if verify_all else found[:1]):
        spine, leaves_at, periods, d = _design_for(w, order, k, H, b)
        edges = [(spine[j], spine[j + 1]) for j in range(k - 1)] + [(spine[j], l) for j in range(k) for l in leaves_at[j]]
        hyper = max([p for ps in periods for p in ps] + [1])
        if verify_all or hyper * (2 * k + 2 * sum(d)) <= 2_000_000:
            sch = _schedule(spine, leaves_at, periods, d, b)
            from .solver import backlog
            actual = backlog(sch, w)
            assert actual <= H, (list(w), k, b, H, actual)
        else:
            sch, actual = None, H
        if best is None or actual < best[0]:
            best = (actual, edges, sch)
    return best
