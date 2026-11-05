"""Exact solver for Graph Bamboo Trimming (GBT) on small graphs.

Weights are positive integers w_i (rescale rational rates by a common denominator). By Lemma 2.1 the backlog of a schedule is max_i w_i T_i, so every achievable backlog is an integer of the form w_i * k. For a target H the deadlines are p_i = floor(H / w_i), and H is achievable iff some infinite walk revisits every i within p_i rounds.

Feasibility is decided exactly by a DFS over the finite state space (current vertex v, counters c_j = rounds since j was last cut). A transition to a neighbor u increments every counter and resets c_u. A state is pruned when some j can no longer be reached in time, i.e. c_j + dist(u, j) > p_j. An infinite walk exists iff the reachable state graph has a cycle, and the cycle found is an optimal periodic schedule.

Starting the DFS at (v0, all counters 0) is without loss of generality: every periodic schedule visits v0, and that state dominates every state on the cycle at v0.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np
from numba import njit, types
from numba.typed import Dict


@njit(cache=True)
def _feasible(nbr_ptr, nbr_idx, dist, p, start, max_states):
    """Return (status, cycle). status 1 = feasible, 0 = infeasible, -1 = state limit hit."""
    n = p.shape[0]
    radix = np.empty(n, np.int64)
    r = 1
    for j in range(n):
        radix[j] = r
        r *= p[j]
    empty = np.empty(0, np.int64)

    # Start state must itself be viable.
    for j in range(n):
        if dist[start, j] > p[j]:
            return 0, empty

    cap = 1024
    st_v = np.empty(cap, np.int64)
    st_it = np.empty(cap, np.int64)
    st_key = np.empty(cap, np.int64)
    st_c = np.empty((cap, n), np.int64)
    color = Dict.empty(key_type=types.int64, value_type=types.int64)  # >=0: on stack at that depth, -1: done

    depth = 0
    st_v[0] = start
    st_it[0] = 0
    st_key[0] = start
    for j in range(n):
        st_c[0, j] = 0
    color[start] = 0
    depth = 1
    newc = np.empty(n, np.int64)

    while depth > 0:
        top = depth - 1
        v = st_v[top]
        it = st_it[top]
        deg = nbr_ptr[v + 1] - nbr_ptr[v]
        if it < deg:
            st_it[top] = it + 1
            u = nbr_idx[nbr_ptr[v] + it]
            ok = True
            key = u
            for j in range(n):
                if j == u:
                    cj = 0
                else:
                    cj = st_c[top, j] + 1
                if cj + dist[u, j] > p[j]:
                    ok = False
                    break
                newc[j] = cj
                key += n * cj * radix[j]
            if not ok:
                continue
            if key in color:
                k = color[key]
                if k >= 0:
                    return 1, st_v[k:depth].copy()
                continue
            if len(color) >= max_states:
                return -1, empty
            if depth == cap:
                cap *= 2
                st_v2 = np.empty(cap, np.int64)
                st_it2 = np.empty(cap, np.int64)
                st_key2 = np.empty(cap, np.int64)
                st_c2 = np.empty((cap, n), np.int64)
                st_v2[:depth] = st_v[:depth]
                st_it2[:depth] = st_it[:depth]
                st_key2[:depth] = st_key[:depth]
                st_c2[:depth] = st_c[:depth]
                st_v, st_it, st_key, st_c = st_v2, st_it2, st_key2, st_c2
            st_v[depth] = u
            st_it[depth] = 0
            st_key[depth] = key
            for j in range(n):
                st_c[depth, j] = newc[j]
            color[key] = depth
            depth += 1
        else:
            color[st_key[top]] = -1
            depth -= 1
    return 0, empty


@dataclass
class Graph:
    """Compact graph representation used by the solver."""

    n: int
    edges: tuple[tuple[int, int], ...]
    nbr_ptr: np.ndarray
    nbr_idx: np.ndarray
    dist: np.ndarray
    indep_masks: np.ndarray  # (num_independent_sets, n) 0/1 matrix

    @classmethod
    def from_edges(cls, n: int, edges) -> "Graph":
        edges = tuple(sorted(tuple(sorted(e)) for e in edges))
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(edges)
        assert nx.is_connected(G), "graph must be connected"
        nbrs = [sorted(G.neighbors(v)) for v in range(n)]
        nbr_ptr = np.zeros(n + 1, np.int64)
        for v in range(n):
            nbr_ptr[v + 1] = nbr_ptr[v] + len(nbrs[v])
        nbr_idx = np.array([u for v in range(n) for u in nbrs[v]], np.int64)
        dist = np.array(nx.floyd_warshall_numpy(G), dtype=np.int64)
        eset = set(edges)
        masks = []
        for k in range(1, n + 1):
            for S in combinations(range(n), k):
                if all((a, b) not in eset for a, b in combinations(S, 2)):
                    m = np.zeros(n, np.int64)
                    m[list(S)] = 1
                    masks.append(m)
        return cls(n, edges, nbr_ptr, nbr_idx, dist, np.array(masks, np.int64))

    def nx(self) -> nx.Graph:
        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        G.add_edges_from(self.edges)
        return G


def gaps(schedule, n: int) -> np.ndarray:
    """Maximum cyclic revisit gap T_i of a periodic schedule (one period given)."""
    L = len(schedule)
    T = np.full(n, np.iinfo(np.int64).max, np.int64)
    for i in range(n):
        pos = [t for t, v in enumerate(schedule) if v == i]
        if not pos:
            continue
        g = [pos[k + 1] - pos[k] for k in range(len(pos) - 1)] + [pos[0] + L - pos[-1]]
        T[i] = max(g)
    return T


def backlog(schedule, w) -> int:
    """Backlog H = max_i w_i T_i of a periodic schedule (Lemma 2.1)."""
    w = np.asarray(w, np.int64)
    return int(np.max(w * gaps(schedule, len(w))))


def is_walk(graph: Graph, schedule) -> bool:
    eset = set(graph.edges)
    L = len(schedule)
    return all(tuple(sorted((schedule[t], schedule[(t + 1) % L]))) in eset for t in range(L))


def lower_bound(graph: Graph, w) -> int:
    """max(density, 2 * max-weight independent set). Equals LB(G, g) on trees (see wolfram/lb_duality.wls)."""
    w = np.asarray(w, np.int64)
    return int(max(w.sum(), 2 * np.max(graph.indep_masks @ w)))


def feasible(graph: Graph, w, H: int, max_states: int = 50_000_000):
    """Return a periodic schedule with backlog <= H, or None if none exists."""
    w = np.asarray(w, np.int64)
    p = H // w
    if np.any(p < 1):
        return None
    status, cyc = _feasible(graph.nbr_ptr, graph.nbr_idx, graph.dist, p.astype(np.int64), 0, max_states)
    if status == -1:
        raise RuntimeError(f"state limit hit for H={H}, p={p}")
    if status == 0:
        return None
    return [int(v) for v in cyc]


def euler_tour(graph: Graph) -> list[int]:
    """Closed DFS traversal of a spanning tree: a simple feasible schedule giving an upper bound."""
    T = nx.minimum_spanning_tree(graph.nx())
    walk = [0]
    for u, v, kind in nx.dfs_labeled_edges(T, 0):
        if kind == "forward" and u != v:
            walk.append(v)
        elif kind == "reverse" and u != v:
            walk.append(u)
    return walk[:-1]  # drop the final return to 0, the schedule is cyclic


def candidates(w, lo: int, hi: int) -> list[int]:
    s = set()
    for wi in w:
        k0 = -(-lo // wi)
        for k in range(k0, hi // wi + 1):
            s.add(int(wi * k))
    return sorted(s)


@dataclass
class Result:
    H: int
    schedule: list[int]
    lb: int


def opt(graph: Graph, w, below: int | None = None) -> Result | None:
    """Exact OPT(G, w) with an optimal periodic schedule.

    If `below` is given, return None unless OPT < below (cheap pruning when only improvements matter).
    """
    w = np.asarray(w, np.int64)
    lb = lower_bound(graph, w)
    base = euler_tour(graph)
    ub, ub_sched = backlog(base, w), base
    if below is not None:
        if lb >= below:
            return None
        if ub >= below:
            cand = [h for h in candidates(w, lb, below - 1)]
            if not cand:
                return None
            s = feasible(graph, w, cand[-1])
            if s is None:
                return None
            ub, ub_sched = backlog(s, w), s
    cand = candidates(w, lb, ub)
    # Binary search for the smallest feasible candidate. cand[-1] == ub is feasible.
    lo, hi = 0, len(cand) - 1
    while cand[hi] > ub:
        hi -= 1
    best = ub_sched
    while lo < hi:
        mid = (lo + hi) // 2
        s = feasible(graph, w, cand[mid])
        if s is None:
            lo = mid + 1
        else:
            best = s
            hi = cand.index(backlog(s, w))  # the schedule found may be even better than cand[mid]
    H = backlog(best, w)
    assert H == cand[lo], (H, cand[lo])
    assert is_walk(graph, best)
    return Result(H, best, lb)
