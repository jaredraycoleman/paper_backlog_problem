"""Nested routes: a recursive route family on a rooted tree, and a local search over its parameters.

Every non-root vertex v has a period a[v] and a phase ph[v], both counted in arrivals at its parent. On its t-th arrival, a vertex visits each child c with t mod a[c] equal to ph[c], in a fixed order, returning to itself after each, then goes back to its parent. The root runs arrivals 0, 1, 2, ... back to back. A subtree's behaviour depends only on its own parameters and on how many times it has been entered, which is the rooted sub-problem behind divide and conquer. The caterpillar sweep is the special case where spine children have period 1.
"""

from math import lcm

import numpy as np


def rooted(n, edges, root):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    children = [[] for _ in range(n)]
    parent = [-1] * n
    order = [root]
    for u in order:
        for v in adj[u]:
            if v != parent[u]:
                parent[v] = u
                children[u].append(v)
                order.append(v)
    return children, parent, order


def route(children, root, a, ph, cap=4000):
    """One full period of the nested route as a list of vertices, or None if it is longer than cap or empty."""

    def cycle(v):
        L = 1
        for c in children[v]:
            L = lcm(L, a[c] * cycle(c))
        return L

    L = cycle(root)
    if L > cap:
        return None
    cnt = [0] * len(children)
    seq = []

    def visit(v):
        seq.append(v)
        t = cnt[v]
        cnt[v] += 1
        for c in children[v]:
            if t % a[c] == ph[c]:
                visit(c)
                seq.append(v)

    for t in range(L):
        for c in children[root]:
            if t % a[c] == ph[c]:
                seq.append(root)
                visit(c)
        if len(seq) > cap:
            return None
    return seq or None


def score(seq, w):
    """(backlog, sum of weight times longest gap) of a periodic schedule; infinite if a vertex is missing."""
    n, L = len(w), len(seq)
    first, last, gap = [-1] * n, [-1] * n, [0] * n
    for i, v in enumerate(seq):
        if first[v] < 0:
            first[v] = i
        else:
            gap[v] = max(gap[v], i - last[v])
        last[v] = i
    if min(first) < 0:
        return (float("inf"), float("inf"))
    vals = [w[v] * max(gap[v], first[v] + L - last[v]) for v in range(n)]
    return (max(vals), sum(vals))


def search(w, edges, root, target, seed=0, budget=4000, patience=300):
    """Local search for nested-route parameters on a rooted tree. Returns (backlog, schedule); stops early at target."""
    n = len(w)
    rng = np.random.default_rng(seed)
    children, parent, order = rooted(n, edges, root)
    for ch in children:
        ch.sort(key=lambda c: -w[c])
    nonroot = order[1:]
    bound = {v: max(1, (2 * target) // (2 * w[v])) for v in nonroot}

    def init(tight):
        a, ph, prod = [1] * n, [0] * n, [1] * n
        for v in nonroot:
            q = target // w[v]
            hi = max(1, q // (2 * prod[parent[v]]))
            a[v] = hi if tight else int(rng.integers(1, hi + 1))
            ph[v] = int(rng.integers(0, a[v]))
            prod[v] = prod[parent[v]] * a[v]
        return a, ph

    def evaluate(a, ph):
        seq = route(children, root, a, ph)
        return ((float("inf"), float("inf")), None) if seq is None else (score(seq, w), seq)

    best, best_seq = (float("inf"), float("inf")), None
    a, ph = init(True)
    cur, seq = evaluate(a, ph)
    stale = 0
    for _ in range(budget):
        if cur < best:
            best, best_seq = cur, seq
        if best[0] <= target:
            break
        if stale > patience:
            a, ph = init(False)
            cur, seq = evaluate(a, ph)
            stale = 0
            continue
        v = nonroot[int(rng.integers(len(nonroot)))]
        a2, ph2 = a[:], ph[:]
        move = int(rng.integers(4))
        if move == 0:
            a2[v] = min(bound[v], a[v] + 1)
        elif move == 1:
            a2[v] = max(1, a[v] - 1)
        elif move == 2:
            a2[v] = min(bound[v], a[v] * 2) if rng.random() < 0.5 else max(1, a[v] // 2)
        ph2[v] = int(rng.integers(0, a2[v])) if (move == 3 or a2[v] != a[v]) else ph[v]
        new, seq2 = evaluate(a2, ph2)
        if new <= cur:
            stale = stale + 1 if new == cur else 0
            a, ph, cur, seq = a2, ph2, new, seq2
        else:
            stale += 1
    if cur < best:
        best, best_seq = cur, seq
    return best[0], best_seq


def best_nested(w, edges, target, seeds=2, budget=4000):
    """Best nested route over all roots. Returns (backlog, root, schedule)."""
    out = (float("inf"), None, None)
    for s in range(seeds):
        for r in sorted(range(len(w)), key=lambda v: -w[v]):
            H, seq = search(w, edges, r, target, seed=s, budget=budget)
            if H < out[0]:
                out = (H, r, seq)
            if H <= target:
                return out
    return out
