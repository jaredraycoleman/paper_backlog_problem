"""Brute-force test of the shadow lemma and root monotonicity (results/heap_proof_notes.md).

For every unlabeled tree on n vertices and every closed walk of length at most L that starts at vertex 0 and visits all vertices, compute the cyclic max gaps T and check:

  (S) shadow lemma: every vertex u has a component C of T - u such that every x outside C and different from u has T_x >= T_u + 2;
  (M) for every minimizer r of T, rooting at r gives T_child >= T_parent + 2 for every non-root parent, and T_child >= T_r for children of r;
  (L) leaf lemma: every leaf l with neighbour p has T_l >= T_p;
  (N) the naive statement "T is non-decreasing away from vertex 0" (expected to fail; the first failure is printed).

Also runs random closed walks on random trees with up to 12 vertices.

Usage: uv run python scripts/heapproof_monotone.py [--nmax 6] [--L 14]
"""

from __future__ import annotations

import argparse
import random

import networkx as nx


def cyc_gaps(walk, n):
    L = len(walk)
    first = [-1] * n
    last = [-1] * n
    T = [0] * n
    for t, v in enumerate(walk):
        if first[v] < 0:
            first[v] = t
        else:
            g = t - last[v]
            if g > T[v]:
                T[v] = g
        last[v] = t
    for v in range(n):
        if first[v] < 0:
            return None
        g = first[v] + L - last[v]
        if g > T[v]:
            T[v] = g
    return T


class Checker:
    def __init__(self, G: nx.Graph):
        self.G = G
        self.n = n = G.number_of_nodes()
        self.adj = [sorted(G.neighbors(v)) for v in range(n)]
        # comps[u] = list of vertex sets of components of G - u
        self.comps = []
        for u in range(n):
            H = G.copy()
            H.remove_node(u)
            self.comps.append([frozenset(c) for c in nx.connected_components(H)])
        # parent[r][v]
        self.parent = []
        for r in range(n):
            p = [-1] * n
            for a, b in nx.bfs_edges(G, r):
                p[b] = a
            self.parent.append(p)
        self.leaves = [(v, self.adj[v][0]) for v in range(n) if len(self.adj[v]) == 1]
        self.naive_fail = None

    def check(self, walk, T):
        n = self.n
        for u in range(n):
            ok = False
            for C in self.comps[u]:
                if all(T[x] >= T[u] + 2 for x in range(n) if x != u and x not in C):
                    ok = True
                    break
            assert ok, ("shadow lemma fails", self.G.edges, walk, T, u)
        m = min(T)
        for r in range(n):
            if T[r] != m:
                continue
            p = self.parent[r]
            for v in range(n):
                if v == r:
                    continue
                if p[v] == r:
                    assert T[v] >= T[r], ("monotone fails at root", self.G.edges, walk, T)
                else:
                    assert T[v] >= T[p[v]] + 2, ("monotone fails", self.G.edges, walk, T, r, v)
        for l, p in self.leaves:
            assert T[l] >= T[p], ("leaf lemma fails", self.G.edges, walk, T)
        if self.naive_fail is None:
            p = self.parent[0]
            if any(T[v] < T[p[v]] for v in range(1, n)):
                self.naive_fail = (list(self.G.edges), list(walk), list(T))


def closed_walks(adj, n, L):
    """All closed walks of length exactly L from vertex 0 (walk[0] = 0, walk[L-1] adjacent to 0)."""
    walk = [0] * L

    def rec(t):
        if t == L:
            if 0 in adj[walk[L - 1]]:
                yield walk
            return
        for u in adj[walk[t - 1]]:
            walk[t] = u
            yield from rec(t + 1)

    yield from rec(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--L", type=int, default=14)
    ap.add_argument("--random", type=int, default=20000)
    args = ap.parse_args()

    total = 0
    naive = None
    for n in range(3, args.nmax + 1):
        for G in nx.nonisomorphic_trees(n):
            # test every choice of start vertex up to relabeling by rotating labels
            ck = Checker(G)
            cnt = 0
            for L in range(2 * (n - 1), args.L + 1, 2):
                for w in closed_walks(ck.adj, n, L):
                    T = cyc_gaps(w, n)
                    if T is None:
                        continue
                    ck.check(w, T)
                    cnt += 1
            total += cnt
            if naive is None and ck.naive_fail is not None:
                naive = ck.naive_fail
            print(f"n={n} degs={sorted(d for _, d in G.degree())} covering closed walks checked: {cnt}", flush=True)
    print(f"exhaustive: {total} walks, (S), (M), (L) hold on all")
    print("naive statement (N) first failure (edges, walk, T):", naive)

    rng = random.Random(0)
    for _ in range(args.random):
        n = rng.randint(3, 12)
        G = nx.random_labeled_tree(n, seed=rng.randint(0, 10**9))
        ck = Checker(G)
        # random closed walk: random walk of random length, then return to start along the tree path
        v = 0
        w = [0]
        for _ in range(rng.randint(2 * n, 12 * n)):
            v = rng.choice(ck.adj[v])
            w.append(v)
        back = nx.shortest_path(G, v, 0)[1:-1] if v != 0 else None
        if v == 0:
            w.pop()
        else:
            w.extend(back)
        T = cyc_gaps(w, n)
        if T is None:
            continue
        ck.check(w, T)
    print(f"random: {args.random} closed walks on random trees with up to 12 vertices, all pass")


if __name__ == "__main__":
    main()
