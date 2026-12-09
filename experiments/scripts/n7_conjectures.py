"""Test the heap conjecture (H) and the ratio conjecture (R) against a search over all labeled trees.

For each weight vector w (sorted, heaviest first, gcd 1):

  1. H* = best_heap_tree(w).H, the best heap-ordered tree (exact branch and bound).
  2. Every labeled tree on n vertices is screened with the cheap bound (density, balance, centrality), vectorized over all n^(n-2) trees.
  3. Survivors are reduced to one representative per weight-coloured isomorphism class (vertices of equal weight are interchangeable).
  4. Each representative gets the traffic bound, then an exact feasibility test at backlog H* - 1. A feasible schedule there is a counterexample to (H).
     By default heap-ordered representatives are tested too, which re-checks the branch and bound itself. With --skip-heap they are only counted.
  5. Best path = min over path trees of 2 max_v w_v ecc(v). Best star = star centred on a heaviest vertex, and every other centre is tested exactly for a strict improvement.

A vector is "verified" when no tree was left unresolved (state limit) and the worker did not time out. Ratios for (R) use H* as the best tree value and are reported only for verified vectors.

Usage:
  uv run python scripts/n7_conjectures.py --n 7 --range 4 --random 300 --random-max 10 --workers 8 --timeout 120
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import random
import time
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import gcd
from functools import reduce
from pathlib import Path

import numpy as np

from gbt.design import best_heap_tree
from gbt.solver import Graph, feasible, opt
from gbt.traffic import traffic_bound
from gbt.trees import prufer_to_edges

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Filled by build() in the parent, inherited by forked workers.
T: dict = {}


def build(n: int) -> None:
    """Edge lists, distance matrices, eccentricities, degrees and independent-set tables of all labeled trees."""
    seqs = list(product(range(n), repeat=n - 2))
    N = len(seqs)
    E = np.empty((N, n - 1, 2), np.int8)
    for i, s in enumerate(seqs):
        E[i] = prufer_to_edges(s, n)
    INF = 100
    D = np.full((N, n, n), INF, np.int16)
    idx = np.arange(N)
    for k in range(n - 1):
        D[idx, E[:, k, 0], E[:, k, 1]] = 1
        D[idx, E[:, k, 1], E[:, k, 0]] = 1
    for v in range(n):
        D[:, v, v] = 0
    for k in range(n):
        D = np.minimum(D, D[:, :, k : k + 1] + D[:, k : k + 1, :])
    assert D.max() < n
    ecc = D.max(axis=2)
    deg = (D == 1).sum(axis=2)
    S = np.arange(1 << n)
    indep = np.ones((N, 1 << n), bool)
    for k in range(n - 1):
        u, v = E[:, k, 0].astype(np.int64), E[:, k, 1].astype(np.int64)
        both = ((S[None, :] >> u[:, None]) & 1) & ((S[None, :] >> v[:, None]) & 1)
        indep &= both == 0
    bits = ((S[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)  # (2^n, n)
    T.update(n=n, N=N, E=E, D=D, ecc=ecc.astype(np.int64), deg=deg, indep=indep, bits=bits)
    T["is_path"] = deg.max(axis=1) <= 2
    T["is_star"] = deg.max(axis=1) == n - 1


def colour_key(n, edges, w):
    """Canonical form of a tree whose vertices are coloured by weight (AHU encoding rooted at the centre)."""
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    degs = [len(a) for a in adj]
    leaves = [v for v in range(n) if degs[v] <= 1]
    left = n
    while left > 2:
        left -= len(leaves)
        new = []
        for l in leaves:
            for u in adj[l]:
                degs[u] -= 1
                if degs[u] == 1:
                    new.append(u)
            degs[l] = 0
        leaves = new
    centre = leaves

    def enc(v, parent):
        return (int(w[v]), tuple(sorted(enc(u, v) for u in adj[v] if u != parent)))

    if len(centre) == 1:
        return (enc(centre[0], -1),)
    a, b = centre
    return tuple(sorted((enc(a, b), enc(b, a))))


def heap_ordered(dist, edges, w) -> bool:
    """Some heaviest vertex is a root from which weights never increase."""
    wmax = w.max()
    for r in np.flatnonzero(w == wmax):
        ok = True
        for u, v in edges:
            near, far = (u, v) if dist[r, u] < dist[r, v] else (v, u)
            if w[far] > w[near]:
                ok = False
                break
        if ok:
            return True
    return False


def check(w, max_states: int, skip_heap: bool) -> dict:
    """Full test of one weight vector. w is sorted heaviest first."""
    t0 = time.time()
    n, N = T["n"], T["N"]
    w = np.asarray(w, np.int64)
    out = {"w": [int(x) for x in w]}

    hres = best_heap_tree(w)
    Hs = hres.H
    out["H_heap"] = Hs
    out["heap_edges"] = [list(map(int, e)) for e in hres.edges]
    out["t_heap"] = round(time.time() - t0, 2)

    # Cheap bound for every labeled tree at once.
    wS = T["bits"] @ w
    mwis = np.empty(N, np.int64)
    for a in range(0, N, 20000):  # chunked to keep memory small at n = 8
        mwis[a : a + 20000] = np.where(T["indep"][a : a + 20000], wS[None, :], 0).max(axis=1)
    cent = (T["ecc"] * w[None, :]).max(axis=1)
    cb = np.maximum(int(w.sum()), np.maximum(2 * mwis, 2 * cent))

    # Paths: centrality is exact (checked separately by --verify-path).
    out["H_path"] = int(2 * cent[T["is_path"]].min())

    # Stars: heaviest centre exactly, other centres tested for a strict improvement.
    star = Graph.from_edges(n, [(0, i) for i in range(1, n)])
    H_star = opt(star, w).H
    star_other = None
    star_unresolved = 0
    for c in range(1, n):
        if w[c] == w[0] or (c > 1 and w[c] == w[c - 1]):
            continue
        g = Graph.from_edges(n, [(c, i) for i in range(n) if i != c])
        if 2 * int(np.max(w * g.dist.max(axis=1))) >= H_star or int(w.sum()) >= H_star:
            continue
        try:
            if feasible(g, w, H_star - 1, max_states) is not None:
                star_other = min(star_other or H_star, opt(g, w).H)
        except RuntimeError:
            star_unresolved += 1
    out["H_star_heaviest"] = int(H_star)
    out["H_star"] = int(star_other) if star_other is not None else int(H_star)
    out["star_unresolved"] = star_unresolved

    # Trees that survive the cheap bound, one per weight-coloured isomorphism class.
    surv = np.flatnonzero(cb < Hs)
    out["n_cheap_survivors"] = int(len(surv))
    reps = {}
    for i in surv:
        key = colour_key(n, T["E"][i].tolist(), w)
        if key not in reps:
            reps[key] = int(i)
    out["n_classes"] = len(reps)

    n_heap = n_nonheap = n_traffic_pruned = n_exact = 0
    unresolved, counter = [], []
    for i in reps.values():
        edges = [tuple(map(int, e)) for e in T["E"][i]]
        is_heap = heap_ordered(T["D"][i], edges, w)
        if is_heap:
            n_heap += 1
            if skip_heap:
                continue
        else:
            n_nonheap += 1
        g = Graph.from_edges(n, edges)
        if traffic_bound(g, w, upper=Hs) >= Hs:
            n_traffic_pruned += 1
            continue
        n_exact += 1
        try:
            s = feasible(g, w, Hs - 1, max_states)
        except RuntimeError:
            unresolved.append({"edges": edges, "heap": bool(is_heap)})
            continue
        if s is not None:
            r = opt(g, w)
            counter.append({"edges": edges, "H": int(r.H), "heap": bool(is_heap), "schedule": r.schedule})
    out.update(
        n_heap_classes=n_heap,
        n_nonheap_classes=n_nonheap,
        n_traffic_pruned=n_traffic_pruned,
        n_exact=n_exact,
        unresolved=unresolved,
        counterexamples=counter,
        time=round(time.time() - t0, 2),
    )
    return out


def worker(wid, tasks, results, max_states, skip_heap):
    while True:
        try:
            w = tasks.get(timeout=1)
        except queue.Empty:
            return
        results.put(("start", wid, w, None))
        try:
            res = check(w, max_states, skip_heap)
            results.put(("done", wid, w, res))
        except Exception as e:  # e.g. state limit inside best_heap_tree
            results.put(("error", wid, w, repr(e)))


def weight_vectors(n, rng_max, n_random, random_max, seed):
    vecs = []
    if rng_max:
        for c in combinations_with_replacement(range(rng_max, 0, -1), n):
            if reduce(gcd, c) == 1:
                vecs.append(c)
    seen = set(vecs)
    r = random.Random(seed)
    tries = 0
    added = 0
    while added < n_random and tries < 100 * max(n_random, 1):
        tries += 1
        c = tuple(sorted((r.randint(1, random_max) for _ in range(n)), reverse=True))
        if reduce(gcd, c) != 1 or c in seen:
            continue
        seen.add(c)
        vecs.append(c)
        added += 1
    return vecs


def verify_path_formula(trials=60, seed=1):
    """OPT on a path equals 2 max_v w_v ecc(v): compare with the exact solver."""
    r = random.Random(seed)
    bad = 0
    for _ in range(trials):
        n = r.randint(3, 7)
        w = np.array([r.randint(1, 6) for _ in range(n)], np.int64)
        g = Graph.from_edges(n, [(i, i + 1) for i in range(n - 1)])
        formula = 2 * int(np.max(w * g.dist.max(axis=1)))
        exact = opt(g, w).H
        if formula != exact:
            bad += 1
            print("PATH FORMULA MISMATCH", w.tolist(), formula, exact)
    print(f"path formula: {trials} random paths (n in 3..7, weights in 1..6), mismatches: {bad}")
    return bad


def summarize(path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    done = [r for r in rows if r["status"] == "done"]
    skipped = [r for r in rows if r["status"] != "done"]
    verified = [r for r in done if not r["unresolved"] and not r["star_unresolved"]]
    cex = [r for r in done if r["counterexamples"]]
    print(f"vectors: {len(rows)}  done: {len(done)}  fully verified: {len(verified)}  skipped (timeout or error): {len(skipped)}")
    for r in skipped:
        print("  skipped", r["w"], r["status"], r.get("error", ""))
    for r in done:
        if r["unresolved"] or r["star_unresolved"]:
            print("  unresolved trees", r["w"], len(r["unresolved"]), "star:", r["star_unresolved"])
    print(f"labeled trees screened per vector: {rows and done and T.get('N')}")
    for k in ("n_cheap_survivors", "n_classes", "n_heap_classes", "n_nonheap_classes", "n_traffic_pruned", "n_exact"):
        print(f"  total {k}: {sum(r[k] for r in done)}")
    print(f"(H) counterexamples: {sum(len(r['counterexamples']) for r in cex)} in {len(cex)} vectors")
    for r in cex:
        for c in r["counterexamples"]:
            print("  COUNTEREXAMPLE w =", r["w"], "H_heap =", r["H_heap"], "tree", c["edges"], "OPT =", c["H"], "heap-ordered:", c["heap"])
    ok = [r for r in verified if not r["counterexamples"]]
    if not ok:
        return
    ratios = [(Fraction(min(r["H_path"], r["H_star"]), r["H_heap"]), r) for r in ok]
    mx = max(q for q, _ in ratios)
    print(f"(R) over {len(ok)} verified vectors: max ratio = {mx} = {float(mx):.4f}; above 4/3: {sum(q > Fraction(4, 3) for q, _ in ratios)}")
    for q, r in sorted(ratios, key=lambda t: -t[0])[:8]:
        print(f"  ratio {q} w={r['w']} path={r['H_path']} star={r['H_star']} tree={r['H_heap']} edges={r['heap_edges']}")
    neither = sum(q > 1 for q, _ in ratios)
    print(f"no path or star optimal: {neither} of {len(ok)} = {neither / len(ok):.3f}")
    print(f"path optimal: {sum(r['H_path'] == r['H_heap'] for r in ok)}, star optimal: {sum(r['H_star'] == r['H_heap'] for r in ok)}")
    print(f"star with a non-heaviest centre strictly better than heaviest centre: {sum(r['H_star'] < r['H_star_heaviest'] for r in ok)}")
    print(f"compute time summed over vectors: {sum(r['time'] for r in done):.0f}s, max {max(r['time'] for r in done):.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--range", type=int, default=4, help="all multisets from 1..range (0 to skip)")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--random-max", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=120, help="seconds per weight vector before the worker is killed")
    ap.add_argument("--max-states", type=int, default=20_000_000)
    ap.add_argument("--skip-heap", action="store_true", help="do not re-test heap-ordered trees")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarize", action="store_true", help="only summarize the existing output file")
    args = ap.parse_args()
    assert args.workers <= 8

    tag = args.tag or f"r{args.range}_rand{args.random}x{args.random_max}"
    path = RESULTS / f"n{args.n}_conjectures_{tag}.jsonl"
    if args.summarize:
        T["N"] = args.n ** (args.n - 2)
        summarize(path)
        return

    verify_path_formula()
    t0 = time.time()
    build(args.n)
    print(f"built {T['N']} labeled trees in {time.time() - t0:.1f}s")
    opt(Graph.from_edges(3, [(0, 1), (1, 2)]), [1, 1, 1])  # compile before forking

    vecs = weight_vectors(args.n, args.range, args.random, args.random_max, args.seed)
    # Cheap instances first is not knowable in advance; shuffle so slow ones spread out.
    random.Random(1).shuffle(vecs)
    print(f"{len(vecs)} weight vectors")

    ctx = mp.get_context("fork")
    tasks, results = ctx.Queue(), ctx.Queue()
    for v in vecs:
        tasks.put(v)
    procs, running = {}, {}

    def spawn(wid):
        p = ctx.Process(target=worker, args=(wid, tasks, results, args.max_states, args.skip_heap), daemon=True)
        p.start()
        procs[wid] = p

    for wid in range(args.workers):
        spawn(wid)
    next_wid = args.workers
    finished = 0
    with path.open("w") as f:
        while finished < len(vecs):
            try:
                kind, wid, w, res = results.get(timeout=1)
                if kind == "start":
                    running[wid] = (w, time.time())
                else:
                    running.pop(wid, None)
                    finished += 1
                    row = dict(res, status="done") if kind == "done" else {"w": list(w), "status": "error", "error": res}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if finished % 25 == 0:
                        print(f"{finished}/{len(vecs)} after {time.time() - t0:.0f}s", flush=True)
            except queue.Empty:
                pass
            now = time.time()
            for wid, (w, ts) in list(running.items()):
                if now - ts > args.timeout:
                    procs[wid].kill()
                    procs[wid].join()
                    running.pop(wid)
                    finished += 1
                    f.write(json.dumps({"w": list(w), "status": "timeout"}) + "\n")
                    f.flush()
                    spawn(next_wid)
                    next_wid += 1
            if not running and all(not p.is_alive() for p in procs.values()) and results.empty():
                break
    print(f"wall time {time.time() - t0:.0f}s, wrote {path}")
    summarize(path)


if __name__ == "__main__":
    main()
