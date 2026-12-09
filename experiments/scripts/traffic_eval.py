"""How tight is the traffic bound? Every labeled tree, exact OPT against the cheap bound and the traffic bound."""

import math
import sys
from collections import defaultdict
from functools import reduce
from multiprocessing import Pool

import numpy as np

from gbt.solver import opt
from gbt.traffic import cheap_bound, traffic_bound
from gbt.trees import labeled_trees
from search import partitions


def work(w):
    w = np.array(w, np.int64)
    rows = []
    for shape, g in labeled_trees(len(w)):
        H = opt(g, w).H
        tb = traffic_bound(g, w)
        assert tb <= H, (g.edges, w, tb, H)
        rows.append((shape, H, cheap_bound(g, w), tb))
    return rows


if __name__ == "__main__":
    for n, Nmax in zip((5, 6), map(int, sys.argv[1:] or ["24", "14"])):
        ws = [w for N in range(n, Nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws, chunksize=2)
        per = defaultdict(list)
        for rows in out:
            for s, H, c, t in rows:
                per[s].append((H / c, H / t))
        print(f"\nn = {n}, total weight up to {Nmax}: {len(out)} vectors, {sum(map(len, out))} (tree, weights) pairs; bound never exceeded OPT")
        print(f"    {'shape':18s} {'cheap: exact':>13s} {'mean':>6s} {'max':>6s}   {'traffic: exact':>15s} {'mean':>6s} {'max':>6s}")
        for s, v in per.items():
            a = np.array(v)
            print(f"    {s:18s} {100 * np.mean(a[:, 0] == 1):12.1f}% {a[:, 0].mean():6.3f} {a[:, 0].max():6.3f}   {100 * np.mean(a[:, 1] == 1):14.1f}% {a[:, 1].mean():6.3f} {a[:, 1].max():6.3f}")
        dc = np.array([min(r[1] for r in rows) / min(r[2] for r in rows) for rows in out])
        dt = np.array([min(r[1] for r in rows) / min(r[3] for r in rows) for rows in out])
        pick = np.mean([min(r[1] for r in rows) == min(rows, key=lambda r: (r[3], r[2]))[1] for rows in out])
        print(f"  design (best tree OPT / min over trees of bound): cheap exact {100 * np.mean(dc == 1):.1f}% (max {dc.max():.3f}); traffic exact {100 * np.mean(dt == 1):.1f}% (max {dt.max():.3f})")
        print(f"  tree minimizing the traffic bound is optimal: {100 * pick:.1f}%")
