"""Exhaustive search over integer weight vectors: which tree shapes are optimal?

For every partition of N into n positive parts (weights up to relabeling, gcd 1) and every N in [n, N_max], compute the exact best OPT for each tree shape. Results go to results/search_n{n}.jsonl, one line per weight vector.

Usage: uv run python scripts/search.py --n 5 --nmax 40
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import reduce
from multiprocessing import Pool
from pathlib import Path

from gbt.report import best_per_shape


def partitions(N, k, maxpart=None):
    """Partitions of N into exactly k positive parts, nonincreasing."""
    if maxpart is None:
        maxpart = N
    if k == 0:
        if N == 0:
            yield ()
        return
    for first in range(min(N - (k - 1), maxpart), 0, -1):
        if first * k < N:
            break
        for rest in partitions(N - first, k - 1, first):
            yield (first,) + rest


def work(w):
    t = time.time()
    res = best_per_shape(list(w))
    best = min(b for b, _ in res.values())
    row = {
        "w": list(w),
        "best": best,
        "per_shape": {s: b for s, (b, _) in res.items()},
        "optimal_shapes": [s for s, (b, _) in res.items() if b == best],
        "witness": {s: {"edges": [list(e) for e in wins[0][0].edges], "schedule": wins[0][1].schedule} for s, (b, wins) in res.items()},
        "secs": round(time.time() - t, 3),
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--nmin", type=int, default=None)
    ap.add_argument("--nmax", type=int, default=30)
    ap.add_argument("--procs", type=int, default=None)
    args = ap.parse_args()
    n = args.n
    ws = [w for N in range(args.nmin or n, args.nmax + 1) for w in partitions(N, n) if reduce(math.gcd, w) == 1]
    out = Path(__file__).resolve().parent.parent / "results" / f"search_n{n}.jsonl"
    out.parent.mkdir(exist_ok=True)
    print(f"n={n}: {len(ws)} weight vectors, writing {out}")
    best_per_shape([1] * n)  # warm the numba cache before forking
    t0 = time.time()
    counts = {}
    with Pool(args.procs) as pool, open(out, "w") as f:
        for i, row in enumerate(pool.imap_unordered(work, ws, chunksize=4)):
            f.write(json.dumps(row) + "\n")
            key = "+".join(row["optimal_shapes"])
            counts[key] = counts.get(key, 0) + 1
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(ws)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")


if __name__ == "__main__":
    main()
