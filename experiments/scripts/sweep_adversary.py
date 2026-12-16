"""Adversarial search: rate vectors that maximise (sweep design backlog) / (best universal lower bound).

The ratio overstates the true approximation ratio, since the lower bound can be below OPT. Its supremum is the best constant the current lower bounds could ever prove for the sweep design.

Usage: sweep_adversary.py [seconds per chain] [n ...]
"""

import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from approx_lib import lower_bounds  # noqa: E402
from gbt.caterpillar import best_sweep  # noqa: E402

CAP = 2000


def ratio(w):
    w = sorted(w, reverse=True)
    lb = lower_bounds(w, split=len(w) <= 24)
    return best_sweep(w)[0] / lb["best"], lb


def start(n, kind, rng):
    if kind == 0:
        return [rng.randint(1, 100) for _ in range(n)]
    if kind == 1:
        return [max(1, min(CAP, int(rng.paretovariate(1.0)))) for _ in range(n)]
    if kind == 2:  # geometric tiers
        r = rng.choice([2, 3, 4])
        return [max(1, CAP // r ** rng.randint(0, 6)) for _ in range(n)]
    if kind == 3:  # a few heavy, many light
        k = rng.randint(1, max(1, n // 3))
        return [rng.randint(200, 1000)] * k + [rng.randint(1, 60) for _ in range(n - k)]
    return [rng.randint(90, 110) for _ in range(n)]  # near uniform


def chain(args):
    n, seed, seconds = args
    rng = random.Random(seed)
    w = start(n, seed % 5, rng)
    cur, _ = ratio(w)
    t0 = time.time()
    while time.time() - t0 < seconds:
        v = w[:]
        m = rng.randint(0, 4)
        i = rng.randrange(n)
        if m == 0:
            v[i] = max(1, min(CAP, int(round(v[i] * rng.choice([0.5, 0.8, 0.9, 1.1, 1.25, 2])))))
        elif m == 1:
            v[i] = v[rng.randrange(n)]
        elif m == 2:
            v[i] = max(1, min(CAP, v[i] + rng.choice([-1, 1])))
        elif m == 3:  # scale a block of the sorted vector
            v.sort(reverse=True)
            a, f = rng.randrange(n), rng.choice([0.5, 0.75, 1.5, 2])
            v = [max(1, min(CAP, int(round(x * f)))) if j >= a else x for j, x in enumerate(v)]
        else:
            v[i] = rng.randint(1, CAP)
        new, _ = ratio(v)
        if new >= cur:
            w, cur = v, new
    return cur, sorted(w, reverse=True), seed % 5


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    ns = [int(x) for x in sys.argv[2:]] or [8, 12, 20, 40]
    kinds = ["uniform", "heavy-tailed", "geometric tiers", "few heavy", "near uniform"]
    for n in ns:
        with Pool(10) as pool:
            out = pool.map(chain, [(n, s, seconds) for s in range(10)])
        out.sort(reverse=True)
        r, w, k = out[0]
        _, lb = ratio(w)
        H, edges, _ = best_sweep(w)
        deg = [0] * n
        for a, b in edges:
            deg[a] += 1
            deg[b] += 1
        print(f"\nn = {n}: ratios by chain {[round(o[0], 3) for o in out]}")
        print(f"  worst {r:.4f} (start: {kinds[k]}), sweep {H}, spine length {sum(d > 1 for d in deg)}, bounds {lb}")
        print(f"  w = {w}")
