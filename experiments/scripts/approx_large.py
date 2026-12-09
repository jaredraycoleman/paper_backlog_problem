"""Part C: larger n without ground truth. Ratio of each constructive algorithm to the best universal lower bound.

Usage: uv run python scripts/approx_large.py [--trials 200]
"""

from __future__ import annotations

import argparse
import random
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from approx_lib import ALGS, COMBOS, lower_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sample(dist, n, rng):
    if dist == "uniform":
        return [rng.randint(1, 100) for _ in range(n)]
    if dist == "near-equal":
        return [rng.randint(90, 110) for _ in range(n)]
    if dist == "geometric":
        r = rng.uniform(0.5, 0.9)
        return [max(1, round(1000 * r**i)) for i in range(n)]
    if dist == "pareto":
        return [min(10**6, int(rng.paretovariate(1.2)) + 0) or 1 for _ in range(n)]
    if dist == "dominant":
        rest = [rng.randint(1, 100) for _ in range(n - 1)]
        return [max(1, round(rng.uniform(0.5, 2.0) * sum(rest)))] + rest
    raise ValueError(dist)


DISTS = ["uniform", "near-equal", "geometric", "pareto", "dominant"]


def one(args):
    dist, n, seed = args
    rng = random.Random(f"{dist}-{n}-{seed}")
    w = sample(dist, n, rng)
    lb = lower_bounds(w, split=(n <= 15))
    vals = {name: alg(w).H for name, alg in ALGS.items()}
    for cname, parts in COMBOS.items():
        vals[cname] = min(vals[p] for p in parts)
    comp = max((k for k in lb if k != "best"), key=lambda k: lb[k])
    return dist, n, w, lb["best"], vals, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    a = ap.parse_args()
    jobs = [(d, n, s) for d in DISTS for n in (8, 10, 15, 20) for s in range(a.trials)]
    with Pool(8) as pool:
        res = pool.map(one, jobs, chunksize=8)
    names = list(ALGS) + list(COMBOS)
    lines = [f"Ratio of algorithm backlog to the best universal lower bound, {a.trials} random weight vectors per cell. Each cell is mean / max. The split bound is used only for n at most 15.", ""]
    lines.append("| distribution | n | " + " | ".join(names) + " | most frequent strongest bound |")
    lines.append("|---|---|" + "---|" * (len(names) + 1))
    worst = {}
    for d in DISTS:
        for n in (8, 10, 15, 20):
            rows = [r for r in res if r[0] == d and r[1] == n]
            cells = []
            for name in names:
                rr = [Fraction(r[4][name], r[3]) for r in rows]
                cells.append(f"{float(sum(rr) / len(rr)):.3f} / {float(max(rr)):.3f}")
                m = max(rows, key=lambda r: Fraction(r[4][name], r[3]))
                x = Fraction(m[4][name], m[3])
                if name not in worst or x > worst[name][0]:
                    worst[name] = (x, d, n, m[2])
            comps = [r[5] for r in rows]
            top = max(set(comps), key=comps.count)
            lines.append(f"| {d} | {n} | " + " | ".join(cells) + f" | {top} ({comps.count(top)}/{len(rows)}) |")
    lines.append("")
    lines.append("Worst ratio to the lower bound per algorithm over all cells:")
    lines.append("")
    for name in names:
        x, d, n, w = worst[name]
        lines.append(f"- {name}: {x} = {float(x):.4f} ({d}, n = {n}, w = {sorted(w, reverse=True)})")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "approx_large_tables.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
