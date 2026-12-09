"""Part D support: extra empirical facts used in results/approx_notes.md.

1. Ratios D / best, exact star / best, and algorithm / (best universal lower bound) on the n = 5, 6 ground truth.
2. The lower-bound family for path + star_pow2: m vertices of weight K and N of weight 1.
3. A probe at n = 7 against the best heap-ordered tree (gbt.design.best_heap_tree), which is an upper bound on the best tree, so the ratios reported are lower estimates of the true ratios.

Usage: uv run python scripts/approx_probe.py [--n7 120]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from approx_lib import ALGS, COMBOS, lower_bounds, path_sweep, star_base, star_density, star_pow2, two_hub  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def row(rec):
    w = rec["w"]
    vals = {k: a(w).H for k, a in ALGS.items()}
    return w, rec["best"], rec["per_shape"]["star"], star_density(w), lower_bounds(w)["best"], vals


def heap7(w):
    from gbt.design import best_heap_tree

    r = best_heap_tree(w)
    vals = {k: a(w).H for k, a in ALGS.items()}
    return w, r.H, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n7", type=int, default=120)
    a = ap.parse_args()
    out = []
    for n in (5, 6):
        recs = [json.loads(l) for l in open(ROOT / "results" / f"search_n{n}.jsonl")]
        with Pool(8) as pool:
            rows = pool.map(row, recs, chunksize=64)
        out.append(f"n = {n}")
        for label, f in [
            ("D / best", lambda r: Fraction(r[3], r[1])),
            ("exact star / best", lambda r: Fraction(r[2], r[1])),
            ("star_pow2 / D", lambda r: Fraction(r[5]["star_pow2"], r[3])),
            ("star_pow2 / max(2 w1, 4 (W - w1))", lambda r: Fraction(r[5]["star_pow2"], max(2 * r[0][0], 4 * (sum(r[0]) - r[0][0])))),
            ("star_pow2 / LB", lambda r: Fraction(r[5]["star_pow2"], r[4])),
            ("min(path, star_pow2) / LB", lambda r: Fraction(min(r[5]["path"], r[5]["star_pow2"]), r[4])),
            ("min(path, star_pow2, two_hub) / LB", lambda r: Fraction(min(r[5]["path"], r[5]["star_pow2"], r[5]["two_hub"]), r[4])),
            ("best / LB", lambda r: Fraction(r[1], r[4])),
        ]:
            m = max(rows, key=f)
            out.append(f"  max {label} = {f(m)} = {float(f(m)):.4f} at w = {m[0]}")
    out.append("")
    out.append("Family: m vertices of weight K, N = 2 m of weight 1, with m = 2^j + 2 and K = 4 m. star_base value is an upper bound on the best tree, 2 (m - 1) K is a lower bound (cover).")
    for j in range(1, 7):
        m = 2**j + 2
        K = 4 * m
        w = [K] * m + [1] * (2 * m)
        p, s, b = path_sweep(w).H, star_pow2(w).H, star_base(w).H
        lb = lower_bounds(w, split=False)
        out.append(f"  j = {j}, m = {m}, n = {len(w)}: path = {p}, star_pow2 = {s}, star_base = {b}, cover bound = {lb['cover']}, min(path, star_pow2) / star_base = {Fraction(min(p, s), b)} = {min(p, s) / b:.4f}")
    out.append("")
    rng = random.Random(7)
    ws = set()
    while len(ws) < a.n7:
        ws.add(tuple(sorted((rng.randint(1, 6) for _ in range(7)), reverse=True)))
    with Pool(8) as pool:
        rows = pool.map(heap7, [list(w) for w in sorted(ws)], chunksize=1)
    out.append(f"n = 7 probe: {len(rows)} random weight vectors with entries in 1..6, against the best heap-ordered tree (ratios are lower estimates).")
    names = list(ALGS) + list(COMBOS)
    for name in names:
        parts = COMBOS.get(name, (name,))
        f = lambda r: Fraction(min(r[2][p] for p in parts), r[1])
        m = max(rows, key=f)
        frac = sum(f(r) == 1 for r in rows) / len(rows)
        mean = float(sum(f(r) for r in rows) / len(rows))
        out.append(f"  {name}: optimal {frac:.3f}, mean {mean:.4f}, worst {f(m)} = {float(f(m)):.4f} at w = {m[0]}")
    text = "\n".join(out)
    print(text)
    (ROOT / "results" / "approx_probe_output.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
