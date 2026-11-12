"""When the star is optimal, is its leaf pinwheel instance an easy one?

On a star with centre c the walk alternates c with a leaf, so at backlog H the leaves form a pinwheel instance (repeats allowed) with periods a_i = floor(H / (2 w_i)). For the best star of each weight vector, at H = OPT(star), we record:
  density   sum of 1 / a_i over the leaves
  spread    max leaf weight / min leaf weight
  distinct  number of distinct leaf periods
and whether trivial methods already achieve OPT(star):
  density   OPT(star) is the smallest H with leaf density <= 1 (no scheduling subtlety at all)
  pow2      rounding every period down to a power of 2 keeps density <= 1 (then a schedule is immediate)
  rr        round robin over the leaves suffices (every a_i >= number of leaves)
We compare weight vectors where a star is optimal with those where it is not.
"""

import json
import sys
from pathlib import Path

import numpy as np

from gbt.solver import candidates

ROOT = Path(__file__).resolve().parent.parent / "results"


def analyze(w, centre, H):
    w = np.asarray(w, np.int64)
    leaves = np.delete(w, centre)
    a = H // (2 * leaves)
    dens = float(np.sum(1.0 / a))
    p2 = 2 ** np.floor(np.log2(a))
    k = len(leaves)
    # Smallest H (a valid backlog value) with centre ok and leaf density <= 1.
    lo = int(max(2 * w[centre], 2 * leaves.sum()))
    h_dens = next(h for h in candidates(2 * w, lo, H) if 2 * w[centre] <= h and np.sum(1.0 / (h // (2 * leaves))) <= 1 + 1e-12)
    return {
        "density": dens,
        "spread": leaves.max() / leaves.min(),
        "distinct": len(set(a.tolist())),
        "dens_tight": h_dens == H,
        "pow2": float(np.sum(1.0 / p2)) <= 1 + 1e-12,
        "rr": bool(np.all(a >= k)),
    }


def summarize(label, rows):
    if not rows:
        return
    d = np.array([r["density"] for r in rows])
    s = np.array([r["spread"] for r in rows])
    print(f"  {label}: {len(rows)} vectors")
    print(f"    leaf density at OPT: mean {d.mean():.3f}, max {d.max():.3f}, share above 5/6: {100 * np.mean(d > 5 / 6):.1f}%")
    print(f"    leaf weight spread (max/min): median {np.median(s):.2f}, max {s.max():.2f}")
    print(f"    OPT(star) set by density alone: {100 * np.mean([r['dens_tight'] for r in rows]):.1f}%")
    print(f"    power-of-2 rounding achieves OPT(star): {100 * np.mean([r['pow2'] for r in rows]):.1f}%")
    print(f"    round robin achieves OPT(star): {100 * np.mean([r['rr'] for r in rows]):.1f}%")
    print(f"    distinct leaf periods: {dict(sorted(__import__('collections').Counter(r['distinct'] for r in rows).items()))}")


for n in map(int, sys.argv[1:] or ["5", "6"]):
    rows = [json.loads(l) for l in (ROOT / f"search_n{n}.jsonl").open()]
    opt_star, not_star, hard = [], [], []
    for r in rows:
        edges = r["witness"]["star"]["edges"]
        centre = int(np.bincount(np.array(edges).ravel()).argmax())
        info = analyze(r["w"], centre, r["per_shape"]["star"])
        info["w"] = r["w"]
        (opt_star if "star" in r["optimal_shapes"] else not_star).append(info)
        if "star" in r["optimal_shapes"] and not info["pow2"] and not info["dens_tight"]:
            hard.append(info)
    print(f"\nn = {n}")
    summarize("star optimal", opt_star)
    summarize("star not optimal (its best star)", not_star)
    print(f"  star optimal but neither density nor power-of-2 settles it: {len(hard)}")
    for h in hard[:5]:
        print(f"    w = {h['w']}  density {h['density']:.3f}  spread {h['spread']:.2f}")
