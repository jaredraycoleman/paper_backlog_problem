"""Regime theorems: which tree shape do the largest rates force? Checked against every exactly solved instance.

Proved statements being checked (w sorted, w1 >= w2 >= ..., W the total, OPT the best tree value):
  F1  OPT < 4 w1  implies the only optimal tree is the star centred on the heaviest vertex (forced-star lemma).
  F2  OPT < 6 w2  implies every optimal tree is a star or a double star whose hubs are the two heaviest vertices (each has eccentricity at most 2).
Weights-only sufficient conditions (no solving needed):
  R1a w1 >= W / 2                                   implies the max-centred star is optimal.
  R1b sum_{i >= 2} 1 / floor(2 w1 / w_i) <= 5/6     implies the max-centred star is optimal (uses the 5/6 pinwheel density theorem).
  R2  U < 6 w2, with U the best explicit upper bound implies the optimal tree is a star or the double star on the two heaviest.
"""

import json
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from approx_lib import path_sweep, star_pow2, two_hub  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"
DOUBLE = {"spider(2,1,1)", "double-star(2,2)", "spider(2,1,1,1)"}


def classify(n, edges):
    deg = np.bincount(np.array(edges).ravel(), minlength=n)
    internal = [v for v in range(n) if deg[v] > 1]
    if len(internal) == 1:
        return "star", internal
    if deg.max() <= 2:
        return "path", internal
    if len(internal) == 2:
        return "double", internal
    return "other", internal


def load():
    data = {}
    for n in (5, 6):
        rows = []
        for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()):
            cls = {"star" if s == "star" else "path" if s == "path" else "double" if s in DOUBLE else "other" for s in r["optimal_shapes"]}
            rows.append({"w": r["w"], "best": r["best"], "classes": cls, "all_optimal_known": True})
        data[n] = rows
    for n, f in ((7, "n7_conjectures_range8.jsonl"), (8, "n8_conjectures_range6.jsonl")):
        rows = []
        for r in map(json.loads, (ROOT / f).open()):
            c, internal = classify(n, r["heap_edges"])
            cls = {c}
            if r["H_star"] == r["H_heap"]:
                cls.add("star")
            if r["H_path"] == r["H_heap"]:
                cls.add("path")
            rows.append({"w": r["w"], "best": r["H_heap"], "classes": cls, "all_optimal_known": False, "tree": (c, internal, r["heap_edges"])})
        data[n] = rows
    return data


def r1b(w):
    return sum(F(1, (2 * w[0]) // x) for x in w[1:]) <= F(5, 6)


def main():
    data = load()
    for n, rows in data.items():
        N = len(rows)
        print(f"\nn = {n}: {N} weight vectors")
        f1 = [r for r in rows if r["best"] < 4 * r["w"][0]]
        f2 = [r for r in rows if r["best"] < 6 * r["w"][1]]
        bad1 = [r for r in f1 if r["classes"] != {"star"}]
        bad2 = [r for r in f2 if not r["classes"] <= {"star", "double"}]
        hubs_bad = [r for r in f2 if "tree" in r and r["tree"][0] == "double" and sorted(r["w"][v] for v in r["tree"][1]) != sorted(r["w"][:2])]
        print(f"  F1 (OPT < 4 w1): applies to {len(f1)} ({100 * len(f1) / N:.1f}%); violations {len(bad1)}")
        print(f"  F2 (OPT < 6 w2): applies to {len(f2)} ({100 * len(f2) / N:.1f}%); violations {len(bad2)}; double stars whose hubs are not the two heaviest: {len(hubs_bad)}")
        star_opt = [r for r in rows if "star" in r["classes"]]
        a = [r for r in rows if 2 * r["w"][0] >= sum(r["w"])]
        b = [r for r in rows if r1b(r["w"])]
        print(f"  R1a (w1 >= W/2): applies to {len(a)}; star optimal in {sum('star' in r['classes'] for r in a)}; covers {100 * len(a) / len(star_opt):.1f}% of the {len(star_opt)} star-optimal vectors")
        print(f"  R1b (leaf density at 4 w1 <= 5/6): applies to {len(b)}; star optimal in {sum('star' in r['classes'] for r in b)}; covers {100 * len(b) / len(star_opt):.1f}%")
        miss = [r for r in star_opt if not r1b(r["w"]) and r["classes"] == {"star"}]
        if miss:
            sh = [r["w"][0] / sum(r["w"]) for r in miss]
            print(f"    star uniquely optimal but R1b silent: {len(miss)}; their largest share ranges {min(sh):.2f} to {max(sh):.2f}")
        ns = [r["w"][0] / sum(r["w"]) for r in rows if "star" not in r["classes"]]
        print(f"  largest share among vectors where the star is NOT optimal: max {max(ns):.3f}")
        r2 = []
        for r in rows:
            U = min(path_sweep(r["w"]).H, star_pow2(r["w"]).H, two_hub(r["w"]).H)
            if U < 6 * r["w"][1]:
                r2.append(r)
        print(f"  R2 (explicit upper bound < 6 w2): applies to {len(r2)} ({100 * len(r2) / N:.1f}%); optimal within star/double star in {sum(r['classes'] <= {'star', 'double'} for r in r2)}")
        print("  optimal class counts (a vector can be in several):", dict(Counter(c for r in rows for c in r["classes"])))
        # Leaf assignment pattern in optimal double stars: which hub (A = heaviest, B = second) each leaf hangs from, leaves in decreasing weight.
        pats = Counter()
        for r in rows:
            if "tree" in r and r["tree"][0] == "double":
                hubs = sorted(r["tree"][1])
                if hubs != [0, 1]:
                    continue
                nb = {v: None for v in range(n)}
                for x, y in r["tree"][2]:
                    for p, q in ((x, y), (y, x)):
                        if p in (0, 1) and q not in (0, 1):
                            nb[q] = "A" if p == 0 else "B"
                pats["".join(nb[v] for v in range(2, n))] += 1
        if pats:
            print("  leaf-to-hub patterns in optimal double stars (leaves heaviest first):", dict(pats.most_common(8)))


if __name__ == "__main__":
    main()
