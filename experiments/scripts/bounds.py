"""How well do the two lower bounds explain the optimal tree?

For a tree T and integer weights w:
  balance bound    B1(T) = 2 * max-weight independent set  (= circulation LB on trees)
  centrality bound B2(T) = 2 * max_v w_v * ecc_T(v)         (v must wait for a round trip to its farthest vertex)
  combined         B(T)  = max(B1, B2) <= OPT(T, w)

Reads results/search_n{n}.jsonl and reports how often min_T B(T) equals the true optimum over trees, and whether the minimizing shapes match the optimal shapes.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from gbt.trees import labeled_trees

ROOT = Path(__file__).resolve().parent.parent / "results"


def bounds(g, w):
    b1 = int(2 * np.max(g.indep_masks @ w))
    b2 = int(2 * np.max(w * g.dist.max(axis=1)))
    return b1, b2


for n in map(int, sys.argv[1:] or ["5", "6"]):
    rows = [json.loads(l) for l in (ROOT / f"search_n{n}.jsonl").open()]
    trees = labeled_trees(n)
    tight_min = shape_match = shape_overlap = 0
    per_shape_tight = Counter()
    per_shape_total = Counter()
    which = Counter()
    gaps = []
    for r in rows:
        w = np.array(r["w"], np.int64)
        best_by_shape = {}
        binding = {}
        for s, g in trees:
            b1, b2 = bounds(g, w)
            b = max(b1, b2)
            if s not in best_by_shape or b < best_by_shape[s]:
                best_by_shape[s] = b
                binding[s] = "both" if b1 == b2 else ("balance" if b1 > b2 else "centrality")
        minB = min(best_by_shape.values())
        argmin = {s for s, b in best_by_shape.items() if b == minB}
        opt_shapes = set(r["optimal_shapes"])
        tight_min += minB == r["best"]
        shape_match += argmin == opt_shapes
        shape_overlap += bool(argmin & opt_shapes)
        gaps.append(r["best"] / minB)
        for s, b in best_by_shape.items():
            per_shape_total[s] += 1
            per_shape_tight[s] += b == r["per_shape"][s]
            if b == r["per_shape"][s]:
                which[(s, binding[s])] += 1
    N = len(rows)
    print(f"n = {n}: {N} weight vectors")
    print(f"  min over trees of max(balance, centrality) equals the true optimum: {tight_min} ({100 * tight_min / N:.1f}%)")
    print(f"  bound-minimizing shapes include an optimal shape: {shape_overlap} ({100 * shape_overlap / N:.1f}%)")
    print(f"  bound-minimizing shapes are exactly the optimal shapes: {shape_match} ({100 * shape_match / N:.1f}%)")
    print(f"  OPT / bound: mean {np.mean(gaps):.3f}, max {np.max(gaps):.3f}")
    print("  per shape, best bound equals best OPT:")
    for s in per_shape_total:
        print(f"    {s:18s} {per_shape_tight[s]:5d}/{per_shape_total[s]}  "
              f"(tight via balance {which[(s, 'balance')]}, centrality {which[(s, 'centrality')]}, both {which[(s, 'both')]})")
