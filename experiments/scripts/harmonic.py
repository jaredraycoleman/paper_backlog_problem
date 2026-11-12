"""Are power-of-two weights easy? Compare the exact best tree with the two cheap lower bounds.

For every multiset of n weights from {1, 2, 4, ..., 2^k}, compute the exact optimal tree value and the bound min over trees of max(balance, centrality). Report how often they agree, against the same statistic for general weights.
"""

import math
import sys
from functools import reduce
from itertools import combinations_with_replacement
from multiprocessing import Pool

import numpy as np

from gbt.report import best_per_shape
from gbt.trees import labeled_trees


def bound(n, w):
    best = None
    for _, g in labeled_trees(n):
        b = max(int(2 * np.max(g.indep_masks @ w)), int(2 * np.max(w * g.dist.max(axis=1))))
        best = b if best is None else min(best, b)
    return best


def work(w):
    w = np.array(w[::-1], np.int64)
    res = best_per_shape(w)
    opt = min(b for b, _ in res.values())
    return tuple(int(x) for x in w), opt, bound(len(w), w), [s for s, (b, _) in res.items() if b == opt]


if __name__ == "__main__":
    for n, k in ((5, 4), (6, 3)):
        ws = [w for w in combinations_with_replacement([2 ** i for i in range(k + 1)], n) if reduce(math.gcd, w) == 1]
        with Pool() as pool:
            out = pool.map(work, ws)
        tight = [o for o in out if o[1] == o[2]]
        ratio = [o[1] / o[2] for o in out]
        print(f"n = {n}, weights from {{1..{2 ** k}}} powers of 2: {len(out)} vectors")
        print(f"  exact optimum equals the cheap bound: {len(tight)}/{len(out)}; OPT/bound max {max(ratio):.3f}")
        for o in [o for o in out if o[1] != o[2]][:6]:
            print(f"    loose: w = {o[0]}  OPT {o[1]}  bound {o[2]}  optimal shapes {o[3]}")
