"""Can a lower bound choose the cut? For each optimal smaller tree, score every heaviest-first cut with the traffic bound and the cheap bound, and check whether the lowest-scoring cut is an optimal split."""

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_heaviest import optimal_trees  # noqa: E402
from split_rule import subtree_info  # noqa: E402
from gbt.solver import Graph, feasible  # noqa: E402
from gbt.traffic import cheap_bound, traffic_bound  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"


def work(args):
    w, best = args
    w = np.array(w, np.int64)
    n = len(w)
    w_sub = w[1:]
    _, sub_trees = optimal_trees(w_sub)
    recs = []
    for edges in sub_trees:
        for o in [v for v in range(n - 1) if w_sub[v] == w_sub.max()]:
            info = subtree_info(n - 1, edges, o)
            kids = sorted(info, key=lambda c: (-w_sub[c], -sum(w_sub[info[c]])))
            cuts = []
            for k in range(len(kids) + 1):
                moved = set(kids[:k])
                new = [(0, o + 1)]
                for a, b in edges:
                    if a == o and b in moved:
                        new.append((0, b + 1))
                    elif b == o and a in moved:
                        new.append((a + 1, 0))
                    else:
                        new.append((a + 1, b + 1))
                g = Graph.from_edges(n, new)
                cuts.append((bool(feasible(g, w, best)), float(traffic_bound(g, w)), float(cheap_bound(g, w))))
            recs.append(cuts)
    return tuple(int(x) for x in w), int(best), recs


if __name__ == "__main__":
    for n, f, cap in ((5, "search_n5.jsonl", 30), (6, "search_n6.jsonl", 22)):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        todo = [(sorted(r["w"], reverse=True), r["best"]) for r in rows if sum(r["w"]) <= cap and r["best"] >= 4 * max(r["w"])]
        with Pool() as pool:
            out = pool.map(work, todo, chunksize=2)
        print(f"\nn = {n}: {len(out)} weight vectors that are not star-forced")
        stats = Counter()
        trees = 0
        for w, best, recs in out:
            per = Counter()
            for cuts in recs:
                if not any(c[0] for c in cuts):
                    continue
                per["trees"] += 1
                for name, j in (("traffic", 1), ("cheap", 2)):
                    lo = min(c[j] for c in cuts)
                    arg = [c for c in cuts if c[j] <= lo + 1e-9]
                    per[f"{name}: every lowest cut optimal"] += all(c[0] for c in arg)
                    per[f"{name}: some lowest cut optimal"] += any(c[0] for c in arg)
                    per[f"{name}: lowest cut with most children taken"] += arg[-1][0]
                    per[f"{name}: bound of lowest cut equals OPT"] += abs(lo - best) < 1e-9
                    per[f"{name}: lowest cut is unique"] += len(arg) == 1
            if not per["trees"]:
                continue
            stats["vectors"] += 1
            trees += per["trees"]
            for k, v in per.items():
                if k != "trees":
                    stats[k] += v
                    stats["V " + k] += v > 0
        print(f"  {trees} (tree, root) pairs with an optimal heaviest-first cut, over {stats['vectors']} vectors")
        for k in [k for k in stats if not k.startswith("V ") and k != "vectors"]:
            print(f"  {k:48s} {100 * stats[k] / trees:5.1f}% of trees; for some optimal smaller tree in {100 * stats['V ' + k] / stats['vectors']:5.1f}% of vectors")
