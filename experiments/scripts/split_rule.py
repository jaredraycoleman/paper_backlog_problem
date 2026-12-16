"""Which children does the new heaviest vertex take? Data for finding a promotion rule.

For each weight vector w (heaviest first) that is not star-forced, take every optimal tree T' for w minus its heaviest vertex, split the heaviest remaining vertex o in every possible way (the new vertex r takes a subset S of o's neighbours), and record which subsets give an optimal tree for w. Then test simple rules for choosing S.
"""

import json
import sys
from collections import Counter
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_heaviest import optimal_trees  # noqa: E402
from gbt.solver import Graph, feasible  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"


def subtree_info(n, edges, o):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    info = {}
    for c in adj[o]:
        seen, stack = {o, c}, [c]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        info[c] = sorted(seen - {o})
    return info


def work(args):
    w, best = args
    w = np.array(w, np.int64)
    n = len(w)
    w_sub = w[1:]
    _, sub_trees = optimal_trees(w_sub)
    cache, records = {}, []
    for edges in sub_trees:
        for o in [v for v in range(n - 1) if w_sub[v] == w_sub.max()]:
            info = subtree_info(n - 1, edges, o)
            kids = sorted(info, key=lambda c: (-w_sub[c], -sum(w_sub[info[c]])))
            desc = [(int(w_sub[c]), int(sum(w_sub[info[c]])), len(info[c])) for c in kids]
            good = []
            for k in range(len(kids) + 1):
                for S in combinations(range(len(kids)), k):
                    moved = {kids[i] for i in S}
                    new = [(0, o + 1)] + [((0 if (o in (a, b) and (a in moved or b in moved)) else a + 1) if a == o else a + 1, (0 if (o in (a, b) and (a in moved or b in moved)) else b + 1) if b == o else b + 1) for a, b in edges]
                    key = frozenset((min(a, b), max(a, b)) for a, b in new)
                    if key not in cache:
                        cache[key] = bool(feasible(Graph.from_edges(n, new), w, best))
                    if cache[key]:
                        good.append(S)
            records.append((desc, good))
    return tuple(int(x) for x in w), int(best), records


def rules(desc, good):
    """For one (tree, o): which rules pick an optimal split."""
    k = len(desc)
    goodset = set(good)
    wt = [d[0] for d in desc]
    sub = [d[1] for d in desc]
    leaf = [d[2] == 1 for d in desc]

    def is_prefix(S, val):
        inn = [val[i] for i in S]
        out = [val[i] for i in range(k) if i not in S]
        return not inn or not out or min(inn) >= max(out)

    def is_suffix(S, val):
        inn = [val[i] for i in S]
        out = [val[i] for i in range(k) if i not in S]
        return not inn or not out or max(inn) <= min(out)

    return {
        "any subset": bool(good),
        "take all": tuple(range(k)) in goodset,
        "take none": () in goodset,
        "take all but one": any(len(S) == k - 1 for S in good),
        "take all or all but one": any(len(S) >= k - 1 for S in good),
        "take the leaf children": tuple(i for i in range(k) if leaf[i]) in goodset,
        "take the non-leaf children": tuple(i for i in range(k) if not leaf[i]) in goodset,
        "heaviest children first (some cut)": any(is_prefix(S, wt) for S in good),
        "lightest children first (some cut)": any(is_suffix(S, wt) for S in good),
        "heaviest branches first (some cut)": any(is_prefix(S, sub) for S in good),
        "lightest branches first (some cut)": any(is_suffix(S, sub) for S in good),
    }


if __name__ == "__main__":
    for n, f, cap in ((5, "search_n5.jsonl", int(sys.argv[1]) if len(sys.argv) > 1 else 30), (6, "search_n6.jsonl", int(sys.argv[2]) if len(sys.argv) > 2 else 22)):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        todo = [(sorted(r["w"], reverse=True), r["best"]) for r in rows if sum(r["w"]) <= cap and r["best"] >= 4 * max(r["w"])]
        with Pool() as pool:
            out = pool.map(work, todo, chunksize=2)
        print(f"\nn = {n}, total weight up to {cap}: {len(out)} weight vectors that are not star-forced")
        some, every = Counter(), Counter()
        for w, best, records in out:
            flags = [rules(d, g) for d, g in records]
            for key in flags[0]:
                some[key] += any(fl[key] for fl in flags)
                every[key] += all(fl[key] for fl in flags)
        for key in some:
            print(f"  {key:38s} works for some optimal smaller tree {100 * some[key] / len(out):5.1f}%, for every one {100 * every[key] / len(out):5.1f}%")
        (ROOT / f"split_rule_n{n}.json").write_text(json.dumps(out))
