"""Do nested (recursive) routes reach the optimum on the recorded optimal trees? Covers every non-caterpillar optimum plus a random sample.

Usage: nested_eval.py [sample size per file]
"""

import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caterpillar import is_caterpillar  # noqa: E402
from gbt.nested import best_nested  # noqa: E402
from gbt.solver import is_walk, Graph  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"
FILES = ((7, "n7_conjectures_range8.jsonl"), (7, "n7_conjectures_random500x20.jsonl"), (8, "n8_conjectures_range6.jsonl"))


def kind(n, edges):
    deg = np.bincount(np.array(edges).ravel(), minlength=n)
    if deg.max() == n - 1:
        return "star"
    if deg.max() == 2:
        return "path"
    return "other caterpillar" if is_caterpillar(n, edges) else "non-caterpillar"


def work(r):
    w, edges, H = r["w"], [tuple(e) for e in r["heap_edges"]], r["H_heap"]
    got, root, seq = best_nested(w, edges, H)
    return w, H, got, kind(len(w), edges), root, seq, edges


def letters(w, seq):
    return " ".join(str(w[v]) for v in seq)


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(0)
    for n, f in FILES:
        rows = [json.loads(l) for l in (ROOT / f).open()]
        noncat = [r for r in rows if not is_caterpillar(n, r["heap_edges"])]
        rest = [r for r in rows if is_caterpillar(n, r["heap_edges"])]
        pick = [rest[i] for i in rng.choice(len(rest), size=min(size, len(rest)), replace=False)]
        with Pool(10) as pool:
            out = pool.map(work, noncat + pick, chunksize=1)
        print(f"\n{f}: {len(noncat)} recorded non-caterpillar optima, {len(pick)} sampled caterpillar optima")
        by = defaultdict(list)
        for o in out:
            by[o[3]].append(o)
        for k, v in sorted(by.items()):
            ratio = np.array([o[2] / o[1] for o in v])
            worst = v[int(ratio.argmax())]
            print(f"  {k:18s} {len(v):4d} trees: nested route reaches OPT {100 * np.mean(ratio == 1):5.1f}%, mean ratio {ratio.mean():.3f}, worst {ratio.max():.3f} at w = {worst[0]}")
        for o in by["non-caterpillar"][:3]:
            g = nx.Graph(o[6])
            assert all(g.has_edge(a, b) for a, b in zip(o[5], o[5][1:] + o[5][:1]))
            print(f"    example w = {o[0]}, OPT {o[1]}, nested {o[2]}, root weight {o[0][o[4]]}: {letters(o[0], o[5])}")
