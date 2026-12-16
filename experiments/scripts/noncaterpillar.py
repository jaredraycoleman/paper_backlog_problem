"""List every solved instance in which no caterpillar is optimal, with the shape of the optimal tree."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caterpillar import is_caterpillar, work  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"


def describe(w, edges):
    """Nested description rooted at vertex 0 (a heaviest vertex): weight(children...)."""
    T = nx.bfs_tree(nx.Graph(edges), 0)

    def rec(v):
        kids = sorted((rec(c) for c in T.successors(v)), reverse=True)
        return f"{w[v]}" + (f"({' '.join(kids)})" if kids else "")

    return rec(0)


if __name__ == "__main__":
    for n, f in ((7, "n7_conjectures_range8.jsonl"), (7, "n7_conjectures_random500x20.jsonl"), (8, "n8_conjectures_range6.jsonl")):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        by_w = {tuple(r["w"]): r for r in rows}
        todo = [r for r in rows if not is_caterpillar(n, r["heap_edges"])]
        with Pool(10) as pool:
            out = pool.map(work, todo, chunksize=1)
        fails = [o for o in out if o[3] is None]
        print(f"\n{f}: {len(fails)} of {len(rows)} with no optimal caterpillar")
        for w, H, best, _ in sorted(fails, key=lambda o: (-o[2] / o[1], o[0])):
            r = by_w[tuple(w)]
            print(f"  w = {w}  OPT {H}  best caterpillar {best} ({best / H:.3f})  path {r['H_path']} star {r['H_star']}  tree {describe(w, r['heap_edges'])}")
