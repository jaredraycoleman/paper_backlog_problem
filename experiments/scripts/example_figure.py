"""Draw one optimal tree per shape for a weight vector, with its route and per-vertex max gaps.

Usage: uv run python scripts/example_figure.py 3 3 3 1 1 1 --denom 10
"""

import argparse
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from gbt.report import best_per_shape
from gbt.solver import gaps

FIG = Path(__file__).resolve().parent.parent / "results" / "figures"
BLUE, INK, INK2 = "#2a78d6", "#0b0b0b", "#52514e"

ap = argparse.ArgumentParser()
ap.add_argument("w", type=int, nargs="+")
ap.add_argument("--denom", type=int, default=None)
args = ap.parse_args()
w = np.array(args.w, np.int64)
n, D = len(w), args.denom or int(w.sum())
names = [chr(65 + i) for i in range(n)]



def tree_layout(G, root):
    """Layered layout: leaves get consecutive x slots, parents sit above the middle of their children."""
    pos, slot = {}, [0]

    def place(v, parent, depth):
        kids = sorted((u for u in G.neighbors(v) if u != parent), key=lambda u: -w[u])
        if not kids:
            pos[v] = (slot[0], -depth)
            slot[0] += 1
        else:
            for u in kids:
                place(u, v, depth + 1)
            pos[v] = (np.mean([pos[u][0] for u in kids]), -depth)

    place(root, None, 0)
    return pos


res = best_per_shape(w)
best = min(b for b, _ in res.values())
panels = [(s, b, wins[0]) for s, (b, wins) in res.items()]
panels.sort(key=lambda p: p[1])

cols = 3
rows = -(-len(panels) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.0 * rows))
for ax in np.ravel(axes):
    ax.axis("off")
for ax, (shape, H, (g, r)) in zip(np.ravel(axes), panels):
    G = g.nx()
    if shape == "path":
        end = next(v for v in G if G.degree(v) == 1)
        pos = {v: (i, i % 2) for i, v in enumerate(nx.dfs_preorder_nodes(G, end))}
    else:
        pos = tree_layout(G, max(G, key=lambda v: (G.degree(v), w[v])))
    T = gaps(r.schedule, n)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=INK2, width=1.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=BLUE, node_size=[650 + 550 * w[v] / w.max() for v in G], edgecolors="white", linewidths=2)
    nx.draw_networkx_labels(G, pos, {v: f"{names[v]}\n{Fraction(int(w[v]), D)}\ngap {T[v]}" for v in G}, ax=ax, font_size=6.5, font_color="white")
    tag = "optimal" if H == best else "not optimal"
    ax.set_title(f"{shape}: backlog {Fraction(int(H), D)} ({tag})", fontsize=10, color=INK)
    ax.text(0.5, -0.02, "route: (" + "".join(names[v] for v in r.schedule) + ")*", transform=ax.transAxes, ha="center", va="top", fontsize=8, color=INK2, family="monospace")
    ax.margins(0.25)
fig.suptitle("Weights " + ", ".join(f"{a} = {Fraction(int(x), D)}" for a, x in zip(names, w)), fontsize=11, color=INK)
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / ("example_" + "".join(map(str, w)) + ".png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
