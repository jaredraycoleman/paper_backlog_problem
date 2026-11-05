"""Summarize search results and make figures.

Reads results/search_n{n}.jsonl (from scripts/search.py) and writes results/summary.md plus figures in results/figures/.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent / "results"
FIG = ROOT / "figures"

# Reference categorical palette, fixed order (dataviz skill).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#b9b8b2"
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(n):
    p = ROOT / f"search_n{n}.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.open()]


def classic_ok(row):
    return any(s in ("path", "star") for s in row["optimal_shapes"])


def margin(row):
    classic = min(row["per_shape"]["path"], row["per_shape"]["star"])
    return Fraction(classic, row["best"])


def summarize(n, rows, out):
    shapes = list(rows[0]["per_shape"].keys())
    bad = [r for r in rows if not classic_ok(r)]
    out.append(f"## n = {n}\n")
    out.append(f"- weight vectors (integer partitions with gcd 1, total up to {max(sum(r['w']) for r in rows)}): {len(rows)}")
    out.append(f"- no path or star is optimal: {len(bad)} ({100 * len(bad) / len(rows):.1f}%)")
    uniq = Counter(r["optimal_shapes"][0] for r in rows if len(r["optimal_shapes"]) == 1)
    opt_any = Counter(s for r in rows for s in r["optimal_shapes"])
    out.append("\n| shape | optimal (incl. ties) | uniquely optimal |\n|---|---|---|")
    for s in shapes:
        out.append(f"| {s} | {opt_any[s]} | {uniq[s]} |")
    if bad:
        bad.sort(key=lambda r: (-margin(r), sum(r["w"])))
        out.append("\nInstances where the best path or star loses by the largest factor (normalized weights, OPT scaled by total weight):\n")
        out.append("| weights | best tree(s) | OPT best | OPT best path | OPT best star | ratio |\n|---|---|---|---|---|---|")
        for r in bad[:10]:
            W = sum(r["w"])
            out.append(f"| ({', '.join(map(str, r['w']))})/{W} | {', '.join(r['optimal_shapes'])} | {Fraction(r['best'], W)} | "
                       f"{Fraction(r['per_shape']['path'], W)} | {Fraction(r['per_shape']['star'], W)} | {float(margin(r)):.3f} |")
        small = min(bad, key=lambda r: (sum(r["w"]), -margin(r)))
        out.append(f"\nSmallest-total counterexample: w = {small['w']} (total {sum(small['w'])}), optimal shapes {small['optimal_shapes']}, per shape {small['per_shape']}.")
    out.append("")
    return bad


def fig_fraction(data):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, (n, rows) in enumerate(sorted(data.items())):
        byN = {}
        for r in rows:
            N = sum(r["w"])
            a, b = byN.get(N, (0, 0))
            byN[N] = (a + (not classic_ok(r)), b + 1)
        Ns = sorted(byN)
        frac = [100 * byN[N][0] / byN[N][1] for N in Ns]
        ax.plot(Ns, frac, color=SERIES[k], lw=2, marker="o", ms=4, label=f"n = {n}")
        ax.annotate(f"n = {n}", (Ns[-1], frac[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xlabel("total integer weight N (weights are partitions of N)")
    ax.set_ylabel("% of weight vectors")
    ax.set_title("Weight vectors where no path or star is an optimal tree", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "fraction_not_path_or_star.png")
    plt.close(fig)


def fig_scatter(n, rows):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ok = [r for r in rows if classic_ok(r)]
    bad = [r for r in rows if not classic_ok(r)]
    def xy(rs):
        return ([sorted(r["w"])[-1] / sum(r["w"]) for r in rs], [sorted(r["w"])[-2] / sum(r["w"]) for r in rs])
    x, y = xy(ok)
    ax.scatter(x, y, s=10, color=MUTED, lw=0, label="a path or star is optimal")
    x, y = xy(bad)
    ax.scatter(x, y, s=14, color=SERIES[0], lw=0.5, edgecolor="white", label="only other trees are optimal")
    ax.set_xlabel("largest normalized weight")
    ax.set_ylabel("second largest normalized weight")
    ax.set_title(f"n = {n}: where other trees win", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(FIG / f"scatter_n{n}.png")
    plt.close(fig)


def fig_witness(examples):
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 3.6))
    if len(examples) == 1:
        axes = [axes]
    for ax, (title, row, shape) in zip(axes, examples):
        W = sum(row["w"])
        wit = row["witness"][shape]
        G = nx.Graph([tuple(e) for e in wit["edges"]])
        pos = nx.kamada_kawai_layout(G)
        names = [chr(ord("A") + i) for i in range(len(row["w"]))]
        sizes = [300 + 2600 * row["w"][v] / W for v in G]
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=INK2, width=1.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=SERIES[0], node_size=sizes, edgecolors="white", linewidths=2)
        nx.draw_networkx_labels(G, pos, {v: f"{names[v]}\n{Fraction(row['w'][v], W)}" for v in G}, ax=ax, font_size=8, font_color="white")
        sched = "".join(names[v] for v in wit["schedule"])
        H = Fraction(row["best"], W)
        p, s = Fraction(row["per_shape"]["path"], W), Fraction(row["per_shape"]["star"], W)
        ax.set_title(f"{title}\nOPT = {H}  (best path {p}, best star {s})", fontsize=9, color=INK)
        ax.text(0.5, -0.04, f"schedule: ({sched})*", transform=ax.transAxes, ha="center", va="top", fontsize=7, color=INK2, family="monospace", wrap=True)
        ax.axis("off")
        ax.margins(0.15)
    fig.savefig(FIG / "witnesses.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = {n: rows for n in (5, 6, 7) if (rows := load(n))}
    out = ["# Is the optimal tree always a path or a star?\n", "Exact optima from `scripts/search.py`. Generated by `scripts/analyze.py`.\n"]
    examples = []
    for n, rows in sorted(data.items()):
        bad = summarize(n, rows, out)
        fig_scatter(n, rows)
        if bad:
            best = max(bad, key=lambda r: (margin(r), -sum(r["w"])))
            examples.append((f"n = {n}, {best['optimal_shapes'][0]}", best, best["optimal_shapes"][0]))
    fig_fraction(data)
    if examples:
        fig_witness(examples)
    (ROOT / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
