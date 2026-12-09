"""Parts A and B: evaluate the constructive algorithms against the exact best tree (n = 5, 6), and check the universal lower bounds.

Usage: uv run python scripts/approx_eval.py
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from approx_lib import ALGS, COMBOS, backlog, is_walk, lower_bounds, path_bruteforce, star_density  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def one(rec):
    w, best = rec["w"], rec["best"]
    out = {"w": w, "best": best, "vals": {}, "errors": []}
    for name, alg in ALGS.items():
        d = alg(w)
        # Independent check of the explicit route: a closed walk on the tree with the claimed backlog.
        if not (is_walk(d.edges, d.schedule) and len(d.edges) == len(w) - 1 and backlog(d.schedule, w) == d.H):
            out["errors"].append(f"{name}: route check failed")
        if d.H < best:
            out["errors"].append(f"{name}: value {d.H} below best {best}")
        out["vals"][name] = d.H
    if out["vals"]["path"] != path_bruteforce(w):
        out["errors"].append("path ordering not optimal")
    if out["vals"]["path"] != rec["per_shape"]["path"]:
        out["errors"].append("path value differs from exact per_shape path")
    if out["vals"]["star_base"] < rec["per_shape"]["star"] or out["vals"]["star_pow2"] < rec["per_shape"]["star"]:
        out["errors"].append("star value below exact per_shape star")
    out["star_exact"] = rec["per_shape"]["star"]
    out["star_density"] = star_density(w)
    out["lb"] = lower_bounds(w)
    for k, v in out["lb"].items():
        if v > best:
            out["errors"].append(f"lower bound {k}={v} exceeds best {best}")
    return out


def summarize(rows, key):
    ratios = [(Fraction(key(r), r["best"]), r["w"]) for r in rows]
    worst = max(x for x, _ in ratios)
    return {
        "opt": sum(x == 1 for x, _ in ratios) / len(rows),
        "mean": float(sum(x for x, _ in ratios) / len(rows)),
        "worst": worst,
        "argworst": [w for x, w in ratios if x == worst],
    }


def main():
    lines = []
    for n in (5, 6):
        recs = [json.loads(l) for l in open(ROOT / "results" / f"search_n{n}.jsonl")]
        with Pool(8) as pool:
            rows = pool.map(one, recs, chunksize=64)
        errs = [(r["w"], e) for r in rows for e in r["errors"]]
        lines.append(f"\n## n = {n} ({len(rows)} weight vectors)\n")
        lines.append(f"Checks (route is a walk on the tree with the claimed backlog, path ordering against brute force over all orderings, lower bounds never exceed best): {len(errs)} failures.")
        for e in errs[:10]:
            lines.append(f"- FAILURE {e}")
        lines.append("\n| algorithm | fraction optimal | mean ratio | worst ratio | weights at worst (up to 4) | count at worst |")
        lines.append("|---|---|---|---|---|---|")
        entries = {name: (lambda r, name=name: r["vals"][name]) for name in ALGS}
        for cname, parts in COMBOS.items():
            entries[cname] = lambda r, parts=parts: min(r["vals"][p] for p in parts)
        entries["exact path or exact star (reference)"] = lambda r: min(r["vals"]["path"], r["star_exact"])
        for name, key in entries.items():
            s = summarize(rows, key)
            lines.append(f"| {name} | {s['opt']:.4f} | {s['mean']:.4f} | {s['worst']} = {float(s['worst']):.4f} | {'; '.join(map(str, s['argworst'][:4]))} | {len(s['argworst'])} |")
        lines.append("\nRatios of the star variants to the exact max-or-any-centred best star (per_shape star) and to the density relaxation D:\n")
        for name in ("star_pow2", "star_base"):
            r1 = max(Fraction(r["vals"][name], r["star_exact"]) for r in rows)
            r2 = max(Fraction(r["vals"][name], r["star_density"]) for r in rows)
            eq = sum(r["vals"][name] == r["star_exact"] for r in rows) / len(rows)
            lines.append(f"- {name}: equals exact best star on {eq:.4f} of vectors, worst ratio to exact best star {r1} = {float(r1):.4f}, worst ratio to D {r2} = {float(r2):.4f}")
        lines.append("\nUniversal lower bounds against the exact best tree:\n")
        lines.append("| bound | violations | fraction tight | mean best/bound | max best/bound |")
        lines.append("|---|---|---|---|---|")
        for k in rows[0]["lb"]:
            viol = sum(r["lb"][k] > r["best"] for r in rows)
            tight = sum(r["lb"][k] == r["best"] for r in rows) / len(rows)
            rr = [Fraction(r["best"], r["lb"][k]) for r in rows]
            lines.append(f"| {k} | {viol} | {tight:.4f} | {float(sum(rr) / len(rr)):.4f} | {max(rr)} = {float(max(rr)):.4f} |")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "approx_eval_tables.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
