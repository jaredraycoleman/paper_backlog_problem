"""The polynomial-time sweep design: check it against the brute-force design search and the exact optimum, then time it at large n."""

import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from approx_lib import lower_bounds, path_sweep, star_pow2, two_hub  # noqa: E402
from cat_sweep import best_sweep_design  # noqa: E402
from gbt.caterpillar import best_sweep  # noqa: E402
from gbt.solver import Graph, backlog, is_walk  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"


def small(args):
    w, truth = args
    H, edges, sch = best_sweep(w)
    g = Graph.from_edges(len(w), edges)
    actual = backlog(sch, w)
    assert is_walk(g, sch) and actual == H, (w, H, actual)
    return actual / truth, actual, best_sweep_design(w)[0], w


def large(w):
    t = time.time()
    H, edges, sch = best_sweep(w)
    dt = time.time() - t
    actual = H
    lb = lower_bounds(list(w), split=False)["best"]
    other = min(path_sweep(list(w)).H, star_pow2(list(w)).H, two_hub(list(w)).H)
    return actual / lb, other / lb, dt


if __name__ == "__main__":
    rng = random.Random(1)
    sets = []
    for n, cap in ((5, 30), (6, 22)):
        rows = [r for r in map(json.loads, (ROOT / f"search_n{n}.jsonl").open()) if sum(r["w"]) <= cap]
        sets.append((f"n = {n}", [(r["w"], r["best"]) for r in rows]))
    for n, f in ((7, "n7_conjectures_range8.jsonl"), (7, "n7_conjectures_random500x20.jsonl"), (8, "n8_conjectures_range6.jsonl")):
        rows = [json.loads(l) for l in (ROOT / f).open()]
        sets.append((f"n = {n} ({f.split('_')[2].split('.')[0]})", [(r["w"], r["H_heap"]) for r in rows]))
    for name, items in sets:
        with Pool(10) as pool:
            out = pool.map(small, items, chunksize=8)
        ratio = np.array([o[0] for o in out])
        agree = np.mean([o[1] <= o[2] for o in out])
        worst = max(out, key=lambda o: o[0])
        print(f"    worst at w = {worst[3]}")
        print(f"{name}: {len(out)} vectors; optimal {100 * np.mean(ratio == 1):.1f}%, mean ratio {ratio.mean():.3f}, worst {ratio.max():.3f}; no worse than brute-force assignment search in {100 * agree:.1f}%")
    print("\nlarge n: ratio to the best universal lower bound (overstates the true ratio), 40 random vectors each")
    for n in (10, 20, 50, 100):
        for dist, gen in (("uniform 1..100", lambda: rng.randint(1, 100)), ("heavy-tailed", lambda: max(1, int(rng.paretovariate(1.2))))):
            ws = [sorted((gen() for _ in range(n)), reverse=True) for _ in range(40)]
            with Pool(10) as pool:
                out = pool.map(large, ws)
            a = np.array(out)
            print(f"  n = {n:3d}, {dist:15s}: sweep design mean {a[:, 0].mean():.2f}, max {a[:, 0].max():.2f}; best of path/star/two-hub mean {a[:, 1].mean():.2f}, max {a[:, 1].max():.2f}; time mean {a[:, 2].mean():.2f}s")
