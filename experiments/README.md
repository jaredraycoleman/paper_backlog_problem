# GBT experiments

Exact computations for Graph Bamboo Trimming on small graphs. Python (uv) does the numerics and plots; Wolfram scripts do the symbolic checks and an independent re-certification.

## Setup

```
cd experiments
uv sync
uv run pytest -q
```

## Layout

- `src/gbt/solver.py`: exact OPT(G, w) for integer weights. For a target H the deadlines are p_i = floor(H / w_i), and H is feasible iff the state graph (current vertex, rounds since each vertex was last cut) has a reachable cycle. A DFS with distance pruning decides this and returns the cycle, which is an optimal periodic schedule. OPT is found by binary search over the candidate values w_i * k.
- `src/gbt/trees.py`: all n^(n-2) labeled trees (Prüfer codes), named by shape.
- `src/gbt/report.py`: exact best OPT per tree shape for one weight vector.
- `tests/test_solver.py`: checks the solver against brute-force enumeration of closed walks.
- `scripts/verify_examples.py`: the two n = 4 examples (line-optimal and star-optimal).
- `scripts/search.py --n 5 --nmax 40`: every integer weight vector with total at most nmax (up to relabeling), exact best OPT for every tree shape. Writes `results/search_n{n}.jsonl`.
- `scripts/analyze.py`: writes `results/summary.md` and `results/figures/`.
- `scripts/bounds.py`: compares the balance bound (2 times the max-weight independent set) and the centrality bound (2 max_v w_v ecc(v)) with the exact optimum. The centrality bound is exact on paths.
- `scripts/heap_check.py`, `scripts/branching.py`: degree structure of optimal trees (heap ordering, light leaves, degree against weight).
- `scripts/coupling.py`: compares OPT with the decoupled bound, which treats each colour class of the tree as an independent half-speed pinwheel instance.
- `scripts/harmonic.py`: the same bounds for power-of-two weights.
- `scripts/star_pinwheel.py`: the leaf pinwheel instance of the best star, and when density alone sets its value.
- `scripts/remove_lightest.py [--distinct]`: whether deleting the lightest leaf of an optimal tree leaves an optimal tree.
- `wolfram/lb_duality.wls`: symbolic proof (quantifier elimination) that on each tree shape with n at most 5 the circulation bound LB(T, g) equals 2 times the max-weight independent set, and that this fails on the triangle.
- `wolfram/certify.wls`: independent Wolfram implementation of the feasibility test, used to re-certify the line, star, and fork examples.

## Conventions

Weights are positive integers; divide by their sum (or any common denominator) to get rates. Backlogs are reported in the same units, so a backlog H for weights w means H / sum(w) under the paper's normalization.
