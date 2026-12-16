# GBT experiments

Exact computations for Graph Bamboo Trimming on small trees. Python (uv) does the numerics and plots. Wolfram scripts do symbolic checks. Read `../main.tex` first for the mathematics, and `../DEAD_ENDS.md` for ideas already tried and dropped.

## Setup

```
cd experiments
uv sync
uv run pytest -q
```

## Conventions

Rates are positive integers ("weights" in the code). Backlogs are in the same units, so a backlog H for weights w is H / sum(w) under the paper's normalization.

## Library (`src/gbt/`)

- `solver.py`: exact OPT(G, w). For a target H each vertex has deadline floor(H / w_i). H is feasible exactly when the state graph (current vertex, rounds since each vertex was cut) has a reachable cycle. Binary search over candidate values. Exponential time.
- `trees.py`: all labeled trees (Prüfer codes), named by shape.
- `report.py`: best OPT per tree shape for one weight vector.
- `traffic.py`: lower bounds. `cheap_bound` (balance and centrality) and `traffic_bound` (linear program from the edge-traffic law).
- `design.py`: `best_heap_tree`, exact best tree by branch and bound over heap-ordered trees.
- `caterpillar.py`: `best_sweep`, the polynomial sweep design on heavy-spine caterpillars.
- `nested.py`: nested routes on any rooted tree, with a local search for their parameters.

## Scripts (`scripts/`)

Ground truth:
- `verify_examples.py`: the two n = 4 examples (one path-optimal, one star-optimal).
- `search.py --n 5 --nmax 40`: every weight vector up to a total, best OPT for every tree shape. Writes `results/search_n{n}.jsonl`.
- `analyze.py`: writes `results/summary.md` and `results/figures/`.
- `n7_conjectures.py`: best tree, best path and best star at n = 7 and 8. Tests heap order and the 4/3 ratio.

Bounds and exact design:
- `traffic_eval.py`: how often each lower bound equals OPT.
- `heap_bnb.py`: checks the branch and bound against exhaustive search.
- `regimes.py`: checks the two regime propositions and how often they apply.
- `sweep_adversary.py`: searches for rate vectors that maximise sweep design divided by lower bound.

Caterpillars and routes:
- `caterpillar.py`, `noncaterpillar.py`: whether some optimal tree is a caterpillar, and the list of exceptions.
- `cat_sweep.py`, `cat_sweep_poly.py`: the sweep design against the optimum.
- `nested_eval.py`: whether nested routes reach the optimum on the optimal tree.

Adding the heaviest vertex:
- `add_heaviest.py`, `split_rule.py`, `split_cut.py`: whether an optimal tree is an optimal smaller tree with its root split, which children move, and whether the traffic bound picks the cut.

Shared helpers: `approx_lib.py` (simple explicit routes and the list of universal lower bounds).

## Wolfram (`wolfram/`)

- `lb_duality.wls`: symbolic proof, for every tree shape with n at most 5, that the fractional bound equals twice the heaviest independent set, and that this fails on the triangle.
- `certify.wls`: an independent implementation of the feasibility test, used to re-check the path, star and fork examples.

## Results (`results/`)

- `search_n5.jsonl`, `search_n6.jsonl`: exhaustive results for n = 5 (total up to 40) and n = 6 (total up to 22).
- `n7_conjectures_*.jsonl`, `n8_conjectures_range6.jsonl`: best tree, path and star at n = 7 and 8.
- `split_rule_n5.json`, `split_rule_n6.json`: optimal root splits.
- `heap_proof_notes.md`: working notes for the heap-order proof.
