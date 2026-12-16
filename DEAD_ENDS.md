# Things we tried that did not work

One entry per idea: what we tested, what happened, and the lesson. Numbers are from exact computations on small instances (n = 5 to 8, integer rates). The scripts behind the removed experiments are in git history at commit `e34099b`, under `experiments/scripts/`. For what did work, see `main.tex`.

## Structure of the optimal tree

- **"The best tree is always a path or a star."** False. For rates (3, 3, 2, 1, 1) the fork is strictly better by a factor of 4/3. No path or star is optimal in 14% of instances at n = 5, rising to about 39% at n = 8.
- **"Remove the lightest leaf of an optimal tree and it stays optimal."** True for some optimal tree in 98 to 99% of instances, false in the rest, even with distinct rates. Counterexample: (9, 7, 4, 3, 1). A nearly full star overflows when the 1 is added and the optimum switches to a fork. (`remove_lightest.py`)
- **"An optimal tree is two optimal subtrees joined by an edge."** True 91 to 96% of the time when a non-star is optimal, but no rule finds the split. The best fixed rule (alternating ranks) works 46% of the time, so one must search over splits, which is no cheaper than branch and bound. (`merge.py`)
- **"Each branch of an optimal tree is optimal for its own rates."** Only 70 to 77% of the time. A branch inside a larger tree must be entered through its root, which changes its problem. A branch cannot be scored by one number: the score depends on how often the parent enters it. (`subtree_opt.py`)
- **"The optimal tree is an optimal smaller tree with its root split to make room for a new heaviest vertex."** True in about 98% of instances, with the new vertex taking the old root's heaviest children. False in 6 of 327 instances at n = 6, for example (5, 3, 3, 3, 2, 1). Where to cut has no fixed rule. The traffic bound keeps the right cut among its best-scoring ones 98 to 99.7% of the time but ties about three times in four. Scripts kept: `add_heaviest.py`, `split_rule.py`, `split_cut.py`.
- **"The optimal tree is always a caterpillar."** True in more than 99% of instances at n = 7 and 8, false in 31 of 5,036. Every exception has a hub with three branches of depth two, as in (8, 5, 5, 5, 2, 2, 2). We found no condition on the rates that guarantees a caterpillar beyond the two proven regimes (one dominant rate, two large rates).
- **Degree patterns.** Beyond heap order we found no usable rule for how many children a vertex has. (`branching.py`)

Common cause of the 1 to 2% failures: packing. A tight arrangement overflows when one vertex is added, and the optimum jumps to a different shape. We do not expect any exact local rule to survive this.

## When stars win

- **"A star is optimal when its leaves have similar rates."** False. The leaf rates vary widely when stars win. What matters is the centre's share of the total rate: stars win almost always above 0.4 and always above 0.5. The provable form is the forced star lemma. (`star_pinwheel.py`)
- **Star with the heaviest vertex as a leaf.** Never better than the star centred on the heaviest vertex.

## Lower bounds

- **Balance plus centrality ("cheap bound").** Equals the optimum in only 33 to 39% of instances. Superseded by the traffic bound (79 to 89%). (`bounds.py`)
- **Two independent half-speed pinwheels, one per colour class.** Exact on stars only. On other trees adjacency couples the two classes and costs up to a factor of 5/3. (`coupling.py`)
- **"Power-of-two rates make the bounds exact."** False: exact in 41 of 70 instances at n = 5 and 17 of 56 at n = 6. The bounds are loose even on uniform rates. (`harmonic.py`)
- **All current lower bounds.** On flat-topped rate vectors such as (20, 20, 10, 10, 8, 6, 5) they fall 40 to 50% short of the optimum. They say 4 times the second-largest rate where the truth is 6 times. The missing ingredient is an exact feasibility test for double stars.

## Algorithms

- **Exact polynomial algorithm.** Ruled out unless pinwheel scheduling is easy: some rate vectors force a star, and routing a star is pinwheel scheduling.
- **Greedy tree building (commit to one parent per vertex).** Optimal 77 to 94% of the time, worst case 4/3. Not better than what the sweep design gives. (`heap_greedy.py`)
- **Best of path sweep, power-of-two star and a two-hub route.** Optimal 72 to 89%, worst case 4/3. Superseded by the sweep design on caterpillars. (`approx_eval.py`)
- **Proving a factor below 4 for the sweep design against the current lower bounds.** The ratio of the sweep design to the best lower bound grows with n (2.0 at n = 8, 2.48 at n = 40), mostly because the bounds are loose. Do not attempt this before the bounds improve. Note that a factor of 2 against the complete graph already follows from the star construction (the "stars are never terrible" theorem in `main.tex`).
