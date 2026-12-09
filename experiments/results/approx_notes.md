# Constructive approximation for the tree design problem

Scripts: `scripts/approx_lib.py` (algorithms and lower bounds), `scripts/approx_eval.py` (parts A and B), `scripts/approx_large.py` (part C), `scripts/approx_probe.py` (support for part D). All values are exact integers or Fractions. Weights are sorted, w_1 at least w_2 at least ... at least w_n, W is their sum, and "best" is the exact optimum over all trees from `search_n5.jsonl` and `search_n6.jsonl`.

## A. Algorithms (tree plus explicit route, polynomial time, no exact solver)

- **path**: heaviest vertex in the middle, the rest alternating outward, swept end to end. Value 2 max_v w_v ecc(v). This ordering is optimal among all orderings: the value is a bottleneck assignment of weights to eccentricities, and if a heavier vertex sits at a larger eccentricity than a lighter one, swapping them does not increase the maximum. Checked against brute force over all n! orderings on every n = 5, 6 vector, and against the exact per-shape path optimum: no mismatch.
- **star_pow2**: star centred on w_1. For a target H, leaf i gets period a_i = the largest power of two at most floor(H / (2 w_i)), and H is accepted when 2 w_1 is at most H and the sum of 1 / a_i is at most 1. The smallest accepted H is found by binary search. The schedule gives leaf i every a_i-th leaf slot (residue classes allocated in order of increasing period), so its backlog is max(2 w_1, max_i 2 w_i a_i), which equals the smallest accepted H.
- **star_base**: the same, but periods are rounded down to b 2^j for the best base b (b ranges over the values floor(q_i / 2^j) in (q_min / 2, q_min], where q_i = floor(H / (2 w_i))). Powers of two are not always included (b = 1 only when q_min = 1), but star_base was never worse than star_pow2 on the n = 5, 6 data or on 3000 random uniform vectors with n in 8..20.
- **two_hub**: double star with hubs h1, h2 the two heaviest vertices. One cycle is h1 (l h1)^k1 h2 (l' h2)^k2, of length L = 2 (k1 + k2 + 1). Hub gaps are 2 k2 + 2 and 2 k1 + 2. Leaf i is visited once every p_i cycles, p_i the largest power of two at most floor(H / (w_i L)), so its gap is p_i L. A target H is accepted when the hub constraints hold and the sum of 1 / p_i is at most k1 + k2. No brute force over leaf assignments is needed: because the 1 / p_i are powers of two, filling the k1 slots of h1 and then the k2 slots of h2 in order of increasing period packs them exactly, so any total density at most k1 + k2 can be split. All (k1, k2) with k1 + k2 at most n - 2 are tried. The case k2 = 0 is a star centred on h1 with h2 as a leaf of period 1.

Every route produced on the n = 5, 6 data was checked independently: it is a closed walk on the stated tree and its backlog, recomputed from the gaps, equals the claimed value. Zero failures.

## B. Against the exact best tree

Ratio = algorithm backlog divided by the exact best tree value.

## n = 5 (9478 weight vectors)

Checks (route is a walk on the tree with the claimed backlog, path ordering against brute force over all orderings, lower bounds never exceed best): 0 failures.

| algorithm | fraction optimal | mean ratio | worst ratio | weights at worst (up to 4) | count at worst |
|---|---|---|---|---|---|
| path | 0.2225 | 1.4223 | 2 = 2.0000 | [4, 1, 1, 1, 1]; [5, 1, 1, 1, 1]; [7, 1, 1, 1, 1]; [6, 2, 1, 1, 1] | 1869 |
| star_pow2 | 0.4384 | 1.1475 | 8/5 = 1.6000 | [4, 4, 2, 2, 1]; [5, 4, 2, 2, 1]; [2, 2, 1, 1, 1]; [5, 4, 2, 2, 2] | 70 |
| star_base | 0.6263 | 1.0728 | 3/2 = 1.5000 | [5, 5, 2, 2, 1]; [5, 5, 2, 2, 2]; [8, 8, 3, 3, 1]; [8, 8, 3, 3, 2] | 11 |
| two_hub | 0.8130 | 1.0290 | 4/3 = 1.3333 | [4, 3, 3, 2, 1]; [5, 3, 1, 1, 1]; [3, 3, 3, 2, 1]; [4, 4, 4, 3, 2] | 163 |
| path+star_pow2 | 0.6363 | 1.0674 | 3/2 = 1.5000 | [5, 5, 2, 2, 1]; [5, 5, 2, 2, 2]; [8, 8, 3, 3, 1]; [8, 8, 3, 3, 2] | 11 |
| path+star_pow2+two_hub | 0.8932 | 1.0157 | 4/3 = 1.3333 | [5, 3, 1, 1, 1]; [4, 3, 1, 1, 1]; [6, 3, 1, 1, 1]; [8, 6, 2, 2, 1] | 70 |
| path+star_base | 0.7698 | 1.0398 | 3/2 = 1.5000 | [5, 5, 2, 2, 1]; [5, 5, 2, 2, 2]; [8, 8, 3, 3, 1]; [8, 8, 3, 3, 2] | 11 |
| path+star_base+two_hub | 0.8932 | 1.0157 | 4/3 = 1.3333 | [5, 3, 1, 1, 1]; [4, 3, 1, 1, 1]; [6, 3, 1, 1, 1]; [8, 6, 2, 2, 1] | 70 |
| exact path or exact star (reference) | 0.8617 | 1.0225 | 4/3 = 1.3333 | [4, 4, 3, 1, 1]; [3, 3, 2, 1, 1]; [6, 6, 4, 1, 1]; [6, 6, 3, 2, 1] | 121 |

Ratios of the star variants to the exact max-or-any-centred best star (per_shape star) and to the density relaxation D:

- star_pow2: equals exact best star on 0.5416 of vectors, worst ratio to exact best star 4/3 = 1.3333, worst ratio to D 8/5 = 1.6000
- star_base: equals exact best star on 0.8272 of vectors, worst ratio to exact best star 4/3 = 1.3333, worst ratio to D 3/2 = 1.5000

Universal lower bounds against the exact best tree:

| bound | violations | fraction tight | mean best/bound | max best/bound |
|---|---|---|---|---|
| sum | 0 | 0.0004 | 1.4008 | 72/37 = 1.9459 |
| max | 0 | 0.1972 | 1.7311 | 4 = 4.0000 |
| second | 0 | 0.1639 | 1.5903 | 18 = 18.0000 |
| cover | 0 | 0.0099 | 1.9584 | 9 = 9.0000 |
| bip | 0 | 0.1993 | 1.3015 | 36/19 = 1.8947 |
| rdens | 0 | 0.5704 | 1.0859 | 3/2 = 1.5000 |
| split | 0 | 0.5704 | 1.0859 | 3/2 = 1.5000 |
| best | 0 | 0.5766 | 1.0836 | 3/2 = 1.5000 |

## n = 6 (583 weight vectors)

Checks (route is a walk on the tree with the claimed backlog, path ordering against brute force over all orderings, lower bounds never exceed best): 0 failures.

| algorithm | fraction optimal | mean ratio | worst ratio | weights at worst (up to 4) | count at worst |
|---|---|---|---|---|---|
| path | 0.1492 | 1.7320 | 3 = 3.0000 | [6, 2, 1, 1, 1, 1]; [5, 1, 1, 1, 1, 1]; [6, 1, 1, 1, 1, 1]; [8, 4, 1, 1, 1, 1] | 65 |
| star_pow2 | 0.2350 | 1.2515 | 16/9 = 1.7778 | [4, 4, 2, 1, 1, 1]; [4, 4, 3, 1, 1, 1] | 2 |
| star_base | 0.5111 | 1.1134 | 3/2 = 1.5000 | [5, 5, 3, 1, 1, 1]; [5, 5, 2, 2, 1, 1]; [5, 5, 2, 1, 1, 1]; [5, 5, 4, 3, 3, 1] | 6 |
| two_hub | 0.6741 | 1.0656 | 4/3 = 1.3333 | [4, 3, 3, 2, 1, 1]; [4, 4, 2, 1, 1, 1]; [4, 3, 3, 1, 1, 1]; [3, 3, 3, 1, 1, 1] | 33 |
| path+star_pow2 | 0.3619 | 1.1758 | 8/5 = 1.6000 | [3, 1, 1, 1, 1, 1]; [6, 2, 2, 2, 2, 1]; [7, 2, 2, 2, 2, 1]; [4, 1, 1, 1, 1, 1] | 13 |
| path+star_pow2+two_hub | 0.7187 | 1.0546 | 4/3 = 1.3333 | [4, 3, 3, 2, 1, 1]; [4, 4, 2, 1, 1, 1]; [4, 3, 3, 1, 1, 1]; [3, 3, 3, 1, 1, 1] | 33 |
| path+star_base | 0.5986 | 1.0865 | 3/2 = 1.5000 | [5, 5, 3, 1, 1, 1]; [5, 5, 2, 2, 1, 1]; [5, 5, 2, 1, 1, 1] | 3 |
| path+star_base+two_hub | 0.7187 | 1.0546 | 4/3 = 1.3333 | [4, 3, 3, 2, 1, 1]; [4, 4, 2, 1, 1, 1]; [4, 3, 3, 1, 1, 1]; [3, 3, 3, 1, 1, 1] | 33 |
| exact path or exact star (reference) | 0.7719 | 1.0392 | 4/3 = 1.3333 | [4, 3, 3, 2, 1, 1]; [4, 4, 2, 1, 1, 1]; [3, 3, 1, 1, 1, 1]; [4, 4, 3, 1, 1, 1] | 13 |

Ratios of the star variants to the exact max-or-any-centred best star (per_shape star) and to the density relaxation D:

- star_pow2: equals exact best star on 0.3362 of vectors, worst ratio to exact best star 8/5 = 1.6000, worst ratio to D 8/5 = 1.6000
- star_base: equals exact best star on 0.7324 of vectors, worst ratio to exact best star 4/3 = 1.3333, worst ratio to D 3/2 = 1.5000

Universal lower bounds against the exact best tree:

| bound | violations | fraction tight | mean best/bound | max best/bound |
|---|---|---|---|---|
| sum | 0 | 0.0086 | 1.3819 | 40/21 = 1.9048 |
| max | 0 | 0.1115 | 2.0427 | 5 = 5.0000 |
| second | 0 | 0.1201 | 1.6874 | 6 = 6.0000 |
| cover | 0 | 0.0240 | 1.6627 | 8/3 = 2.6667 |
| bip | 0 | 0.1235 | 1.3307 | 20/11 = 1.8182 |
| rdens | 0 | 0.5437 | 1.1235 | 5/3 = 1.6667 |
| split | 0 | 0.5437 | 1.1235 | 5/3 = 1.6667 |
| best | 0 | 0.5575 | 1.1112 | 3/2 = 1.5000 |

Observations.

- path + star_pow2 has worst ratio 3/2 at n = 5 and 8/5 at n = 6. Adding two_hub brings the worst ratio to 4/3 at both sizes, the same as the exact reference min(best path, best star).
- star_base is never the reason for the worst case of the three-way combination: path + star_base + two_hub and path + star_pow2 + two_hub have identical statistics.
- The split bound never beats rdens on this data. rdens is tight on 57 percent (n = 5) and 54 percent (n = 6) of vectors, and the best tree is at most 3/2 times the combined bound.
- The claim "OPT at least 2 (W - w_1)" is false (297 violations at n = 5, 39 at n = 6, for example w = (9, 9, 6, 2, 2) has a double star schedule of backlog 36 while 2 (W - w_1) = 38). It is not used.

## C. Larger n, against universal lower bounds

Lower bounds valid for every tree on the weights (n at least 3), all checked on the n = 5, 6 ground truth with zero violations (table above):

- sum: W.
- max: 2 w_1.
- second: 4 w_2 (Lemma 2 below).
- cover: max_k 2 (k - 1) w_k (Lemma 3 below). This one is new relative to the task statement.
- bip: 2 min over bipartitions of the heavier side.
- rdens: the least H with sum_v 1 / (2 floor(H / (2 w_v))) at most 1 (gaps on a tree are even, and visit frequencies sum to 1).
- split: the least H for which the vertices split into two classes, each with sum of 1 / floor(H / (2 w_v)) at most 1 (each colour class of the tree is visited at exactly half speed). Exact subset-sum, used for n at most 15.
- best: the maximum of the above, rounded up to the next value of the form 2 j w_v.

Distributions: uniform on 1..100, near-equal on 90..110, geometric (round(1000 r^i), r uniform in [0.5, 0.9]), pareto (integer part of Pareto(1.2)), dominant (one weight equal to 0.5 to 2 times the sum of the others, others uniform on 1..100).

Ratio of algorithm backlog to the best universal lower bound, 200 random weight vectors per cell. Each cell is mean / max. The split bound is used only for n at most 15.

| distribution | n | path | star_pow2 | star_base | two_hub | path+star_pow2 | path+star_pow2+two_hub | path+star_base | path+star_base+two_hub | most frequent strongest bound |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 8 | 1.564 / 2.346 | 1.892 / 2.394 | 1.704 / 2.000 | 1.579 / 1.986 | 1.512 / 1.975 | 1.455 / 1.737 | 1.497 / 1.867 | 1.455 / 1.737 | rdens (157/200) |
| uniform | 10 | 1.674 / 2.500 | 2.026 / 2.453 | 1.827 / 2.111 | 1.734 / 2.062 | 1.634 / 2.153 | 1.565 / 1.953 | 1.601 / 1.953 | 1.565 / 1.953 | rdens (146/200) |
| uniform | 15 | 1.742 / 2.667 | 2.295 / 2.691 | 2.030 / 2.269 | 1.968 / 2.200 | 1.732 / 2.162 | 1.716 / 2.074 | 1.720 / 2.124 | 1.716 / 2.074 | rdens (125/200) |
| uniform | 20 | 1.831 / 2.719 | 2.368 / 2.667 | 2.166 / 2.491 | 2.112 / 2.352 | 1.821 / 2.392 | 1.810 / 2.178 | 1.815 / 2.320 | 1.810 / 2.178 | rdens (114/200) |
| near-equal | 8 | 1.024 / 1.111 | 1.285 / 1.384 | 1.150 / 1.222 | 1.124 / 1.211 | 1.024 / 1.111 | 1.024 / 1.111 | 1.024 / 1.111 | 1.024 / 1.111 | cover (200/200) |
| near-equal | 10 | 1.022 / 1.088 | 1.816 / 1.934 | 1.168 / 1.222 | 1.148 / 1.211 | 1.022 / 1.088 | 1.022 / 1.088 | 1.022 / 1.088 | 1.022 / 1.088 | cover (200/200) |
| near-equal | 15 | 1.015 / 1.067 | 1.324 / 1.384 | 1.188 / 1.222 | 1.173 / 1.222 | 1.015 / 1.067 | 1.015 / 1.067 | 1.015 / 1.067 | 1.015 / 1.067 | cover (200/200) |
| near-equal | 20 | 1.010 / 1.044 | 1.778 / 1.890 | 1.200 / 1.222 | 1.188 / 1.222 | 1.010 / 1.044 | 1.010 / 1.044 | 1.010 / 1.044 | 1.010 / 1.044 | cover (200/200) |
| geometric | 8 | 1.988 / 3.876 | 1.547 / 2.062 | 1.469 / 1.918 | 1.375 / 1.805 | 1.401 / 1.675 | 1.312 / 1.616 | 1.369 / 1.667 | 1.312 / 1.616 | rdens (196/200) |
| geometric | 10 | 2.574 / 4.960 | 1.564 / 2.160 | 1.483 / 2.002 | 1.367 / 1.900 | 1.487 / 2.006 | 1.332 / 1.749 | 1.424 / 1.958 | 1.332 / 1.749 | rdens (200/200) |
| geometric | 15 | 3.536 / 6.536 | 1.705 / 2.330 | 1.578 / 2.241 | 1.483 / 2.186 | 1.664 / 2.219 | 1.457 / 2.045 | 1.540 / 2.186 | 1.457 / 2.045 | rdens (200/200) |
| geometric | 20 | 5.007 / 9.217 | 1.720 / 2.424 | 1.592 / 2.273 | 1.489 / 2.197 | 1.716 / 2.346 | 1.489 / 2.197 | 1.591 / 2.273 | 1.489 / 2.197 | rdens (200/200) |
| pareto | 8 | 2.599 / 4.000 | 1.388 / 2.286 | 1.189 / 2.000 | 1.157 / 1.778 | 1.343 / 2.000 | 1.154 / 1.667 | 1.187 / 2.000 | 1.154 / 1.667 | rdens (109/200) |
| pareto | 10 | 3.131 / 5.000 | 1.459 / 2.667 | 1.272 / 2.000 | 1.216 / 2.000 | 1.400 / 2.083 | 1.215 / 1.800 | 1.266 / 2.000 | 1.215 / 1.800 | rdens (95/200) |
| pareto | 15 | 3.973 / 7.000 | 1.638 / 2.370 | 1.413 / 2.000 | 1.350 / 1.905 | 1.611 / 2.370 | 1.349 / 1.905 | 1.412 / 2.000 | 1.349 / 1.905 | rdens (132/200) |
| pareto | 20 | 5.360 / 10.000 | 1.720 / 3.200 | 1.484 / 2.160 | 1.428 / 2.160 | 1.701 / 2.727 | 1.428 / 2.160 | 1.484 / 2.160 | 1.428 / 2.160 | rdens (142/200) |
| dominant | 8 | 3.575 / 4.000 | 1.181 / 1.600 | 1.100 / 1.346 | 1.093 / 1.346 | 1.181 / 1.600 | 1.093 / 1.346 | 1.100 / 1.346 | 1.093 / 1.346 | max (116/200) |
| dominant | 10 | 4.553 / 5.000 | 1.180 / 1.600 | 1.098 / 1.390 | 1.095 / 1.315 | 1.180 / 1.600 | 1.095 / 1.315 | 1.098 / 1.390 | 1.095 / 1.315 | max (122/200) |
| dominant | 15 | 6.422 / 7.000 | 1.194 / 1.649 | 1.114 / 1.337 | 1.112 / 1.337 | 1.194 / 1.649 | 1.112 / 1.337 | 1.114 / 1.337 | 1.112 / 1.337 | max (131/200) |
| dominant | 20 | 9.041 / 10.000 | 1.196 / 1.574 | 1.124 / 1.354 | 1.123 / 1.354 | 1.196 / 1.574 | 1.123 / 1.354 | 1.124 / 1.354 | 1.123 / 1.354 | max (120/200) |

Worst ratio to the lower bound per algorithm over all cells:

- path: 10 = 10.0000 (pareto, n = 20, w = [86, 29, 5, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
- star_pow2: 16/5 = 3.2000 (pareto, n = 20, w = [5, 4, 4, 4, 4, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
- star_base: 680/273 = 2.4908 (uniform, n = 20, w = [98, 91, 85, 78, 77, 70, 67, 57, 57, 56, 52, 49, 34, 31, 31, 29, 27, 19, 17, 5])
- two_hub: 388/165 = 2.3515 (uniform, n = 20, w = [99, 98, 97, 84, 81, 79, 67, 62, 54, 38, 35, 29, 27, 23, 17, 15, 14, 12, 9, 8])
- path+star_pow2: 30/11 = 2.7273 (pareto, n = 20, w = [6, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1])
- path+star_pow2+two_hub: 4968/2261 = 2.1973 (geometric, n = 20, w = [1000, 895, 802, 718, 643, 576, 516, 462, 414, 370, 332, 297, 266, 238, 213, 191, 171, 153, 137, 123])
- path+star_base: 225/97 = 2.3196 (uniform, n = 20, w = [97, 75, 68, 60, 52, 48, 46, 46, 35, 30, 29, 27, 26, 25, 22, 19, 18, 11, 4, 2])
- path+star_base+two_hub: 4968/2261 = 2.1973 (geometric, n = 20, w = [1000, 895, 802, 718, 643, 576, 516, 462, 414, 370, 332, 297, 266, 238, 213, 191, 171, 153, 137, 123])

Reading: the ratios here are against a lower bound that is itself up to 3/2 below the best tree at n = 5, 6 (and probably further at larger n), so they overstate the true ratios. The three-way combination stays below 2.2 times the lower bound in every trial. The path alone is unbounded (ratio about n / 2 on dominant weights). star_pow2 alone reaches 3.2 times the lower bound.

## D. What is proved

Setting: a schedule is an infinite walk on a tree in which every vertex is visited infinitely often. g_v is the largest gap between consecutive visits to v, and the backlog is H = max_v w_v g_v. A tree is bipartite, so every gap is even and at least 2.

**Lemma 1 (density, any graph).** H is at least W and at least 2 w_1. Proof: v is visited at least once in every g_v consecutive steps, so its visit frequency is at least 1 / g_v, which is at least w_v / H. Frequencies sum to 1, so W / H is at most 1. Gaps are at least 2 because there are no loops.

**Lemma 2.** For n at least 3, H is at least 4 w_2. Proof: if g_v = 2 the walk visits v at every other step. Two such vertices u, v would force the walk u v u v ..., which never visits a third vertex. So at most one vertex has largest gap 2, every other vertex has an even gap of at least 4, and one of the two heaviest vertices is among them.

**Lemma 3 (cover lemma).** Let S be a set of k vertices of a tree and suppose every vertex of S has largest gap at most g. Then g is at least 2 (k - 1). More precisely g is at least twice the number of edges of the smallest subtree containing S.

Proof. Pick a time t0 after every vertex of S has been visited at least once. Let t1 be the first time at or after t0 by which every vertex of S has been visited during [t0, t1], and let y be the vertex visited at time t1. For k at least 2, y is in S and is not visited during [t0, t1 - 1] (otherwise the cover would have been complete earlier). Let s be the last visit to y before t0. The walk from time s to time t1 is a closed walk at y, with no visit to y in between, so its length t1 - s is a single gap of y and is at most g. This closed walk contains the window [t0, t1], so it visits all of S. The edges used by a closed walk on a tree form a connected subgraph, here containing S, so at least k - 1 distinct edges (at least the edges of the subtree spanned by S), and a closed walk on a tree crosses each edge it uses an even number of times, so at least twice. Hence g is at least t1 - s, which is at least 2 (k - 1). QED.

**Corollary 4 (cover bound).** For every tree and every k, OPT is at least 2 (k - 1) w_k. Proof: the k heaviest vertices all have g_v at most H / w_v, which is at most H / w_k. Apply Lemma 3.

This is the tree version of the fact that a single patroller cannot beat the travelling salesman tour. For equal weights it gives OPT = 2 (n - 1) on every tree (the Euler tour attains it), so with equal weights all trees are equally good.

**Theorem 5 (star_pow2 value).** star_pow2 is at most max(2 w_1, 4 (W - w_1)).

Proof. Let H0 = max(2 w_1, 4 (W - w_1)), an integer. For each leaf i, x_i = H0 / (2 w_i) is at least 2 (W - w_1) / w_i, which is at least 2 because w_i is at most W - w_1. The period a_i is the largest power of two at most x_i, so a_i is at least 1 and a_i > x_i / 2. Then the sum of 1 / a_i over leaves is less than the sum of 4 w_i / H0, which is 4 (W - w_1) / H0, at most 1. Also 2 w_1 is at most H0. So H0 is accepted, and by fact (3) the explicit schedule exists. The algorithm returns the smallest accepted integer. QED.

**Theorem 6 (factor 4, proved).** For every weight vector, star_pow2 is at most 4 (1 - w_1 / W) times the best tree, in particular less than 4 times. More precisely, with x = w_1 / W:

- if x is at least 2/3, star_pow2 = 2 w_1 and is optimal;
- if x is between 1/2 and 2/3, the ratio is at most 2 (1 - x) / x, which is at most 2;
- if x is at most 1/2, the ratio is at most 4 (1 - x).

Proof. Theorem 5 and Lemma 1: divide max(2 w_1, 4 (W - w_1)) by max(W, 2 w_1). QED.

The same bound holds for "best of path and star_pow2" and for every combination containing star_pow2. Since Lemma 1 holds on every graph, star_pow2 is within the same factor of the optimum on the complete graph, not only of the best tree.

**Theorem 7 (rounding loses at most 2 against the density star).** Let D be the least H with 2 w_1 at most H and sum over leaves of 1 / floor(H / (2 w_i)) at most 1. Then D is at most the optimum of the star centred on w_1, and star_pow2 is at most 2 D.

Proof. Density at most 1 is necessary for the leaf pinwheel, which gives the first claim. At H = 2 D, floor(2 D / (2 w_i)) is at least 2 b_i with b_i = floor(D / (2 w_i)), and the largest power of two at most 2 b_i is greater than b_i. So the rounded density is less than the sum of 1 / b_i, at most 1. QED.

Also D is at most 2 OPT(T) for every tree T (and every graph): at target 2 H the leaf period floor(H / w_i) is at least g_i, and the sum of 1 / g_i is at most 1. Combined with Theorem 7 this gives factor 4 again, not better.

**Proposition 8 (factor 2 is the limit for path + star_pow2).** Take m = 2^j + 2 vertices of weight K = 4 m and 2 m vertices of weight 1. Then star_pow2 = 4 K (m - 2) (the m - 1 heavy leaves need a power-of-two period of at least m - 1, which is 2^(j+1) = 2 (m - 2)), the path costs more than that, and the star centred on a heavy vertex with heavy leaves at period m and light leaves sharing the one remaining residue class has backlog 2 K m. So min(path, star_pow2) / best tree is at least 2 (m - 2) / m, which tends to 2. Computed values for j = 1..6 (star_base finds the good star, so its value is an upper bound on the best tree, and the cover bound 2 (m - 1) K shows that star is within a factor m / (m - 1) of the best tree):

- j = 1, m = 4, n = 12: path = 224, star_pow2 = 128, star_base = 128, cover bound = 96, min(path, star_pow2) / star_base = 1 = 1.0000
- j = 2, m = 6, n = 18: path = 528, star_pow2 = 384, star_base = 288, cover bound = 240, min(path, star_pow2) / star_base = 4/3 = 1.3333
- j = 3, m = 10, n = 30: path = 1520, star_pow2 = 1280, star_base = 800, cover bound = 720, min(path, star_pow2) / star_base = 8/5 = 1.6000
- j = 4, m = 18, n = 54: path = 5040, star_pow2 = 4608, star_base = 2592, cover bound = 2448, min(path, star_pow2) / star_base = 16/9 = 1.7778
- j = 5, m = 34, n = 102: path = 18224, star_pow2 = 17408, star_base = 9248, cover bound = 8976, min(path, star_pow2) / star_base = 32/17 = 1.8824
- j = 6, m = 66, n = 198: path = 69168, star_pow2 = 67584, star_base = 34848, cover bound = 34320, min(path, star_pow2) / star_base = 64/33 = 1.9394

So the true worst-case ratio of path + star_pow2 lies in [2, 4): 4 is proved, 2 is forced by this family.

## What is only empirical

- Worst observed ratio to the exact best tree (n = 5, 6): path + star_pow2 8/5, path + star_base 3/2, any combination with two_hub 4/3. No proof of any constant below 4.
- min(exact best path, exact best star) is at most 4/3 of the best tree on all data. D / best is also at most 4/3 on all data. If D were at most 4/3 of the best tree in general, Theorem 7 would give star_pow2 at most 8/3 of the best tree. Not proved.
- two_hub: no guarantee proved beyond the one it inherits when k2 = 0 (it then contains a star centred on w_1 with power-of-two periods in cycles, but with h2 forced to period 1, so it does not dominate star_pow2 formally). Empirically it is the strongest single algorithm (worst 4/3, optimal on 81 percent of n = 5 and 67 percent of n = 6 vectors).
- star_base: empirically never worse than star_pow2 on the n = 5, 6 data and removes the factor-2 family of Proposition 8. The pinwheel literature (Chan and Chin, single-number reduction) gives a density threshold of about 0.65 for this kind of rounding. I did not verify that statement or derive a guarantee from it.
- The factor 4 is the product of two losses of 2: the star wastes one colour class (density bound W against 2 (W - w_1)), and rounding to powers of two. Against the lower bounds proved here (W, 2 w_1, 4 w_2, cover) no constant below 3 can be shown for star_pow2: for example w = (121, 121, 121, 61, 61, 61, 31, 31, 31) has max(W, 2 w_1, 4 w_2, cover) = 639 and star_pow2 = 1936, ratio 3.03 (the rdens bound is 726 there, ratio 2.67, and the path costs 1210). A proof of a smaller constant needs a stronger lower bound on deep trees.

Extra ratios on the ground truth (LB is the combined universal lower bound):

n = 5

- max D / best = 4/3 = 1.3333 at w = [4, 4, 3, 1, 1]
- max exact star / best = 4/3 = 1.3333 at w = [4, 4, 3, 1, 1]
- max star_pow2 / D = 8/5 = 1.6000 at w = [4, 4, 2, 2, 1]
- max star_pow2 / max(2 w1, 4 (W - w1)) = 1 = 1.0000 at w = [8, 1, 1, 1, 1]
- max star_pow2 / LB = 2 = 2.0000 at w = [4, 4, 2, 2, 1]
- max min(path, star_pow2) / LB = 8/5 = 1.6000 at w = [8, 4, 2, 2, 1]
- max min(path, star_pow2, two_hub) / LB = 3/2 = 1.5000 at w = [4, 4, 2, 2, 1]
- max best / LB = 3/2 = 1.5000 at w = [3, 3, 3, 2, 1]

n = 6

- max D / best = 4/3 = 1.3333 at w = [4, 3, 3, 2, 1, 1]
- max exact star / best = 4/3 = 1.3333 at w = [4, 3, 3, 2, 1, 1]
- max star_pow2 / D = 8/5 = 1.6000 at w = [1, 1, 1, 1, 1, 1]
- max star_pow2 / max(2 w1, 4 (W - w1)) = 1 = 1.0000 at w = [10, 1, 1, 1, 1, 1]
- max star_pow2 / LB = 2 = 2.0000 at w = [4, 4, 2, 2, 1, 1]
- max min(path, star_pow2) / LB = 2 = 2.0000 at w = [4, 4, 4, 1, 1, 1]
- max min(path, star_pow2, two_hub) / LB = 2 = 2.0000 at w = [3, 3, 3, 1, 1, 1]
- max best / LB = 3/2 = 1.5000 at w = [4, 3, 2, 2, 2, 1]

Probe at n = 7: 120 random weight vectors with entries in 1..6, against the best heap-ordered tree (ratios are lower estimates).
- path: optimal 0.433, mean 1.1645, worst 2 = 2.0000 at w = [6, 6, 2, 2, 1, 1, 1]
- star_pow2: optimal 0.058, mean 1.4017, worst 16/9 = 1.7778 at w = [4, 4, 4, 4, 2, 2, 1]
- star_base: optimal 0.075, mean 1.2599, worst 3/2 = 1.5000 at w = [5, 5, 4, 4, 3, 3, 1]
- two_hub: optimal 0.242, mean 1.1661, worst 3/2 = 1.5000 at w = [5, 5, 5, 4, 3, 3, 2]
- path+star_pow2: optimal 0.458, mean 1.1315, worst 8/5 = 1.6000 at w = [6, 2, 2, 2, 2, 1, 1]
- path+star_pow2+two_hub: optimal 0.575, mean 1.0772, worst 4/3 = 1.3333 at w = [3, 3, 3, 1, 1, 1, 1]
- path+star_base: optimal 0.467, mean 1.1200, worst 4/3 = 1.3333 at w = [3, 3, 3, 1, 1, 1, 1]
- path+star_base+two_hub: optimal 0.575, mean 1.0772, worst 4/3 = 1.3333 at w = [3, 3, 3, 1, 1, 1, 1]

The n = 7 reference is the best heap-ordered tree from `gbt.design.best_heap_tree`, an upper bound on the best tree, so these ratios are lower estimates of the true ratios (equal to them if some optimal tree is heap-ordered, which is itself only an observation).
