# Heap ordering: proof notes

Status: the heap-ordering conjecture is proved. The proof is short and uses a statement about every walk on a tree, not only optimal ones. Every step is below. Brute-force checks are in `scripts/heapproof_monotone.py` and `scripts/heapproof_relabel.py`.

## Setting

T is a tree on n vertices (n at least 2) with positive real weights w. A schedule is an infinite walk s_1, s_2, ... on T. For a vertex i with visit rounds t_i^1 < t_i^2 < ... and t_i^0 = 0, the max gap is T_i = sup_j (t_i^j - t_i^(j-1)), infinite if i is visited finitely often. The backlog is H = max_i w_i T_i and OPT(T, w) is the infimum over walks.

A labeled tree is heap-ordered if for some heaviest vertex r, every vertex v other than r has weight at most the weight of its neighbour on the path to r.

## Lemma 1 (shadow lemma)

Let s be any walk on a tree T and u a vertex with T_u finite. Then there is a component C of T minus u such that every vertex x outside C and different from u has T_x > T_u.

Proof. Gaps are positive integers, so the supremum T_u is attained: there is j at least 1 with b - a = T_u, where a = t_u^(j-1) and b = t_u^j. Every gap after the first is at least 2 because two consecutive vertices of a walk are distinct, so T_u is at least 2 and the set of rounds a+1, ..., b-1 is non-empty. In these rounds the walk avoids u and moves along edges, so it stays inside one component C of T minus u. Let x be a vertex outside C with x different from u. Then x is not visited in rounds a+1, ..., b-1, and not in round b (that is u). If a is at least 1, x is also not visited in round a. Let c be the last visit of x before round a+1, or c = 0 if there is none; then c is at most a. If x is never visited after round b then T_x is infinite. Otherwise its next visit d is at least b+1, and c, d are consecutive entries of the visit sequence of x (with t_x^0 = 0), so T_x is at least d - c, which is at least b + 1 - a = T_u + 1. QED.

Remark. If a is at least 1 then c is at most a - 1 and the bound is T_x at least T_u + 2. For a periodic walk with cyclic gaps (the convention of `gbt.solver.gaps`) the bound is always T_x at least T_u + 2. The lemma also holds verbatim in any connected graph (it says nothing when u is not a cut vertex).

## Lemma 2 (gaps are monotone away from a gap minimizer)

Let s be a walk on a tree T with all T_v finite, and let r be a vertex minimizing T_v. Root T at r. Then for every vertex v other than r with parent p: if p = r then T_v is at least T_r, and if p is not r then T_v > T_p. More strongly, every proper descendant x of a non-root vertex u has T_x > T_u.

Proof. The case p = r is the choice of r. Let u be a vertex other than r, and let C be the component given by Lemma 1 for u. If r were outside C we would get T_r > T_u, contradicting minimality of T_r. So C is the component of T minus u that contains r, which is the component containing the parent of u. Every proper descendant x of u lies in a different component of T minus u, so x is outside C and x is not u, and Lemma 1 gives T_x > T_u. QED.

Consequences (not needed for the theorem). (i) T has at most two minimizers, and two minimizers are adjacent: if r and r' are minimizers at distance at least 2, the vertex u next to r' on the path from r is a non-root vertex with descendant r', so T_r' > T_u, which is at least T_r. (ii) For cyclic gaps, a vertex at depth d at least 1 from r has T_v at least T_r + 2(d - 1). (iii) The leaf lemma: for a leaf l with neighbour p, T_l is at least T_p. Proof: apply Lemma 1 to u = p. If l is outside C then T_l > T_p. Otherwise C = {l}, the maximal gap of p is a single step p, l, p (or the initial wait), so T_p = 2, and T_l is at least 2. For n at least 3 the inequality is strict: in the second case T_p = 2, while T_l = 2 would force the walk to alternate between l and p forever.

## Lemma 3 (rearrangement)

Let T_(1) <= ... <= T_(n) be positive numbers attached to positions 1..n and let w_(1) >= ... >= w_(n) be weights. Among all assignments of the weights to the positions, the sorted assignment (weight w_(k) on position k) minimizes the maximum product.

Proof. Let k maximize w_(k) T_(k). In any assignment, the k heaviest weights (each at least w_(k)) occupy k distinct positions, so one of them sits on a position with index at least k, whose T is at least T_(k). That product is at least w_(k) T_(k). QED.

## Theorem (heap ordering)

Let T be a tree shape on n vertices and w a multiset of n positive weights. Then for every labeling of T by w and every walk s with finite backlog H, there is a heap-ordered labeling of the same tree for which the same walk has backlog at most H. Consequently:

1. For every tree shape, the minimum of OPT over the labelings of that shape is attained by a heap-ordered labeling.
2. For every weight vector, among the trees minimizing OPT there is a heap-ordered one (the conjecture).

Proof. Finite backlog means every T_v is finite. Let r minimize T_v and root T at r. Order the vertices as v_1, ..., v_n by increasing T_v, breaking ties by increasing depth (remaining ties arbitrarily). Then v_1 = r, since r has minimum T and is the only vertex of depth 0. Moreover every vertex v other than r comes after its parent p: if p = r this is v_1 = r, and otherwise T_v > T_p by Lemma 2. Assign the weights in non-increasing order to v_1, ..., v_n. By Lemma 3 the walk s has backlog at most H under the new labeling. The root v_1 carries a heaviest weight and every other vertex carries a weight at most that of its parent, so the new labeling is heap-ordered.

For the consequences we need that an optimal walk exists. Every finite backlog is a value w_i k with k a positive integer, and for any bound B only finitely many such values are at most B. So the set of achievable backlogs has a minimum, and OPT(T, w) is attained by some walk (no periodicity is needed). For (1), take the labeling minimizing OPT and an optimal walk for it, and apply the first part: the heap-ordered labeling has OPT at most the minimum. For (2), take a tree minimizing OPT over all labeled trees and apply (1) to its shape. QED.

The theorem justifies the heap-ordered branch and bound in `src/gbt/design.py`: restricting the design search to heap-ordered trees loses nothing.

## What is false (with counterexamples)

- "T is non-decreasing away from an arbitrary root" is false. Path with edges 1-0, 1-2, 0-3 and the periodic walk 0, 1, 2, 1, 2, 1, 0, 3 has T = (6, 4, 6, 8) for vertices 0..3. Rooted at 0, the child 1 has a smaller gap than its parent. The root must be a minimizer of T.
- "In an optimal walk the heaviest vertex has the smallest gap" is false, so the relabeling step is needed in general. Star with centre 0, weights (3, 10, 2, 5, 2): the solver's optimal walk has T = (2, 4, 20, 8, 20) and H = 40, and the minimizer of T is the centre, of weight 3. (Here moving weight 10 to the centre gives a heap-ordered star with backlog at most 40 under the same walk.)
- "Every tree minimizing OPT is heap-ordered" is false. Weights (8, 8, 8, 11, 7) on the path 1 - 0 - 3 - 4 - 2 (weights along the path: 8, 8, 11, 7, 8) attain the design optimum 64, and this labeling is not heap-ordered (7 sits between 11 and 8). A second example: weights (3, 2, 5, 2, 8, 8) on the spider(3,1,1) with edges 0-1, 1-3, 1-5, 2-4, 4-5, OPT = 48.

## Experimental checks

- `scripts/heapproof_monotone.py --nmax 7 --L 18 --random 100000`: for every unlabeled tree with 3 to 7 vertices and every closed walk of length at most 18 that covers the tree (4,078,914 walks; rotations are covered because every covering closed walk passes through vertex 0), the shadow lemma, Lemma 2 for every minimizer (with the cyclic bound T_child >= T_parent + 2 for non-root parents), and the leaf lemma all hold. The same holds for 100,000 random closed walks on random trees with up to 12 vertices. These checks use cyclic gaps, which equal the paper's T_i for the periodic walk (the initial wait is at most the wrap-around gap).
- `scripts/heapproof_relabel.py`: for 40 random weight vectors (entries 1..12) and all 125 labeled trees on 5 vertices, and 4 random weight vectors (entries 1..9) and all 1296 labeled trees on 6 vertices, the relabeling of the theorem applied to the solver's optimal walk always gives a heap-ordered labeling whose backlog under the same walk is at most the original OPT. The counterexamples above come from this script.

## Gaps and caveats

- None known in the proof. The only model-specific points are that gaps are integers (so suprema and the infimum are attained) and that the first wait counts from round 0, which weakens the strict bound from T_u + 2 to T_u + 1 in one case but keeps it strict.
- The theorem gives existence of a heap-ordered optimum. It does not say which heap-ordered tree is best, and it does not extend to non-tree graphs as stated (heap order needs a tree; Lemma 1 holds at cut vertices of any graph).
