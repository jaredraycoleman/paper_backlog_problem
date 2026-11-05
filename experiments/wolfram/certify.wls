#!/usr/bin/env wolframscript
(* Independent exact certification of which tree shapes are optimal for given integer weights.
   This reimplements the feasibility test from scratch (no shared code with the Python solver):
   H is achievable on T iff the reachable state graph (vertex, rounds-since-last-cut counters) with deadlines p_i = Floor[H / w_i] contains a directed cycle. *)

pruferDecode[seq_, n_] := Module[{deg = ConstantArray[1, n], edges = {}, leaf},
  Scan[(deg[[#]]++) &, seq];
  Do[leaf = First[Flatten[Position[deg, 1]]]; AppendTo[edges, Sort[{leaf, x}]]; deg[[leaf]]--; deg[[x]]--, {x, seq}];
  AppendTo[edges, Flatten[Position[deg, 1]]];
  Sort[edges]];

labeledTrees[n_] := DeleteDuplicates[pruferDecode[#, n] & /@ Tuples[Range[n], n - 2]];

shape[n_, edges_] := Module[{d = ReverseSort[Counts[Flatten[edges]] // Values]},
  Which[Max[d] <= 2, "path", Max[d] == n - 1, "star", True, "other" <> ToString[d]]];

(* Feasibility of backlog H. Returns True iff an infinite walk with all weighted gaps <= H exists. *)
feasibleQ[n_, edges_, w_, H_] := Module[{G, dist, nbrs, p, start, seen, queue, arcs, succ, s, u, c, cn},
  p = Floor[H/w];
  If[Min[p] < 1, Return[False]];
  G = Graph[Range[n], UndirectedEdge @@@ edges];
  dist = GraphDistanceMatrix[G];
  nbrs = AdjacencyList[G, #] & /@ Range[n];
  start = {1, ConstantArray[0, n]};
  seen = <|start -> True|>; queue = {start}; arcs = Internal`Bag[];
  While[queue =!= {},
    s = First[queue]; queue = Rest[queue];
    Do[
      cn = s[[2]] + 1; cn[[u]] = 0;
      If[And @@ Thread[cn + dist[[u]] <= p],
        Internal`StuffBag[arcs, s -> {u, cn}];
        If[! KeyExistsQ[seen, {u, cn}], seen[{u, cn}] = True; AppendTo[queue, {u, cn}]]],
      {u, nbrs[[s[[1]]]]}]];
  ! AcyclicGraphQ[Graph[Keys[seen], Internal`BagPart[arcs, All]]]];

gapBacklog[sched_, w_] := Max[Table[
  With[{pos = Flatten[Position[sched, i]]}, w[[i]] Max[Append[Differences[pos], First[pos] + Length[sched] - Last[pos]]]],
  {i, Length[w]}]];

(* Largest achievable-looking value strictly below H: candidates are integers w_i * k. *)
candidateBelow[w_, H_] := Max[Select[Flatten[Table[wi k, {wi, w}, {k, 1, Floor[(H - 1)/wi]}]], # < H &]];

(* Certify: the witness schedule on the winning tree attains Hwin; that tree cannot do better; every tree of each other listed shape needs more than Hwin. *)
certify[label_, w_, winEdges_, winSched_, beatShapes_] := Module[{n = Length[w], Hwin, trees, ok = True, below, losers},
  Print["== ", label, "  w = ", w];
  Hwin = gapBacklog[winSched, w];
  Print["  witness schedule ", winSched, " on edges ", winEdges, " has backlog ", Hwin, " (walk: ",
    And @@ Table[MemberQ[winEdges, Sort[{winSched[[t]], winSched[[Mod[t, Length[winSched]] + 1]]}]], {t, Length[winSched]}], ")"];
  below = candidateBelow[w, Hwin];
  Print["  winning tree infeasible at next candidate ", below, ": ", ! feasibleQ[n, winEdges, w, below]];
  trees = labeledTrees[n];
  Do[
    losers = Select[trees, shape[n, #] == sh &];
    Print["  all ", Length[losers], " labeled ", sh, " trees infeasible at H = ", Hwin, ": ",
      AllTrue[losers, ! feasibleQ[n, #, w, Hwin] &]],
    {sh, beatShapes}];
];

(* Example 1, line: weights 1/6, 1/4, 1/4, 1/6 scaled by 12. Line A-B-C-D, back and forth. *)
certify["line example", {2, 3, 3, 2}, {{1, 2}, {2, 3}, {3, 4}}, {1, 2, 3, 4, 3, 2}, {"star"}];

(* Example 2, star: weights 1/6, 1/2, 1/6, 1/6 scaled by 6. Star centered at B, round robin. *)
certify["star example", {1, 3, 1, 1}, {{1, 2}, {2, 3}, {2, 4}}, {1, 2, 3, 2, 4, 2}, {"path"}];

(* Fork: weights (10, 7, 5, 3, 2)/27. Spider centered at B with legs B-A-C, B-D, B-E. Schedule found by the Python solver. *)
certify["fork example", {10, 7, 5, 3, 2}, {{1, 2}, {1, 3}, {2, 4}, {2, 5}},
  {5, 2, 1, 3, 1, 2, 4, 2, 1, 2, 1, 3, 1, 2, 4, 2, 1, 3, 1, 2}, {"path", "star"}];
