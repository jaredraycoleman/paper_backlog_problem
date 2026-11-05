#!/usr/bin/env wolframscript
(* Symbolic check: on trees, the circulation lower bound LB(G, g) of Theorem 2.2 equals 2 * (max-weight independent set).

   LB(G,g) <= c  iff  there is a circulation z >= 0 on the arcs with total mass c and inflow_i(z) >= g_i for every i (substitute z = c x).
   We eliminate the arc variables by quantifier elimination and compare with  c >= 2 g(S) for every independent set S.
   A non-tree (the triangle, an odd cycle) is included to show where the identity breaks. *)

independentSets[n_, edges_] := Select[Subsets[Range[n], {1, n}], Function[S, NoneTrue[edges, SubsetQ[S, #] &]]];

lbCondition[n_, edges_, g_, c_] := Module[{arcs, z, zs, cons},
  arcs = Join[edges, Reverse /@ edges];
  zs = Table[z[a], {a, arcs}];
  cons = And @@ Join[
    Thread[zs >= 0],
    {Total[zs] == c},
    Table[Total[z /@ Select[arcs, #[[2]] == i &]] == Total[z /@ Select[arcs, #[[1]] == i &]], {i, n}],
    Table[Total[z /@ Select[arcs, #[[2]] == i &]] >= g[[i]], {i, n}]];
  Resolve[Exists[Evaluate[zs], cons], Reals]];

isCondition[n_, edges_, g_, c_] := And @@ Table[c >= 2 Total[g[[S]]], {S, independentSets[n, edges]}];

check[name_, n_, edges_] := Module[{g = Array[Subscript[gg, #] &, n], c, lb, is, eq, t},
  {t, eq} = AbsoluteTiming[
    lb = lbCondition[n, edges, g, c];
    is = isCondition[n, edges, g, c];
    Resolve[ForAll[Evaluate[Append[g, c]], Implies[And @@ Thread[g > 0], Equivalent[lb, is]]], Reals]];
  Print[StringPadRight[name, 30], " LB == 2 maxIS for all g > 0 : ", eq, "   (", ToString[NumberForm[t, {4, 2}]], "s)"];
  If[eq =!= True,
    Print["    counterexample: ", FindInstance[And @@ Thread[g > 0] && Total[g] == 1 && ! Equivalent[lb, is], Append[g, c], Reals]]];
  eq];

cases = {
  {"n=3 path", 3, {{1, 2}, {2, 3}}},
  {"n=4 path", 4, {{1, 2}, {2, 3}, {3, 4}}},
  {"n=4 star", 4, {{1, 2}, {1, 3}, {1, 4}}},
  {"n=5 path", 5, {{1, 2}, {2, 3}, {3, 4}, {4, 5}}},
  {"n=5 star", 5, {{1, 2}, {1, 3}, {1, 4}, {1, 5}}},
  {"n=5 spider(2,1,1)", 5, {{1, 2}, {1, 3}, {1, 4}, {4, 5}}},
  {"triangle (not a tree)", 3, {{1, 2}, {2, 3}, {1, 3}}}
};

Print["Circulation LB versus independent-set bound"];
Scan[check @@ # &, cases];

(* Consequence: every tree is bipartite, one side carries at least half the weight, so OPT(T, g) >= LB(T, g) >= sum(g) on every tree, with equality in LB only when the two sides balance. *)
