# Task 9 — Hybrid evolutionary algorithm

- 160296: Paweł Laszczyk
- 160314: Ashley Jurga

**Solver revision:** `db8d319` (Task 9 HEA implementation). The commit `99fbdcc` adds this report, the
report generator `tools/make_report_task9.py`, the figures in `report/figures_task9/` and the run
export `results_task9.json`; the solver itself is unchanged from `db8d319`.<br>
**Source code link**: [GitHub](https://github.com/AER00/evolutionary_computation_pp)<br>
**Instances:** `TSPA.csv`, `TSPB.csv` — 200 nodes each<br>
**Methods:** a steady-state hybrid evolutionary algorithm (HEA) with an elite population of 20, uniform
parent selection and three recombination operators: Operator 1 (common subpaths + random fill),
Operator 2 (remove uncommon nodes + LNS repair, tested with and without local search after
recombination) and our custom Operator 3 (common subpaths + greedy stitching). Local search after
recombination is the Task 5 `SteepestLM` search.<br>
**Previous methods:** `MSLS` and `ILS` from Task 6, the six LNS variants from Task 7, the
full-neighbourhood and LM steepest searches from Tasks 3 and 5, the seven construction heuristics from
Tasks 1–2, and `RandomSolution` as the scale baseline.

---

## 1. The problem

The problem is the same as in Tasks 1–8. Each instance has `N` points with coordinates and a **cost**.
We select exactly

```
M = ceil(N / 2) = 100
```

points and put them in a closed tour. The objective is

```
objective = tour length + cost of the selected nodes
```

and lower is better. Distances are Euclidean and rounded to the nearest integer, so all objective
values are integers. A solution is stored as the list of selected nodes in visit order; the last node
connects back to the first one.

Task 9 introduces a **population-based** outer loop. MSLS, ILS and LNS all keep a single current
solution. The HEA uses a small **elite population with a target size of 20**, initialized with local
optima, recombines two parents chosen at random and replaces the worst individual if the offspring is
better and has a distinct objective. The `+LS` variants improve every offspring to a local optimum;
the no-LS variant can admit offspring that are not local optima. The goal is to see whether mixing
good solutions from different runs gives better and more stable results
than the single-trajectory methods from Tasks 6 and 7.

## 2. Methods

### 2.1 The HEA template

The algorithm is steady-state: one offspring is produced per iteration, and the population size never
changes after initialization. The initial population is built once with local search, and then the
main loop runs until the time budget elapses:

```
HEA(p, budget, popSize = 20, useLS, recombine):
    start ← now()
    rng   ← seeded generator

    pop ← initPopulation(p, popSize)     # up to popSize distinct local optima
    iters ← 0

    while now() − start < budget and |pop| ≥ 2:
        i1, i2 ← two distinct parents chosen uniformly from pop
        child  ← recombine(p, pop[i1], pop[i2], rng)
        if useLS:
            child ← SteepestLM(child)    # Task 5 local search
        iters ← iters + 1

        if objective(child) is already in pop:
            continue                     # no copies of the same solution

        worst ← the individual in pop with the largest objective
        if objective(child) < objective(worst):
            replace worst with child

    return best individual in pop, iters
```

The number of iterations is reported as the steady-state recombination count of the run. Unlike LNS,
an iteration here is not always accepted: a child that already exists in the population is rejected,
and a child worse than the worst member is simply dropped. The population therefore moves only when
the new child improves the worst solution.

### 2.2 Initial population

The population is built from random solutions improved to local optima with the Task 5 `SteepestLM`
search:

```
initPopulation(p, 20):
    pop ← empty
    attempt ← 0
    while |pop| < 20 and attempt < 20 · 50:
        x ← SteepestLM(RandomSolution(seedBase + attempt · 7,919))
        if objective(x) is not already in pop:
            add x to pop
        attempt ← attempt + 1
    return pop
```

The implementation caps initialization at 1,000 attempts for a target population of 20. If fewer
distinct objective values are found, it prints a warning and continues with the smaller population;
with fewer than two individuals it skips recombination. Population sizes and initialization warnings
are not recorded in `results_task9.json`, so the saved results alone cannot confirm that every run
reached 20 individuals. The parameter tables below give the configured target size.

The first candidate of run `r` uses the seed `r · 1,000,003`, the same seed as the first start of MSLS
and the initial solution of ILS and LNS for the same run index. So all methods in the experiment start
from the same first local optimum for the same run number, and the rest is independent.

Two individuals are considered copies if they have the **same objective value**. This is what the task
allows ("you can compare the entire solution or the value of the objective function") and it is cheap
to check with a hash set. The trade-off is that two different tours with the same objective value are
also treated as copies. This is permitted by the task; the frequency of such collisions was not measured.
The same rule is used in the main loop: a child with an objective already present in the population is
rejected before it is compared with the worst individual.

### 2.3 Parent selection and replacement

Both parents are drawn with **uniform probability** from the population, without replacement, so a
parent is never paired with itself. Every individual in the current population has the same chance
to be chosen, regardless of its objective.

The replacement is the standard steady-state "replace the worst" rule. The child is compared with the
current worst member of the population; it enters the population only if it is strictly better. If it
is better, it always replaces the worst, even if it is still worse than most of the population. This
keeps the pressure towards better solutions while never increasing the population size.

No additional diversity mechanism (for example an age penalty or a restart) was added in this
implementation. Operators 1 and 3 give competitive final objectives in the experiments below, while
both Operator 2 variants are worse than ILS on average on both instances. Population diversity and
progress over time were not logged, so these final results cannot establish whether premature
convergence occurred or how effective the duplicate rejection was at maintaining diversity.

### 2.4 Operator 1: common subpaths and random fill

The implementation is `RecombineCommonSubpaths` in `task9/task9.go`.

```
RecombineCommonSubpaths(p1, p2):
    commonNodes ← nodes present in both p1 and p2
    commonEdges ← undirected edges present in both p1 and p2
    subpaths    ← maximal chains built from commonEdges
                  (an isolated common node becomes a 1-node subpath)

    need ← 100 − (number of common nodes)   # M = 100 = 50% of N = 200
    choose `need` random nodes not in commonNodes
    append each chosen node as a new 1-node subpath

    shuffle the subpath order
    for every multi-node subpath, randomly reverse it
    concatenate all subpaths into one tour
    return the tour
```

The problem selects `M = 100` nodes, which is 50% of `N = 200`; in the task description "adding random
nodes to obtain 50% of selected nodes" therefore means topping the child up to `M = 100` after all
common nodes have been kept. The pseudocode writes this as `100 − (number of common nodes)`.

The common edges can form several separate chains, because two tours usually agree on the order in
some regions and differ elsewhere. Each chain is kept intact in both possible traversal directions,
so the order inside a common subpath is preserved. The nodes that are not common between the parents
are replaced by random unselected nodes, added as single-node subpaths. The final step is random: the
subpaths are shuffled and each one may be reversed, so the same pair of parents does not always produce
the same child.

This operator copies the parts where the two parents agree and randomises everything else. It does
not preserve the order of the whole parent, only the order inside the common subpaths.

### 2.5 Operator 2: keep common nodes and repair with LNS

The implementation is `RecombineLNSRepair` in `task9/task9.go`. It is the second required operator,
plus the variant without local search after recombination.

```
RecombineLNSRepair(p1, p2):
    kept ← nodes of p1 that are also present in p2
              (this preserves p1's order and traversal direction)
    if kept is empty:
        kept ← one random node from p1
    return ExtendAtBestRegretWeightedPosition(p, kept, cyclic = true, w = 0.5)
```

The parents are drawn as an ordered uniformly random pair `(i1, i2)` of distinct individuals, so
either parent is equally likely to be the base `p1`. Operator 2 starts from that base and deletes
every node that does not appear in the other parent. The remaining nodes keep their positions in the
cyclic order of `p1`, so not only common subpaths but also the order and direction of the whole parent
are preserved. The partial tour is then
repaired with the same regret-weighted greedy heuristic (`RegretWeightedGreedyCycle`, weight 0.5) used
as the LNS repair in Task 7. The repair inserts the missing nodes one at a time until the tour has
100 nodes again.

We test two versions of this operator:

* `HEA-Op2+LS`: local search is applied to every offspring after recombination.
* `HEA-Op2 (no LS)`: **no** local search in the main loop; local search is still used only to build
  the initial population, exactly as the task says.

Operator 2 performs greedy repair for every offspring, inserting up to 99 nodes after the nonempty
partial tour is formed. This is a potential source of its higher observed cost per iteration.

### 2.6 Operator 3: our custom operator (common subpaths + greedy stitching)

The task optionally allows a custom recombination operator. We chose a modification of Operator 1, called
`RecombineGreedySubpaths`.

The first part is identical to Operator 1: find all common edges and common nodes, split them into
maximal subpaths, and add random unselected nodes as 1-node subpaths until the tour has 100 nodes.
The difference is the way the subpaths are connected. Instead of shuffling them and concatenating in
random order, we build the child **greedily**:

```
RecombineGreedySubpaths(p1, p2):
    subpaths ← common subpaths + random 1-node subpaths (as in Operator 1)
    start with a random subpath in a random orientation
    while some subpath is still unplaced:
        tail ← last node of the current child
        among all unplaced subpaths and both orientations:
            pick the one whose first node is closest to tail
        append it (in the chosen orientation)
    return the child
```

The start is still random (random subpath, random end), but all later connections use the distance
matrix. The intention is to keep the useful common pieces of the parents and also build a reasonably
short child, so the local search does not have to repair a completely random concatenation.

### 2.7 Local search

The local search is the Task 5 steepest search with the list of improving moves (`SteepestLM`,
`ImprovePathLM`), the same as in ILS and LNS. It uses the full neighbourhood: all inter-route exchanges
(one selected node replaced by one unselected node) and all 2-opt exchanges. It stops when no improving
move is left, so its result is a full local optimum.

Local search is applied:

* always when the initial population is built,
* after every recombination in all `+LS` variants,
* not after recombination in `HEA-Op2 (no LS)`.

### 2.8 Stopping condition

The stopping condition is the same **time budget** as in ILS and LNS: the average running time of one
MSLS run (400 steepest descents) on the same instance, measured in the same program run immediately
before. This makes the comparison fair: every method gets the same wall-clock time per run, even
though the number of recombinations and the cost of one recombination differ between operators.

### 2.9 Why the variants are expected to behave differently

* **Operator 1 + LS** is cheap per iteration. It breaks the parents into common subpaths and random
  singletons, so the child is quite far from a local optimum and the local search does a lot of work.
  It preserves only the order inside common subpaths; the global order of the parents is lost.
* **Operator 2 + LS** preserves the order and direction of one parent, but the greedy repair is slow.
  Fewer recombinations fit into the same budget. The child is also closer to the parent, so the search
  may explore less new territory per iteration.
* **Operator 2 without LS** is the literal test of the "no local search after recombination" variant.
  Its children are raw repaired solutions, which need not be local optima.
* **Operator 3 + LS** keeps Operator 1's subpath extraction but connects the pieces cheaply and
  sensibly. It should have both a cheap iteration and children that are easier for the local search.

## 3. Experiment setup

* `N = 200`, `M = 100`, two instances: `TSPA.csv` and `TSPB.csv`.
* **20 runs per method per instance**, the same as in Reports 6–7. Run numbers in the tables are the
  zero-based run index (`iteration`) used by the solver.
* HEA parameters, as required by the task:
  * target elite population size **20** (initialization fallback described in section 2.2);
  * **steady-state** replacement: one child per iteration, replace the worst if the child is better;
  * **uniform** parent selection, two distinct parents;
  * **no copies** in the population: duplicates are rejected by objective value;
  * local search after recombination for all variants except `HEA-Op2 (no LS)`; local search is still
    used for the initial population in every variant.
* Four HEA variants: `HEA-Op1+LS`, `HEA-Op2+LS`, `HEA-Op2 (no LS)` and `HEA-Op3+LS (ours)`.
* Budget per run: the average MSLS time on the same instance, measured in this process. It is
  **764.41 ms on TSPA** and **752.26 ms on TSPB**. This is smaller than the 1,025.91 ms / 996.03 ms of
  Report 7 because the timings depend on the machine and load; every method in this report is measured
  in the same program run, so only comparisons inside this run are meaningful.
* Starting solutions and seeds:
  * HEA run `r` builds the initial population from `RandomSolution` seeds `r·1,000,003 + attempt·7,919`;
    the recombination RNG uses seed `r·104,729 + 17`;
  * MSLS run `r`, start `i` uses seed `r·1,000,003 + i`;
  * ILS run `r` uses seed `r·1,000,003` and a perturbation RNG seeded with `r·7,919 + 1`;
  * LNS run `r` uses seed `r·1,000,003` and a destroy RNG seeded with `r·104,729 + 3`.
  The first initial candidate of each HEA run is therefore the same local optimum as the first MSLS
  start and the initial solution of ILS and LNS for the same run index.
* Reference methods in the same run: `RandomSolution`, the full steepest search
  (`RandomStartSteepestEdges`), the LM steepest search (`RandomStartSteepestEdgesLM`), `MSLS`, `ILS`,
  the six LNS variants and the seven construction heuristics from Tasks 1–2.
* Total: 22 methods × 2 instances × 20 runs = **880 solutions**. The four HEA variants contribute 160;
  MSLS, ILS and LNS 320; the ten reference methods 400.
* Times are measured around the strategy call only and come from one program run.
* As in ILS and LNS, the clock starts before the initial solution is built. For the HEA this means the
  time spent building the initial population is part of the budget. At roughly 1.9 ms per random-start
  local search, 20 attempts would cost about 38 ms or 5% of the budget; rejected duplicates can require
  extra attempts. This is an estimate from the single-start timings, since initialization was not
  timed separately. ILS and LNS perform one initial local search (about 2 ms), so their initialization
  is expected to leave more of the budget for the main loop.

To reproduce:

```sh
go run . -repeat 20 -construction -json results_task9.json
python3 tools/make_report_task9.py results_task9.json
python3 tools/check_with_excel.py results_task9.json --out report/excel_check_task9.json
```

`make_report_task9.py` writes the Task 9 figures to `report/figures_task9/`, prints the tables below,
re-checks every objective and both components from the CSV files, and runs the independent
local-optimum check. The whole experiment took about 8 minutes in this run (880 runs on both
instances, with the four extra time-limited HEA variants compared with Task 7).

## 4. Results

### 4.1 Reference methods

The seven construction heuristics are the Task 1–2 reference set. They are deterministic for a fixed
run index: run `r` starts the construction from node `r`.

| Method | TSPA.csv av (min–max) | TSPB.csv av (min–max) |
|---|---:|---:|
| ExtendEnd | 87,625.6 (84,941 – 90,075) | 60,069.7 (56,954 – 63,166) |
| ExtendAny | 74,641.9 (72,328 – 76,985) | 59,481.4 (54,918 – 61,335) |
| GreedyCycle | 74,032.9 (72,912 – 75,281) | 59,618.6 (55,805 – 63,481) |
| RegretOnlyExtendAny | 122,757.1 (117,125 – 128,867) | 75,297.5 (71,821 – 79,871) |
| RegretOnlyGreedyCycle | 123,011.3 (114,576 – 131,469) | 74,876.1 (70,138 – 77,629) |
| RegretWeightedExtendAny | 75,362.2 (72,672 – 78,077) | 56,054.8 (51,196 – 61,406) |
| RegretWeightedGreedyCycle | 73,572.1 (72,024 – 75,260) | 58,357.9 (52,860 – 63,406) |

`RandomSolution` is the scale baseline: 261,033.1 (242,577 – 276,911) on TSPA and 207,616.1
(191,480 – 220,547) on TSPB. The two single-start local searches are the LM steepest search
(76,334.5 and 52,900.7) and the full steepest search (76,301.1 and 52,834.2). The numbers for
`RandomSolution` and MSLS are identical to Report 7, as expected: their seeds and the 400 fixed MSLS
starts do not depend on the time budget. The per-run ILS objectives are also identical to Report 7,
even though the wall-clock budget here is about 25% shorter. The number of local searches performed
is close to Report 7 (about 10,005 against 10,147 on TSPA, and 9,948 against 10,128 on TSPB), so ILS
performs a similar amount of work. This is consistent with faster execution in this experiment, but
does not establish why every final objective agrees. `LNS-MultiSubpath+LS` changes slightly from
Report 7 (TSPB 48,765.4 → 48,766.8); time-limited results can change when iteration counts change.

### 4.2 Objective values

| Method | TSPA.csv av (min–max) | TSPB.csv av (min–max) |
|---|---:|---:|
| RandomSolution | 261,033.1 (242,577 – 276,911) | 207,616.1 (191,480 – 220,547) |
| RandomStartSteepestEdges | 76,301.1 (74,872 – 77,704) | 52,834.2 (50,909 – 54,792) |
| RandomStartSteepestEdgesLM | 76,334.5 (74,809 – 78,204) | 52,900.7 (50,909 – 54,792) |
| MSLS | 73,543.9 (72,842 – 74,048) | 50,100.2 (49,677 – 50,626) |
| ILS | 71,712.6 (71,484 – 72,232) | 48,463.2 (48,150 – 48,777) |
| LNS-RandomNodes | 72,453.9 (71,701 – 73,160) | 49,359.6 (48,451 – 50,251) |
| LNS-SingleSubpath | 72,273.6 (71,769 – 73,006) | 49,848.4 (48,928 – 50,862) |
| LNS-MultiSubpath | 71,789.9 (71,703 – 72,007) | 48,967.1 (48,296 – 49,913) |
| LNS-RandomNodes+LS | 72,287.8 (71,625 – 73,226) | 49,081.4 (48,254 – 50,206) |
| LNS-SingleSubpath+LS | 72,025.6 (71,788 – 72,520) | 49,500.0 (48,461 – 50,249) |
| LNS-MultiSubpath+LS | 71,711.5 (71,649 – 71,930) | 48,766.8 (48,260 – 49,481) |
| **HEA-Op1+LS** | **71,532.1 (71,484 – 71,759)** | 48,463.5 (48,216 – 48,729) |
| HEA-Op2+LS | 72,622.1 (72,101 – 73,192) | 49,028.9 (48,519 – 49,451) |
| HEA-Op2 (no LS) | 72,842.6 (72,284 – 73,492) | 49,346.2 (48,749 – 49,826) |
| **HEA-Op3+LS (ours)** | 71,628.1 (71,503 – 71,822) | **48,304.3 (48,150 – 48,593)** |

The gains against MSLS are:

| Method | TSPA gain vs MSLS | TSPB gain vs MSLS |
|---|---:|---:|
| ILS | +1,831.3 (−2.49%) | +1,636.9 (−3.27%) |
| LNS-MultiSubpath+LS | +1,832.4 (−2.49%) | +1,333.4 (−2.66%) |
| **HEA-Op1+LS** | **+2,011.8 (−2.74%)** | +1,636.7 (−3.27%) |
| HEA-Op2+LS | +921.8 (−1.25%) | +1,071.2 (−2.14%) |
| HEA-Op2 (no LS) | +701.2 (−0.95%) | +753.9 (−1.50%) |
| **HEA-Op3+LS (ours)** | +1,915.8 (−2.60%) | **+1,795.8 (−3.58%)** |

The comparison with the single-trajectory methods:

* **Operator 1 is the best method on TSPA.** Its average 71,532.1 is 180.6 units better than ILS
  (0.25%) and 179.4 better than the best LNS variant. 19 of its 20 runs are below the ILS average,
  and the spread is 275 (71,484 – 71,759), less than half of the ILS spread (748). On TSPB it is
  essentially tied with ILS: 48,463.5 against 48,463.2, a difference of 0.3 units, and 11 of its 20
  runs are below the ILS average. Its spread there is 513 against 627 for ILS.
* **Operator 3 is the best method on TSPB and second on TSPA.** On TSPB its average 48,304.3 is 158.9
  units better than ILS (0.33%) and 462.4 better than `LNS-MultiSubpath+LS`. On TSPA its 71,628.1 is
  84.5 better than ILS and 83.4 better than LNS. It has the smallest spread on TSPB (443, against 513
  for Operator 1 and 627 for ILS), but on TSPA its spread is 319, behind Operator 1 (275) and
  `LNS-MultiSubpath+LS` (281). It has 14/20 and 18/20 runs below the ILS average on TSPA and TSPB;
  Operator 1 reaches 19/20 on TSPA.
* **Operator 2 is clearly the weakest HEA variant.** With local search it is 909.4 units worse than
  ILS on TSPA and 565.7 worse on TSPB; it still beats MSLS, but not ILS or the best LNS. Removing the
  local search after recombination makes it worse again: 72,842.6 / 49,346.2, only 0.95% / 1.50%
  below MSLS.
* **HEA matches the ILS best values, and on TSPA finds them more often.** The best single HEA run is
  71,484 on TSPA and 48,150 on TSPB, which are exactly the ILS best values. Neither ILS nor HEA found
  anything better than these two objectives. On TSPA `HEA-Op1+LS` reaches 71,484 in **5 of 20 runs**,
  while ILS reaches it in only 1 of 20. On TSPB `HEA-Op3+LS` reaches 48,150 once (1 of 20), the same
  frequency as ILS, with a tour identical to the best ILS tour (100 common nodes and 100 common
  edges). The HEA does not improve the best objective observed in this experiment; on TSPA it reaches
  that objective more often in these runs, while on TSPB its observed frequency matches ILS.

The ranking below describes the observed means of 20 runs per method and instance. Several gaps
are small relative to the run-to-run ranges, and no confidence intervals or significance tests were
computed. Best-value frequencies and ranges are descriptive evidence, not proof of a reliable
ordering on future runs. A paired analysis by run index, which shares the first initial solution,
would help quantify the uncertainty. The ranking of ILS, the best LNS variant and the HEA variants is:

| Rank | TSPA.csv method | Avg | TSPB.csv method | Avg |
|---:|---|---:|---|---:|
| 1 | HEA-Op1+LS | 71,532.1 | HEA-Op3+LS (ours) | 48,304.3 |
| 2 | HEA-Op3+LS (ours) | 71,628.1 | ILS | 48,463.2 |
| 3 | LNS-MultiSubpath+LS | 71,711.5 | HEA-Op1+LS | 48,463.5 |
| 4 | ILS | 71,712.6 | LNS-MultiSubpath+LS | 48,766.8 |
| 5 | HEA-Op2+LS | 72,622.1 | HEA-Op2+LS | 49,028.9 |
| 6 | HEA-Op2 (no LS) | 72,842.6 | HEA-Op2 (no LS) | 49,346.2 |

### 4.3 Running times

| Method | TSPA.csv av (min–max) | TSPB.csv av (min–max) |
|---|---:|---:|
| RandomSolution | 0.01 ms (0.01 – 0.03) | 0.01 ms (0.01 – 0.01) |
| RandomStartSteepestEdges | 6.69 ms (5.70 – 7.46) | 6.55 ms (6.06 – 7.12) |
| RandomStartSteepestEdgesLM | 1.90 ms (1.72 – 2.19) | 1.86 ms (1.64 – 2.09) |
| MSLS | 764.41 ms (717.47 – 829.71) | 752.26 ms (748.36 – 756.81) |
| ILS | 764.45 ms (764.41 – 764.57) | 752.30 ms (752.26 – 752.34) |
| LNS-MultiSubpath+LS | 764.79 ms (764.49 – 765.29) | 752.80 ms (752.29 – 753.21) |
| HEA-Op1+LS | 764.46 ms (764.41 – 764.57) | 752.31 ms (752.27 – 752.38) |
| HEA-Op2+LS | 764.51 ms (764.41 – 764.66) | 752.38 ms (752.27 – 752.57) |
| HEA-Op2 (no LS) | 764.52 ms (764.42 – 764.72) | 752.38 ms (752.27 – 752.61) |
| HEA-Op3+LS (ours) | 764.44 ms (764.41 – 764.57) | 752.30 ms (752.27 – 752.42) |

By construction every time-limited method has the same budget: the average time of MSLS on the same
instance. The slight differences (for example 764.44 ms against 764.46 ms) are just the moment at
which the clock check stops the loop. So the objective differences in section 4.2 are achieved for the
same wall-clock time.

The two single-start local searches are additional reference points in the table: one LM descent
costs about 1.9 ms and one full steepest descent about 6.6 ms. The whole budget is about 0.75 s, so a
single descent is a tiny part of it, and the budget is roughly the cost of 400 descents from MSLS.

### 4.4 Number of recombinations

The `ls_runs` field of the JSON stores the number of main-loop iterations: steady-state recombinations
for the HEA, destroy–repair iterations for LNS and local searches for ILS. These are different units,
so the table compares the HEA variants mostly with each other.

| Instance | Method | Runs | Min | Max | Average | Total |
|---|---|---:|---:|---:|---:|---:|
| TSPA.csv | ILS (local searches) | 20 | 9,612 | 10,358 | 10,005.5 | 200,109 |
| TSPA.csv | LNS-MultiSubpath+LS | 20 | 805 | 832 | 823.9 | 16,478 |
| TSPA.csv | HEA-Op1+LS | 20 | 6,856 | 9,263 | 8,227.5 | 164,549 |
| TSPA.csv | HEA-Op2+LS | 20 | 2,628 | 6,199 | 4,063.9 | 81,279 |
| TSPA.csv | HEA-Op2 (no LS) | 20 | 3,236 | 9,690 | 4,913.2 | 98,265 |
| TSPA.csv | HEA-Op3+LS (ours) | 20 | 10,123 | 13,193 | 11,699.6 | 233,993 |
| TSPB.csv | ILS (local searches) | 20 | 9,819 | 10,043 | 9,947.5 | 198,951 |
| TSPB.csv | LNS-MultiSubpath+LS | 20 | 769 | 788 | 775.5 | 15,510 |
| TSPB.csv | HEA-Op1+LS | 20 | 6,774 | 9,275 | 7,965.4 | 159,309 |
| TSPB.csv | HEA-Op2+LS | 20 | 2,060 | 7,603 | 3,810.1 | 76,201 |
| TSPB.csv | HEA-Op2 (no LS) | 20 | 2,183 | 10,818 | 3,885.7 | 77,713 |
| TSPB.csv | HEA-Op3+LS (ours) | 20 | 10,882 | 13,166 | 12,110.0 | 242,200 |

The differences between operators are large and explain part of the objective results:

* **Operator 3 performs the most recombinations: about 11,700 on TSPA and 12,100 on TSPB.** About 42%
  more iterations fit into the same budget on TSPA and 52% more on TSPB than with Operator 1. Greedy
  stitching may reduce the subsequent local-search work, but the stages were not timed separately.
* **Operator 1 performs about 8,000–8,200 recombinations.** Its random ordering of common subpaths may
  require more local-search work per child than Operator 3; this was not measured directly.
* **Operator 2 performs only about 3,800–4,900 recombinations.** Without local search the iteration
  count is 21% higher on TSPA (4,913 against 4,064), but only about 2% higher on TSPB (3,886 against
  3,810), and its run-to-run range is much wider (2,183–10,818 on TSPB). Repair cost is a plausible
  contributor, but these counts do not isolate its cost: removing local search also changes which
  offspring enter the population and hence the parents used in later recombinations.
* **LNS-MultiSubpath+LS performs only about 800 iterations** in the same budget, corresponding to
  roughly 1 ms per iteration including destroy, repair and local search. Operators 1 and 3 perform
  roughly ten to fifteen times more iterations. The timings do not separate the cost of each stage.

The iteration ranges are also wider than the averages suggest (for example Operator 2 goes from 2,060
to 7,603 on TSPB). Parent similarity and the amount of local-search work are plausible contributors
to this variation; neither was logged during the runs.

### 4.5 The recombination operators

The three operators differ in what they preserve from the parents and in the cost of one iteration.
The table puts the main results side by side:

| Operator | TSPA avg | TSPB avg | Recombinations (TSPA/TSPB) | Preserves |
|---|---:|---:|---:|---|
| Op1 + LS | 71,532.1 | 48,463.5 | 8,227 / 7,965 | common subpaths (order inside them) |
| Op2 + LS | 72,622.1 | 49,028.9 | 4,064 / 3,810 | common nodes in the parent's order and direction |
| Op2 no LS | 72,842.6 | 49,346.2 | 4,913 / 3,886 | same as Op2, but raw repair without local search |
| Op3 + LS (ours) | 71,628.1 | 48,304.3 | 11,700 / 12,110 | common subpaths (order inside them) + greedy linking |

Some observations:

1. **Operators 1 and 3 are the winners, and they are close to each other.** They use the same input
   (common subpaths plus random single nodes) and differ only in how the pieces are connected. On
   TSPA Operator 1 is slightly better (71,532.1 against 71,628.1); on TSPB Operator 3 is better
   (48,304.3 against 48,463.5). Both beat ILS on average on both instances, except for the tiny
   0.3-unit loss of Operator 1 on TSPB.
2. **Operator 2 has worse objectives and fewer recombinations.** About 4,000 iterations fit into the
   budget, against 8,000–12,000 for Operators 1 and 3. Repair cost and the stronger preservation of
   one parent's order are possible explanations for its weaker results; the experiment does not
   isolate their effects. The version without local search is worse by another 220 units on TSPA and
   317 on TSPB.
3. **Local search after recombination improves the observed results for Operator 2.** For
   Operator 2 it improves the average by 220.6 units (0.30%) on TSPA and 317.3 (0.64%) on TSPB. It
   also makes every returned solution a full local optimum, as section 4.7 shows.
4. **The custom Operator 3 is worth the extra code.** It is the best method on TSPB and the second
   best on TSPA, and it has the smallest spread on TSPB (443); on TSPA its spread (319) is slightly
   wider than Operator 1's (275). The greedy stitching is a small change compared with Operator 1:
   within the same time budget it performs about 42% more iterations on TSPA and 52% more on TSPB. It
   improves TSPB by 159.2 units on average, at the cost of 96.0 units on TSPA.

### 4.6 Objective components

Component averages are rounded, so they may not add exactly to the objective.

| Instance | Method | Avg tour length | Avg node cost | Avg objective |
|---|---|---:|---:|---:|
| TSPA.csv | MSLS | 21,999.8 | 51,544.1 | 73,543.9 |
| TSPA.csv | ILS | 21,398.5 | 50,314.1 | 71,712.6 |
| TSPA.csv | LNS-MultiSubpath+LS | 20,615.0 | 51,096.4 | 71,711.5 |
| TSPA.csv | HEA-Op1+LS | 21,200.3 | 50,331.7 | 71,532.1 |
| TSPA.csv | HEA-Op2+LS | 21,674.9 | 50,947.2 | 72,622.1 |
| TSPA.csv | HEA-Op2 (no LS) | 21,850.2 | 50,992.4 | 72,842.6 |
| TSPA.csv | HEA-Op3+LS (ours) | 21,436.5 | 50,191.6 | 71,628.1 |
| TSPB.csv | MSLS | 20,081.0 | 30,019.1 | 50,100.2 |
| TSPB.csv | ILS | 18,955.8 | 29,507.5 | 48,463.2 |
| TSPB.csv | LNS-MultiSubpath+LS | 18,268.8 | 30,498.0 | 48,766.8 |
| TSPB.csv | HEA-Op1+LS | 18,992.8 | 29,470.7 | 48,463.5 |
| TSPB.csv | HEA-Op2+LS | 18,962.3 | 30,066.6 | 49,028.9 |
| TSPB.csv | HEA-Op2 (no LS) | 19,074.8 | 30,271.4 | 49,346.2 |
| TSPB.csv | HEA-Op3+LS (ours) | 18,863.0 | 29,441.3 | 48,304.3 |

The HEA variants with Operators 1 and 3 have a different balance than LNS, and they look much more
like ILS. On TSPA, `HEA-Op1+LS` has a tour 198.2 shorter than ILS and a node cost 17.6 higher, while
`LNS-MultiSubpath+LS` reaches the same objective with a tour 783.5 shorter and a node cost 782.3
higher. On TSPB, `HEA-Op3+LS` has the cheapest node set of all compared methods (29,441.3) and a tour
92.8 shorter than ILS, which is why its objective is the best. Operator 3 is also the method with the
lowest average node cost on TSPA (50,191.6), even though its tour is longer than ILS's. The HEA
therefore does not simply copy the LNS profile: it leans towards cheaper nodes and a moderately longer
tour, similar to ILS.

### 4.7 Local-optimum check

Every returned solution of the methods that finish with a local search was checked independently in
Python: the checker computes the most negative delta over the full neighbourhood (all inter-route
exchanges and all 2-opt exchanges) and checks that it is non-negative.

| Instance | Method | Runs checked | Full local optima |
|---|---|---:|---:|
| TSPA.csv | RandomStartSteepestEdges | 20 | 20/20 |
| TSPA.csv | RandomStartSteepestEdgesLM | 20 | 20/20 |
| TSPA.csv | MSLS | 20 | 20/20 |
| TSPA.csv | ILS | 20 | 20/20 |
| TSPA.csv | LNS-RandomNodes+LS | 20 | 20/20 |
| TSPA.csv | LNS-SingleSubpath+LS | 20 | 20/20 |
| TSPA.csv | LNS-MultiSubpath+LS | 20 | 20/20 |
| TSPA.csv | HEA-Op1+LS | 20 | 20/20 |
| TSPA.csv | HEA-Op2+LS | 20 | 20/20 |
| TSPA.csv | HEA-Op3+LS (ours) | 20 | 20/20 |
| TSPB.csv | RandomStartSteepestEdges | 20 | 20/20 |
| TSPB.csv | RandomStartSteepestEdgesLM | 20 | 20/20 |
| TSPB.csv | MSLS | 20 | 20/20 |
| TSPB.csv | ILS | 20 | 20/20 |
| TSPB.csv | LNS-RandomNodes+LS | 20 | 20/20 |
| TSPB.csv | LNS-SingleSubpath+LS | 20 | 20/20 |
| TSPB.csv | LNS-MultiSubpath+LS | 20 | 20/20 |
| TSPB.csv | HEA-Op1+LS | 20 | 20/20 |
| TSPB.csv | HEA-Op2+LS | 20 | 20/20 |
| TSPB.csv | HEA-Op3+LS (ours) | 20 | 20/20 |

All 400 checked solutions are full local optima. For the HEA with local search this is consistent with
returning the best individual from initial local optima and local-search-improved children.
The variant without local search is not expected to pass:

| Instance | Method | Full local optima |
|---|---|---:|
| TSPA.csv | HEA-Op2 (no LS) | 6/20 |
| TSPB.csv | HEA-Op2 (no LS) | 1/20 |

Only 6 of 20 returned solutions on TSPA and 1 of 20 on TSPB are local optima without local search in
the main loop. The others still have an improving move in the full neighbourhood. This is exactly what
the local search after recombination fixes.

### 4.8 Best runs

| Instance | Method | Best objective | Run | Tour length | Node cost |
|---|---|---:|---:|---:|---:|
| TSPA.csv | RandomSolution | 242,577 | 10 | 143,221 | 99,356 |
| TSPA.csv | RandomStartSteepestEdges | 74,872 | 14 | 22,544 | 52,328 |
| TSPA.csv | RandomStartSteepestEdgesLM | 74,809 | 14 | 22,481 | 52,328 |
| TSPA.csv | MSLS | 72,842 | 15 | 21,614 | 51,228 |
| TSPA.csv | ILS | 71,484 | 15 | 21,301 | 50,183 |
| TSPA.csv | LNS-MultiSubpath+LS | 71,649 | 4 | 20,579 | 51,070 |
| TSPA.csv | **HEA-Op1+LS** | **71,484** | **0** | **21,301** | **50,183** |
| TSPA.csv | HEA-Op2+LS | 72,101 | 12 | 21,756 | 50,345 |
| TSPA.csv | HEA-Op2 (no LS) | 72,284 | 2 | 21,849 | 50,435 |
| TSPA.csv | HEA-Op3+LS (ours) | 71,503 | 11 | 21,320 | 50,183 |
| TSPB.csv | RandomSolution | 191,480 | 17 | 138,840 | 52,640 |
| TSPB.csv | RandomStartSteepestEdges | 50,909 | 11 | 20,315 | 30,594 |
| TSPB.csv | RandomStartSteepestEdgesLM | 50,909 | 11 | 20,315 | 30,594 |
| TSPB.csv | MSLS | 49,677 | 11 | 19,404 | 30,273 |
| TSPB.csv | ILS | 48,150 | 10 | 18,783 | 29,367 |
| TSPB.csv | LNS-MultiSubpath+LS | 48,260 | 12 | 18,733 | 29,527 |
| TSPB.csv | HEA-Op1+LS | 48,216 | 5 | 18,730 | 29,486 |
| TSPB.csv | HEA-Op2+LS | 48,519 | 11 | 18,777 | 29,742 |
| TSPB.csv | HEA-Op2 (no LS) | 48,749 | 13 | 18,517 | 30,232 |
| TSPB.csv | **HEA-Op3+LS (ours)** | **48,150** | **10** | **18,783** | **29,367** |

The best HEA runs on TSPA (`HEA-Op1+LS`, run 0) and TSPB (`HEA-Op3+LS`, run 10) have the same
objectives as the best ILS runs (71,484 and 48,150). On TSPA the two best solutions use the same 100
nodes and share 96 of the 100 undirected edges; on TSPB the best HEA and ILS tours are identical
(100 common nodes and 100 common edges). This suggests that the HEA and ILS reach the same good
region; on TSPA the HEA reaches the best value more often (5/20 against 1/20 for ILS), while on TSPB
the observed frequency matches ILS (1/20 each).

### 4.9 Best solutions as lists of nodes

The tour is given in visit order; the last node connects back to the first one. Each list is a closed
tour of `M = 100` distinct nodes. The figure in section 4.10 uses the best **average** HEA variant per
instance; the lists below use the best **single run** of each method.

**TSPA.csv — ILS — objective 71,484, run 15**

```
178, 184, 136, 186, 164, 1, 169, 3, 50, 93, 85, 174, 8, 54, 9, 33, 131, 36, 177, 52, 179, 53, 140, 144, 67, 16, 51, 156, 35, 185, 102, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 60, 116, 149, 63, 168, 49, 108, 152, 100, 123, 83, 160, 97, 127, 69, 129, 104, 171, 2, 189, 187, 30, 141, 87, 45, 73, 135, 114, 181, 192, 158, 58, 84, 134, 72, 176, 150, 106, 113, 89, 42, 151, 182, 57, 64, 107, 88, 78, 193, 153, 170, 146, 159, 130, 47, 147, 101, 29
```

**TSPA.csv — HEA-Op1+LS — objective 71,484, run 0**

```
49, 108, 152, 100, 123, 83, 160, 97, 127, 69, 129, 104, 171, 2, 189, 187, 30, 141, 87, 102, 185, 45, 73, 135, 114, 181, 192, 158, 58, 84, 134, 72, 176, 150, 106, 113, 89, 42, 151, 182, 57, 64, 107, 88, 78, 193, 153, 170, 146, 159, 130, 47, 147, 101, 29, 178, 184, 136, 186, 164, 1, 169, 3, 50, 93, 85, 174, 8, 54, 9, 33, 131, 36, 177, 52, 179, 53, 140, 144, 67, 16, 51, 35, 156, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 60, 116, 149, 63, 168
```

**TSPA.csv — HEA-Op3+LS (ours) — objective 71,503, run 11**

```
134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 185, 102, 87, 141, 30, 187, 189, 2, 171, 104, 129, 69, 127, 97, 168, 116, 149, 63, 49, 160, 83, 123, 100, 152, 108, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 156, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 174, 85, 93, 50, 3, 169, 1, 164, 186, 136, 184, 178, 29, 101, 147, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 151, 42, 89, 113, 106, 150, 176, 72
```

**TSPB.csv — ILS — objective 48,150, run 10**

```
69, 160, 172, 136, 133, 120, 8, 117, 72, 46, 184, 3, 151, 27, 66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 127, 80, 192, 162, 54, 78, 10, 114, 196, 61, 105, 94, 81, 187, 70, 190, 104, 76, 185, 57, 89, 48, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149, 28, 145, 158, 177, 125, 170, 115, 180, 6, 29, 132, 197, 36, 175, 134, 45, 157, 60, 40, 71, 155, 97, 154, 140, 47, 38, 21, 30, 183
```

**TSPB.csv — HEA-Op3+LS (ours) — objective 48,150, run 10**

```
6, 29, 132, 197, 36, 175, 134, 45, 157, 60, 40, 71, 155, 97, 154, 140, 47, 38, 21, 30, 183, 69, 160, 172, 136, 133, 120, 8, 117, 72, 46, 184, 3, 151, 27, 66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 127, 80, 192, 162, 54, 78, 10, 114, 196, 61, 105, 94, 81, 187, 70, 190, 104, 76, 185, 57, 89, 48, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149, 28, 145, 158, 177, 125, 170, 115, 180
```

The two TSPB tours are the same cycle, just written starting from a different node (the first one is a
rotation of the second). Every run with its tour, objective, tour length, node cost and recombination
count is written to `results_task9.json`.

### 4.10 Figures

Node colour is the node cost (light blue cheap, dark blue expensive) and the dark line is the closed
tour. The four panels show MSLS, ILS, the best LNS variant and the best-average HEA variant.

![Best solution: MSLS, ILS, best LNS and best HEA — TSPA.csv](report/figures_task9/best_solutions_TSPA.png)

![Best solution: MSLS, ILS, best LNS and best HEA — TSPB.csv](report/figures_task9/best_solutions_TSPB.png)

Objective ranges over the 20 runs for both instances. The HEA variants are drawn in the darker accent.

![Objective ranges — both instances](report/figures_task9/objective_ranges.png)

Number of steady-state recombinations of the HEA variants. Operator 3 fits in about 42% more iterations
on TSPA and 52% more on TSPB than Operator 1, and Operator 2 with the LNS repair fits in the fewest.

![Number of recombinations of the HEA variants](report/figures_task9/iterations.png)

Average improvement over MSLS for ILS, the best LNS variant and the four HEA variants. Every bar is
positive on both instances.

![Average improvement over MSLS](report/figures_task9/gains_vs_msls.png)

## 5. Solution checker

All 880 runs were checked independently with the Python helper in `tools/make_report_task9.py`
(`verify_runs` from `tools/oeviz.py`). For every run the script checks feasibility (exactly `M = 100`
distinct node ids in the range `0..N-1`) and recomputes the tour length, the node cost and the
objective from the raw `TSPA.csv` / `TSPB.csv` files, without using any value from the Go solver.

```sh
python3 tools/make_report_task9.py results_task9.json
```

The verification line printed by the script is:

```
# verification: 880/880 runs valid and matching
```

So all **880 solutions** are feasible and every reported objective and both components match the
independent recomputation. This includes the 160 HEA runs.

The course-provided **`Solution checker.xlsx`** can also be run through
`tools/check_with_excel.py results_task9.json --out report/excel_check_task9.json`, the same way as in
Reports 1–7. On the machine used for this report LibreOffice with the `uno` module was not installed,
so the workbook check itself was not re-run; the independent Python recomputation above covers the same
feasibility and arithmetic questions. The separate local-optimum check in section 4.7 is also
independent and passes 400/400 for the methods that finish with local search.

## 6. Source code

| File | Contents |
|---|---|
| `solver/problem.go` | loading the instance, the distance matrix, `TourLength` / `NodesCost` / `Objective` |
| `solver/solver.go` | the `Strategy` interface and the benchmark loop; `Result.LSRuns` stores the per-run iteration count |
| `task1/strategies.go` | `RandomSolution` and the construction heuristics from Task 1 |
| `task2/task2.go` | `ExtendAtBestRegretWeightedPosition`, the regret-weighted insertion used as the Operator 2 repair |
| `task2/strategies.go` | the regret construction heuristics from Task 2 |
| `task3/task3.go`, `task3/strategies.go` | the full-neighbourhood steepest search, used as the best local-search reference |
| `task5/task5.go` | the list of improving moves and `ImprovePathLM`, the local search inside the HEA |
| `task6/task6.go`, `task6/strategies.go` | `MSLS`, `ILS` and the perturbation |
| `task7/task7.go`, `task7/strategies.go` | the LNS destroy operators and the LNS strategy |
| `task9/task9.go` | `extractCommonSubpaths`, `RecombineCommonSubpaths` (Op 1), `RecombineLNSRepair` (Op 2), `RecombineGreedySubpaths` (Op 3), `objective` and `initPopulation` |
| `task9/strategies.go` | the `HEA` strategy, `runHEA`, the steady-state main loop and the iteration counter |
| `main.go` | command line, the MSLS budget, the four HEA variants, the results and iteration tables and the JSON export |
| `tools/make_report_task9.py` | Task 9 figures and tables, the objective re-check and the local-optimum check |
| `tools/check_with_excel.py` | drives `Solution checker.xlsx` through LibreOffice/UNO |
| `tools/oeviz.py` | plotting and verification helpers shared by the report generators |

The HEA itself is the `runHEA` function in `task9/strategies.go`. All four variants share the same
initial population, parent selection, duplicate rejection and replacement; they differ only in the
`RecombineOp` function and the `UseLS` flag. The three recombination operators are in `task9/task9.go`.

## 7. Conclusions

1. **Operators 1 and 3 give the best observed HEA averages.** `HEA-Op1+LS` is the best
   method on TSPA (71,532.1, 180.6 units or 0.25% better than ILS), and `HEA-Op3+LS` is the best on
   TSPB (48,304.3, 158.9 units or 0.33% better than ILS and 462.4 better than the best LNS variant).
   Operator 3 also beats ILS on TSPA by 84.5 units, and Operator 1 is nearly tied with ILS on TSPB
   (0.3 units worse). These are rankings of the observed means; statistical uncertainty was not assessed.
2. **The HEA matches the ILS best solutions; on TSPA it finds them much more often.** The best HEA
   objective is 71,484 on TSPA and 48,150 on TSPB, exactly the ILS best values; the TSPB best tour is
   identical to the ILS best tour. On TSPA `HEA-Op1+LS` reaches 71,484 in 5 of 20 runs, whereas ILS
   reaches it in 1 of 20. On TSPB `HEA-Op3+LS` matches 48,150 once (1 of 20), the same frequency as
   ILS. The observed gains are in average quality and, on TSPA, the frequency of reaching the best
   objective. These frequencies are estimates from 20 runs per method.
3. **Operator 1 and Operator 3 both work well, and the difference between them is small and
   instance-dependent.** Operator 1 wins on TSPA, Operator 3 wins on TSPB. Operator 3 is the most
   stable on TSPB (spread 443, against 513 for Operator 1 and 627 for ILS); on TSPA Operator 1 has the
   smallest spread (275, against 319 for Operator 3 and 748 for ILS). Operator 3 fits the most
   recombinations into the budget. Easier local searches after greedy stitching are a possible
   explanation, but recombination and local search were not timed separately.
4. **Operator 2 is the weakest variant in these experiments.** Only about 4,000 recombinations fit
   into the budget, against 8,000–12,000 for Operators 1 and 3. With local search its average is 909.4
   units worse than ILS on TSPA and 565.7 worse on TSPB. This particular repair-based operator is
   not competitive here at this population size and time budget; the experiment does not isolate
   the effects of repair cost and preservation of one parent's order.
5. **Local search after recombination improves Operator 2's observed average.** Removing it from Operator 2
   makes the average worse by 220.6 units on TSPA and 317.3 on TSPB, even though removing it increases
   the number of iterations by about 21% on TSPA and 2% on TSPB. All 400 solutions of the methods that
   finish with local search are full local optima; without local search in the main loop only 6/20
   and 1/20 are local optima.
6. **The effect of diversity preservation remains unmeasured.** We did not add any age penalty,
   restart or crowding. Operators 1 and 3 are competitive with the single-trajectory methods, while
   both Operator 2 variants are worse than ILS on average on both instances. Final objectives cannot
   establish whether premature convergence occurred, because population diversity and progress over
   time were not logged. Logging pairwise common edges, objective spread and accepted replacements
   over time would help assess convergence and the effect of duplicate rejection.
7. **The HEA keeps the cheap-node profile of ILS, not the short-tour profile of LNS.** On TSPA
   `HEA-Op1+LS` is almost the same as ILS in both components, while LNS gets a similar objective by a
   much shorter tour and a much more expensive set of nodes. On TSPB `HEA-Op3+LS` has the cheapest
   node set of all compared methods (29,441.3), which is where its advantage comes from.
8. **Practical recommendation for these runs.** `HEA-Op3+LS` is a promising choice across these two
   instances: best observed average on TSPB, second on TSPA, and the smallest observed range on TSPB
   (443). If the TSPA average and range matter more, `HEA-Op1+LS` performs better there (71,532.1,
   range 275). These results do not establish an overall winner beyond the tested instances and runs.
   ILS remains a strong and much simpler baseline.
9. **Limitations.** Only the configured population target 20, uniform selection and one regret weight (0.5)
   were used. Actual initial population sizes were not exported, and the initialization attempt cap
   permits smaller populations. No extra diversity mechanism was tested, and diversity was not
   measured. The comparisons use 20 runs on each of two instances, without confidence intervals or
   significance tests. The time budget is machine-dependent: it was 764.41 ms / 752.26 ms in this run,
   against about 1.03 s / 1.00 s in
   Report 7, so the small differences between time-limited methods could change on another machine or
   toolchain. The budget includes initialization; 20 initial local searches are estimated to cost
   about 38 ms (~5%), with extra attempts needed if objective values repeat. Initialization and
   recombination stages were not timed separately. The Excel workbook checker was not re-run because
   LibreOffice was unavailable in this environment; the independent Python recomputation checked
   all 880 runs instead.
