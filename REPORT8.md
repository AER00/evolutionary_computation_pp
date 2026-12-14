# Task 8 — Global convexity: fitness–distance/similarity correlations

- 160296: Paweł Laszczyk
- 160314: Ashley Jurga

**Solver revision:** `1ff49b8` (Task 8 analysis). The working tree adds this report, the regenerated
figures, a chart-header spacing fix in `tools/make_report_task8.py`, and
`tools/make_task8_reference_check.py`; the solver itself is unchanged.<br>
**Source code link**: [GitHub](https://github.com/AER00/evolutionary_computation_pp)<br>
**Instances:** `TSPA.csv`, `TSPB.csv` — 200 nodes each<br>
**Sample:** 1,000 random-start local optima per instance, produced by the Task 5 steepest local search.<br>
**Similarity versions:** average similarity to all other local optima, similarity to the best of the 1,000,
and similarity to a very good solution from the best prior method. Two measures per version: common edges
and common selected nodes. This gives 12 charts and 12 correlation coefficients.<br>
**Reference solution:** the best of 20 ILS runs under the Task 6/7 time budget — `71,484` on TSPA and
`48,150` on TSPB.<br>
**Previous methods:** `ILS` and `MSLS` from Task 6, the LNS variants from Task 7, the full-neighbourhood
and LM steepest searches from Tasks 3 and 5, the seven construction heuristics from Tasks 1–2, and
`RandomSolution` as the scale baseline.

---

## 1. The problem

The problem is the same as in Tasks 1–7. Each instance has `N` points with coordinates and a **cost**.
We select exactly

```
M = ceil(N / 2) = 100
```

points and put them in a closed tour. The objective is

```
objective = tour length + cost of the selected nodes
```

and lower is better. Distances are Euclidean and rounded to the nearest integer, so all objective values
are integers. A solution is stored as the list of selected nodes in visit order; the last node connects
back to the first one.

Task 8 does **not** introduce another search method. It studies the **shape of the landscape** of local
optima. The question is whether the objective value of a local optimum is related to how similar that
optimum is to other local optima, or to a known very good solution. If better optima are systematically
more similar to the rest of the population and to a good solution, this is evidence consistent with a **big-valley** structure: good local optima may cluster around a
high-quality region. These correlations alone do not establish global convexity or guarantee that a
similarity-based search will reach the global optimum. If there is no such relation, local optima
are scattered and similarity carries no information about quality.

We test the hypothesis with 1,000 local optima per instance and the three similarity versions required by
the task. For each version we use two measures — the number of **common edges** and the number of
**common selected nodes** — and plot objective (x-axis) against similarity (y-axis). A negative
correlation means that **lower objective values go with higher similarity**, which is the big-valley
signature. We report the Pearson correlation coefficient for all 12 charts.

## 2. Methods

### 2.1 The 1,000 local optima

Each sample is a random solution improved to a local optimum by the Task 5 steepest local search
(`ImprovePathLM`, the same search used inside MSLS, ILS and LNS in Reports 6–7). The random solution for
sample `i` is produced by `RandomSolution` with seed `i`:

```
sample(i):
    x ← RandomSolution(seed = i)          # shuffle 0..N-1, take the first M nodes
    x ← ImprovePathLM(x)                  # Task 5 steepest local search
    return x
```

`RandomSolution` shuffles a permutation of all `N` nodes and takes the first `M = 100`. `ImprovePathLM`
uses the full neighbourhood from Task 3 — every inter-route exchange (one selected node replaced by one
unselected node) and every 2-opt exchange — and the list of improving moves from Task 5. It always applies
an improving move and stops when the list contains no applicable improving move, so the returned solution
is a **full local optimum** of that neighbourhood. The task asks for "greedy local search"; this steepest
descent is a greedy improvement rule in exactly that sense.

The samples use seeds `0, 1, …, 999`, so they are deterministic. The reference construction uses its own
Task 6 ILS seeds (run `r` starts from seed `r·1,000,003` with perturbation seed `r·7,919 + 1`); only
the first ILS run starts from seed 0, which is also the first sample, and the reference is then improved
far beyond that single descent. All 1,000 samples are full local optima; `task8.Analyze` also validates
every tour (exactly `M` distinct nodes in `0..N-1`) before using it.

### 2.2 Similarity measures

For two solutions `A` and `B` let `V(A)` be the set of selected nodes and `E(A)` the set of **undirected**
edges of the cycle. Both sets have size `M = 100`. The two measures are

```
similarity_nodes(A, B) = |V(A) ∩ V(B)|
similarity_edges(A, B) = |E(A) ∩ E(B)|
```

Both are counts in `0 … 100`; a larger value means **more similar**. Edges are undirected: if `A` and `B`
both contain the unordered pair `{u, v}`, it is counted once, regardless of the direction in which the two
tours traverse it. For two identical cycles both measures equal 100.

The implementation stores, for every solution, a boolean selected array and the two cycle neighbours of
every selected node. One comparison then walks the `M = 100` nodes of `A`, checks node membership in `B`
and checks whether the next node of `A` is one of the two neighbours of the current node in `B`. The cost
is `O(M)` per pair and `O(M · K²)` for all `K = 1,000` samples, which is what makes the full pairwise
analysis cheap enough to run for every sample.

### 2.3 The three similarity versions

For sample `i`, with `K = 1,000` samples, the three versions are

```
average_i^m  = 1/(K-1) · Σ_{j ≠ i} sim_m(x_i, x_j)
best_i^m     = sim_m(x_i, x_best)                    for i ≠ best
reference_i^m = sim_m(x_i, x_ref)
```

where `m` is either `nodes` or `edges`. The three versions follow the task exactly:

1. **Average similarity to all other local optima.** Each sample is compared with the other 999 samples;
   the sample itself is excluded from its own average. This is a population-level measure of how central
   an optimum is.
2. **Similarity to the best of the 1,000 local optima.** The best sample itself is **omitted from the
   chart**, because it would have 100% similarity to itself and would be an artificial outlier. The chart
   and the correlation therefore use `n = 999` points.
3. **Similarity to a very good solution from another method.** The reference is the best ILS solution
   described in section 2.4. It is not one of the 1,000 samples, so no point has to be removed; all
   `n = 1,000` points are used. No sample is identical to the reference anyway (the largest similarity is
   73 shared edges / 94 shared nodes on TSPA and 72 / 91 on TSPB).

The pairwise similarity is symmetric, so the average in version 1 is also the average pairwise similarity
of the whole sample. The best-solution versions are not symmetric: they compare every sample with one
fixed point.

### 2.4 The reference solution

The "very good solution generated by the best method so far" is the best of **20 ILS runs** from Task 6,
with the same time budget used in Reports 6–7:

```
reference(instance):
    budget ← mean time of one MSLS run (400 local searches) on this instance
    run ILS 20 times with this budget
    return the best of the 20 runs
```

The budget is re-measured in the same process, immediately before the ILS runs, exactly as in Report 7.
One ILS run starts from one random solution and performs about 10,000 perturb-and-improve local searches
in that budget (Report 7 measured about 10,100 per run), so the reference has had far more search effort
than a single random-start descent. In Report 7 ILS is the best method on average (a tie with
`LNS-MultiSubpath+LS` on TSPA, ahead on TSPB) and produced the best single solutions of all methods
(71,484 and 48,150), so this is the strongest reference available.

The reference objectives are **71,484** on TSPA and **48,150** on TSPB, with components:

| Instance | Reference | Objective | Tour length | Node cost | Best of the 1,000 | Reference advantage |
|---|---|---:|---:|---:|---:|---:|
| TSPA.csv | best of 20 ILS | 71,484 | 21,301 | 50,183 | 72,822 | 1,338 (1.84%) |
| TSPB.csv | best of 20 ILS | 48,150 | 18,783 | 29,367 | 50,053 | 1,903 (3.80%) |

The reference is better than **every** one of the 1,000 random-start local optima on both instances. It
is itself a local optimum of the same neighbourhood, because every ILS iteration ends with the Task 5
local search. The node cost is 70.2% of the reference objective on TSPA and 61.0% on TSPB, so the
selection of nodes matters at least as much as the routing between them.

### 2.5 Correlation coefficient

For a chart with objective values `x_i` and similarities `y_i`, we report the **Pearson correlation
coefficient**

```
r = Σ (x_i − x̄)(y_i − ȳ) / sqrt( Σ (x_i − x̄)² · Σ (y_i − ȳ)² )
```

and its square `r²`, the fraction of the objective variance explained by a linear fit. Because the
charts show a monotone cloud rather than a tightly linear one, we also compute the **Spearman rank
correlation** as a robustness check; it does not assume a linear relation and is less sensitive to a few
extreme points. The sign is the important part: a **negative** `r` means that better (lower) objectives
go with higher similarity. We use these coefficients descriptively; no confidence intervals are reported. In particular, average
similarity values share pairwise comparisons, so their observations are not independent.

The correlation is computed on exactly the points shown in the chart. Version 2 therefore has
`n = 999`; versions 1 and 3 have `n = 1,000`.

### 2.6 Why the versions and measures can differ

The three versions answer different questions:

* **Average similarity** is a property of the whole sample. Averaging over 999 partners suppresses the
  idiosyncrasies of any single partner, so it should give the cleanest measure of whether good optima
  occupy a central region.
* **Similarity to the best sample** uses a single partner that is itself only a random-start local
  optimum. It can be noisy: the best of 1,000 descents is better than the others but is not necessarily
  a good representative of the global optimum.
* **Similarity to the ILS reference** uses a much stronger solution. If the reference is near the global
  optimum, this version should be the most directly relevant to the question "how far is this local
  optimum from a very good solution?".

The two measures also differ. Common edges describe the **routing structure**, while common nodes
describe the **selection**. Since the objective contains both the tour length and the node cost, both
measures should carry information, but not necessarily the same amount: node sharing can be high even
when the edges differ, and two tours can use different nodes but similar local routing patterns.

## 3. Experiment setup

* `N = 200`, `M = 100`, two instances: `TSPA.csv` and `TSPB.csv`.
* **1,000 local optima per instance**, from `RandomSolution` seeds `0 … 999`, each improved by the Task 5
  `ImprovePathLM` steepest search to a full local optimum.
* **Reference:** the best of 20 ILS runs, with the time budget equal to the mean running time of one MSLS
  run of 400 descents, as in Reports 6–7. The reference objectives are 71,484 and 48,150.
* **Three similarity versions** (average, best sample, best method) **× two measures** (edges, nodes)
  = 12 charts in total (6 per instance), 12 correlation coefficients.
* The best sample is removed from version 2 only; the reference is not in the sample, so version 3 keeps
  all 1,000 points.
* Correlations are Pearson, with Spearman as a rank-based check. The full-precision coefficients are
  written to `report/task8_correlations.csv`; the report rounds them to four decimal places.
* **Work performed:** 2 × 1,000 random-start descents for the samples, 2 × 20 MSLS runs of 400 descents
  (16,000 descents) for the time budget, and 2 × 20 ILS runs of about 10,000 local searches each for the
  reference. The reference construction dominates the running time; the 1,000-sample analysis itself is
  a small part. There is no time budget for the sampling — the amount of work is fixed.
* To reproduce:

```sh
go run ./cmd/task8
python3 tools/make_report_task8.py report/task8_data.json
python3 tools/make_task8_reference_check.py report/task8_data.json
python3 tools/check_with_excel.py /tmp/task8_reference_check.json --out report/excel_check_task8.json
```

The existing JSON reproduces the reported plots and coefficients. Rerunning `cmd/task8` repeats the
experiment but may produce different references and results because the ILS budget depends on measured
runtime. `cmd/task8` writes `report/task8_data.json`; the Python generator writes the 12 figures to
`report/figures_task8/` and the correlation table to `report/task8_correlations.csv`.
`make_task8_reference_check.py` extracts the two reference tours into the runs JSON that the course
checker accepts; the last command checks them with the workbook (section 5).

## 4. Results

### 4.1 The sampled population

The 1,000 random-start local optima have the following objective distributions:

| Instance | Minimum | Q1 | Median | Mean | Q3 | Maximum | SD | Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TSPA.csv | 72,822 | 75,512 | 76,173 | 76,232.0 | 76,867 | 80,490 | 1,051.8 | 7,668 |
| TSPB.csv | 50,053 | 51,927 | 52,584 | 52,624.1 | 53,236 | 55,697 | 939.0 | 5,644 |

The distributions are roughly symmetric, with a long but modest upper tail. The sample mean is 76,232 on
TSPA and 52,624 on TSPB. The ILS reference is 4,748 (6.2%) below the TSPA sample mean and 4,474 (8.5%)
below the TSPB sample mean, so it is a genuinely strong solution rather than a lucky sample.

The average pair of sampled optima shares **42.1 edges and 84.5 nodes** on TSPA, and **41.1 edges and
79.6 nodes** on TSPB. The two instances therefore differ in how concentrated the optima are: TSPA optima
agree on more selected nodes, while TSPB optima are more diverse in node selection. Both share fewer than
half of the 100 edges on average, so their routing differs substantially even when many nodes are common.

### 4.2 Similarity summary and the 12 correlations

The table gives, for every version and measure, the distribution of the similarity values and the
correlation with the objective.

| Instance | Similarity version | Measure | n | Min | Median | Mean | Max | Pearson r | r² | Spearman |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TSPA.csv | average | common edges | 1,000 | 36.01 | 42.21 | 42.11 | 47.51 | **−0.7259** | 0.527 | −0.7063 |
| TSPA.csv | average | common nodes | 1,000 | 80.52 | 84.61 | 84.49 | 87.50 | **−0.6563** | 0.431 | −0.6222 |
| TSPA.csv | best sample | common edges | 999 | 30 | 47 | 47.01 | 64 | **−0.5646** | 0.319 | −0.5423 |
| TSPA.csv | best sample | common nodes | 999 | 79 | 87 | 86.64 | 93 | **−0.5835** | 0.340 | −0.5534 |
| TSPA.csv | best method (ILS) | common edges | 1,000 | 36 | 50 | 50.73 | 73 | **−0.6268** | 0.393 | −0.6127 |
| TSPA.csv | best method (ILS) | common nodes | 1,000 | 79 | 87 | 87.24 | 94 | **−0.7280** | 0.530 | −0.7097 |
| TSPB.csv | average | common edges | 1,000 | 33.87 | 41.08 | 41.13 | 46.96 | **−0.7349** | 0.540 | −0.7270 |
| TSPB.csv | average | common nodes | 1,000 | 74.41 | 79.65 | 79.57 | 83.36 | **−0.6731** | 0.453 | −0.6489 |
| TSPB.csv | best sample | common edges | 999 | 29 | 45 | 45.41 | 61 | **−0.4963** | 0.246 | −0.4984 |
| TSPB.csv | best sample | common nodes | 999 | 74 | 82 | 82.30 | 89 | **−0.5540** | 0.307 | −0.5394 |
| TSPB.csv | best method (ILS) | common edges | 1,000 | 35 | 49 | 49.02 | 72 | **−0.6207** | 0.385 | −0.5965 |
| TSPB.csv | best method (ILS) | common nodes | 1,000 | 74 | 83 | 82.48 | 91 | **−0.6603** | 0.436 | −0.6218 |

All twelve coefficients are **negative**, between `−0.4963` and `−0.7349`, and every Spearman
coefficient is within about `0.04` of the corresponding Pearson coefficient. This agreement is consistent with a broadly monotone relationship, although it does not rule out an
influence from extreme points. The coefficient of determination ranges from 0.246 to
0.540: similarity explains between a quarter and slightly more than half of the objective variance.

### 4.3 Strength of the correlation

The coefficients fall into a clear order:

1. **Average similarity is the most consistently strong version.** Its edges version gives the highest
   coefficient on TSPB (`−0.7349`) and the second highest on TSPA (`−0.7259`, just behind `−0.7280` for
   the ILS-reference nodes); its nodes version is slightly weaker (`−0.6563` and `−0.6731`). Since the
   average is taken over 999 partners, this version is the most robust measure of how central an optimum
   is in the sample.
2. **The ILS reference is almost as strong, and for nodes it is the strongest single coefficient on
   TSPA** (`−0.7280`). Its edges coefficients are `−0.6268` (TSPA) and `−0.6207` (TSPB). Using a genuinely
   good solution from a stronger method therefore preserves most of the signal.
3. **The best of the 1,000 is the weakest reference.** Its coefficients are `−0.5646` / `−0.5835` on TSPA
   and `−0.4963` / `−0.5540` on TSPB. The best sample is better than the other samples, but it is still a
   random-start local optimum, and a single such point is a noisier anchor than either the population
   average or the ILS reference.

The difference between the best-sample and best-method versions is the most important practical result:
on TSPA, replacing the best sample (edges) by the ILS reference raises `|r|` from 0.565 to 0.627; on
TSPB it rises from 0.496 to 0.621. On the node measure the corresponding rises are 0.584 to 0.728 (TSPA)
and 0.554 to 0.660 (TSPB). In these two comparisons, the ILS reference gives a stronger correlation; more reference solutions
would be needed to establish whether that pattern generalizes.

The two measures split by version. For **average** similarity, the edge measure is stronger on both
instances (`−0.726` vs `−0.656` on TSPA, `−0.735` vs `−0.673` on TSPB). For similarity to a **single good
solution**, the node measure is stronger on both instances, and the effect is largest for the ILS
reference (`−0.728` vs `−0.627` on TSPA, `−0.660` vs `−0.621` on TSPB). This is consistent with the
reference's composition: 61–70% of its objective is node cost, and a good solution's **selection** of
cheap nodes is its most transferable property. Edge sharing, by contrast, is the better summary of the
overall placement of an optimum in the population.

### 4.4 Effect sizes by objective quartile

Correlations describe the whole cloud; the table below shows the same effect as a concrete contrast. For
each version and measure, it gives the mean similarity of the best quarter of the objectives and of the
worst quarter.

| Instance | Version | Measure | Best objective quartile | Worst objective quartile | Difference |
|---|---|---|---:|---:|---:|
| TSPA.csv | average | edges | 43.87 | 40.34 | 3.53 |
| TSPA.csv | average | nodes | 85.33 | 83.46 | 1.87 |
| TSPA.csv | best sample | edges | 50.68 | 43.63 | 7.05 |
| TSPA.csv | best sample | nodes | 88.31 | 84.79 | 3.52 |
| TSPA.csv | best method | edges | 55.58 | 46.46 | 9.12 |
| TSPA.csv | best method | nodes | 89.40 | 84.98 | 4.42 |
| TSPB.csv | average | edges | 43.03 | 39.32 | 3.71 |
| TSPB.csv | average | nodes | 80.62 | 78.26 | 2.36 |
| TSPB.csv | best sample | edges | 48.86 | 42.32 | 6.54 |
| TSPB.csv | best sample | nodes | 84.18 | 80.24 | 3.94 |
| TSPB.csv | best method | edges | 53.86 | 45.21 | 8.66 |
| TSPB.csv | best method | nodes | 84.82 | 80.05 | 4.77 |

The gradients are consistent in sign and direction. On TSPA the best quarter of the sample shares on
average 3.5 more edges with the other optima than the worst quarter, and 4.4 more nodes with the ILS
reference. On TSPB the corresponding contrasts are 3.7 and 4.8. The single-reference versions show
larger contrasts because they are measured in counts against one fixed point (up to 9.1 edges), while
the average versions are smoothed by averaging over 999 partners. In every row, a better objective goes
with a genuinely higher similarity; the effect is not a few-percent artefact.

### 4.5 The reference is central, not an outlier

A good solution could in principle be far from every random-start optimum, which would make the
similarity-to-reference version a measure of isolation rather than quality. The data show the opposite:

| Instance | Quantity | Average sample–sample | Sample–reference | Best sample–sample |
|---|---|---:|---:|---:|
| TSPA.csv | common edges | 42.11 | 50.73 | 47.01 |
| TSPA.csv | common nodes | 84.49 | 87.24 | 86.64 |
| TSPB.csv | common edges | 41.13 | 49.02 | 45.41 |
| TSPB.csv | common nodes | 79.57 | 82.48 | 82.30 |

The ILS reference shares **more** structure with the 1,000 optima than a typical sample does with the
rest of the sample: 50.7 vs 42.1 edges on TSPA and 49.0 vs 41.1 on TSPB. The best sample is also central,
but less so than the ILS reference. This suggests that the references share substantial structure with the sampled optima, consistent with
a big-valley picture. It does not establish their position relative to all local optima.

### 4.6 Do the three versions measure the same thing?

The three similarity vectors are positively correlated but not interchangeable. The table gives the
Pearson correlation between versions for the same instance and measure (pairs involving the best-sample
version use 999 points; average versus best method uses all 1,000).

| Instance | Measure | Average vs best sample | Average vs best method | Best sample vs best method |
|---|---|---:|---:|---:|
| TSPA.csv | common edges | 0.581 | 0.694 | 0.680 |
| TSPA.csv | common nodes | 0.646 | 0.676 | 0.697 |
| TSPB.csv | common edges | 0.540 | 0.666 | 0.456 |
| TSPB.csv | common nodes | 0.621 | 0.652 | 0.556 |

The average and ILS-reference versions agree most strongly (0.65–0.69). The best-sample version is the
least related to the others, especially on TSPB (0.456 against the reference for edges). This is another
way to see that the best of 1,000 random starts is a noisy anchor: its similarity ordering is only
partly the same as the ordering produced by the population average or by the stronger ILS solution.

### 4.7 TSPA against TSPB

Both instances show the same qualitative picture, but the quantities differ:

* The TSPA sample is denser: the average pair shares 84.5 nodes, against 79.6 on TSPB. TSPA optima also
  lie closer to the ILS reference (87.2 shared nodes against 82.5).
* Nevertheless the ILS reference is relatively further ahead on TSPB: it is 1.84% below the best sample
  on TSPA and 3.80% below it on TSPB, and 6.2% / 8.5% below the sample means. TSPB's local optima are
  more scattered around a reference that is still substantially better.
* The correlations are of similar strength, with the average edges version slightly stronger on TSPB
  (`−0.735` vs `−0.726`). The weakest coefficient on TSPA is the best-sample edges version (`−0.565`);
  on TSPB it is also the best-sample edges version (`−0.496`). The ranking of the versions is therefore
  stable across the two instances even though the absolute spatial concentration differs.

The sampled TSPA optima therefore share more structure and are closer to their reference than the
sampled TSPB optima. These similarities alone do not establish which landscape is more convex or rugged. Both landscapes
still show the global-convexity signal: lower objectives go with higher similarity in all 12 charts.

### 4.8 The 12 charts

#### Average similarity to all other local optima

Average common edges. TSPA: `r = −0.7259`, `n = 1000`. TSPB: `r = −0.7349`, `n = 1000`. The best
objectives have the highest average edge sharing on both instances.

![Average common edges — TSPA](report/figures_task8/average_similarity_common_edges_TSPA.png)

![Average common edges — TSPB](report/figures_task8/average_similarity_common_edges_TSPB.png)

Average common selected nodes. TSPA: `r = −0.6563`, `n = 1000`. TSPB: `r = −0.6731`, `n = 1000`.

![Average common nodes — TSPA](report/figures_task8/average_similarity_common_nodes_TSPA.png)

![Average common nodes — TSPB](report/figures_task8/average_similarity_common_nodes_TSPB.png)

#### Similarity to the best of the 1,000 local optima

The best sample itself is omitted, so `n = 999`. Common edges: TSPA `r = −0.5646`, TSPB
`r = −0.4963`. Common nodes: TSPA `r = −0.5835`, TSPB `r = −0.5540`. The clouds are visibly looser than
for the average version, especially on TSPB.

![Similarity to best sample, common edges — TSPA](report/figures_task8/similarity_to_best_local_optimum_common_edges_TSPA.png)

![Similarity to best sample, common edges — TSPB](report/figures_task8/similarity_to_best_local_optimum_common_edges_TSPB.png)

![Similarity to best sample, common nodes — TSPA](report/figures_task8/similarity_to_best_local_optimum_common_nodes_TSPA.png)

![Similarity to best sample, common nodes — TSPB](report/figures_task8/similarity_to_best_local_optimum_common_nodes_TSPB.png)

#### Similarity to the best prior method (ILS reference)

All 1,000 points are used; the reference is not in the sample. Common edges: TSPA `r = −0.6268`,
TSPB `r = −0.6207`. Common nodes: TSPA `r = −0.7280`, TSPB `r = −0.6603`. The node charts are the
strongest of the single-reference versions, consistent with the large node-cost share of the objective.

![Similarity to best method, common edges — TSPA](report/figures_task8/similarity_to_best_method_common_edges_TSPA.png)

![Similarity to best method, common edges — TSPB](report/figures_task8/similarity_to_best_method_common_edges_TSPB.png)

![Similarity to best method, common nodes — TSPA](report/figures_task8/similarity_to_best_method_common_nodes_TSPA.png)

![Similarity to best method, common nodes — TSPB](report/figures_task8/similarity_to_best_method_common_nodes_TSPB.png)

### 4.9 Is the landscape globally convex?

The results provide **evidence consistent with a big valley**: all twelve correlations are negative, most
of them are moderate to strong, and the rank correlations agree. They do not prove global convexity. Better local optima are systematically more similar
to the other local optima and to the ILS reference. The references share more edges and nodes with the sample than the average sample does. This is
consistent with a big-valley structure in the sampled population.

The relation is not deterministic. Similarity explains 25–54% of the objective variance, and the charts
contain both good solutions with below-average similarity and poor solutions with high similarity. A
single similarity coordinate is therefore a **partial** guide: it identifies the region where good
solutions are likely, but it cannot rank two solutions reliably. The strength also depends on the
reference: the population average and the strong ILS solution are clearly better anchors than the best
of the 1,000 random-start optima.

## 5. Solution checker

Task 8 introduces no new solver output beyond the reference solution; the 1,000 sampled local optima are
analysed internally and only their similarity statistics are exported. We checked the two solutions that
are stored as tours — the TSPA and TSPB ILS references — with the course-provided
**`Solution checker.xlsx`** through `tools/check_with_excel.py`. The script pastes the tour into
`F3:F102`, closes the cycle, calls `calculateAll()` and reads the node cost (`I2`), the tour length
(`J2`) and the objective (`K2`) from the workbook itself.

| Instance | Solution | Feasible | Objective matches | Components match |
|---|---|---|---:|---:|
| TSPA.csv | best of 20 ILS | yes (100 distinct ids) | 71,484 = 71,484 | 21,301 + 50,183 |
| TSPB.csv | best of 20 ILS | yes (100 distinct ids) | 48,150 = 48,150 | 18,783 + 29,367 |

Both reference tours are feasible and both objectives and components match the Go solver exactly; there
are **0 failures**. The per-run record is in `report/excel_check_task8.json`. The 2,000 sampled optima
are validated for feasibility by `task8.Analyze` (`validTour`: exactly `M` distinct in-range nodes) and
their objectives are computed by `solver.Objective` from the generated tours, but their tours are not
part of the exported JSON, so the workbook check cannot be repeated on them without regenerating the
sample. The similarity counts, objectives and correlation table in this report are computed directly
from that exported JSON by `tools/make_report_task8.py`.

## 6. Source code

| File | Contents |
|---|---|
| `task8/task8.go` | `Dataset` / `LocalOptimum`, compact cycle representation, `commonCounts`, `Analyze`, `sampleOptima`, `fillSimilarities`, `validTour` |
| `cmd/task8/main.go` | command line (`-instances`, `-samples`, `-reference-runs`, `-msls-starts`, `-json`), the ILS reference construction and the JSON export |
| `task1/strategies.go` | `RandomSolution`, the random starting solutions (seed = run index) |
| `task5/task5.go` | `ImprovePathLM`, the steepest local search with the list of improving moves |
| `task6/task6.go`, `task6/strategies.go` | `MSLS`, `ILS` and the perturbation used to build the reference |
| `solver/problem.go`, `solver/solver.go` | instance loading, objective components, the `Strategy` interface and the benchmark loop |
| `tools/make_report_task8.py` | the 12 charts, the Pearson table and the correlation CSV |
| `tools/make_task8_reference_check.py` | extracts the two reference tours into the runs JSON accepted by the course checker |
| `tools/oeviz.py` | shared plotting theme and instance helpers |
| `tools/check_with_excel.py` | drives `Solution checker.xlsx` through LibreOffice/UNO |

The analysis is one function, `Analyze` in `task8/task8.go`. It samples the optima with
`sampleOptima`, then `fillSimilarities` computes the three versions. Pairwise similarities are computed
once per unordered pair and added to both totals, so the average version costs `K(K−1)/2` comparisons
instead of `K²`. Each comparison is `O(M)`; with `K = 1,000` and `M = 100` this is about 50 million
node/edge checks per instance, which is negligible in Go.

## 7. Conclusions

1. **All 12 correlations are negative.** The coefficients range from `−0.496` to `−0.735`, and the
   Spearman coefficients agree to within 0.04. Better local optima are more similar to the rest of the
   population and to the ILS reference. The landscape shows the **big-valley / global-convexity** signal
   on both instances.
2. **Average similarity is the most consistently strong version**, with common edges giving `−0.7259` on
   TSPA and `−0.7349` on TSPB (the second value is the highest coefficient in the study). Averaging over
   999 partners reduces dependence on any one partner in this sample.
3. **In these experiments, the ILS reference is a better anchor than the best of the sample.** The ILS reference
   gives `|r|` of 0.621–0.728, while the best of the 1,000 random-start optima gives only 0.496–0.584.
   The best random-start optimum is better than the other samples, but it is still a weak local optimum
   and a noisy single point.
4. **The measures split by version.** Common edges are the better measure for average similarity
   (`−0.726` / `−0.735` against `−0.656` / `−0.673` for nodes). Common nodes are the better measure for
   similarity to one good solution, especially the ILS reference (`−0.728` / `−0.660` against `−0.627` /
   `−0.621` for edges). This matches the objective composition: node cost is 61–70% of the objective, so
   sharing the reference's cheap nodes is highly informative, while edge sharing captures the overall
   population structure.
5. **The effect is real but partial.** Similarity explains 25–54% of the objective variance. Against the
   population average, the best objective quartile shares 3.5–3.7 more edges and 1.9–2.4 more nodes than
   the worst quartile; against the ILS reference the node gap is 4.4–4.8 and the edge gap 8.7–9.1. But a
   single similarity coordinate cannot rank two solutions reliably; the charts contain clear exceptions
   in both directions.
6. **The references share substantial structure with the sample.** The ILS reference shares on average 50.7 edges and 87.2
   nodes with the TSPA sample (49.0 / 82.5 on TSPB), more than the average sample–sample similarity
   (42.1 / 84.5 on TSPA, 41.1 / 79.6 on TSPB). This is consistent with the reference lying near the sampled population; it does not establish its
   position relative to all local optima.
7. **The sampled TSPB optima are more diverse in node selection.** Its optima share fewer nodes on average (79.6 vs 84.5) and are
   farther from the ILS reference (82.5 vs 87.2 shared nodes), while the reference's relative objective
   advantage is larger (3.80% vs 1.84% below the best sample). Both instances show negative correlations, consistent with a big-valley signal; these measurements alone
   do not establish relative ruggedness.
8. **Consistency with the earlier reports.** Report 7 found that the best ILS and LNS tours share 96–97
   nodes and 83–85 edges with each other. Two average random-start optima share a comparable fraction of
   nodes (84.5 on TSPA, 79.6 on TSPB) but only 41–42 edges. The strong methods converge to a compact,
   high-quality region of the landscape, and the edge measure in particular is much higher between them
   than between random-start optima — exactly what the negative fitness–similarity correlations describe.
9. **Practical implication.** Similarity to a high-quality solution or to the population average can be
   used as a partial guide for selection or for choosing promising starting points, but it should not be
   the only criterion. The population average and the ILS reference gave stronger correlations than the best sample here;
   further experiments would be needed to compare anchors more generally.
10. **Limitations.** The study uses one local search (the Task 5 LM steepest search), two instances and
    the task's fixed sample size of 1,000. The reference depends on the time budget and therefore on the
    machine. The sampled tours are not exported, so only the two reference tours could be re-checked
    with the workbook. Similarity is measured as raw counts, not normalized by the maximum, and no
    clustering analysis was performed; a clustering of the optima would be a natural next step to test
    whether the big valley contains several sub-basins.
