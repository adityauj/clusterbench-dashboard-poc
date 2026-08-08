# Correlation, Timeline, Powercap & Interconnect — Design Spec

Date: 2026-08-07
Status: approved

## Purpose

The 2026-08-06 spec built the multi-page foundation and one page (Node), and
deferred the remaining four to "their own specs". This is that spec, for all
four at once: the foundation is settled and tested, so what is left is four
page bodies plus four small, additive foundation extensions.

Binding on every decision below: **the dataset grows**. No cap level,
partition, benchmark, node or metric range may be written as a literal. Every
list is read from the database at query time.

## Foundation extensions

Four additions, all additive. Nothing existing changes shape.

| file | change |
|---|---|
| `db.py` | `PAIR_ROWS` predicate; `pairs_only=` on `get_partitions` / `get_benchmarks` |
| `filters.py` | `Spec.power_cap`, `Spec.top_x`, `Spec.pairs_only`; the two new widgets; `POWER_CAP_KEY` / `TOP_X_KEY` |
| `stats.py` | `rank_by_fluctuation`, `rank_by_deviation` — pure ranking helpers |
| `pairs.py` | **new** — splits a comma-joined `node_name` into its two endpoints |
| `charts.py` | `build_correlation_heatmap`, `build_scatter`, `build_ranking`, `build_cap_violin`, `build_multi_node_timeline` |

`get_rows` is unchanged: it already accepts `power_caps` and already returns
both cap columns, exactly as the previous spec provisioned.

### Filter matrix, now binding

| page | cap_mode | widgets | required | cardinality |
|---|---|---|---|---|
| Histograms | no_cap | Partition, Benchmark, dates | Partition, Benchmark | multi |
| Node | no_cap | Partition, Node, Benchmark, dates | all three | all single |
| Correlation | no_cap | Partition, Node, Benchmark, dates | Partition, Benchmark | Partition/Benchmark single, Node multi |
| Timeline | no_cap | Partition, Benchmark, dates, Top X | Partition, Benchmark | both single |
| Powercap | capped | Partition, Node, Benchmark, Powercap, dates | Partition, Benchmark | Partition/Benchmark single, Node/Powercap multi |
| Interconnect | no_cap | Partition, Benchmark, dates, Top X | Partition, Benchmark | both single |

Correlation, Timeline and Powercap are single-select on Partition and Benchmark
for the reason already settled twice: `benchmark_score` has no common scale
across benchmarks (HPL median 3,811 vs STREAM 305), so pooling them produces a
statistic that ranks by which benchmark ran. That argument binds a correlation
coefficient, a dispersion ranking and a cap sweep just as it binds the Node
page. Node stays multi where it appears, because narrowing to a subset of nodes
is a refinement of one comparable population, not a pooling of two.

## Interconnect is not a matrix

Measured 2026-08-07 over the uncapped slice, splitting `node_name` on its comma:

| partition | rows | pairs | nodes | grid density |
|---|---|---|---|---|
| multinode | 1,241 | 1,060 | 977 | 0.111% |
| cpu | 607 | 290 | 305 | 0.312% |
| h100 | 109 | 90 | 91 | 1.087% |
| a40 | 46 | 38 | 43 | 2.055% |
| spr1tb | 34 | 31 | 41 | 1.844% |
| a100 | 19 | 18 | 35 | 1.469% |
| spr2tb | 5 | 5 | 8 | 7.812% |

Pairs ≈ node count: each node has roughly two measured partners. This is a
sparse graph, not a matrix, and grid area grows with the square of the node
count while measured pairs grow linearly — so a heatmap gets emptier as the
cluster grows. **Rejected: any grid, restricted axes or not.**

Also measured, and load-bearing below: every OSU row is exactly two
comma-separated tokens; no pair appears in both directions (0 reverse
duplicates); there are no self-pairs; a pair is measured 1–5 times.

The page therefore draws two rankings per metric:

- **Pairs** — one horizontal bar per link.
- **Nodes** — one bar per node, over the links that node participates in on
  either side.

### Both rank by deviation from the partition median

Not by "worst first". Polarity is not uniform across the metric list: a low
`benchmark_score` is bad, a low `temperature_c` is not, and the page renders
every metric. `|median − partition median|`, descending, is the only
metric-agnostic ranking, and it surfaces both ends — an unusually slow link and
an unusually fast one are both worth seeing. Each bar is labelled with the
**signed** deviation, so direction is on screen even though the sort ignores it.

### The page finds its own benchmarks

Interconnect is the OSU page in practice, but `"OSU"` is not written anywhere.
`Spec.pairs_only` routes the Partition and Benchmark option lookups through
`node_name LIKE '%,%'`, so the page offers exactly the partitions and
benchmarks that actually report node pairs. A second pair-reporting benchmark
would appear on its own; `preempt`, which has no OSU rows, correctly never
appears.

## Timeline ranks by fluctuation percentage

The 2026-08-06 spec recorded a three-way contradiction — "highest standard
deviation", "distance from the mean", "distance from the median" — and required
this spec to pick one. **Picked: fluctuation percentage**, the
`max(median − min, max − median) / median × 100` that `stats.metric_stats`
already returns and the histograms already display. It is scale-free, so it
stays comparable across metrics; it reuses tested code rather than adding a
fourth definition of "spread"; and it ranks by worst excursion, which is the
regression question the page exists to answer.

### A node needs three readings to be ranked

Runs per node, measured 2026-08-07, range from 1 (widespread on `cpu`,
`multinode` and every OSU partition) to 2,430 (`spr2tb`). Over a single reading
the fluctuation is exactly 0 — not "stable", but "never measured twice" — and
those nodes would sort to the bottom of the ranking as if they were the most
reliable in the partition. Over two it is half the range and says almost
nothing. Nodes with fewer than `MIN_RANK_SAMPLES = 3` non-zero readings are
excluded from the ranking and their count is captioned, rather than being
silently dropped or silently ranked.

### Clicking a bar opens that node

The ranking answers "which node", and the Node page answers "why". The bar's
category label is the node name, so the handoff is
`filters.seed(partition, node, benchmark)` then `st.switch_page`. This is what
`filters.seed()` was written for in the previous round; it has had no caller
until now.

## Correlation

Metrics are `metrics.METRICS + [metrics.UPTIME]` — six. Uptime is a property of
the node rather than a result of the benchmark, which is why it was exported
separately and why only this page appends it.

**Zeros.** Settled by the previous spec and restated because it drives every
cell: points are a chart, so zeros plot; *r* is a statistic, so it is computed
over rows where **both** metrics are non-zero. A metric that is constant across
the selection has no variance and no defined correlation — its heatmap cell and
its scatter panel both read **"No data"**, never a blank and never an empty
plot.

That case is common, not exotic. Measured 2026-08-07 over the uncapped slice:
`total_power_mem_w` is entirely zero on 17 of the 22 (partition, benchmark)
combinations, `temperature_c` on 8, and `benchmark_score` on `a100`/`h100` OSU.

**Normalising both axes to 0–1** is a requirement carried forward, and it is
what puts the scatter panels on a shared scale. Pearson's *r* is invariant
under linear rescaling, so the normalisation changes the axes and not the
coefficients.

**Rendering.** One heatmap over all six metrics, then one scatter panel per
unordered metric pair (15), three to a row. Panels use `Scattergl`: a wide
selection is 17.5k rows, and 15 SVG panels of that is a quarter of a million
DOM nodes.

The heatmap uses a **diverging** RdBu scale centred on 0, the one deliberate
departure from viridis in this dashboard. Viridis is sequential and would render
*r* = −1 and *r* = +1 as merely "two different colours" when they are opposite
findings.

## Powercap

`cap_mode="capped"`, so the option lists offer only what the sweep covers
(2026-08-07: `h100` and `preempt`, `GPU_DGEMM` and `GPU_STREAM`, caps 200–700,
four nodes each — and the sweep is expected to widen, so all four lists are read
from the database).

**The uncapped reference is a second query.** A cap sweep without its baseline
cannot answer "how much did capping cost", but the uncapped rows are by
definition outside `CAPPED`. So the page issues `get_rows("capped", …)` and
`get_rows("no_cap", …)` over the same partition and benchmark, and concatenates
them with a `_cap` column: the row's `gpu_power_cap` for the sweep, `0` for the
reference, rendered on the axis as **"uncapped"**. This is what the previous
spec meant by "`gpu_power_cap = 0` is available to the Powercap page as its no
cap reference column, but is not part of `CAPPED` itself".

**Violins, one per cap level**, per metric, two metrics to a row. A violin is a
distribution chart, so zeros stay in it, and `stats.zero_note` captions the
panel exactly as it does on Histograms and Node.

The Powercap widget is an optional multi-select that narrows the sweep levels
shown. The uncapped reference is always drawn and is not one of its options —
it is the baseline being compared against, not a level of the sweep.

## Navigation

`app.py` reaches its final six: Histograms, Node, Correlation, Timeline,
Powercap, Interconnect. Histograms stays the default landing page.

## Out of scope

- Any change to the cap predicates, the zero policy, the fluctuation formula or
  the light theme.
- `scheduler.db` stays unused.
- A metric selector. Every page renders the full metric list, and a metric with
  no readings says so; that is the established shape of this dashboard.
- Cross-partition comparison on Correlation, Timeline and Powercap — see the
  single-select argument above.

## Testing

Per the established discipline: AppTest integration tests per page, run against
the real `results.db`, with **every fixture value read from the database** and
no assertion pinned to a row count, a node name or a set of observed values.
Pure logic in `stats.py`, `pairs.py` and `charts.py` is unit-tested against
constructed frames, including the degenerate cases each new function has:
constant column, single sample, all-zero metric, a pair string that is not two
tokens, and a cap sweep with no uncapped reference rows.

`db.get_partitions("no_cap")` returning empty stays an assertion, never a skip —
it is the shape of the cap-predicate regression this project has already had.
