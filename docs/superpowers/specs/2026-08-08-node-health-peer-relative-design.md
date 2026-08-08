# Node Health — Peer-Relative Straggler Page — Design Spec

Date: 2026-08-08
Status: draft

## Purpose

The six pages built so far are all descriptive: a human picks a node, reads a
chart, and decides. None of them answers "which node should I look at first",
and with 1,335 nodes in `results.db` on 2026-08-08 that question cannot be
answered by paging through timelines.

This spec adds a seventh page, **Health**, whose output is a ranked worklist:
the nodes furthest from their peers, with enough columns beside each to say
*what kind* of far. Every other page is a drill-down. This is the list you
drill down from.

Binding on every decision below, as on every prior spec: **the dataset grows**.
No node count, partition, benchmark, cap level or metric range is written as a
literal. Every list is read from the database at query time.

## Why peer-relative rather than absolute

`benchmark_score` has no meaning across benchmarks — HPL's median is 3,811 and
STREAM's is 305 — and no fixed "good" value within one. A node is slow only
relative to the nodes it sits beside, running the same benchmark, at the same
time. Normalising against that cohort is what makes a single number comparable
across the whole page.

It also disposes of two confounds for free. Fleet-wide drift over the 350 days
of data and diurnal ambient-temperature variation both move every node in a
cohort together, so they cancel in a within-cohort comparison rather than
needing to be modelled.

## Scope

In scope: one new page, one new pure-analysis module, one query, one table.

Explicitly **not** in scope, each deferred to its own spec:

- Change-point detection (*when* a node stepped down). Needs dense per-node
  time series; only spr2tb, singlenode, h100 and preempt qualify.
- Rack/slot spatial aggregation.
- Job-level straggler attribution across the 7,537 multi-node jobs.
- Node fingerprint clustering.
- Uptime/aging analysis.

## Sequencing

The package layout refactor (`2026-08-08-package-layout-refactor-design.md`)
is approved and moves the nine root modules into `data/`, `analysis/` and
`ui/`. This spec originally required that refactor to land first, and named
its paths accordingly.

**Reversed 2026-08-08, while writing the implementation plan.** The refactor
is approved but unstarted, and blocking a feature on an unstarted refactor
costs more than adding one file to that refactor's move list. Paths below are
written in the layout that exists today, with `health.py` at the root. The
plan carries the mapping to the package layout, which is a mechanical rename
in either direction.

## The statistic

### Unit of observation

One observation is one **(node, `epoch_timestamp`)** pair — a run.

GPU benchmarks store one row per `gpu_id`, so a node emits 4 or 8 rows per
timestamp. Those collapse to their median first. Without that collapse an
8-GPU node would carry twice the weight of a 4-GPU one in every cohort
statistic, which is a property of the hardware inventory, not of health.

### Robust z

One z, computed **per run**:

```
z = (run_value - cohort_center) / cohort_scale

cohort_center = median over peer nodes of (that peer's median in the window)
cohort_scale  = 1.4826 * median over peer nodes of (that peer's own MAD
                                                   across its runs in the window)
```

MAD rather than standard deviation, and median rather than mean, throughout:
the population being summarised is the one this page exists to find outliers
in, and a single dead node drags a mean and inflates a standard deviation
enough to hide itself. The 1.4826 factor makes the scale match a standard
deviation for normally distributed data, so a threshold of 2.5 keeps its
familiar meaning.

#### Why the center and the scale are drawn from different things

The center is a **between-node** quantity — where the peer group sits. The
scale is a **within-node** quantity — how much a single node's runs normally
move. That asymmetry is deliberate, and two properties of the data force it.

**A run must be scaled by run-level spread.** The value being scored is one
run. Dividing it by the spread of peer *node medians* would divide run-level
noise by a between-node quantity that is systematically smaller, inflating
every z on the page.

**Between-node spread collapses on homogeneous hardware.** A partition of
identically-configured nodes has nearly identical node medians, so their MAD
approaches zero and every trivial deviation reads as an enormous z. It is
exactly zero whenever a metric reads all-zero, which happens here. Within-node
run spread does not have that failure mode: it is bounded below by real
measurement noise.

A peer node contributing only **one** run in the window has no within-node MAD.
It still contributes its value to the center; it contributes nothing to the
scale. Both counts are reported.

### Cohort membership

The cohort for a run is every **other** node's runs of the same
`(partition, benchmark)` inside the applicable window.

Two properties of that sentence are load-bearing:

- **Leave-one-out.** A node compared against a cohort containing itself is
  pulled toward its own value. With cohorts as small as the 15-node spr2tb
  partition that bias is not negligible.
- **One contribution per peer node, not per peer row** — which is why both
  the center and the scale are medians *over peer nodes* rather than over
  pooled rows. Within-cohort run counts are mild almost everywhere (a ratio
  of 2.0 or less between the busiest node and the cohort median for every
  partition/benchmark except one), but on spr2tb one node held 2,429 runs
  against a cohort median of 15 on 2026-08-08. Pooling rows would let that one
  node define the center that the other fourteen are judged against.

### Cohort window — two modes

A radio control, `Cohort`, with two settings. The active mode's name appears
in the caption and in every z column header, so the two numbers are never read
as one.

| Mode | Window |
|---|---|
| **Pooled** | Every run of the (partition, benchmark) inside the date filter. |
| **Bucketed** | Only runs in the same time bucket as the run being scored. |

Bucketed starts at 7 days. If a bucket holds fewer than `MIN_PEERS` distinct
peer nodes it widens — 7d, 30d, 90d, then the whole filtered range — and the
width actually used is disclosed per row. A partition like spr1tb, with 46
nodes averaging ~14 runs each over 350 days, will routinely land on a widened
bucket; that is a disclosure, not a failure.

Pooled is the simpler statistic and the one to reach for when the date filter
already narrows to a period of interest. Bucketed is the one that survives
fleet drift and seasonality.

### Direction

The metric list has no shared polarity, so "worse" is defined per metric:

| Metric | Worse is | Flagged when |
|---|---|---|
| `benchmark_score` | lower | `z <= -T` |
| `avg_freq_mhz` | lower | `z <= -T` |
| `temperature_c` | higher | `z >= +T` |
| `total_power_w` | either | `abs(z) >= T` |
| `total_power_mem_w` | either | `abs(z) >= T` |

Power is two-sided because neither direction is inherently bad on its own: a
node drawing far less than its peers is as suspicious as one drawing far more,
and which of the two is a fault is decided by reading it beside the score.

The table displays the **signed** z, because the sign is what tells the reader
which way the node is unusual. Sorting and flagging apply the direction rule.

`T = 2.5`, a named constant.

### Degenerate cases, all real in this data

- **`cohort_scale == 0`.** Every peer node's runs identical, or the metric
  reads all-zero. Reachable today: `temperature_c` reads 0 on roughly half of
  baseline rows and whole partition/benchmark combinations read all-zero. The
  cell renders `no spread`; it never renders `inf` and never participates in a
  ranking.
- **Fewer than `MIN_PEERS` peer nodes.** The row shows `insufficient peers`,
  is counted, and is excluded from the ranking rather than ranked on noise.
  `MIN_PEERS = 8`, counted after leave-one-out.
- **No peer node has more than one run in the window**, so the scale has no
  contributors even though the center does. Same treatment as
  `cohort_scale == 0`.

Both states follow the precedent already set by `MIN_RANK_SAMPLES` in
`analysis/stats.py`: a group that cannot support the statistic is excluded and
disclosed, never silently ranked at a value that sorts it somewhere flattering.

One consequence to state plainly rather than let a reader file as a bug:
**the `singlenode` partition has three nodes and will always read
`insufficient peers`.** Peer-relative health is not defined for a population
of two peers, and the page says so instead of producing a number.

### Relationship to `rank_by_deviation`

`analysis/stats.py` already ranks groups by distance from an overall median.
It is not this. It has no scale in its denominator, so it cannot be compared
across metrics; it has no cohort window; and it ranks node medians rather than
runs. It stays exactly as it is, serving the Timeline page. The new module
does not call it and does not replace it.

## Persistence

The point of the page is to separate a node that is chronically bad from one
that had a bad afternoon.

- Window: a node's **last `N` runs**, `N = 10`.
- `bad / N` counts how many of those runs were flagged **on the sort metric
  only**. Five persistence counts per row would be noise; the reader is
  sorting by one metric and that is the one the count belongs to.
- A node with fewer than `N` runs shows `k/m` with its actual `m`. The
  denominator is never padded to `N`.

### Why run-count and not a fixed number of days

Cadence spreads over nearly two orders of magnitude — singlenode nodes have
806 runs each, multinode nodes 15, over the same 350 days. A 30-day window
would give the dense partitions hundreds of runs and the sparse ones zero or
one, and a node flagged on its single run in the window would read as `1/1`,
which is 100% and means nothing.

Run-count keeps the statistic well-defined everywhere. What it hides —
that a node's "last 10 runs" may stretch back nine months — is made visible
instead of assumed away:

- A **span** column prints the first and last date of the `N` runs counted.

### The displayed z

The z columns show the **median of that node's per-run z over the same last
`N` runs**. One window drives the z, the flag count and the span, so the three
numbers on a row always describe the same set of runs.

## Page

Nav position: seventh, after Interconnect.

`filters.Spec`:

```python
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    top_x=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)
```

Single-select on both, for the reason Timeline and Node already record:
pooling two benchmarks or two partitions produces a figure that describes
which benchmark ran, not how a node is behaving. That z is unitless and would
*permit* pooling is true and was considered; it was rejected because a node
would then occupy one row per benchmark, and a triage list whose primary key
is not the thing being triaged is harder to read, not easier.

Plus one page-local control: the `Cohort` radio (Pooled / Bucketed).

## Table

One row per node, `st.dataframe`, row count from the existing `top_x` control.

Default sort: `z score`, worst first under the direction rule. The sort metric
is what `bad / N` counts against, so changing the sort changes that column.
This is stated in the caption.

| Column | Contents |
|---|---|
| Node | node name; hand-off to the Node page is deferred, see below |
| z score | signed robust z, `benchmark_score` |
| z power | signed robust z, `total_power_w` |
| z mem power | signed robust z, `total_power_mem_w` |
| z freq | signed robust z, `avg_freq_mhz` |
| z temp | signed robust z, `temperature_c` |
| bad / N | flagged runs among the last N, on the sort metric |
| span | first and last date of those N runs |
| worst GPU | GPU id and its deviation from its own node's median |

Column headers carry the cohort mode. Cells render `no spread` or
`insufficient peers` where the statistic is undefined.

**`worst GPU` is present only when the selected benchmark emits `gpu_id`**,
and absent — not blank — otherwise. It reports deviation *within* the node,
not against the cohort: the question it answers is "is one of this node's GPUs
dragging the rest", which is a comparison against its siblings.

### Hand-off to the Node page

**Deferred to a follow-up, and deliberately not in the first implementation.**
Found while writing the plan: `st.dataframe` has no click-to-navigate event on
Streamlit 1.61. `on_select` yields the selected rows, not a click target, and
the hand-off pattern this repo already uses (`filters.clicked_category` in
`views/timeline.py`) reads a Plotly selection, which a dataframe does not
produce. Wiring it means choosing a mechanism — a row-selection handler, or a
severity bar chart beside the table — and that choice deserves its own
decision rather than being invented mid-task.

What follows is the constraint that mechanism will have to satisfy, recorded
now because it is the expensive part to rediscover.

Through the existing `filters.seed()`, exactly as `views/timeline.py` already
does it — **seeding the node only**, then `st.switch_page`.

This is not a stylistic choice. `seed()` documents that a page may only seed
keys whose widgets it does not itself render: Streamlit raises
`StreamlitAPIException` on any assignment to a session-state key after that
key's widget has been instantiated, and `render()` instantiates them at the
top of the page. Health renders Partition and Benchmark, so seeding either
would crash on the click that triggered the hand-off. It costs nothing —
those two keys are shared across pages and already hold the values the Node
page should inherit.

### Reading a row

Reading the row is the diagnosis the page exists to deliver. Low score with
low frequency and high temperature is thermal throttling. Low score at normal
frequency and normal temperature is not, and points at memory, interconnect or
silicon. That distinction comes free from columns already in the query.

## Inherited data policy

Nothing here revises a settled policy. Restated so the implementation does not
have to rediscover them:

- **Zeros are absent sensor readings stored as `0.0`.** Excluded from every
  median and MAD computed on this page, per the policy that already lives in
  `analysis/stats.py`. The excluded count is disclosed through the existing
  `zero_note`, and `zero_toggle` is honoured.
- **Baseline is `cap_mode="no_cap"`** — `(cpu IS NULL AND gpu IS NULL) OR
  (cpu = 0 AND gpu = 0)`. Capped runs are the Powercap page's subject and
  would show up here as fleet-wide stragglers that are working as configured.
- **`epoch_timestamp = 0` rows** follow the existing rule: included when no
  date bound is set, excluded once one is. Bucketed mode needs a timestamp, so
  those rows can only ever join a pooled cohort; the caption says so when any
  are present.
- **Date bounds are built with `tzinfo=timezone.utc`.** A naive
  `datetime.timestamp()` reads as host local time and makes row counts depend
  on the machine's timezone.
- **Metric values are never negative.** Confirmed 2026-08-06 and not expected
  to change.

## Modules

| file | change |
|---|---|
| `health.py` | **new** — `runs`, `per_node_stats`, `cohort_stats`, `bucket_index`, `score_runs`, `is_flagged`, `recent`, `persistence`, `worst_gpu`, `node_table`. Pure: no Streamlit, no Plotly, no database. |
| `stats.py` | unchanged |
| `db.py` | **unchanged** |
| `filters.py` | the `Cohort` radio and its key |
| `charts.py` | unchanged — the table is a `st.dataframe`, not a figure |
| `views/health.py` | **new** — the page body |

Bucketing, z and persistence are computed in Python rather than SQL. The
statistic is the part of this page most likely to be argued with and revised,
and in `health.py` it can be unit-tested directly against hand-built frames
with no database in the loop — the same separation `stats.py` already earns its
keep by having.

### `db.py` gains no query

An earlier draft of this spec called for a new query returning per-(node,
timestamp) medians, on the grounds that the GPU collapse is a large reduction
SQL should own. **Dropped 2026-08-08**, on three counts found while writing the
plan:

- `db.get_rows` already returns every column this page reads.
- Its docstring argues explicitly against per-page query shapes — "six per-page
  query functions would be six copies of one thing, and six places for the cap
  predicate to drift". A seventh would be the first exception, for a page with
  no unusual predicate.
- The reduction is not large in absolute terms. The biggest single (partition,
  benchmark) slice held roughly 15,000 rows on 2026-08-08. Collapsing that in
  pandas is imperceptible, and doing it in `health.runs` puts it where it can
  be tested without a database.

## Testing

Unit tests against `analysis/health.py` directly, with hand-built arrays:

- z of a value equal to `cohort_center` is 0; a value one `cohort_scale` away
  is 1.
- Leave-one-out: a node's own runs contribute to neither the center nor the
  scale of its own cohort.
- One contribution per peer node: a peer with 2,429 runs and a peer with 15
  move the center equally, and move the scale equally.
- The scale is drawn from within-node spread: two cohorts with identical node
  medians but different run-to-run spread produce different z for the same
  run value.
- A peer with exactly one run contributes to the center and not to the scale,
  and both contributor counts are reported.
- `cohort_scale == 0` returns the undefined state, not `inf` or a
  `ZeroDivisionError`.
- Fewer than `MIN_PEERS` peers returns the insufficient state and is counted.
- Bucket widening steps 7d → 30d → 90d → all and reports the width used.
- Direction: a low `benchmark_score` and a high `temperature_c` both flag; a
  low `temperature_c` does not.
- Persistence over fewer than `N` runs reports the real denominator.
- Zeros are excluded from both the cohort statistic and the node value.

App-level tests through `AppTest`, following the rule this repo has been
bitten by twice: **`.select()` and `.set_value()` on a value absent from a
widget's options silently do nothing and do not raise.** Every test pins its
selection (`assert at.selectbox(key=...).value == expected`) before asserting
anything downstream.

## Rejected

- **A composite health index.** One weighted number per node, ranked. The
  weights would be arbitrary and unjustifiable from the data, and collapsing
  the five z's destroys exactly the signature that names the cause.
- **One row per (node, GPU).** Direct, but the table's primary key would change
  with the benchmark selection — node for HPL and STREAM, node+GPU for
  GPU_DGEMM — and row counts would jump roughly 8x. The `worst GPU` column
  keeps the entity fixed and still surfaces the failing GPU.
- **Collapsing GPUs to a node median with no GPU column at all.** A single
  failing GPU out of eight barely moves the median; the failure mode the page
  most needs to see would be the one it hides.
- **Fleet-wide pooling across partitions and benchmarks.** Statistically legal
  once the values are unitless, and reconsidered here for that reason, but it
  puts a node on one row per benchmark. Recorded so the next reader knows it
  was weighed rather than overlooked.
- **A fixed-day persistence window.** See the cadence spread above.
- **Reusing `rank_by_deviation`.** Unscaled, cohort-free, and ranks node
  medians rather than runs.
