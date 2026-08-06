# Multi-Page Foundation & Node Page — Design Spec

Date: 2026-08-06
Status: approved

## Purpose

The dashboard is one page. It needs six: **Histograms** (today's Distributions,
renamed), **Node**, **Correlation**, **Timeline**, **Powercap**, **Interconnect**.

Each new page needs filters the current bar cannot express — a node, a power
cap, a Top-X count — and three of them need rows the current query layer
deliberately excludes. Building all six in one spec would mean one
implementation plan of forty-odd tasks whose foundation gets re-litigated on
every page.

So this spec covers **the foundation plus one page**. The Node page is the
proving ground: it is the only new page that exercises every part of the
foundation at once (a new filter widget, single-select cardinality, cascading
option lookups, and cross-page state seeding). The remaining four pages each get
their own spec, written against a foundation that is already settled and tested.

Out of scope, deferred to their own specs: Correlation, Timeline, Powercap,
Interconnect. One Timeline decision is made here anyway — see
[Timeline's Benchmark filter is single-select](#timelines-benchmark-filter-is-single-select) —
because the Node page's inbound handoff depends on it.

## Principle — the dataset grows

This is a live dashboard, not a one-off report. `results.db` gains rows over
time and gains nodes, partitions, benchmarks and power-cap levels over space.
The power-cap sweep in particular is expected to grow well past its current two
partitions and two benchmarks.

Two rules follow, and they bind every spec in this series:

- **Nothing in the design may depend on a row count, a node count, or a set of
  observed values.** Cap levels, partitions, benchmarks, nodes and metric ranges
  are read from the database at query time — `get_power_caps` rather than a
  literal `[200, 300, 400, 500, 600, 700]`, cascading option lookups rather than
  a hardcoded map of valid pairs, adaptive binning rather than a bin count
  chosen for today's sample sizes.
- **No test asserts an absolute count against the real `results.db`.** Tests
  assert structure (five charts render, the caption ends in `rows`, the option
  list is a subset of the partition's nodes) or assert exact counts only against
  the synthetic fixture database, whose contents the test controls.

Every count and every table in this document is **evidence gathered on
2026-08-06**, quoted to justify a decision. None of it is a contract, and none
of it may be read back as an invariant.

## Change 1 — The no-cap predicate is redefined

### What the data said on 2026-08-06

`results.db` holds 89,117 rows. The two cap columns are never mixed:

| `cpu_power_cap IS NULL` | `gpu_power_cap IS NULL` | rows |
|---|---|---|
| yes | yes | 44,904 |
| no | no | 44,213 |

Among the 44,213 non-NULL rows, `cpu_power_cap` is **always 0**. The only cap
that ever varies is `gpu_power_cap`, taking `0` (30,485 rows) or one of
`200, 300, 400, 500, 600, 700` (2,288 rows each). The 200–700 sweep exists only
for `h100` and `preempt`, only for `GPU_DGEMM` and `GPU_STREAM`, four nodes each.

Today's baseline filter is `cpu_power_cap IS NULL`. That treats the 30,485
`(0, 0)` rows as power-capped. They are not:

h100 / GPU_DGEMM, by cap value:

| `gpu_power_cap` | rows | median score | median power (W) |
|---|---|---|---|
| NULL | 964 | 53.0 | 498.3 |
| **0** | 1,023 | **52.9** | **498.6** |
| 200 | 572 | 45.7 | 398.4 |
| 300 | 572 | 45.7 | 398.4 |
| 400 | 572 | 46.2 | 399.0 |
| 500 | 572 | 52.4 | 498.4 |
| 600 | 572 | 52.7 | 498.4 |
| 700 | 572 | 52.7 | 498.4 |

Cap 0 draws full power and scores like an uncapped run. A genuine 0 W cap would
draw ~0 W and score ~0. Caps 200–400 visibly throttle; 500–700 sit above what
the part draws anyway, so they read as uncapped — consistent with 0 meaning
"no cap applied".

The two eras are also disjoint in time and identical in outcome:

| partition | benchmark | cap kind | rows | nodes | first | last | median score |
|---|---|---|---|---|---|---|---|
| multinode | HPL | NULL | 10,216 | 989 | 2025-08-22 | 2025-12-18 | 3811.73 |
| multinode | HPL | (0,0) | 7,316 | 991 | 2026-01-30 | 2026-08-05 | 3813.32 |
| spr2tb | STREAM | NULL | 4,976 | 15 | 2025-08-22 | 2026-01-07 | 438.03 |
| spr2tb | STREAM | (0,0) | 81 | 15 | 2026-01-30 | 2026-07-27 | 438.32 |
| cpu | HPL | (0,0) | 1,446 | 305 | 2026-06-28 | 2026-07-30 | 20175.00 |

No `(node_name, benchmark_name, epoch_timestamp)` key appears in both eras. Same
nodes, medians matching to four significant figures. The cap columns started
being written as `0` instead of left NULL around 2026-01-30.

### The decision

"Not power-capped" means **no cap was applied**, however the collector recorded
it:

```python
NO_CAP = ("((cpu_power_cap IS NULL AND gpu_power_cap IS NULL) "
          "OR (cpu_power_cap = 0 AND gpu_power_cap = 0))")
CAPPED = "(cpu_power_cap > 0 OR gpu_power_cap > 0)"
```

Both constants live in `db.py` and nowhere else. No page writes its own cap SQL.

Consequences, all intended:

- The no-cap slice takes in the whole zero-cap era, which is where all new data
  lands. Under the old predicate the dashboard would have shown progressively
  less of the database as time passed.
- The Partition dropdown gains **`cpu`**, which has no NULL-era rows at all and
  has therefore been invisible since the dashboard was built.
- Benchmarks gain **OSU**, which exists *only* at `(0, 0)`. Without this change
  the Interconnect page would have nothing to plot.
- **Existing Histograms charts will shift** once the zero-cap era is included.
  This is a deliberate correction, not a regression.
- `gpu_power_cap = 0` is available to the Powercap page as its "no cap"
  reference column, but is not part of `CAPPED` itself.

`CAPPED` tests both columns rather than `gpu_power_cap` alone (corrected
2026-08-07, during implementation). Only `gpu_power_cap` has ever varied, but a
predicate resting on that would drop a row capped on the CPU alone out of *both*
slices, making it invisible on every page with nothing to indicate it exists —
precisely the dependence on observed values the growth principle above forbids.
Written as a disjunction, the two modes partition the table exactly. Verified on
2026-08-07: zero rows fall outside both slices, zero rows fall inside both.

### Rows with `epoch_timestamp = 0` are unaffected

Every such row observed so far carries a non-zero `gpu_power_cap`, so the new
no-cap predicate still excludes them, and they coincide exactly with the rows
where `uptime_seconds = 0`. That coincidence is an observation, not a guarantee,
so the rule is enforced rather than assumed: `get_rows` keeps the existing
behaviour of including `epoch_timestamp = 0` when no date bound is set and
excluding it once one is, in **both** cap modes.

## Change 2 — One query function replaces `get_filtered_rows`

```python
db.get_rows(cap_mode, partitions, benchmarks, nodes=None,
            power_caps=None, date_from=None, date_to=None)
```

`cap_mode` is `"no_cap"` or `"capped"` and selects between the two constants
above. `nodes` and `power_caps` are optional and each append an `IN` clause when
present. The returned frame carries every column any page needs:

```
partition, node_name, benchmark_name, gpu_id, epoch_timestamp,
uptime_seconds, benchmark_score, avg_freq_mhz, total_power_w,
total_power_mem_w, temperature_c, cpu_power_cap, gpu_power_cap
```

Six per-page query functions would be six copies of one WHERE clause. One
function with optional arguments keeps the cap predicate, the `st.cache_data`
policy, and the UTC date-bound handling defined once. All of that logic moves
across from `get_filtered_rows` unchanged, including its comment explaining why
`tzinfo=timezone.utc` is mandatory.

`get_filtered_rows` is removed rather than kept as a wrapper — one caller exists
and it is being rewritten anyway.

## Change 3 — Option lookups cascade

```python
db.get_partitions(cap_mode)
db.get_benchmarks(cap_mode, partitions)
db.get_nodes(cap_mode, partitions, benchmarks)
db.get_power_caps(cap_mode, partitions, benchmarks)
```

Each returns only values that actually occur under the given selection. Two
reasons this is not optional:

- Most (partition, benchmark) combinations do not exist — on 2026-08-06, 24 of a
  possible 40. Picking `cpu` should narrow Benchmark to what `cpu` actually ran
  rather than offering every benchmark and producing "No data for this
  selection" for most of them. Which pairs are valid is read from the database,
  never enumerated in code, because new pairs appear as the cluster is
  re-benchmarked.
- Without cascading, the Node page's Node box lists every node in the database
  (1,626 on 2026-08-06, and rising). Cascaded, it lists only the nodes that ran
  the selected benchmark in the selected partition.

This is a behaviour change to the Histograms page: its Benchmark list will
shrink as partitions are chosen.

### Stale selections are pruned before render

When an option list shrinks, a value already in `st.session_state` may no longer
be valid. `filters.render` intersects each stored selection with the current
option list and writes the pruned value back **before** constructing the widget.
Left alone, Streamlit carries a selection that matches no row and the page shows
an empty chart with no explanation of why.

## Change 4 — `filters.py` takes a declarative per-page spec

The six pages need different widget sets, cardinalities and required sets:

| page | widgets | required | cardinality | settled by |
|---|---|---|---|---|
| Histograms | Partition, Benchmark, dates | Partition, Benchmark | multi | this spec |
| Node | Partition, Node, Benchmark, dates | all three | all single | this spec |
| Correlation | Partition, Node, Benchmark, dates | Partition, Benchmark | *provisional* | its own spec |
| Timeline | Partition, Benchmark, dates, Top X | Partition, Benchmark | Benchmark single; rest *provisional* | Benchmark here, rest its own spec |
| Powercap | Partition, Node, Benchmark, Powercap, dates | Partition, Benchmark | *provisional* | its own spec |
| Interconnect | Partition, dates | Partition | *provisional* | its own spec |

Only the Histograms and Node rows are binding. The other four are the filter
sets you described, recorded so `Spec` is designed wide enough for them; their
cardinalities are decided in their own specs, with the one exception noted
below.

A page declares what it needs; `filters.py` owns everything else:

```python
SPEC = filters.Spec(
    partition="single", node="single", benchmark="single",
    dates=True, gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)

filters.render(SPEC)
filters.is_ready(SPEC)       # derived from SPEC.required
filters.get_selection(SPEC)  # "single" -> scalar, "multi" -> tuple
```

Each widget field is `"single"`, `"multi"` or `None` (absent);
`dates` and `gpu_median_toggle` are booleans. `is_ready` is derived from
`required`, not hand-written per page — that is what stops the six pages from
drifting apart on when they start querying. `gpu_median_toggle` is declared by
the Node page only, and renders conditionally (Change 7).

`render` keeps what it already owns: the horizontal column layout, the
`vertical_alignment="bottom"` that puts Refresh on the inputs' baseline, and the
local DB-read-failure fallback that shows an inline error and empty option lists
rather than replacing the page with a traceback.

Session-state keys stay the module-level constants they are today
(`filter_partitions`, `filter_benchmarks`, …), shared across pages. A Partition
chosen on Histograms survives a switch to Node. That sharing is also what makes
Change 6 nearly free.

Alternatives rejected: a widget library that pages compose themselves (the
column-ratio and alignment logic gets copy-pasted six times, and "which filters
are required" drifts per page); one global bar that pages ignore parts of
(Interconnect would show a Benchmark box that does nothing, and Node would show
multiselects it silently takes `[0]` of).

## Change 5 — `metrics.py`

`METRICS` currently lives inside `views/distributions.py`. Six pages need it, so
it moves to its own module alongside the labels' units:

```python
METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]
UNITS = {"benchmark_score": "", "total_power_w": "W",
         "total_power_mem_w": "W", "avg_freq_mhz": "MHz",
         "temperature_c": "°C"}
UPTIME = ("Uptime", "uptime_seconds")
```

Pure data, no Streamlit and no Plotly, in the manner of `stats.py`.
`uptime_seconds` is deliberately **not** in `METRICS`: it is a property of the
node, not a result of the benchmark, and only the Correlation page asked for it.
It is exported separately so that page can append it.

## Change 6 — Cross-page navigation

Clicking a node on the Timeline page opens the Node page already filtered to
that node.

```python
filters.seed(partition=..., node=..., benchmark=...)  # writes the widget keys
st.switch_page("views/node.py")
```

Because every page reads the same session-state keys, seeding is just writing
them. Two rules make it safe:

- Seeded values are validated against the destination page's cascaded option
  lists during `render`, by the same pruning described in Change 3. A node that
  does not exist under the seeded partition is dropped rather than producing a
  silently empty page.
- Click capture uses `st.plotly_chart(fig, on_select="rerun", key=...)`; the
  clicked bar's category label is the node name.

### Timeline's Benchmark filter is single-select

The handoff has to deliver exactly one benchmark, because the Node page is
single-select. Timeline is therefore single-select on Benchmark.

This is the right call independently of the handoff. Timeline is intended to rank
nodes by how much a metric varies. Pooling HPL (median score 3,811) and STREAM
(median 305) into one per-node dispersion figure ranks nodes by which benchmark
they ran, not by how unstable they are — the same incompatible-scale problem
that makes the Node page single-select. That holds for any dispersion statistic
the Timeline spec settles on.

Everything else about the Timeline page is deferred to its own spec, including
one contradiction to resolve there: the second chart was described as "highest
standard deviation within the partition", then as "calculate the mean within the
partition and find nodes farther from the median". Standard deviation,
distance-from-mean and distance-from-median are three different rankings and the
spec must pick one.

## Change 7 — The Node page

### Filters

Partition (single), Node (single, searchable), Benchmark (single), From, To,
Refresh. All three of Partition, Node and Benchmark are required; nothing is
queried until all three are set.

Selecting OSU makes the Node list a list of node *pairs* (`h34-55,h34-56`).
That is correct: `node_name` holds two comma-separated nodes on every one of the
2,061 OSU rows, because an OSU run is a run between two nodes.

### The node picker

A search text input sits beside the Node selectbox. Options are the cascaded
node list filtered by case-insensitive substring, truncated to **50**, captioned
`showing 50 of N — type to narrow` when truncation occurs, where N is whatever
the cascaded list currently holds. Streamlit's selectbox already filters as you
type; the cap governs how much is rendered up front.

The cap is not sized to today's largest partition (`multinode`, 991 nodes on
2026-08-06). It exists so the widget stays usable as the node count grows —
which is why the caption reports the true total rather than hiding the
truncation.

### GPU rows

GPU benchmarks store one row per GPU, so a node emits several rows at a single
timestamp:

| rows per (node, benchmark, timestamp) | combos |
|---|---|
| 1 — HPL, STREAM, OSU | 64,301 |
| 4 — GPU_* | 1,344 |
| 8 — GPU_* | 714 |

These are not duplicates. Within one node and timestamp, the mean spread across
GPUs is 1.4 °C temperature, 10–13 MHz frequency and 0.4–2.8 W power, so a single
degrading GPU is visible in the data.

A **`Median across GPUs`** toggle sits in the filter row:

- **off** (default) — one trace per `gpu_id`, sampled along viridis.
- **on** — one trace of the per-timestamp median across GPUs, plus a shaded
  min–max band so the spread stays legible without eight lines.

The toggle renders only for GPU benchmarks. HPL, STREAM and OSU have an empty
`gpu_id` and one row per timestamp, so there is nothing to collapse.

### Layout

One row per metric, five rows, `st.columns([7, 3])`.

**Left, 70% — timeline.** x is `epoch_timestamp` converted to a UTC datetime,
y is the metric, mode `lines+markers`. Markers matter: median samples per node
run from 6 (`cpu`) to 45 (`a40` GPU benchmarks), and a six-point line without
markers reads as a continuous signal it is not. A dashed horizontal line marks
the node's median for that metric — the same value the histogram beside it marks
vertically, which is what ties the two panels together. A second dashed trace
draws a **rolling median over a 5-sample window**: sampling is irregular and a
slow thermal drift is otherwise invisible against run-to-run noise.

**Right, 30% — histogram.** `charts.build_distribution` over the same rows,
single group: viridis density bars, dashed median line, fluctuation badge.
Upright, x = metric, y = count — identical to the Histograms page, deliberately,
so the two pages read the same way.

### Adaptive bin count

The fixed 50 bins do not survive a single node's sample count:

| partition | benchmark | nodes | median rows per node |
|---|---|---|---|
| cpu | HPL | 305 | 6 |
| a100 | HPL | 36 | 8 |
| multinode | HPL | 991 | 18 |
| a40 | GPU_SGEMM | 44 | 45 |
| singlenode | HPL | 3 | 1,208 |

Ten values across 50 bins is ten count-1 bars — a picket fence, not a
distribution. So `charts.build_distribution` computes
`bins = min(50, max(5, ceil(sqrt(n))))`, and the Node page captions the sample
count so a five-bin chart explains itself.

This rule applies to **every** caller, not just the Node page. That is a visible
change to the Histograms page: 50 bins now require n ≥ 2,500, and a narrow
selection there sits well below that — a single small partition and benchmark
was 287 rows on 2026-08-06, giving 17 bins instead of 50. The alternative,
adaptive binning on the Node page and fixed 50 elsewhere, was rejected: the
picket-fence problem is a property of the sample size, not of which page is
asking, and two binning rules would make the Node page's histogram stop matching
the Histograms page it is supposed to mirror. Wide selections are unaffected,
and the widened no-cap slice pushes more selections above the threshold than
before.

### Empty states

- Node with no rows in the date window — one `st.info` line, no empty axes.
- Metric that is entirely zero for this node — the chart still renders (see the
  zero policy below) and the fluctuation badge reads `N/A`, as it does today.

## The zero-reading policy is unchanged

A zero means "no reading was reported"; the data stores that as `0.0`, not NULL.
The existing policy carries over verbatim to every new page: **zeros stay in the
charts, and are excluded from every statistic.**

This matters more here than it did on one page. Share of zero readings in the
no-cap slice:

| partition | benchmark | temp = 0 | mem power = 0 | power = 0 |
|---|---|---|---|---|
| multinode | HPL | 33.7% | 0.1% | 0.1% |
| spr2tb | HPL | 82.6% | 0.0% | 0.0% |
| singlenode | HPL | 83.9% | 0.0% | 0.0% |
| a100 | HPL | 100% | 100% | 0.0% |
| h100 | GPU_DGEMM | 0.0% | 100% | 0.0% |
| h100 | HPL | 100% | 100% | 100% |

On the Node page the visible consequence is that a timeline can dive to the axis
and back where a sensor reported nothing. That is accepted: the median line, the
rolling median and the fluctuation badge all ignore those points, so the
statistics stay honest even where the line does not.

For the later Correlation spec, the same rule resolves as: scatter **points** are
a chart, so zeros plot; the **r value** and the **heatmap** are statistics, so
both are computed over rows where *both* metrics are non-zero.

Where a metric is entirely zero across the selection there is no correlation to
compute, and the answer is neither a blank cell nor an empty plot: the heatmap
cell and the corresponding scatter panel both read **"No data"**. Decided here so
that spec does not have to re-decide it.

## Architecture delta

| file | change |
|---|---|
| `db.py` | `NO_CAP` / `CAPPED` constants; `get_rows` replaces `get_filtered_rows`; `get_partitions` / `get_benchmarks` / `get_nodes` / `get_power_caps` cascade; `get_all_partitions` / `get_all_benchmarks` removed |
| `filters.py` | `Spec`; `render(spec)`, `is_ready(spec)`, `get_selection(spec)`; stale-selection pruning; `seed()`; node search input; `Median across GPUs` toggle |
| `metrics.py` | **new** — `METRICS`, `UNITS`, `UPTIME` |
| `charts.py` | adaptive bin count in `build_distribution`; new `build_timeline` |
| `views/histograms.py` | renamed from `views/distributions.py`; imports `metrics`; passes a `Spec` |
| `views/node.py` | **new** |
| `app.py` | two pages in `st.navigation`; Histograms default. Remaining four tabs are added by their own specs — a tab that renders "not built yet" is worse than no tab |
| `Makefile` | `SOURCES` gains `metrics.py`, `views/histograms.py`, `views/node.py`; drops `views/distributions.py` |

Nav order once all six exist: Histograms, Node, Correlation, Timeline, Powercap,
Interconnect. Histograms stays the default landing page.

Unchanged: `stats.py`, `config.py`, viridis density colouring, the median line,
the fluctuation badge, the light theme.

## Testing

### Fixture schema grows

`tests/test_db.py` builds its own `results` table with 11 columns. The new pages
need `gpu_id` and `uptime_seconds`, so it grows to 13.

One fixture row also changes. `('cpu', 'h9999', 'STREAM', …, cpu_power_cap=0,
gpu_power_cap=NULL)` is a combination the real table never contains — the two cap
columns are NULL together on all 89,117 rows — and under the new predicate it is
neither no-cap nor capped. It becomes `(0, 0)`, which additionally gives the
suite a row from the newly-included zero-cap era.

### Tests

`test_db.py`

- The no-cap predicate admits NULL-era rows and `(0, 0)` rows, and rejects
  `gpu_power_cap > 0`.
- `cap_mode="capped"` does the inverse and admits `gpu_power_cap = 700`.
- A row where the two cap columns disagree (`cpu_power_cap = 200`,
  `gpu_power_cap = 0`) lands in `capped` and not in `no_cap`. This is the only
  fixture row where they disagree, and so the only thing pinning the
  `cpu_power_cap` half of `NO_CAP`: without it, `NO_CAP` could be rewritten to
  read `gpu_power_cap` alone and the whole suite would still pass. Confirmed by
  mutation on 2026-08-07 — the rewrite makes exactly this test fail.
- `get_benchmarks` returns only benchmarks present in the given partitions.
- `get_nodes` returns only nodes present in the given partitions and benchmarks.
- `get_rows` filters by `nodes` and by `power_caps` when given.
- `get_rows` returns `gpu_id` and `uptime_seconds`.
- Existing coverage carried over to `get_rows`: empty-selection rejection,
  `epoch_timestamp = 0` inclusion/exclusion around date bounds, exact UTC epoch
  bounds, host-timezone stability, concurrent calls.

`test_filters.py` — new

- The spec decides which widgets render.
- `is_ready` follows `SPEC.required` and is False until all of them are set.
- `"single"` returns a scalar and `"multi"` returns a tuple from
  `get_selection`.
- A session-state value absent from the current option list is pruned before the
  widget is built.
- `seed()` writes the keys it is given and leaves the others alone.
- The node search input narrows the option list and the 50-item cap holds.

`test_charts.py`

- Bin count: n=10 gives 5 bins, n=5,000 gives 50.
- `build_timeline` produces one trace per `gpu_id`.
- With the median toggle on it produces one median trace plus a min–max band.
- The median line and the rolling-median trace are present.

`test_node_app.py` — new, AppTest against the real `results.db`

- Gate message before all three filters are set.
- Five timeline+histogram pairs once they are.
- The GPU toggle is absent for HPL and present for GPU_DGEMM.
- Node search narrows the rendered option list.

`test_histograms_app.py` — renamed from `test_distributions_app.py`

- Existing assertions carry over unchanged. They are already structural
  (`len(plotly_chart) == 5`, the caption ends in `rows`) rather than
  count-based, so the widened no-cap slice does not disturb them.
- One new cascading assertion, written relationally: the Benchmark options
  offered for a chosen partition are a subset of all benchmarks, and every one
  of them returns rows. No literal list of benchmark names — that set changes as
  the cluster is re-benchmarked.

`make check` and `make smoke` are unchanged in shape; `check` covers the new
source files via the `SOURCES` update.

## Out of scope

Everything in this list is explicitly **not** being built or changed:

- The Correlation, Timeline, Powercap and Interconnect pages — each has its own
  spec.
- Any change to `stats.py` or to the fluctuation formula.
- `scheduler.db` stays unused. No page in this spec joins it, and the earlier
  decision to leave it alone stands.
- Making the cap predicate user-toggleable in the UI. It is a `cap_mode`
  argument, chosen by the page, not by the reader.

### Carried forward to the later specs

Findings from this round that those specs must not rediscover:

- **Interconnect is sparse, and gets sparser as nodes are added.** Splitting
  OSU's `node_name` pairs into x and y axes gave, on 2026-08-06: `multinode`
  925 × 932 with 0.12% of cells filled, `cpu` 246 × 254 with 0.46%, `h100`
  70 × 72 with 1.8%, `spr2tb` 4 × 4 with 31%. Grid area grows with the square of
  the node count while measured pairs grow roughly linearly, so this gets worse
  over time, not better — the spec needs a strategy (aggregation, or an
  axis restricted to nodes with measurements) rather than a raw grid. The pair
  split itself is safe: `node_name` was exactly two comma-separated tokens on
  every OSU row observed. Most pairs are measured once, a few up to five times,
  so the cell value needs an aggregation rule.
- **Correlation has constant columns.** Whole (partition, benchmark)
  combinations read all-zero on a metric — on 2026-08-06, `total_power_mem_w` on
  every GPU partition, `temperature_c` on a100/a40/h100/preempt for HPL and
  STREAM, `total_power_w` on h100/preempt for HPL and STREAM. A constant column
  has no variance and no defined correlation, so those cells and their scatter
  panels read **"No data"** (decided above). Which combinations are affected
  must be detected from the data on each run, never listed in code.
- **Normalising every metric to 0–1 is a deliberate requirement**, and it is
  what puts the scatter panels on a shared, comparable scale. Worth knowing
  while implementing: Pearson's *r* is invariant under linear rescaling, so
  `corr(x, y) == corr(norm(x), norm(y))` exactly — the normalisation changes the
  axes, not the coefficients. That is a note about what to expect, not an
  argument against doing it.
- **The Powercap page must derive its cap levels from the database.** On
  2026-08-06 the sweep covers `h100` and `preempt`, `GPU_DGEMM` and
  `GPU_STREAM`, at caps 200–700, and the sweep is expected to widen. So the
  violin x-axis is built from `get_power_caps(...)`, never from a literal cap
  list, and the page must not assume the sweep is confined to GPU benchmarks or
  to two partitions. One observation worth carrying: caps at or above what the
  part actually draws measure the same as uncapped, so a flat region at the top
  of the sweep is expected physics, not a data fault.
