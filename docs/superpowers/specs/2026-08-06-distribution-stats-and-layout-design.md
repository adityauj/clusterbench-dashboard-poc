# Distribution Stats & Layout Revision — Design Spec

Date: 2026-08-06

## Purpose

Six changes to the Distributions view built on 2026-08-05, driven by review of the running app:

1. Median line plus its value on every distribution chart.
2. Viridis colouring of the distribution — bright where dense, dark where sparse.
3. A fluctuation percentage, top right of each chart, measuring the widest deviation from the median.
4. Light theme by default.
5. Filters moved from the vertical sidebar to one horizontal bar at the top of the page, under the page tabs.
6. Cluster no longer shown as a bare letter (`a`, `f`, `h`).

This spec is a **revision of** `2026-08-05-hpc-regression-dashboard-design.md`, not a replacement. Everything not mentioned here — the `results` schema, the baseline `cpu_power_cap IS NULL` filter, the `epoch_timestamp = 0` rule, per-query DuckDB connections, `st.cache_data(ttl=300)`, the five metrics in two columns — stands unchanged. Where the two specs conflict, this one wins.

Sections of the base spec that this supersedes: *Cluster is derived, not stored*; *Filters*; *Distributions View*; the `charts.py` part of *Architecture*.

## Change 6 — Cluster filter removed

The cluster filter is **deleted**, not renamed. Partition becomes the primary filter.

Rationale: the only reason cluster existed as a letter was that `results` has no cluster column, and the letter is what the derivation produced. Rather than translate the letter, drop the dimension: **each partition maps to exactly one cluster within `results`**, so filtering by partition already pins the cluster. The letter was the confusing part, and it disappears entirely.

Removed from `db.py`:

- `CLUSTER_EXPR` (`regexp_extract(node_name, '^[a-zA-Z]+')`) — every use of it
- `get_cluster_partition_map()`, replaced by `get_all_partitions()` returning a flat sorted list
- the derived `cluster` column in the `get_filtered_rows` `SELECT` list
- the cluster `IN (…)` `WHERE` clause and its parameters

`get_filtered_rows` loses a parameter:

```python
get_filtered_rows(partitions, benchmarks, date_from, date_to)
```

Removed from `filters.py`: the partition-pruning block that kept Partition selections consistent with the chosen Cluster. With nothing to cascade from, all partitions are always offered and no pruning is needed. `is_ready()` becomes `partitions and benchmarks`.

Partition values (`a100`, `a40`, `multinode`, `singlenode`, `spr1tb`, `spr2tb`, `h100`, `preempt`) are shown verbatim — they are already readable names, and taking them straight from the query keeps the option list dynamic.

### No `scheduler.db` join

**The app reads `results.db` only. Nothing in this spec joins `scheduler.db`, and no code should.**

Recorded so it is not re-investigated: `scheduler.db` does hold real cluster names (Alex, Fritz, Helma) in `benchmarks.cluster`, and joining on `job_id` would match all 89,117 rows. It is not used. Cluster names were the only thing that join would have bought, and the cluster dimension is gone — so the second database stays out of the query path entirely.

## Change 5 — Horizontal filter bar

The sidebar is removed. `st.navigation(position="top")` in `app.py` is unchanged and keeps holding the page tabs, so future pages appear there.

`filters.py` renders one horizontal row directly below the tabs, built with `st.columns(..., vertical_alignment="bottom")` — present in the installed Streamlit 1.61, and what makes the Refresh button sit level with the input boxes rather than floating above them:

```
[ Distributions ]   ( future pages )        <- st.navigation(position="top")
────────────────────────────────────────────────────────────
Partition       Benchmark      From      To
[a100        ▾] [HPL        ▾] [·     ▾] [·     ▾]  [ Refresh ]
────────────────────────────────────────────────────────────
12,481 rows
  charts …
```

Order left to right, as specified: Partition, Benchmark, From, To, Refresh. Partition and Benchmark stay `st.multiselect`; From and To stay two separate `st.date_input`s defaulting to `None`; Refresh keeps calling `st.cache_data.clear()`.

Session-state keys are unchanged apart from the dropped cluster key, so the existing `get_selection()` contract holds minus its first element:

```python
get_selection() -> (partitions, benchmarks, date_from, date_to)
```

Module boundaries are unchanged in spirit: `filters.py` owns the control row and its session state, `views/distributions.py` decides what to draw, `charts.py` decides how to draw it, `db.py` owns SQL. `filters.py` growing from a sidebar to a bar does not move that line.

### Read-failure handling

Unchanged in behaviour — friendly error plus empty option lists rather than a traceback — but the error renders inline above the bar, since there is no longer a sidebar that survives independently of the page body.

## Change 4 — Light theme

`.streamlit/config.toml` gains:

```toml
[theme]
base = "light"
```

This makes light the startup theme regardless of the viewer's OS preference. Streamlit's own Settings dialog can still override it per user — matching "by default", not "forced".

Plotly figures set `template="plotly_white"` so charts match the page instead of inheriting Plotly's grey default.

## Changes 1–3 — Chart and stats rework

### The "Color by" dropdown is removed

Grouping is now **implicit in the selection**, not a separate control. A group is each distinct `(partition, benchmark)` pair present in the returned rows.

- **One group** → a single histogram, bars coloured by density (Change 2). No legend.
- **More than one group** → one histogram per group, overlaid, each in a single flat colour sampled from viridis. Legend on, labelled `a100 · HPL`.

Groups are sorted by `(partition, benchmark)` so colour assignment is stable across reruns for an unchanged selection. Known consequence: colours are sampled evenly across however many groups exist, so adding a selection re-samples and can change an existing group's colour. Accepted — the legend is the source of truth, not colour memory.

Baseline data holds 24 distinct pairs (8 partitions × 5 benchmarks, minus combinations with no baseline rows), so the worst case is 24 overlays. Viridis is a sequential palette: its samples stop being distinguishable well before that, and 24 translucent overlays are unreadable in any palette. Therefore **when a selection produces more than 6 groups**, the charts still render, and a caption above them reads:

> 18 groups overlaid — narrow the Partition or Benchmark filter to compare fewer.

No silent cap, no dropped groups.

### Change 2 — Viridis density colouring

`px.histogram` cannot colour a bar by its own height, so `charts.py` bins explicitly:

1. `numpy.histogram(values, bins=50)` → counts and bin edges.
2. `go.Bar` with `marker=dict(color=counts, colorscale="Viridis", showscale=False)`.

Tall bins land at the bright end of viridis, sparse bins at the dark end, which is the requested reading. The colourbar is hidden: bar height already encodes count, so the scale would be redundant furniture.

**50 fixed bins**, not `numpy`'s `'auto'` — Freedman–Diaconis on 40k rows produces hundreds of bins, which turns the histogram into noise and makes bar-level colour meaningless.

Multi-group path: bin edges are computed **once over every value in the selection** — zeros included, since zeros stay in the chart — then every group is binned against those same edges. Without shared edges, overlaid bars differ in width and offset between groups and cannot be compared — which defeats the point of overlaying. Group colours come from `plotly.colors.sample_colorscale("Viridis", numpy.linspace(0, 1, n_groups))`, with `opacity=0.75` and `barmode="overlay"` (as today).

### Zero readings — provisional policy, deliberately documented

Many metric values are `0.0` meaning "this node reported no reading", stored as 0 rather than NULL. On baseline rows: `temperature_c` is 0 for **20,980 of 44,904**, `total_power_mem_w` for **8,804**. Whole partition/benchmark combinations read all-zero (e.g. `spr2tb`/`HPL` temperature, `a40`/`GPU_STREAM` memory power).

**Rule: zeros are kept in the histogram, and excluded from the statistics.** The chart shows exactly what the database holds, including the spike at 0; the median line and fluctuation percentage are computed only over non-zero values.

Visible consequence, expected and not a bug: the median line can sit far from the tallest bar, because the tallest bar may be the zero spike the median deliberately ignores.

Whenever a metric has any zero rows in the current selection, a caption under that chart states it:

> 20,980 of 44,904 rows read 0 — shown in the chart, excluded from the statistics.

**This policy is provisional.** A different treatment of zero/missing readings is planned but not yet specified. It is written down here, and surfaced in-app, so the current behaviour is never mistaken for a considered final answer. Anything implementing it should keep the zero filtering in one place (`stats.py`, below) so the policy can change without touching chart or query code.

### Changes 1 and 3 — Median line and fluctuation percentage

New module `stats.py`. Pure functions: no Streamlit, no Plotly, no DB. All edge cases live here, which is exactly why it is separate — it is unit-testable without rendering a figure or starting a server.

```python
metric_stats(values) -> dict  # keys: median, lo, hi, fluct_pct, zero_count, total
```

Returns a plain dict with exactly those six keys.

- `zero_count`, `total` — counted over all input values, for the caption
- `median`, `lo`, `hi` — median, min and max of the **non-zero** subset
- `fluct_pct = max(median - lo, hi - median) / median * 100`

The formula takes whichever of min and max sits further from the median, as specified, and reports it as a single magnitude.

**Undefined case.** When the non-zero subset is empty, all four of `median`, `lo`, `hi` and `fluct_pct` are `None` (`zero_count` and `total` are still real counts): no median line is drawn and both readouts print `N/A`. The data contains no negative values, so once zeros are excluded a median of exactly 0 is only possible from an empty subset — a single `median is None or median == 0` guard covers both, and the guard is written to cover both regardless.

A one-row subset is valid, not undefined: `lo == hi == median`, `fluct_pct == 0.0`.

### Rendering the stats

**One group** — dashed vertical line at the median, annotated with its value; fluctuation as a paper-anchored annotation (`xref="paper", yref="paper", x=1, y=1`) at the top right:

```
Benchmark Score                                       ±31.2%

              ┆ median = 472.7
     ▁▃▆█▆▃▁
```

**Two to six groups** — one dashed line per group in that group's colour, and a stacked block top right, one line per group. Per-group labels are not written on the lines themselves because they collide once distributions overlap:

```
Temperature                          a100 · HPL   med 46.5   ±31.2%
                                     a40 · HPL    med 51.2    ±8.7%
   ▐            ┆a100  ┆a40
   ▐▁▁▁▁▁▁▁▁▁▃▆█▆▃▁
   0                                                          82.3
20,980 of 44,904 rows read 0 — shown in the chart, excluded from the statistics.
```

**More than six groups** — median lines are still drawn per group, but the in-chart stats block is omitted; seven or more lines of annotation overflow the plot area. The narrow-your-filter caption stands in for it. Rendering per-group stats as a table below the charts is a possible follow-up, out of scope here.

Number formatting: median `{:,.1f}`, fluctuation `±{:.1f}%`.

## Architecture delta

```
charts.py     rewritten: manual numpy binning + go.Bar/go.Figure; density colouring
              for one group, shared-edge viridis-sampled overlay for many; median
              lines and annotations. No DB, no session state.
stats.py      NEW. metric_stats(values). Pure; owns the zero policy and the
              undefined-median rule.
filters.py    horizontal bar instead of sidebar; cluster widget and cascade removed
db.py         cluster derivation removed; get_all_partitions() replaces
              get_cluster_partition_map(); get_filtered_rows() loses a parameter
views/
  distributions.py   COLOR_OPTIONS and the Color by selectbox deleted; groups
                     derived from the data; group-count caption
app.py        unchanged
config.py     unchanged
.streamlit/config.toml   [theme] base = "light"
```

## Testing

New `tests/test_stats.py`:

- zeros excluded from median, lo, hi, and the percentage
- all-zero input → `median is None`, `fluct_pct is None`
- single non-zero value → `fluct_pct == 0.0`
- min-side deviation larger than max-side → the min side is reported
- max-side larger → the max side is reported
- exact percentage on a hand-checked case
- `zero_count` and `total` count all input values, not the filtered subset

`tests/test_charts.py` updated:

- one group → `Viridis` colourscale present, `marker.color` is per-bar counts
- N groups → N traces, all sharing identical bin edges
- median line count matches group count
- undefined median → no line, annotation text contains `N/A`
- more than 6 groups → no in-chart stats block, lines still present

`tests/test_db.py` — cluster assertions removed, `get_all_partitions()` covered, `get_filtered_rows` exercised with the four-parameter signature.

`tests/test_filters_error_handling.py` and `tests/test_distributions_app.py` — no sidebar, no cluster widget, no Color by; read failure renders inline; `is_ready()` gated on two filters.

## Out of scope

- Correlations view (still deferred from the base spec)
- Making the `cpu_power_cap IS NULL` baseline filter toggleable
- The eventual replacement zero/missing-reading policy
- Any use of `scheduler.db`, joined or otherwise
- Per-group stats tables for selections over 6 groups
- Any new page beyond Distributions
