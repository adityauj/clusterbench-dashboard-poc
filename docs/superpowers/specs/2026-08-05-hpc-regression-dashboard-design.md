# HPC Regression Dashboard — Design Spec

Date: 2026-08-05

## Purpose

A Streamlit dashboard, backed entirely by a DuckDB results database (default `dashboard/results.db`, path configurable — see Configuration), showing regression/distribution data across HPC cluster nodes and benchmarks. Lets someone filter down to a cluster/partition/benchmark/date range and see whether performance, power, and thermal metrics have drifted.

This is the first of several planned views. A **Correlations view is an explicit TODO for later** (not in this spec) — the architecture below is chosen so it can be added as a new page without restructuring what's built now.

## Data Source

Single DuckDB table, `results`, ~89,000 rows:

| Column | Type | Notes |
|---|---|---|
| partition | VARCHAR | a100, a40, cpu, h100, multinode, preempt, singlenode, spr1tb, spr2tb |
| node_name | VARCHAR | usually one node (e.g. `a0121`); ~2.3% of rows are comma-joined multi-node runs (e.g. `a0122,a0123`) |
| benchmark_name | VARCHAR | GPU_DGEMM, GPU_SGEMM, GPU_STREAM, HPL, OSU, STREAM |
| job_id, sub_job_id, gpu_id | — | job/sub-job/GPU identifiers; `gpu_id` blank for CPU-only benchmarks (HPL, OSU, STREAM) |
| epoch_timestamp | BIGINT | unix seconds; see data quality note below |
| uptime_seconds | DOUBLE | not used by this spec's charts |
| benchmark_score | DOUBLE | |
| avg_freq_mhz | DOUBLE | |
| total_energy_j, total_power_w | DOUBLE | |
| total_energy_mem_j, total_power_mem_w | DOUBLE | |
| temperature_c | DOUBLE | |
| cpu_power_cap, gpu_power_cap | INTEGER | see power-cap note below |

This table describes the raw schema — every partition and benchmark value that exists in `results` at all. The dashboard's Partition and Benchmark filters offer fewer options than this: **8 partitions, not 9** (`cpu` is absent), and **5 benchmarks, not 6** (`OSU` is absent). That's because the `cpu` partition (3,499 rows) and `OSU` benchmark (2,061 rows) have **zero** rows with `cpu_power_cap IS NULL` — every row of each is a power-cap sweep row, so the baseline filter (see below) correctly filters both out of the cascading lookup queries entirely, not just out of individual result rows.

All 5 metric columns used by this dashboard (`benchmark_score`, `avg_freq_mhz`, `total_power_w`, `total_power_mem_w`, `temperature_c`) are fully populated (no NULLs) for every benchmark. However, "populated" isn't the same as "meaningful": on baseline (non-power-capped) rows, `total_power_mem_w` is **0 for 100% of GPU-benchmark rows** (GPU_DGEMM/GPU_SGEMM/GPU_STREAM, 7,300 rows) — Memory Power Draw is a degenerate single bar at zero for any GPU benchmark selection — and `temperature_c` is **0 for 20,980 of the 44,904 baseline rows** (all from HPL/STREAM) — Temperature carries a large artificial spike at 0 whenever those benchmarks are included. Both are real values in the data, not nulls, so no per-benchmark null gaps to design around — but be aware these two charts will look this way; this isn't a rendering bug.

### Cluster is derived, not stored

No `cluster` column exists. Cluster is the leading letter(s) of `node_name`: `regexp_extract(node_name, '^[a-zA-Z]+')`. This yields three clusters:

- `a` → partitions a100, a40
- `f` → partitions multinode, singlenode, spr1tb, spr2tb
- `h` → partitions cpu, h100, preempt

Verified: none of the comma-joined multi-node rows mix clusters across the comma-list (checked all 2,061 of them), so this regex-based derivation stays correct even for those rows. In practice, though, none of these 2,061 rows reach the dashboard today: **all 2,061 are `OSU` rows, and all 2,061 are power-capped** (`cpu_power_cap = 0`), so the baseline filter excludes every one of them. The correctness of the cluster derivation for multi-node rows is still worth having verified — the power-cap sweep data these rows are currently confined to is exactly what the deferred Correlations view will need — but it's not load-bearing for this dashboard's current baseline-filtered views.

### Baseline power-cap filter

`cpu_power_cap` and `gpu_power_cap` are always NULL together (44,904 of 89,117 rows). When non-null, `cpu_power_cap` is only ever `0`; `gpu_power_cap` takes values 0/200/300/400/500/600/700 — these are power-cap sweep experiments, not baseline runs.

**Every query in this spec applies `WHERE cpu_power_cap IS NULL`** to select baseline (non-power-capped) data. This is hardcoded for now, marked `# TODO: make toggleable once Correlations view needs power-cap sweep data`.

### `epoch_timestamp = 0` rows

2,208 rows (~2.5%) have `epoch_timestamp = 0`. Verified these are **not corrupt**: every other column is fully valid (`benchmark_score` ranges 18.55–4481.84, all metrics populated). They're isolated to the h100 and preempt partitions, GPU_STREAM and GPU_DGEMM benchmarks only, spanning 184 distinct jobs — consistent with a timestamp-capture bug for that specific slice, not bad data generally.

Rule: these rows are **included when no date filter is set** (so full-history views keep this real data) and **excluded once either date bound is picked**.

This needs an explicit `epoch_timestamp > 0` condition whenever either bound is set. It does not fall out of the range comparison by itself: a From-only filter excludes them naturally (0 is below any real from-bound), but a To-only filter has no lower bound, so `0 <= to` is trivially true and the rows would leak in.

**Correction:** all 2,208 of these rows are power-capped (`cpu_power_cap` is non-null on every one of them), so the baseline filter (`cpu_power_cap IS NULL`) already excludes all of them regardless of date filtering — on the current data, the `epoch_timestamp > 0` rule described above never actually fires, because no epoch-zero row ever reaches a baseline-filtered query in the first place. The rule is kept as defensive correctness (baseline-filtered epoch-zero rows are plausible in future ingested data, since the two properties are independent), not because it's currently load-bearing.

## Architecture

```
dashboard/
  results.db, scheduler.db          provided externally by user, gitignored, never committed
  config.py                         RESULTS_DB_PATH (and future config), env-var overridable
  app.py                            entry point; st.navigation(position="top") router
  db.py                             per-query connections (opened+closed per call) + cache_data query functions
  charts.py                         Plotly histogram builder(s)
  filters.py                        sidebar filter widgets; reads/writes st.session_state
  views/
    distributions.py                today's page: 5 histograms + color-by
    (future pages, e.g. correlations.py, drop in here)
  tests/
    test_db.py                      pytest unit tests against synthetic fixture data
```

Navigation uses `st.navigation(pages=[...], position="top")` (confirmed available in the installed Streamlit 1.61.0) — real top-tab navigation, and each page is its own script with isolated execution (switching tabs doesn't recompute other pages' charts). This frees the sidebar entirely for filters.

Filter state lives in `st.session_state`, shared globally across pages — filters are picked once and apply no matter which page/tab is active, including the future Correlations page.

## Configuration (`config.py`)

- `RESULTS_DB_PATH = os.environ.get("RESULTS_DB_PATH", "results.db")` — a single place to point the dashboard at a different database file. Editing the default switches it for local runs; setting the `RESULTS_DB_PATH` env var overrides it without touching code at all (e.g. for pointing a production deployment at a different path). `db.py` imports this constant rather than hardcoding a path.

## Data Layer & Caching (`db.py`)

- **Connection**: each query function (`get_cluster_partition_map`, `get_all_benchmarks`, `get_filtered_rows`) opens its own `duckdb.connect(config.RESULTS_DB_PATH, read_only=True)`, runs its query, and closes it (`with ... as con:`) — no shared, long-lived connection object. This is deliberate, for two independent reasons verified against an earlier `@st.cache_resource`-shared-connection design: (1) a single `DuckDBPyConnection` is not safe for concurrent `execute()`/`fetchdf()` calls from Streamlit's per-session threads — concurrent calls could return `None` from `fetchdf()`, which `st.cache_data` would then cache as the result for the full TTL; (2) holding one connection open for the app's lifetime holds DuckDB's file lock for that entire time, which blocks the external ingest process from ever writing to `results.db`. Opening and closing per query releases the lock between queries, so ingest can write. The measured overhead (~10ms to open+close, only on a cache miss) is negligible next to typical query time.
- **Query shape**: one combined function `get_filtered_rows(filters) -> DataFrame` returns cluster, partition, benchmark_name, epoch_timestamp, and all 5 metric columns for matching rows — a single DB round trip feeds all 5 histograms, not five separate queries.
- **Caching freshness**: `@st.cache_data(ttl=300)` on that function, keyed on a hashable filter tuple (multiselect values converted list→tuple before the call, since `st.cache_data` requires hashable arguments). New ingested results become visible within 5 minutes automatically — and because connections are opened per query rather than held for the app's lifetime (see Connection above), the ingest process is never locked out in between, so this freshness guarantee actually holds in practice. A **"Refresh now"** sidebar button calls `st.cache_data.clear()` for an immediate override.
- **Cluster filter implementation**: DuckDB doesn't reliably resolve a SELECT-list alias inside `WHERE`, so the `regexp_extract(node_name, '^[a-zA-Z]+')` expression is repeated directly in `WHERE` rather than relying on a `cluster` alias.
- **Cascading Partition options**: a small cached lookup query, `SELECT DISTINCT regexp_extract(node_name, '^[a-zA-Z]+') AS cluster, partition FROM results WHERE cpu_power_cap IS NULL`, builds a cluster→partitions map once (same `cache_data` default). Note the baseline filter here matches the implementation — an earlier version of this line omitted it, which would have offered partitions (like `cpu`) that have no baseline rows to actually show. The Partition multiselect only offers partitions belonging to the currently-selected cluster(s).
- Binning is **not** done in SQL — filtered rows are handed to Plotly (`px.histogram`) which bins and colors client-side. At this scale (≤89k rows, typically far fewer after filtering) that's trivial for the browser and keeps the "SQL filters, Python/Plotly shapes" split clean.

## Filters

All in the sidebar, global via `st.session_state`, persisting across page/tab switches:

- **Cluster**, **Partition**, **Benchmark** — multiselects, all **required** (no "All" default). No query fires until all three have ≥1 value each; until then the page shows: *"Select Cluster, Partition, and Benchmark to see data."* This gate applies everywhere data would otherwise load, including the Refresh button — not just on initial page load.
- **Partition cascades from Cluster**: selecting Cluster = `a` limits Partition's options to a100/a40 only (see cascading lookup above). If a Cluster change invalidates an already-selected Partition (e.g. h100 was selected, Cluster narrows to just `a`), that stale value is silently pruned from `st.session_state` rather than left dangling.
- **From / To date_input** — optional. Both unset = full history (including the `epoch_timestamp = 0` rows per the rule above). If From > To, show `st.warning` and fire no query. Date bounds are interpreted as **UTC calendar days**, regardless of the host's local timezone — From 00:00:00 UTC through To 23:59:59.999999 UTC — so a given date filter returns the same rows whether the dashboard is deployed on a UTC host or e.g. a Europe/Berlin one. (A naive local-time interpretation would silently change row counts by host timezone — verified against the real data: one date's count differed by 212 rows between local and UTC interpretation.)
- **Refresh now** button — clears `st.cache_data`; subject to the same required-filter gate as everything else.

## Distributions View (`views/distributions.py`)

- **Color by** — a page-level control (not in the sidebar, since it's a display option rather than a data filter): None / Cluster / Partition / Benchmark. None renders a plain single-color histogram; any other choice overlays colored histograms via Plotly, with a legend.
- **5 metrics**, human-labeled:
  - Benchmark Score → `benchmark_score`
  - Power Draw → `total_power_w`
  - Memory Power Draw → `total_power_mem_w`
  - Average Frequency → `avg_freq_mhz`
  - Temperature → `temperature_c`
- **Layout**: 2-column grid (`st.columns(2)`) — Score | Power Draw, Memory Power Draw | Avg Frequency, Temperature | (empty). All 5 visible at once; no per-metric selector.
- Each chart: `px.histogram(df, x=metric, color=color_by or None)`, Plotly's automatic bin count.
- The matched row count is shown above the grid (e.g. "3,412 rows") so a narrow filter combination's sample size is visible at a glance.
- If the filters are valid (all 3 required fields picked) but the combination + date range matches zero rows, show *"No data for this selection"* in place of the chart grid.

## Error Handling & Data Quality

- The DB query call is wrapped in `try/except duckdb.Error`. `results.db` may be actively written to by whatever process ingests new results; a transient read failure shows `st.error("Couldn't read results.db, retry in a moment")` instead of crashing the app, and logs the traceback via `logging.exception`. The catch is deliberately scoped to DuckDB errors rather than bare `Exception` — a programming error (e.g. the empty-selection `ValueError` guard, or a mistyped column) must surface as a real exception rather than be disguised as a transient read failure.
- Invalid date range (From > To) → `st.warning`, no query fired (see Filters).
- Multi-node rows (comma-joined `node_name`) are included normally everywhere, no special-casing — confirmed they never cross cluster boundaries, so filtering/attribution stays correct if/when they do appear. On the current data none actually reach the dashboard: all 2,061 comma-joined rows are `OSU` benchmark rows and all are power-capped, so the baseline filter excludes every one (see the note under "Cluster is derived, not stored").

## Testing

- `pytest` unit tests (`tests/test_db.py`) for `db.py`'s pure logic: filter-building/SQL construction, the cluster-derivation regex, the cascading cluster→partition map, date-range validation, and the epoch=0 inclusion rule. These run against a small synthetic in-memory DuckDB table with crafted fixture rows (multi-node names, epoch=0, null/non-null power caps) — not against the live `results.db` — so they're repeatable regardless of how the real data changes over time.
- UI/layout (widgets, tab navigation, chart rendering) gets a manual smoke test via `streamlit run` for this version. No automated browser testing — more machinery than a first version warrants; revisit if the dashboard's UI logic grows complex enough to justify it.

## Tech Stack

- Python, Streamlit ≥ 1.61 (for `st.navigation(position="top")`; confirmed present in the project's `.venv`, version 1.61.0)
- DuckDB (`duckdb` Python package, confirmed installed, version 1.5.5)
- Plotly (confirmed MIT-licensed via package metadata, fully open-source and free, no account/API key; renders client-side via bundled plotly.js — confirmed installed, version 6.9.0)
- pandas (via DuckDB's `.fetchdf()`)

## Out of Scope (Deferred)

- **Correlation view** — explicitly deferred per requirements. Will likely need the power-cap baseline filter to become toggleable/selectable rather than hardcoded, since correlating against power-cap sweep data requires including the rows this spec's baseline filter excludes.
- Histogram bin-count control — not requested; Plotly's automatic binning is used for v1.
- Per-node drill-down / splitting multi-node rows into their constituent nodes — not requested; current dropdowns are Cluster/Partition/Benchmark only, no Node-level dropdown.
