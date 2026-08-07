# clusterbench-dashboard-poc

A Streamlit dashboard for reading HPC benchmark regression data: pick a partition, a benchmark and a date range, and see how performance, power and thermals are distributed — with the median, the spread around it, and the density of each region of the distribution.

Proof of concept. Two pages so far:

- **Histograms** — distributions across a whole selection, one or several `(partition, benchmark)` groups overlaid.
- **Node** — one node's runs over time, with that node's distribution beside each timeline.

Four more (Correlation, Timeline, Powercap, Interconnect) each get their own spec; tabs are added as they land.

## Requirements

- Python 3.12 (developed against 3.12.3)
- A virtualenv at `~/.venv`, or override with `make VENV=/path/to/venv`
- `results.db` in the repo root — see [Data](#data)

```bash
make install    # installs the pinned dependencies into $(VENV)
```

Dependencies are pinned exactly in [requirements.txt](requirements.txt). One pin needs explaining rather than upgrading: `starlette==1.3.1`. Streamlit 1.61 requires starlette without an upper bound, but calls its gzip middleware in a way starlette 1.4.0 broke. Installing the latest starlette makes **every browser request** return HTTP 500 while a plain `curl` healthcheck still returns 200 — because the middleware only runs on requests that send `Accept-Encoding: gzip`, which `curl` omits by default. `make smoke` sends that header deliberately, so it catches this; a naive healthcheck does not.

## Running

```bash
make serve                 # http://localhost:8501
make serve PORT=8600       # somewhere else
```

The app is configured `headless = true` ([.streamlit/config.toml](.streamlit/config.toml)) because auto-opening a browser is unreliable under WSL and the first-run email prompt blocks startup. Open the printed Local URL yourself.

Light is the default theme regardless of your OS preference; Streamlit's own Settings dialog can still override it per user.

## Data

Two DuckDB/SQLite files live in the repo root and are **gitignored** — they are provided externally, never committed (`scheduler.db` alone is ~150 MB):

| File | Used? | Notes |
|---|---|---|
| `results.db` | **yes** | DuckDB. Single `results` table (89,117 rows as of 2026-08-07, and growing). The only thing the app reads. |
| `scheduler.db` | **no** | Present but deliberately unused. See below. |

Point the app at a different results database with `RESULTS_DB_PATH`:

```bash
RESULTS_DB_PATH=/path/to/other.db make serve
```

### Why `scheduler.db` is not used

It holds a real `cluster` column with proper names (Alex, Fritz, Helma), joinable to `results` on `job_id` with full row coverage. Cluster names were the only thing that join would have bought, and the cluster dimension was removed from the UI (see below), so the second database stays out of the query path entirely. **Do not reintroduce it** without revisiting that decision.

### Data quirks that shape the queries

These are not obvious from the schema and each one is load-bearing. Counts quoted below are dated evidence, not invariants: **the database grows over time and space**, so nothing in the code may depend on a row count, a node count, or a set of observed values. Cap levels, partitions, benchmarks, nodes and GPU ids are all read at query time, never listed in code.

- **There is no cluster column.** Cluster used to be derived from the leading letter of `node_name`, which surfaced in the UI as a bare `a`, `f` or `h` — confusing to read. The dimension was dropped rather than translated: within `results.db` each partition maps to exactly one cluster, so filtering by partition already pins it.
- **"Not power-capped" is recorded two different ways.** Rows written before roughly 2026-01-30 leave both cap columns NULL; rows written after set both to `0`. Both mean *no cap was applied* — verified: at `gpu_power_cap = 0` a run draws full power and scores like an uncapped one, while caps of 200–400 visibly throttle. So every page but Powercap filters on `(cpu_power_cap IS NULL AND gpu_power_cap IS NULL) OR (cpu_power_cap = 0 AND gpu_power_cap = 0)`, and Powercap filters on `(cpu_power_cap > 0 OR gpu_power_cap > 0)`. The two predicates partition the table exactly, deliberately: a row capped on one column alone would otherwise satisfy neither and vanish from every page. Both live in `db.py` and nowhere else — no page writes its own cap SQL.

  The earlier filter, `cpu_power_cap IS NULL` alone, silently hid every row from the newer era: the whole `cpu` partition, all of the OSU benchmark, and everything recorded after January 2026.
- **A `0.0` metric value means "no reading was reported"**, not a measured zero — the data stores it as `0.0` rather than NULL, and it is common. Whole partition/benchmark combinations read all-zero (`temperature_c` across the GPU partitions' CPU benchmarks, `total_power_mem_w` across every GPU partition). Current policy: **zeros stay in the chart and are excluded from every statistic**, with a caption on each affected chart saying so. This policy is provisional — see [Known gaps](#known-gaps).
- **`epoch_timestamp = 0`** on 2,208 rows is a timestamp-capture bug, not corruption — every other column is valid. Those rows are included when no date filter is set and excluded once either bound is picked. That needs an explicit `epoch_timestamp > 0` condition: a To-only filter has no lower bound, so `0 <= to` is trivially true and the rows would otherwise leak in.
- **Date bounds are UTC**, built with `tzinfo=timezone.utc`. A naive `datetime.timestamp()` is read as host local time, which made the row count for a given date depend on which machine ran the dashboard (2025-09-26 returns 442 rows read as Europe/Berlin vs. 654 as UTC).

## Reading the charts

Filters sit in one row at the top of the page, and each page declares which of them it wants: Histograms takes Partition and Benchmark as multi-selects; Node takes Partition, Node and Benchmark one at a time, plus a search box for the node list and a `Median across GPUs` toggle. Nothing queries until that page's required filters are all set.

Option lists cascade — choosing a partition narrows Benchmark to what that partition actually ran, and narrows the Node list to the nodes that ran it. Most `(partition, benchmark)` combinations do not exist, so an uncascaded list would offer dead ends. A selection that a narrowed list no longer contains is dropped before the widget is drawn.

### Node

One node, one benchmark, over time. Each metric gets a wide timeline and a narrow histogram side by side, sharing a median: the timeline's dashed horizontal line and the histogram's dashed vertical line mark the same number.

GPU benchmarks store one row per GPU, so a node reports several readings at a single timestamp and they genuinely differ — a single degrading GPU shows up as one line drifting from its siblings. The `Median across GPUs` toggle collapses them to one line plus a shaded min–max band, so the spread survives the collapse rather than being averaged away. It only appears when the selection actually has per-GPU rows. A dotted line tracks the rolling median over a 5-sample window; sampling is irregular, and slow drift is otherwise invisible against run-to-run noise.

The histogram's bin count is `ceil(sqrt(n))`, clamped to 5–50. A single node contributes on the order of ten runs, and ten values across fifty bins is a picket fence rather than a distribution. The panel captions its sample count and bin count so a five-bar chart explains itself.

### Histograms

A **group** is one `(partition, benchmark)` pair, derived from your selection — there is no "Color by" control.

- **One group** → a single histogram whose bars are coloured by their own count along viridis: bright where the distribution is dense, dark where it thins out. A dashed line marks the median, labelled with its value, and a `±N%` badge sits top right.
- **Several groups** → one histogram per group, overlaid, each a flat viridis sample, all sharing bin edges so the shapes are actually comparable. Every group gets a dashed median line in its own colour, and the medians move into a single top-right block (labels on the lines collide once distributions overlap).
- **More than six groups** → the charts still render with all their median lines, but the in-chart block is dropped (seven or more lines overflow the plot) and a caption asks you to narrow the filters. Viridis is a sequential palette; its samples stop being distinguishable long before 24 overlays.

The **fluctuation percentage** takes whichever of the minimum and maximum sits furthest from the median and expresses that gap as a percentage of the median — a single magnitude, not a direction.

A metric with no non-zero reading in the current selection has no median: no line is drawn and both readouts show `N/A`. A median line sitting far from the tallest bar is expected, not a bug — that bar is the spike at zero which the statistics ignore.

## Architecture

```
app.py                  entry point; st.navigation(position="top") router
config.py               RESULTS_DB_PATH, env-var overridable
db.py                   SQL; the two cap predicates, one short-lived connection
                        per query, st.cache_data(ttl=300)
filters.py              the horizontal filter row, built from a per-page Spec;
                        owns its st.session_state keys
metrics.py              the (label, column) metric list every page shares; pure data
stats.py                median, range, fluctuation %, and the caption disclosing
                        missing readings; pure — no Streamlit, Plotly or DB
charts.py               Plotly figures; numpy binning, viridis, median lines, annotations
views/
  histograms.py         distributions across a selection
  node.py               one node over time, timeline + histogram per metric
```

A page declares what it needs and `filters.py` owns the rest:

```python
SPEC = filters.Spec(
    cap_mode="no_cap", partition="single", node="single", benchmark="single",
    dates=True, gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)
```

`is_ready` is derived from `required` rather than hand-written per page, which is what stops six pages drifting apart on when they start querying. The session-state keys are shared across pages, so a Partition chosen on one survives a switch to another — and `filters.seed()` plus `st.switch_page` is all a hand-off needs.

Each file has one job, and the layering is one-directional: `views` → `charts`/`stats`/`db`/`filters`, with `stats.py` at the bottom depending on nothing but numpy.

Two deliberate constraints:

- **All zero filtering lives in `stats.py`** and nowhere else, so the provisional zero policy can change in one file without touching chart or query code. That includes the sentence disclosing it: `stats.zero_note(summary)` returns the caption or `None`, and each page renders it rather than holding its own copy of the wording.
- **`charts.py` bins with numpy rather than using `px.histogram`**, because Plotly Express gives a histogram trace one colour per group, not one colour per bar — and per-bar colour is the whole point of the density reading.

`db.py` connections are opened and closed per call rather than shared. A single cached connection is not safe for concurrent use: interleaved calls corrupt each other's in-flight result, and `fetchdf()` can return `None` for the losing thread of a race, which `st.cache_data` then caches under otherwise-correct arguments for the full TTL.

## Tests

```bash
make test        # 170 tests
make check       # byte-compile every source file
make all         # check, then test
make smoke       # boot the server and verify a browser-style (gzip) request
```

Three layers:

- **Pure unit tests** — `tests/test_stats.py`, `tests/test_charts.py`, `tests/test_timeline_chart.py`, `tests/test_metrics.py`, `tests/test_filters.py`, `tests/test_config.py`. No database, no browser; charts are verified by inspecting the resulting Plotly figure, and the filter spec by writing `st.session_state` directly.
- **Query tests** — `tests/test_db.py`, against a temp-file fixture database, including a concurrency regression test and timezone-stability tests that run the same query under three `TZ` values. The fixture carries a row of every cap shape, including the only one where the two cap columns disagree — without it the `cpu_power_cap` half of the no-cap predicate could be deleted with the suite still green.
- **Page tests** — `tests/test_histograms_app.py`, `tests/test_node_app.py`, `tests/test_filters_error_handling.py`, `tests/test_app.py`, driving the real page script (or, for the last, `app.py`'s `st.navigation` router) through Streamlit's `ScriptRunner` (`AppTest`) with no browser involved. These run against the real `results.db`, so they assert structure — never a row count or a literal partition name, which the next round of benchmarking would invalidate.

One trap worth knowing before writing another page test: `.select()` / `.set_value()` on a value that is not in a widget's options is a **silent no-op in `AppTest`, not an error**. A test can therefore pass or fail for a reason that never raises. Pin the selection (`assert at.selectbox(key=…).value == expected`) before asserting anything that depends on it.

The root [conftest.py](conftest.py) is empty on purpose: its presence is what puts the repo root on `sys.path` so tests can import the top-level modules. Don't delete it.

## Documentation

Design specs and implementation plans are tracked in the repo:

- `docs/superpowers/specs/` — what to build and why, including the decisions that were considered and rejected
- `docs/superpowers/plans/` — task-by-task implementation plans

## Known gaps

- **The zero-reading policy is provisional.** Keeping zeros in the bars while excluding them from the statistics is the current behaviour, not a settled answer. A different treatment is planned; the policy is confined to `stats.py` so that change lands in one place.
- **A NULL in a metric column would crash the page.** `stats.py` filters NaN; `charts.py` does not, so `np.histogram_bin_edges` raises `ValueError: autodetected range of [nan, nan] is not finite`, and the view's `try/except` covers only the database read. Unreachable on the current data — all five metric columns are fully populated — and it belongs with the zero-policy decision above rather than ahead of it.
- **`numpy` is imported directly by `stats.py` and `charts.py` but is not pinned in `requirements.txt`**, arriving transitively via pandas/streamlit (2.5.1 in the development venv). Worth pinning.
- **The power-cap sweep is not reachable from the UI yet.** `db.get_rows` already takes a `cap_mode`, and `"capped"` works, but no page passes it until the Powercap page is built.
- **Four pages are specified but not built** — Correlation, Timeline, Powercap and Interconnect. Each gets its own spec. Two things are already decided for them: Timeline's Benchmark filter is single-select (pooling HPL and STREAM into one dispersion ranking would rank nodes by which benchmark they ran), and a metric that is entirely zero across a Correlation selection reads "No data" rather than leaving a blank cell.
- **Negative metric values are assumed impossible.** The fluctuation formula divides by the median, so a negative median would render a nonsensical `±-100.0%`. Confirmed as a non-case for this data; noted so it is not mistaken for an oversight.

## License

MIT — see [LICENSE](LICENSE).
