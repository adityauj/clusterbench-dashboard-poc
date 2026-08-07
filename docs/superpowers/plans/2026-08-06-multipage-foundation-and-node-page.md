# Multi-Page Foundation & Node Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the single-page dashboard into a multi-page one by building the shared foundation — a corrected power-cap predicate, one parameterised query function, cascading option lookups, and a declarative per-page filter spec — and prove it with the Node page.

**Architecture:** `db.py` gains two cap predicates and replaces `get_filtered_rows` with one `get_rows` that every page calls; option lookups become cascading so each widget offers only values that exist. `filters.py` stops hardcoding one bar and instead renders whatever a page's `Spec` declares, pruning session-state values that a narrowed option list has invalidated. `metrics.py` holds the metric list the pages share. `charts.py` gains `build_timeline` and an adaptive bin count. `views/distributions.py` becomes `views/histograms.py`; `views/node.py` is new.

**Tech Stack:** Python 3.12, Streamlit 1.61, Plotly 6.9, numpy 2.5, pandas 3.0, DuckDB 1.5, pytest 9.1.

Spec: `docs/superpowers/specs/2026-08-06-multipage-foundation-and-node-page-design.md`.

## Global Constraints

- Interpreter is `$(HOME)/.venv/bin/python`. Never system python. `make test` and `make check` already use it.
- Run tests from the repo root as `$(HOME)/.venv/bin/python -m pytest`, or `make test`. The root `conftest.py` is what puts the repo root on `sys.path`; do not delete it.
- The app reads `results.db` **only**. Nothing in this plan may read, join, or `ATTACH` `scheduler.db`.
- **The dataset grows.** No design decision, chart axis, or assertion may depend on a row count, a node count, or a set of observed values. Cap levels, partitions, benchmarks, nodes and GPU ids are read from the database at query time — never a literal list in code.
- **No test asserts an absolute count against the real `results.db`.** Assert structure there (five charts render, a caption ends in `rows`, an option list is a subset). Exact counts are asserted only against the synthetic fixture database in `tests/test_db.py`, whose contents the test controls.
- "Not power-capped" is `(cpu_power_cap IS NULL AND gpu_power_cap IS NULL) OR (cpu_power_cap = 0 AND gpu_power_cap = 0)`. Defined once, in `db.py`. No page writes its own cap SQL.
- Every query keeps the `epoch_timestamp > 0` condition whenever either date bound is set, in **both** cap modes.
- Date bounds are built with `tzinfo=timezone.utc`. Never a naive `datetime`.
- Zero metric values are real rows: they stay in the charts and are excluded from every statistic. All zero filtering lives in `stats.py` and nowhere else.
- Viridis is the only colourscale. Bright = dense.
- Error copy is exact: `Couldn't read results.db, retry in a moment.`
- Histograms gate copy is exact: `Select Partition and Benchmark to see data.`
- Node gate copy is exact: `Select Partition, Node and Benchmark to see data.`
- No-data copy is exact: `No data for this selection.`
- Date-order copy is exact: `From date must be on or before To date.`
- Commit after every task. Never commit with a failing suite.

---

### Task 1: `metrics.py` — the metric list the pages share

`METRICS` currently lives inside `views/distributions.py`. Six pages need it, so it moves to its own module. Pure data — no Streamlit, no Plotly, no database — in the manner of `stats.py`.

**Files:**
- Create: `metrics.py`
- Create: `tests/test_metrics.py`
- Modify: `views/distributions.py:11-17` (delete the local `METRICS`, import the module)
- Modify: `Makefile:7` (add `metrics.py` to `SOURCES`)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `metrics.METRICS` — a `list` of `(label: str, column: str)` tuples, in display order.
  - `metrics.UNITS` — a `dict` mapping every column in `METRICS` to a unit string (`""` when unitless).
  - `metrics.UPTIME` — a single `(label, column)` tuple, `("Uptime", "uptime_seconds")`, deliberately **not** in `METRICS`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_metrics.py`:

```python
import metrics


def test_metrics_are_label_column_pairs_in_display_order():
    assert metrics.METRICS == [
        ("Benchmark Score", "benchmark_score"),
        ("Power Draw", "total_power_w"),
        ("Memory Power Draw", "total_power_mem_w"),
        ("Average Frequency", "avg_freq_mhz"),
        ("Temperature", "temperature_c"),
    ]


def test_every_metric_has_a_unit_entry():
    # A missing entry would silently produce an unlabelled axis on the pages
    # that build axis titles from UNITS.
    for _label, column in metrics.METRICS:
        assert column in metrics.UNITS


def test_units_are_only_defined_for_known_columns():
    known = {column for _label, column in metrics.METRICS}
    assert set(metrics.UNITS) == known


def test_benchmark_score_is_unitless():
    # Scores are in whatever unit the benchmark reports (GFLOP/s for HPL,
    # GB/s for STREAM), so there is no single unit to print.
    assert metrics.UNITS["benchmark_score"] == ""


def test_uptime_is_exported_separately_and_is_not_a_metric():
    # Uptime is a property of the node, not a result of the benchmark. Only
    # the Correlation page asks for it, so it is exported for that page to
    # append rather than being in the list every page renders.
    assert metrics.UPTIME == ("Uptime", "uptime_seconds")
    assert metrics.UPTIME not in metrics.METRICS
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_metrics.py -v`

Expected: FAIL — `ModuleNotFoundError: No module named 'metrics'`

- [ ] **Step 3: Write the module**

Create `metrics.py`:

```python
"""The metric list every page shares.

Pure data: no Streamlit, no Plotly, no database, in the manner of stats.py.
This lived inside views/distributions.py while there was one page; six pages
cannot each own their own copy without drifting apart on labels and order.
"""

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

# Empty string means "no unit to print", not "unit unknown": a benchmark score
# is in whatever unit that benchmark reports, so there is no single label.
UNITS = {
    "benchmark_score": "",
    "total_power_w": "W",
    "total_power_mem_w": "W",
    "avg_freq_mhz": "MHz",
    "temperature_c": "°C",
}

# Deliberately not in METRICS: uptime is a property of the node, not a result
# of the benchmark. Only the Correlation page asks for it, so it is exported
# separately for that page to append.
UPTIME = ("Uptime", "uptime_seconds")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_metrics.py -v`

Expected: PASS, 5 tests.

- [ ] **Step 5: Point the existing view at the module**

In `views/distributions.py`, delete lines 11–17 (the local `METRICS` list) and add `import metrics` to the import block. The loop at line 61 becomes:

```python
                for i, (label, metric_column) in enumerate(metrics.METRICS):
```

The full import block at the top of `views/distributions.py` is now:

```python
import logging

import duckdb
import streamlit as st

import charts
import db
import filters
import metrics
import stats
```

- [ ] **Step 6: Add the module to `make check`**

In `Makefile`, line 7 becomes:

```make
SOURCES := app.py config.py db.py charts.py filters.py metrics.py stats.py views/distributions.py
```

- [ ] **Step 7: Run the whole suite**

Run: `make test`

Expected: PASS, every test. The view renders the same five charts from the same five columns; only where the list lives has changed.

- [ ] **Step 8: Commit**

```bash
git add metrics.py tests/test_metrics.py views/distributions.py Makefile
git commit -m "refactor: move the metric list into its own module"
```

---

### Task 2: `db.py` — cap predicates, one query function, cascading lookups

The largest task, and deliberately one task: `get_filtered_rows` and `get_all_partitions`/`get_all_benchmarks` all bake the old cap filter into their SQL, and the fixture database has to grow two columns for any of it to be testable. Splitting it would leave a commit where the suite is red.

**Files:**
- Modify: `db.py` (whole file)
- Modify: `tests/test_db.py` (whole file)
- Modify: `views/distributions.py:36` (call `get_rows`)
- Modify: `filters.py:26-27` (call the new lookups)
- Modify: `tests/test_distributions_app.py:54-63` (reroute the zero-row test; see Step 6)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `db.NO_CAP`, `db.CAPPED` — SQL predicate strings.
  - `db.get_rows(cap_mode, partitions, benchmarks, nodes=None, power_caps=None, date_from=None, date_to=None) -> pandas.DataFrame`. `cap_mode` is `"no_cap"` or `"capped"`. `partitions`/`benchmarks` are non-empty tuples; `nodes`/`power_caps` are tuples or `None`; `date_from`/`date_to` are `datetime.date` or `None`. Raises `ValueError` on an empty `partitions` or `benchmarks`, and on an unknown `cap_mode`. Columns returned, in order: `partition, node_name, benchmark_name, gpu_id, epoch_timestamp, uptime_seconds, benchmark_score, avg_freq_mhz, total_power_w, total_power_mem_w, temperature_c, cpu_power_cap, gpu_power_cap`.
  - `db.get_partitions(cap_mode) -> list[str]`
  - `db.get_benchmarks(cap_mode, partitions=()) -> list[str]`
  - `db.get_nodes(cap_mode, partitions=(), benchmarks=()) -> list[str]`
  - `db.get_power_caps(cap_mode, partitions=(), benchmarks=()) -> list[int]`
  - `db.get_gpu_ids(cap_mode, partitions=(), benchmarks=()) -> list[str]` — distinct non-empty `gpu_id` values.
  - `db.is_valid_date_range(date_from, date_to) -> bool` — unchanged.
  - `db.get_filtered_rows`, `db.get_all_partitions`, `db.get_all_benchmarks` are **removed**.

- [ ] **Step 1: Rewrite the test fixture and the tests**

Replace the whole of `tests/test_db.py` with:

```python
import threading
from datetime import date, datetime, time, timezone

import duckdb
import pytest
import streamlit as st

import db

# Column order matches the CREATE TABLE below, which in turn follows the real
# results.db ordering for the columns the dashboard reads.
FIXTURE_ROWS_SQL = """
    INSERT INTO results VALUES
    -- NULL era: the collector left both cap columns NULL. Uncapped.
    ('a100', 'a0121', 'HPL', '', 1735689600, 1000.0, 100.0, 2000.0, 300.0, 50.0, 60.0, NULL, NULL),
    ('a40', 'a0221', 'HPL', '', 1735689600, 1000.0, 110.0, 2100.0, 310.0, 55.0, 61.0, NULL, NULL),
    -- Uncapped and epoch_timestamp = 0: included only when no date bound is set.
    ('h100', 'h22-04', 'GPU_STREAM', 'GPU0', 0, 0.0, 200.0, 1500.0, 400.0, 80.0, 70.0, NULL, NULL),
    -- Zero-cap era: the collector writes 0 into both columns. Also uncapped.
    ('cpu', 'h9999', 'STREAM', '', 1735689600, 2000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0),
    ('multinode', 'f0122,f0123', 'OSU', '', 1735689600, 3000.0, 50.0, 1200.0, 250.0, 40.0, 55.0, 0, 0),
    -- Genuinely capped. Two GPUs reporting at one timestamp on h22-05.
    ('h100', 'h22-05', 'GPU_STREAM', 'GPU0', 1735689600, 4000.0, 999.0, 1500.0, 999.0, 999.0, 999.0, 0, 600),
    ('h100', 'h22-05', 'GPU_STREAM', 'GPU1', 1735689600, 4000.0, 998.0, 1500.0, 998.0, 998.0, 998.0, 0, 600),
    ('h100', 'h22-06', 'GPU_DGEMM', 'GPU0', 1735689600, 4000.0, 500.0, 1400.0, 450.0, 0.0, 65.0, 0, 300),
    -- A partition that only ever appears capped: it must never reach a
    -- no_cap option list.
    ('preempt', 'p001', 'GPU_DGEMM', 'GPU0', 1735689600, 4000.0, 300.0, 1300.0, 400.0, 0.0, 64.0, 0, 700)
"""


def _write_fixture_db(path):
    """Creates a fixture DuckDB *file* (not :memory:) with the standard rows.

    A file is required (not an in-memory connection passed by argument)
    because the query functions no longer take a connection parameter -- each
    opens its own short-lived connection from db.RESULTS_DB_PATH. Tests point
    that path at this file instead.

    The schema carries gpu_id and uptime_seconds, which the real table has and
    the new pages read. It is still a subset of the real table: job_id,
    sub_job_id and the two energy columns are not read by any page.
    """
    setup_con = duckdb.connect(str(path))
    try:
        setup_con.execute("""
            CREATE TABLE results (
                partition VARCHAR, node_name VARCHAR, benchmark_name VARCHAR,
                gpu_id VARCHAR, epoch_timestamp BIGINT, uptime_seconds DOUBLE,
                benchmark_score DOUBLE, avg_freq_mhz DOUBLE,
                total_power_w DOUBLE, total_power_mem_w DOUBLE,
                temperature_c DOUBLE,
                cpu_power_cap INTEGER, gpu_power_cap INTEGER
            )
        """)
        setup_con.execute(FIXTURE_ROWS_SQL)
    finally:
        setup_con.close()


@pytest.fixture(autouse=True)
def _clear_caches():
    # Every query function is cached by st.cache_data, keyed only on its
    # arguments. Without clearing between tests, two tests calling the same
    # function with the same arguments would silently share a cache entry even
    # though each points db.RESULTS_DB_PATH at a different fixture database.
    st.cache_data.clear()
    yield


@pytest.fixture
def con(tmp_path, monkeypatch):
    """Points db.RESULTS_DB_PATH at a fresh temp-file fixture DB for the test.

    db.py does `from config import RESULTS_DB_PATH`, which binds the value
    into db's own module namespace at import time -- patching
    config.RESULTS_DB_PATH would not affect db (it already has its own
    binding), so we patch db.RESULTS_DB_PATH directly. Since db.py's
    functions look up the bare name `RESULTS_DB_PATH` in their enclosing
    module's globals at call time (not at def time), this monkeypatch is
    picked up by every call made during the test.
    """
    path = tmp_path / "fixture.duckdb"
    _write_fixture_db(path)
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(path))
    return path


# --- the cap predicate ---


def test_no_cap_includes_the_null_era(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",))
    assert len(df) == 1
    assert df.iloc[0]["node_name"] == "a0121"


def test_no_cap_includes_the_zero_cap_era(con):
    """The collector switched from leaving the cap columns NULL to writing 0.
    A run at (0, 0) draws full power and scores like an uncapped run, so it is
    uncapped data; filtering on `cpu_power_cap IS NULL` alone hid it."""
    df = db.get_rows("no_cap", ("cpu",), ("STREAM",))
    assert len(df) == 1
    assert df.iloc[0]["cpu_power_cap"] == 0
    assert df.iloc[0]["gpu_power_cap"] == 0


def test_no_cap_excludes_a_real_power_cap(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",))
    # h22-05's two capped rows are out; only the uncapped h22-04 row is left.
    assert list(df["node_name"]) == ["h22-04"]


def test_capped_selects_only_rows_with_a_positive_gpu_cap(con):
    df = db.get_rows("capped", ("h100",), ("GPU_STREAM",))
    assert len(df) == 2
    assert set(df["gpu_power_cap"]) == {600}


def test_unknown_cap_mode_is_rejected(con):
    with pytest.raises(ValueError):
        db.get_rows("baseline", ("a100",), ("HPL",))


# --- get_rows ---


def test_get_rows_requires_non_empty_selection(con):
    with pytest.raises(ValueError):
        db.get_rows("no_cap", (), ("HPL",))
    with pytest.raises(ValueError):
        db.get_rows("no_cap", ("a100",), ())


def test_get_rows_returns_every_column_the_pages_read(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",))
    assert list(df.columns) == [
        "partition", "node_name", "benchmark_name", "gpu_id",
        "epoch_timestamp", "uptime_seconds",
        "benchmark_score", "avg_freq_mhz", "total_power_w",
        "total_power_mem_w", "temperature_c",
        "cpu_power_cap", "gpu_power_cap",
    ]


def test_get_rows_filters_by_node(con):
    df = db.get_rows("no_cap", ("a100", "a40"), ("HPL",), nodes=("a0121",))
    assert list(df["node_name"]) == ["a0121"]


def test_get_rows_filters_by_power_cap(con):
    df = db.get_rows("capped", ("h100",), ("GPU_DGEMM", "GPU_STREAM"),
                     power_caps=(300,))
    assert list(df["node_name"]) == ["h22-06"]


def test_get_rows_handles_multiple_partitions(con):
    df = db.get_rows("no_cap", ("a100", "a40"), ("HPL",))
    assert sorted(df["partition"]) == ["a100", "a40"]


def test_get_rows_returns_no_cluster_column(con):
    # The derived cluster column is gone: partition alone identifies the
    # machine group now, and the single-letter cluster was the confusing part.
    df = db.get_rows("no_cap", ("multinode",), ("OSU",))
    assert len(df) == 1
    assert "cluster" not in df.columns


# --- epoch_timestamp = 0 ---


def test_epoch_zero_included_when_no_date_filter(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",))
    assert list(df["epoch_timestamp"]) == [0]


def test_epoch_zero_excluded_when_both_bounds_set(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_from=date(2025, 1, 1), date_to=date(2025, 12, 31))
    assert len(df) == 0


def test_epoch_zero_excluded_when_only_date_to_set(con):
    # Regression test: with no lower bound, epoch_timestamp=0 trivially
    # satisfies `epoch_timestamp <= date_to`, so it must be excluded explicitly.
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_to=date(2025, 12, 31))
    assert len(df) == 0


def test_epoch_zero_excluded_when_only_date_from_set(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_from=date(2025, 1, 1))
    assert len(df) == 0


def test_epoch_zero_rule_applies_in_capped_mode_too(con):
    """The Powercap page is the only page that will ever see epoch-zero rows,
    so the rule cannot live only on the no_cap path."""
    con2 = duckdb.connect(str(con))
    try:
        con2.execute("""
            INSERT INTO results VALUES
            ('h100', 'h22-07', 'GPU_STREAM', 'GPU0', 0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 600)
        """)
    finally:
        con2.close()
    st.cache_data.clear()

    unbounded = db.get_rows("capped", ("h100",), ("GPU_STREAM",))
    assert 0 in list(unbounded["epoch_timestamp"])

    bounded = db.get_rows("capped", ("h100",), ("GPU_STREAM",),
                          date_from=date(2025, 1, 1))
    assert 0 not in list(bounded["epoch_timestamp"])


def test_real_row_survives_a_date_to_only_filter(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",), date_to=date(2025, 1, 2))
    assert list(df["epoch_timestamp"]) == [1735689600]


def test_real_row_survives_a_date_from_only_filter(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",), date_from=date(2025, 1, 1))
    assert list(df["epoch_timestamp"]) == [1735689600]


def test_real_row_survives_both_bounds(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",),
                     date_from=date(2025, 1, 1), date_to=date(2025, 1, 2))
    assert list(df["epoch_timestamp"]) == [1735689600]


# --- date range validation ---


def test_is_valid_date_range_accepts_open_ended():
    assert db.is_valid_date_range(None, None) is True
    assert db.is_valid_date_range(date(2026, 1, 1), None) is True
    assert db.is_valid_date_range(None, date(2026, 1, 1)) is True


def test_is_valid_date_range_rejects_from_after_to():
    assert db.is_valid_date_range(date(2026, 6, 1), date(2026, 1, 1)) is False


def test_is_valid_date_range_accepts_equal_bounds():
    assert db.is_valid_date_range(date(2026, 1, 1), date(2026, 1, 1)) is True


# --- date bounds are UTC, independent of host timezone ---


def test_date_bounds_are_exact_utc_epoch_seconds(con):
    """Pins the exact epoch bounds built for a known date, so this can't
    silently drift if someone reintroduces a naive (host-local) conversion.

    2026-01-01 00:00:00 UTC == 1767225600; 2026-01-01 23:59:59.999999 UTC
    truncates (via int()) to 1767311999. These are hardcoded independently of
    datetime.combine precisely so a bug in the production conversion can't
    cancel out against an identical bug in the test's own computation.
    """
    expected_from = 1767225600
    expected_to = 1767311999

    con2 = duckdb.connect(str(con))
    try:
        con2.execute("""
            INSERT INTO results VALUES
            ('a100', 'a0999', 'HPL', '', ?, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', '', ?, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', '', ?, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', '', ?, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL)
        """, [expected_from - 1, expected_from, expected_to, expected_to + 1])
    finally:
        con2.close()
    st.cache_data.clear()

    df = db.get_rows("no_cap", ("a100",), ("HPL",),
                     date_from=date(2026, 1, 1), date_to=date(2026, 1, 1))
    assert sorted(df["benchmark_score"]) == [2.0, 3.0]


@pytest.mark.parametrize("tz_name", ["UTC", "Europe/Berlin", "America/New_York"])
def test_date_bounds_stable_across_host_timezones(con, monkeypatch, tz_name):
    """Same query, same fixture, different TZ env vars -- must return the same
    rows every time. This proves the result doesn't depend on the host's local
    timezone at all, rather than just checking behaviour under whatever TZ this
    test happens to run in.
    """
    import time as time_module

    monkeypatch.setenv("TZ", tz_name)
    time_module.tzset()
    try:
        st.cache_data.clear()
        df = db.get_rows("no_cap", ("a100",), ("HPL",),
                         date_from=date(2025, 1, 1), date_to=date(2025, 1, 2))
        assert list(df["epoch_timestamp"]) == [1735689600]

        st.cache_data.clear()
        df2 = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                          date_from=date(2025, 1, 1))
        assert len(df2) == 0
    finally:
        monkeypatch.delenv("TZ", raising=False)
        time_module.tzset()


def test_utc_date_conversion_matches_hand_computed_bounds():
    """Direct unit check of the conversion itself (independent of the DB),
    pinned against hand-computed UTC epoch seconds for a known date so any
    regression to a naive/local conversion is caught immediately.
    """
    d = date(2025, 9, 26)
    lo = int(datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp())
    hi = int(datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp())
    assert lo == 1758844800
    assert hi == 1758931199


# --- cascading option lookups ---


def test_get_partitions_lists_only_uncapped_partitions(con):
    assert db.get_partitions("no_cap") == [
        "a100", "a40", "cpu", "h100", "multinode"
    ]


def test_get_partitions_excludes_an_entirely_capped_partition(con):
    """'preempt' has only capped rows in the fixture, so it must not appear as
    an option on any page that reads the uncapped slice."""
    assert "preempt" not in db.get_partitions("no_cap")
    assert "preempt" in db.get_partitions("capped")


def test_get_benchmarks_lists_only_uncapped_benchmarks(con):
    assert db.get_benchmarks("no_cap") == [
        "GPU_STREAM", "HPL", "OSU", "STREAM"
    ]


def test_get_benchmarks_excludes_an_entirely_capped_benchmark(con):
    assert "GPU_DGEMM" not in db.get_benchmarks("no_cap")


def test_get_benchmarks_cascades_from_the_partitions(con):
    # 'cpu' only ran STREAM, so offering it anything else would produce a
    # "No data for this selection." dead end.
    assert db.get_benchmarks("no_cap", ("cpu",)) == ["STREAM"]


def test_get_nodes_cascades_from_partitions_and_benchmarks(con):
    assert db.get_nodes("no_cap", ("h100",), ("GPU_STREAM",)) == ["h22-04"]
    assert db.get_nodes("capped", ("h100",), ("GPU_STREAM",)) == ["h22-05"]


def test_get_nodes_returns_osu_pairs_verbatim(con):
    # An OSU run is between two nodes and node_name holds both, comma
    # separated. The pair is the unit of selection; it is not split here.
    assert db.get_nodes("no_cap", ("multinode",), ("OSU",)) == ["f0122,f0123"]


def test_get_power_caps_lists_the_caps_actually_present(con):
    assert db.get_power_caps("capped", ("h100",)) == [300, 600]
    assert db.get_power_caps("capped", ("h100",), ("GPU_STREAM",)) == [600]


def test_get_power_caps_skips_nulls(con):
    # In no_cap mode the column is NULL or 0; a None in an option list would
    # render as an empty choice.
    assert None not in db.get_power_caps("no_cap")


def test_get_gpu_ids_lists_the_gpus_that_reported(con):
    assert db.get_gpu_ids("capped", ("h100",), ("GPU_STREAM",)) == [
        "GPU0", "GPU1"
    ]


def test_get_gpu_ids_is_empty_for_a_cpu_benchmark(con):
    # CPU benchmarks store an empty string, not NULL. An empty result is what
    # tells the Node page there is nothing to collapse a median across.
    assert db.get_gpu_ids("no_cap", ("cpu",), ("STREAM",)) == []


# --- concurrency ---


def test_concurrent_calls_all_return_correct_data(con):
    """Regression test for the shared-singleton-connection bug.

    db.py once cached a single duckdb.DuckDBPyConnection via st.cache_resource
    and every query ran against that one shared object from whatever thread
    happened to be running. DuckDBPyConnection.execute()/fetchdf() is not safe
    for concurrent use from multiple threads against one connection:
    interleaved calls corrupt each other's in-flight result, and fetchdf() can
    return None instead of a DataFrame for the "loser" thread of a race --
    which st.cache_data then caches under that thread's own (otherwise
    correct) argument tuple for the full TTL.

    Each call now opens and closes its own connection, so there is no shared
    connection object for concurrent threads to race on.
    """
    # Distinct combinations so st.cache_data can't serve one shared cache hit
    # for every thread -- the query body actually has to run concurrently.
    combos = [
        ("no_cap", ("a100",), ("HPL",), None, 1),
        ("no_cap", ("a40",), ("HPL",), None, 1),
        ("no_cap", ("h100",), ("GPU_STREAM",), None, 1),
        ("no_cap", ("multinode",), ("OSU",), None, 1),
        ("no_cap", ("a100", "a40"), ("HPL",), None, 2),
        ("capped", ("h100",), ("GPU_STREAM",), None, 2),
        ("no_cap", ("h100",), ("GPU_STREAM",), date(2025, 1, 1), 0),
    ]
    calls = combos * 15

    results = [None] * len(calls)
    errors = [None] * len(calls)

    def worker(i, args):
        cap_mode, partitions, benchmarks, date_from, _expected = args
        try:
            results[i] = db.get_rows(
                cap_mode, partitions, benchmarks, date_from=date_from
            )
        except Exception as e:  # noqa: BLE001 - capture anything for the assertion
            errors[i] = e

    threads = [
        threading.Thread(target=worker, args=(i, args))
        for i, args in enumerate(calls)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [None] * len(calls), \
        f"concurrent calls raised: {[e for e in errors if e]}"
    for i, (df, args) in enumerate(zip(results, calls)):
        expected_len = args[-1]
        assert df is not None, f"call {i} returned None instead of a DataFrame"
        assert len(df) == expected_len, \
            f"call {i} expected {expected_len} rows, got {len(df)}"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_db.py -v`

Expected: FAIL — `AttributeError: module 'db' has no attribute 'get_rows'` on most tests.

- [ ] **Step 3: Rewrite `db.py`**

Replace the whole of `db.py` with:

```python
from datetime import datetime, time, timezone

import duckdb
import streamlit as st

from config import RESULTS_DB_PATH

# "Not power-capped" means no cap was applied, however the collector recorded
# it. Rows written before ~2026-01-30 leave both cap columns NULL; rows written
# after set both to 0. The two eras are disjoint in time, cover the same nodes,
# and produce the same medians -- and a run at gpu_power_cap = 0 draws full
# power and scores like an uncapped run, which a genuine 0 W cap could not.
# Filtering on `cpu_power_cap IS NULL` alone silently hid every row from the
# newer era, along with the whole 'cpu' partition and all of OSU.
NO_CAP = (
    "((cpu_power_cap IS NULL AND gpu_power_cap IS NULL) "
    "OR (cpu_power_cap = 0 AND gpu_power_cap = 0))"
)

# The Powercap page's slice. cpu_power_cap is only ever NULL or 0, so
# gpu_power_cap is the only cap that ever varies.
CAPPED = "(cpu_power_cap > 0 OR gpu_power_cap > 0)"

CAP_PREDICATES = {"no_cap": NO_CAP, "capped": CAPPED}


def _cap_predicate(cap_mode):
    """The SQL for one cap mode. Defined here and nowhere else: a page that
    wrote its own cap filter would be a second definition to keep in step."""
    try:
        return CAP_PREDICATES[cap_mode]
    except KeyError:
        raise ValueError(
            f"cap_mode must be one of {sorted(CAP_PREDICATES)}, got {cap_mode!r}"
        ) from None


def _in_clause(column, values, where, params):
    where.append(f"{column} IN ({','.join(['?'] * len(values))})")
    params.extend(values)


def _add_date_bounds(where, params, date_from, date_to):
    """Appends the date conditions, in both cap modes.

    epoch_timestamp = 0 marks a timestamp-capture bug, not a run at the epoch.
    Those rows are real data and stay visible while no date bound is set, but
    once the reader picks a window they cannot honestly be placed in it. With
    no lower bound, 0 trivially satisfies `<= date_to`, so the exclusion has to
    be explicit rather than implied by the bounds.

    Date bounds are interpreted as UTC calendar days, not the host's local
    timezone: datetime.combine(date, time.min/max) alone builds a naive
    datetime, and .timestamp() reads a naive datetime as local time. That made
    the row count for a given date depend on the timezone of whatever machine
    is running the dashboard (verified: 2025-09-26 returns 442 rows read as
    Europe/Berlin local time vs. 654 read as UTC). Pinning tzinfo explicitly
    makes the bounds deterministic regardless of host TZ.
    """
    if date_from is None and date_to is None:
        return
    where.append("epoch_timestamp > 0")
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(
            int(datetime.combine(date_from, time.min, tzinfo=timezone.utc).timestamp())
        )
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(
            int(datetime.combine(date_to, time.max, tzinfo=timezone.utc).timestamp())
        )


def is_valid_date_range(date_from, date_to):
    if date_from is not None and date_to is not None:
        return date_from <= date_to
    return True


@st.cache_data(ttl=300)
def get_rows(cap_mode, partitions, benchmarks, nodes=None, power_caps=None,
             date_from=None, date_to=None):
    """Every page's query. The WHERE clause has the same shape on all six
    pages, so six per-page query functions would be six copies of one thing --
    and six places for the cap predicate to drift.

    Returns every column any page reads, including the two cap columns: the
    Powercap page groups by gpu_power_cap and the others use them for nothing,
    which costs one integer per row and saves a second query shape.
    """
    if not partitions or not benchmarks:
        raise ValueError("partitions and benchmarks must each be non-empty")

    where = [_cap_predicate(cap_mode)]
    params = []
    _in_clause("partition", partitions, where, params)
    _in_clause("benchmark_name", benchmarks, where, params)
    if nodes:
        _in_clause("node_name", nodes, where, params)
    if power_caps:
        _in_clause("gpu_power_cap", power_caps, where, params)
    _add_date_bounds(where, params, date_from, date_to)

    sql = f"""
        SELECT
            partition,
            node_name,
            benchmark_name,
            gpu_id,
            epoch_timestamp,
            uptime_seconds,
            benchmark_score,
            avg_freq_mhz,
            total_power_w,
            total_power_mem_w,
            temperature_c,
            cpu_power_cap,
            gpu_power_cap
        FROM results
        WHERE {' AND '.join(where)}
    """
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return con.execute(sql, params).fetchdf()


def _distinct(cap_mode, column, filters, extra=None):
    """Sorted distinct values of one column under a cap mode and some filters.

    `column` and `extra` are interpolated rather than parameterised because
    they are fixed strings chosen by the functions below -- never user input.
    Every value that reaches a filter is bound as a parameter.
    """
    where = [_cap_predicate(cap_mode)]
    params = []
    for name, values in filters.items():
        if values:
            _in_clause(name, values, where, params)
    if extra:
        where.append(extra)

    sql = (
        f"SELECT DISTINCT {column} FROM results "
        f"WHERE {' AND '.join(where)} ORDER BY 1"
    )
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return [r[0] for r in con.execute(sql, params).fetchall()]


# The option lookups cascade: each one narrows by the selections made to its
# left in the filter bar. Most (partition, benchmark) combinations do not
# exist, so an uncascaded list offers dead ends -- and which combinations exist
# changes as the cluster is re-benchmarked, so it is read, never enumerated.


@st.cache_data(ttl=300)
def get_partitions(cap_mode):
    return _distinct(cap_mode, "partition", {})


@st.cache_data(ttl=300)
def get_benchmarks(cap_mode, partitions=()):
    return _distinct(cap_mode, "benchmark_name", {"partition": partitions})


@st.cache_data(ttl=300)
def get_nodes(cap_mode, partitions=(), benchmarks=()):
    return _distinct(
        cap_mode, "node_name",
        {"partition": partitions, "benchmark_name": benchmarks},
    )


@st.cache_data(ttl=300)
def get_power_caps(cap_mode, partitions=(), benchmarks=()):
    return _distinct(
        cap_mode, "gpu_power_cap",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra="gpu_power_cap IS NOT NULL",
    )


@st.cache_data(ttl=300)
def get_gpu_ids(cap_mode, partitions=(), benchmarks=()):
    """Distinct GPU ids that actually reported. Empty for a CPU benchmark,
    which stores an empty string rather than NULL -- that emptiness is how the
    Node page knows there are no per-GPU rows to collapse."""
    return _distinct(
        cap_mode, "gpu_id",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra="gpu_id IS NOT NULL AND gpu_id <> ''",
    )
```

- [ ] **Step 4: Run the db tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_db.py -v`

Expected: PASS, every test.

- [ ] **Step 5: Update the two callers**

In `filters.py`, lines 26–27 become:

```python
        all_partitions = db.get_partitions("no_cap")
        all_benchmarks = db.get_benchmarks("no_cap", tuple(
            st.session_state.get(PARTITION_KEY, [])
        ))
```

In `views/distributions.py`, line 36 becomes:

```python
            df = db.get_rows(
                "no_cap", partitions, benchmarks,
                date_from=date_from, date_to=date_to,
            )
```

- [ ] **Step 6: Run the whole suite**

Run: `make test`

Expected: PASS, **except** `test_zero_row_selection_shows_no_data_message`, which cascading breaks. That test reached the no-data state by picking `a100` and then `GPU_SGEMM`, a benchmark only `a40` runs. Cascading removes `GPU_SGEMM` from `a100`'s options, so `.select()` becomes a silent no-op, the Benchmark filter stays empty and the page shows the gate message instead.

Its purpose still holds — the page must say "No data for this selection." when a valid selection returns no rows — but its route is gone: cascading guarantees every offered pair has rows. Reroute it through an empty date window, which is the only remaining route:

```python
def test_zero_row_selection_shows_no_data_message():
    at = _run_app()
    _select_filters(at)
    # Cascading means an offered partition+benchmark pair always has rows, so
    # picking a benchmark the partition never ran is no longer possible. A date
    # window predating the dataset is the remaining route to zero rows, and it
    # stays empty as the database grows forward.
    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=30)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]
```

Then re-run `make test`: every test PASS. The other assertions in that file are structural (`len(plotly_chart) == 5`, the caption ends in `rows`), so the widened uncapped slice does not disturb them.

- [ ] **Step 7: Look at the app once, by hand**

Run: `make serve`, open the dashboard, and confirm the Partition dropdown now offers `cpu` and the Benchmark dropdown offers `OSU` — the two things the old predicate hid. Then pick `cpu` and confirm Benchmark narrows rather than offering every benchmark. Stop the server.

- [ ] **Step 8: Commit**

```bash
git add db.py tests/test_db.py filters.py views/distributions.py
git commit -m "feat: treat a zero power cap as uncapped and cascade the option lists"
```

---

### Task 3: `filters.py` — a declarative per-page spec

Six pages need different widget sets, cardinalities and required sets. This task builds the spec mechanism and the partition/benchmark/date widgets on it; the node widget and the GPU toggle come in Task 6, once there is a page that needs them.

**Files:**
- Modify: `filters.py` (whole file)
- Create: `tests/test_filters.py`
- Modify: `views/distributions.py:25-30` (pass a `Spec`, read the selection dict)

`tests/test_filters_error_handling.py` is deliberately **not** modified here: its assertions describe behaviour the rewrite must preserve, so leaving it untouched is what proves the rewrite preserved it. Task 4 changes only the page path in it.

**Interfaces:**
- Consumes: `db.get_partitions`, `db.get_benchmarks` from Task 2.
- Produces:
  - `filters.Spec(cap_mode="no_cap", partition=None, node=None, benchmark=None, dates=False, gpu_median_toggle=False, required=())` — a frozen dataclass. `partition`/`node`/`benchmark` are `"single"`, `"multi"` or `None`. `required` is a tuple of widget names drawn from `{"partition", "benchmark", "node"}`.
  - `filters.render(spec) -> None`
  - `filters.is_ready(spec) -> bool`
  - `filters.get_selection(spec) -> dict` with keys `partition`, `benchmark`, `node`, `date_from`, `date_to`, `gpu_median`. A `"single"` widget gives a scalar or `None`; a `"multi"` widget gives a tuple (hashable, so it passes straight into an `st.cache_data` query).
  - Session-state key constants `PARTITION_KEY`, `BENCHMARK_KEY`, `NODE_KEY`, `DATE_FROM_KEY`, `DATE_TO_KEY`, `GPU_MEDIAN_KEY`, `NODE_SEARCH_KEY`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_filters.py`:

```python
"""Unit tests for the filter spec's pure parts.

render() needs a Streamlit script context, so it is exercised end to end by
the AppTest suites instead. Everything here -- readiness, selection shape and
the pruning rule -- is testable by writing st.session_state directly.
"""
import pytest
import streamlit as st

import filters


@pytest.fixture(autouse=True)
def _clear_state():
    st.session_state.clear()
    yield
    st.session_state.clear()


MULTI = filters.Spec(
    partition="multi", benchmark="multi", dates=True,
    required=("partition", "benchmark"),
)
SINGLE = filters.Spec(
    partition="single", node="single", benchmark="single", dates=True,
    gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)


def test_spec_defaults_to_the_uncapped_slice():
    assert filters.Spec().cap_mode == "no_cap"


def test_is_ready_is_false_until_every_required_widget_is_set():
    assert filters.is_ready(MULTI) is False
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    assert filters.is_ready(MULTI) is False
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is True


def test_is_ready_ignores_widgets_the_spec_does_not_require():
    # The Node page requires a node; the Histograms page does not, and must
    # not be gated on one.
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is True
    assert filters.is_ready(SINGLE) is False


def test_is_ready_treats_an_empty_multiselect_as_unset():
    st.session_state[filters.PARTITION_KEY] = []
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    assert filters.is_ready(MULTI) is False


def test_selection_returns_tuples_for_multi_widgets():
    # Tuples, not lists: these go straight into st.cache_data-decorated
    # queries, which hash their arguments.
    st.session_state[filters.PARTITION_KEY] = ["a100", "a40"]
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    selection = filters.get_selection(MULTI)
    assert selection["partition"] == ("a100", "a40")
    assert selection["benchmark"] == ("HPL",)


def test_selection_returns_scalars_for_single_widgets():
    st.session_state[filters.PARTITION_KEY] = "a100"
    st.session_state[filters.NODE_KEY] = "a0121"
    st.session_state[filters.BENCHMARK_KEY] = "HPL"
    selection = filters.get_selection(SINGLE)
    assert selection["partition"] == "a100"
    assert selection["node"] == "a0121"
    assert selection["benchmark"] == "HPL"


def test_selection_is_none_for_widgets_the_spec_omits():
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    selection = filters.get_selection(MULTI)
    assert selection["node"] is None


def test_selection_reports_the_gpu_median_toggle():
    assert filters.get_selection(SINGLE)["gpu_median"] is False
    st.session_state[filters.GPU_MEDIAN_KEY] = True
    assert filters.get_selection(SINGLE)["gpu_median"] is True


def test_prune_drops_a_multi_value_that_is_no_longer_an_option():
    # Cascading means an option list can shrink under a stored selection:
    # pick a partition that never ran the benchmark you had chosen and that
    # benchmark disappears. Left alone, Streamlit keeps the stale value and
    # the page queries for rows that cannot exist.
    st.session_state[filters.BENCHMARK_KEY] = ["HPL", "GPU_SGEMM"]
    filters.prune(MULTI, {"benchmark": ["HPL", "STREAM"]})
    assert st.session_state[filters.BENCHMARK_KEY] == ["HPL"]


def test_prune_leaves_a_still_valid_multi_value_alone():
    st.session_state[filters.BENCHMARK_KEY] = ["HPL"]
    filters.prune(MULTI, {"benchmark": ["HPL", "STREAM"]})
    assert st.session_state[filters.BENCHMARK_KEY] == ["HPL"]


def test_prune_clears_a_single_value_that_is_no_longer_an_option():
    st.session_state[filters.NODE_KEY] = "a0121"
    filters.prune(SINGLE, {"node": ["h22-04"]})
    assert st.session_state[filters.NODE_KEY] is None


def test_prune_ignores_widgets_with_no_option_list_this_run():
    # A DB read failure leaves some option lists absent entirely; pruning
    # against a missing list would wipe a selection the user can still use
    # once the database comes back.
    st.session_state[filters.PARTITION_KEY] = ["a100"]
    filters.prune(MULTI, {})
    assert st.session_state[filters.PARTITION_KEY] == ["a100"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters.py -v`

Expected: FAIL — `AttributeError: module 'filters' has no attribute 'Spec'`

- [ ] **Step 3: Rewrite `filters.py`**

Replace the whole of `filters.py` with:

```python
import logging
from dataclasses import dataclass

import duckdb
import streamlit as st

import db

PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
NODE_KEY = "filter_nodes"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"
GPU_MEDIAN_KEY = "filter_gpu_median"
NODE_SEARCH_KEY = "filter_node_search"

# Which session-state key each widget name owns. One mapping, used by
# readiness, selection and pruning alike, so the three cannot disagree.
KEYS = {
    "partition": PARTITION_KEY,
    "benchmark": BENCHMARK_KEY,
    "node": NODE_KEY,
}


@dataclass(frozen=True)
class Spec:
    """What one page wants from the filter bar.

    partition/node/benchmark are "single", "multi" or None (widget absent).
    `required` names the widgets that must hold a value before the page
    queries anything -- is_ready is derived from it rather than hand-written
    per page, which is what stops six pages drifting apart on when they start
    querying.

    The session-state keys are module constants shared by every page, so a
    Partition chosen on one page survives a switch to another, and one page
    can hand off to another simply by writing them (see seed()).
    """

    cap_mode: str = "no_cap"
    partition: str | None = None
    node: str | None = None
    benchmark: str | None = None
    dates: bool = False
    gpu_median_toggle: bool = False
    required: tuple = ()


def _as_list(value):
    """The stored value as a list, whatever shape it was stored in.

    Streamlit stores a multiselect's value as a list and a selectbox's as a
    scalar, and every page shares these keys. Switching pages therefore hands
    each function a value in the other page's shape, and converting by the
    declared cardinality is silently wrong in both directions: list("a100")
    splits a partition name into four characters, and wrapping a stored list
    for a single-select page nests a list where a scalar belongs. Normalising
    by the value's actual type is what makes a page switch safe.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def selected(key, cardinality):
    """The current selection for one widget, always as a list.

    Empty when the spec omits the widget: a value may still be sitting in
    session state from a page that did include it, and feeding that into a
    cascading lookup would filter by a dimension this page does not show.
    """
    if cardinality is None:
        return []
    return _as_list(st.session_state.get(key))


def prune(spec, options):
    """Drops session-state values that are no longer valid options.

    Cascading means an option list can shrink under a selection that is
    already stored -- pick a partition that never ran the benchmark you had
    chosen and that benchmark disappears from the list. Streamlit would keep
    the stale value and the page would query for rows that cannot exist, with
    nothing on screen to explain why. This has to run before the widget is
    constructed, because the widget takes its value from session state.

    A widget with no option list this run (a DB read failed, or the spec does
    not include it) is left alone: wiping a selection because the database was
    briefly unreachable would lose work the reader can still use.

    Pruning also converts between the two stored shapes: the same key is
    written as a list by a multi-select page and a scalar by a single-select
    page, so a selection carried over from the other kind of page has to
    arrive here in the shape this page expects before its widget is built.
    """
    for name, cardinality in (
        ("partition", spec.partition),
        ("benchmark", spec.benchmark),
        ("node", spec.node),
    ):
        if not cardinality or name not in options:
            continue
        key = KEYS[name]
        valid = options[name]
        kept = [v for v in _as_list(st.session_state.get(key)) if v in valid]
        if cardinality == "single":
            st.session_state[key] = kept[0] if kept else None
        else:
            st.session_state[key] = kept


def is_ready(spec):
    """True once every widget named in spec.required holds a value."""
    return all(
        bool(st.session_state.get(KEYS[name])) for name in spec.required
    )


def get_selection(spec):
    """The current selection as a dict.

    A "single" widget gives a scalar or None; a "multi" widget gives a tuple,
    which is hashable and so can be passed straight to an st.cache_data
    -decorated query. A widget the spec omits reads None.
    """
    return {
        "partition": _value(PARTITION_KEY, spec.partition),
        "benchmark": _value(BENCHMARK_KEY, spec.benchmark),
        "node": _value(NODE_KEY, spec.node),
        "date_from": st.session_state.get(DATE_FROM_KEY) if spec.dates else None,
        "date_to": st.session_state.get(DATE_TO_KEY) if spec.dates else None,
        "gpu_median": bool(st.session_state.get(GPU_MEDIAN_KEY)),
    }


def _value(key, cardinality):
    if cardinality is None:
        return None
    values = _as_list(st.session_state.get(key))
    if cardinality == "single":
        return values[0] if values else None
    return tuple(values)


def _options(spec):
    """Reads the option list for each widget the spec asks for, cascading:
    benchmarks are narrowed by the chosen partitions."""
    options = {}
    if spec.partition:
        options["partition"] = db.get_partitions(spec.cap_mode)
    partitions = tuple(selected(PARTITION_KEY, spec.partition))
    if spec.benchmark:
        options["benchmark"] = db.get_benchmarks(spec.cap_mode, partitions)
    return options


def render(spec):
    """Renders the filter bar this page's spec asks for.

    The option lookups run before the page's own try/except (they're needed to
    draw the widgets at all), so a DB read failure here is handled locally:
    show a friendly error and fall back to empty option lists rather than
    letting a raw traceback replace the whole page and leave the reader with
    no way to retry. The error renders inline above the bar -- there is no
    sidebar that could survive independently of the page body.
    """
    try:
        options = _options(spec)
    except duckdb.Error:
        logging.exception("Failed to read results.db for the filter widgets")
        options = {}
        read_failed = True
    else:
        read_failed = False

    if read_failed:
        st.error("Couldn't read results.db, retry in a moment.")

    prune(spec, options)

    # One horizontal row under the page tabs, in the order the reader scans:
    # what machine, what benchmark, what time span, then the action.
    # vertical_alignment="bottom" is what puts the button on the same baseline
    # as the inputs -- without it the button floats level with their labels.
    slots = _slots(spec)
    columns = st.columns([width for _, width in slots], vertical_alignment="bottom")
    for column, (name, _width) in zip(columns, slots):
        with column:
            _render_slot(name, spec, options)


def _slots(spec):
    """(name, relative width) for each widget this page shows, left to right."""
    slots = []
    if spec.partition:
        slots.append(("partition", 2))
    if spec.benchmark:
        slots.append(("benchmark", 2))
    if spec.dates:
        slots.append(("from", 1.4))
        slots.append(("to", 1.4))
    slots.append(("refresh", 1))
    return slots


def _render_slot(name, spec, options):
    if name == "partition":
        _selection_widget(
            "Partition", PARTITION_KEY, spec.partition,
            options.get("partition", []),
        )
    elif name == "benchmark":
        _selection_widget(
            "Benchmark", BENCHMARK_KEY, spec.benchmark,
            options.get("benchmark", []),
        )
    elif name == "from":
        st.date_input("From", value=None, key=DATE_FROM_KEY)
    elif name == "to":
        st.date_input("To", value=None, key=DATE_TO_KEY)
    elif name == "refresh":
        if st.button("Refresh", key="filter_refresh"):
            st.cache_data.clear()


def _selection_widget(label, key, cardinality, options):
    if cardinality == "single":
        st.selectbox(
            label, options, index=None, key=key,
            placeholder=f"Choose {label.lower()}",
        )
    else:
        st.multiselect(label, options, key=key)
```

- [ ] **Step 4: Run the filter tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters.py -v`

Expected: PASS, 12 tests.

- [ ] **Step 5: Wire the existing view to a `Spec`**

In `views/distributions.py`, replace lines 23–30 with:

```python
SPEC = filters.Spec(
    cap_mode="no_cap", partition="multi", benchmark="multi", dates=True,
    required=("partition", "benchmark"),
)

st.title("Distributions")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition and Benchmark to see data.")
else:
    selection = filters.get_selection(SPEC)
    partitions = selection["partition"]
    benchmarks = selection["benchmark"]
    date_from = selection["date_from"]
    date_to = selection["date_to"]
```

Everything below that (the date-range check, the query, the chart loop) is unchanged — it already reads the four local names.

- [ ] **Step 6: Confirm the degraded state still works, without touching its test**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters_error_handling.py -v`

Expected: PASS, both tests, unmodified. They assert that a missing database yields the friendly error, two multiselects with empty option lists, the gate message, and nothing in the sidebar. The rewrite has to preserve all of that; editing the test to match a rewrite would defeat the point of having it.

If `test_shows_friendly_error_when_db_missing` fails, the likely cause is `_options` raising before the `try` block or `prune` wiping a selection against an absent option list — fix `filters.py`, not the test.

- [ ] **Step 7: Run the whole suite**

Run: `make test`

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add filters.py tests/test_filters.py views/distributions.py
git commit -m "refactor: drive the filter bar from a per-page spec"
```

---

### Task 4: Rename to Histograms and add the navigation

The page is renamed and `app.py` becomes a real multi-page app. Nothing about its behaviour changes.

**Files:**
- Rename: `views/distributions.py` → `views/histograms.py`
- Rename: `tests/test_distributions_app.py` → `tests/test_histograms_app.py`
- Modify: `app.py` (whole file)
- Modify: `tests/test_filters_error_handling.py:25,53` (page path)
- Modify: `Makefile:7` (`SOURCES`)
- Modify: `README.md` (any reference to the Distributions page)

**Interfaces:**
- Consumes: Task 3's `Spec`.
- Produces: `views/histograms.py` as the default page; `views/node.py` is added to the nav in Task 8.

- [ ] **Step 1: Rename the files with git**

```bash
git mv views/distributions.py views/histograms.py
git mv tests/test_distributions_app.py tests/test_histograms_app.py
```

- [ ] **Step 2: Update the page title and docstring**

In `views/histograms.py`, the title line becomes:

```python
st.title("Histograms")
```

In `tests/test_histograms_app.py`, the module docstring's first line becomes:

```python
"""AppTest-based integration tests for views/histograms.py.
```

and `_run_app` becomes:

```python
def _run_app():
    at = AppTest.from_file("../views/histograms.py")
    at.run(timeout=30)
    return at
```

- [ ] **Step 3: Update the two paths in the error-handling tests**

In `tests/test_filters_error_handling.py`, both occurrences of

```python
    at = AppTest.from_file("../views/distributions.py")
```

become

```python
    at = AppTest.from_file("../views/histograms.py")
```

- [ ] **Step 4: Add a cascading assertion to the Histograms suite**

Append to `tests/test_histograms_app.py`:

```python
def test_benchmark_options_cascade_from_the_chosen_partition():
    """Most (partition, benchmark) combinations do not exist, so an uncascaded
    list offers dead ends.

    The partition is chosen from the database, and chosen specifically as one
    whose benchmark list is shorter than the full list -- otherwise the
    assertion could not tell cascading from no cascading at all. A non-strict
    subset assertion is vacuous here: if the partition were ignored entirely,
    the narrowed list would equal the full list and still be a subset of it.
    Nothing is asserted against a literal benchmark name, because which
    benchmarks exist changes as the cluster is re-benchmarked.
    """
    all_benchmarks = db.get_benchmarks("no_cap")
    partition = next(
        (
            p
            for p in db.get_partitions("no_cap")
            if len(db.get_benchmarks("no_cap", (p,))) < len(all_benchmarks)
        ),
        None,
    )
    if partition is None:
        pytest.skip(
            "every partition runs every benchmark, so cascading is unobservable"
        )

    at = _run_app()
    everything = at.multiselect(key="filter_benchmarks").options

    at.multiselect(key="filter_partitions").select(partition)
    at.run(timeout=30)

    assert not at.exception
    # .select() on an option that is not in the list is a silent no-op in
    # AppTest, so pin that the selection actually landed before reading
    # anything that depends on it.
    assert at.multiselect(key="filter_partitions").value == [partition]
    narrowed = at.multiselect(key="filter_benchmarks").options
    assert narrowed
    assert set(narrowed) < set(everything)
```

This needs `import db` in that file's import block.

**A note that applies to every widget test in this project:** `.select()` on an
option that is not in the widget's list is a silent no-op, not an error. A test
that selects and then asserts can therefore pass or fail for reasons that never
raise. Pin the selection before relying on it.

- [ ] **Step 5: Rewrite `app.py`**

Replace the whole of `app.py` with:

```python
import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

# Pages are added as their specs land. A tab that renders "not built yet" is
# worse than no tab. Final order: Histograms, Node, Correlation, Timeline,
# Powercap, Interconnect.
pg = st.navigation(
    [
        st.Page("views/histograms.py", title="Histograms", default=True),
    ],
    position="top",
)
pg.run()
```

- [ ] **Step 6: Update `make check`**

In `Makefile`, line 7 becomes:

```make
SOURCES := app.py config.py db.py charts.py filters.py metrics.py stats.py views/histograms.py
```

- [ ] **Step 7: Update the README**

In `README.md`, replace every mention of the "Distributions" page with "Histograms". Leave descriptions of what it draws alone — only the name changed.

- [ ] **Step 8: Run the whole suite and the smoke test**

Run: `make check test smoke`

Expected: byte-compile clean, every test PASS, and `smoke OK: HTTP 200 for a gzip-accepting request`.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor: rename the Distributions page to Histograms"
```

---

### Task 5: `charts.py` — adaptive bin count

**Files:**
- Modify: `charts.py:7` (add `MIN_BIN_COUNT`, a `math` import, and `bin_count`)
- Modify: `charts.py:43-45` (bin against the adaptive count)
- Modify: `tests/test_charts.py:38-40` (the fifty-bins test)

**Interfaces:**
- Consumes: nothing.
- Produces: `charts.bin_count(n: int) -> int`, and `charts.BIN_COUNT` / `charts.MIN_BIN_COUNT` as the clamp bounds.

- [ ] **Step 1: Write the failing tests**

In `tests/test_charts.py`, delete `test_build_distribution_uses_fifty_bins` (lines 38–40) and put these five tests in its place:

```python
def test_bin_count_is_the_square_root_clamped_to_the_bounds():
    # ceil(sqrt(n)), so ten values give a handful of bins rather than ten
    # count-1 bars in a fifty-bin picket fence.
    assert charts.bin_count(100) == 10
    assert charts.bin_count(2401) == 49
    assert charts.bin_count(2500) == charts.BIN_COUNT


def test_bin_count_rounds_up_rather_than_down():
    # Every other n asserted here is a perfect square or lands outside the
    # clamp, where ceil and floor agree -- so without this case, changing
    # math.ceil to math.floor would leave the whole suite green while the bin
    # count came out one short for every n that is not a perfect square.
    # sqrt(101) is 10.05: ceil gives 11, floor gives 10, and neither clamp
    # fires.
    assert charts.bin_count(101) == 11


def test_bin_count_never_goes_below_the_floor():
    assert charts.bin_count(1) == charts.MIN_BIN_COUNT
    assert charts.bin_count(0) == charts.MIN_BIN_COUNT


def test_bin_count_never_goes_above_fifty():
    assert charts.bin_count(5000) == charts.BIN_COUNT
    assert charts.bin_count(10_000_000) == charts.BIN_COUNT


def test_build_distribution_bins_a_small_sample_at_the_floor():
    # SAMPLE has seven values: ceil(sqrt(7)) is 3, below the floor.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert len(fig.data[0].y) == charts.MIN_BIN_COUNT


def test_build_distribution_bins_a_large_sample_at_fifty():
    values = [float(v % 97) + 1.0 for v in range(3000)]
    fig = charts.build_distribution(_dist_df(values), "temperature_c", "Temperature")
    assert len(fig.data[0].y) == charts.BIN_COUNT
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`

Expected: FAIL — `AttributeError: module 'charts' has no attribute 'bin_count'`

- [ ] **Step 3: Implement the adaptive count**

At the top of `charts.py`, add `import math` to the standard-library imports and replace line 7 with:

```python
BIN_COUNT = 50
MIN_BIN_COUNT = 5
```

Add, below the constants:

```python
def bin_count(n):
    """Bins for n values: ceil(sqrt(n)), clamped to [MIN_BIN_COUNT, BIN_COUNT].

    A single node contributes on the order of ten runs, and ten values across
    fifty bins is ten count-1 bars -- a picket fence, not a distribution.

    The rule applies to every caller, not just the Node page: the problem
    belongs to the sample size, not to the page asking, and two binning rules
    would stop the Node page's histogram matching the Histograms page it is
    supposed to mirror. Fifty bins are still reached at 2,500 samples, which
    any wide selection clears.
    """
    if n <= 0:
        return MIN_BIN_COUNT
    return int(min(BIN_COUNT, max(MIN_BIN_COUNT, math.ceil(math.sqrt(n)))))
```

In `build_distribution`, replace the `np.histogram_bin_edges` call (lines 43–45) with:

```python
    edges = np.histogram_bin_edges(
        df[metric_column].to_numpy(dtype="float64"), bins=bin_count(len(df))
    )
```

and update the comment above it so it no longer says "Fixed bin count":

```python
    # Edges span every value in the selection, zeros included, because zeros
    # remain in the chart. An explicit count, not numpy's 'auto': Freedman-
    # Diaconis on 40k rows yields hundreds of bins, which turns the shape into
    # noise and makes the per-bar colour meaningless. See bin_count for why
    # the count is not simply fixed at fifty.
```

- [ ] **Step 4: Run the chart tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`

Expected: PASS. Every other test in the file is unaffected: they assert medians, colours, annotations and trace counts, none of which depend on how many bins there are.

- [ ] **Step 5: Run the whole suite**

Run: `make test`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add charts.py tests/test_charts.py
git commit -m "feat: scale the histogram bin count to the sample size"
```

---

### Task 6: `filters.py` — node picker, GPU toggle, and cross-page seeding

The three widgets the Node page needs on top of Task 3's bar.

**Files:**
- Modify: `filters.py` (add `visible_nodes`, `seed`, the node/search/toggle slots, and the node option lookup)
- Modify: `tests/test_filters.py` (add the new tests)

**Interfaces:**
- Consumes: `db.get_nodes`, `db.get_gpu_ids` from Task 2; `Spec`, `prune`, `selected` from Task 3.
- Produces:
  - `filters.NODE_OPTION_LIMIT` — `50`.
  - `filters.visible_nodes(all_nodes, search, selected=None) -> (list[str], int)` — the options actually rendered and the total number of matches.
  - `filters.seed(partition=None, node=None, benchmark=None) -> None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_filters.py`:

```python
NODES = [f"n{i:04d}" for i in range(120)] + ["h22-04", "h22-05"]


def test_visible_nodes_caps_the_rendered_list():
    shown, total = filters.visible_nodes(NODES, search="")
    assert len(shown) == filters.NODE_OPTION_LIMIT
    assert total == len(NODES)


def test_visible_nodes_filters_by_a_case_insensitive_substring():
    shown, total = filters.visible_nodes(NODES, search="H22")
    assert shown == ["h22-04", "h22-05"]
    assert total == 2


def test_visible_nodes_returns_everything_when_it_fits():
    shown, total = filters.visible_nodes(["a", "b"], search="")
    assert shown == ["a", "b"]
    assert total == 2


def test_visible_nodes_always_keeps_the_current_selection():
    # Streamlit raises if a widget's stored value is absent from its options,
    # so the cap must never be allowed to hide the selection itself.
    shown, _total = filters.visible_nodes(NODES, search="", selected="h22-05")
    assert "h22-05" in shown


def test_visible_nodes_ignores_a_selection_that_is_not_a_real_node():
    # A stale hand-off names a node from another partition. prune() clears it;
    # this makes sure it is not resurrected into the option list first.
    shown, _total = filters.visible_nodes(NODES, search="", selected="gone")
    assert "gone" not in shown


def test_visible_nodes_ignores_surrounding_whitespace_in_the_search():
    shown, _total = filters.visible_nodes(NODES, search="  h22-04  ")
    assert shown == ["h22-04"]


def test_seed_writes_the_widget_keys():
    filters.seed(partition="multinode", node="f0122", benchmark="HPL")
    assert st.session_state[filters.PARTITION_KEY] == "multinode"
    assert st.session_state[filters.NODE_KEY] == "f0122"
    assert st.session_state[filters.BENCHMARK_KEY] == "HPL"


def test_seed_leaves_unnamed_keys_alone():
    st.session_state[filters.BENCHMARK_KEY] = "STREAM"
    filters.seed(partition="cpu")
    assert st.session_state[filters.PARTITION_KEY] == "cpu"
    assert st.session_state[filters.BENCHMARK_KEY] == "STREAM"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters.py -v`

Expected: FAIL — `AttributeError: module 'filters' has no attribute 'visible_nodes'`

- [ ] **Step 3: Add the constant and the two functions**

In `filters.py`, add below `NODE_SEARCH_KEY`:

```python
# How many node options are rendered at once. Not sized to today's largest
# partition -- it exists so the widget stays usable as the node count grows,
# which is why the caption reports the true total rather than hiding the
# truncation.
NODE_OPTION_LIMIT = 50
```

Add, below `prune`:

```python
def visible_nodes(all_nodes, search, selected=None):
    """The node options actually rendered, and how many matched in total.

    Streamlit's selectbox filters as you type, but it renders every option it
    is given; a partition with a thousand nodes makes that a thousand-item
    list. The search box narrows first and the cap bounds what is drawn.

    The current selection is always kept: Streamlit raises if a widget's
    stored value is absent from its options, so the cap must never be allowed
    to hide the selection itself. A value that is not a real node is left out
    -- prune() is what clears it.

    The selection goes through _as_list because a page that declares the Node
    widget "multi" stores a list where a "single" page stores a scalar.
    Comparing the raw stored value against the node names silently never
    matches for a list, and the widget then raises on its own value.

    The returned list is therefore at most NODE_OPTION_LIMIT options *plus*
    whatever the selection contributes: the cap bounds how much is drawn, and
    is never allowed to hide the selection.
    """
    term = (search or "").strip().lower()
    matches = [n for n in all_nodes if term in n.lower()] if term else list(all_nodes)
    shown = matches[:NODE_OPTION_LIMIT]
    kept = [v for v in _as_list(selected) if v in all_nodes and v not in shown]
    return kept + shown, len(matches)


def seed(partition=None, node=None, benchmark=None):
    """Pre-sets the filter widgets, for one page handing off to another.

    Every page reads the same session-state keys, so seeding is just writing
    them; the caller then calls st.switch_page. Values written here are
    scalars, for a single-select destination such as the Node page.

    A seeded value that does not exist on the destination is removed by
    prune() during render, so a stale hand-off degrades to an unset filter
    rather than to an empty chart with no explanation.
    """
    for key, value in (
        (PARTITION_KEY, partition),
        (NODE_KEY, node),
        (BENCHMARK_KEY, benchmark),
    ):
        if value is not None:
            st.session_state[key] = value
```

- [ ] **Step 4: Extend the option lookup, the slots and the renderer**

Replace `_options` with:

```python
def _options(spec):
    """Reads the option list for each widget the spec asks for, cascading:
    benchmarks are narrowed by the chosen partitions, nodes by both."""
    options = {}
    if spec.partition:
        options["partition"] = db.get_partitions(spec.cap_mode)
    partitions = tuple(selected(PARTITION_KEY, spec.partition))
    if spec.benchmark:
        options["benchmark"] = db.get_benchmarks(spec.cap_mode, partitions)
    benchmarks = tuple(selected(BENCHMARK_KEY, spec.benchmark))
    if spec.node:
        options["node"] = db.get_nodes(spec.cap_mode, partitions, benchmarks)
    if spec.gpu_median_toggle:
        # Whether there are per-GPU rows to collapse is a property of the data,
        # not of the benchmark's name: a naming convention like "GPU_*" would
        # be one more thing to keep in step as benchmarks are added.
        options["gpu_ids"] = db.get_gpu_ids(spec.cap_mode, partitions, benchmarks)
    return options
```

Replace `_slots` with:

```python
def _slots(spec, options):
    """(name, relative width) for each widget this page shows, left to right.

    The search box sits immediately before the Node box it narrows. The GPU
    toggle appears only when the current selection actually has per-GPU rows.
    """
    slots = []
    if spec.partition:
        slots.append(("partition", 2))
    if spec.node:
        slots.append(("node_search", 1.4))
        slots.append(("node", 2))
    if spec.benchmark:
        slots.append(("benchmark", 2))
    if spec.dates:
        slots.append(("from", 1.4))
        slots.append(("to", 1.4))
    if spec.gpu_median_toggle and options.get("gpu_ids"):
        slots.append(("gpu_median", 1.6))
    slots.append(("refresh", 1))
    return slots
```

In `render`, the line that builds the slot list becomes:

```python
    slots = _slots(spec, options)
```

The `st.columns(...)` line below it and the loop under it are unchanged.

Add the three new branches to `_render_slot`, between the `benchmark` branch and the `from` branch:

```python
    elif name == "node_search":
        st.text_input("Node search", key=NODE_SEARCH_KEY, placeholder="substring")
    elif name == "node":
        all_nodes = options.get("node", [])
        shown, total = visible_nodes(
            all_nodes,
            st.session_state.get(NODE_SEARCH_KEY, ""),
            st.session_state.get(NODE_KEY),
        )
        _selection_widget("Node", NODE_KEY, spec.node, shown)
        # More matches than the cap means the list was truncated. More shown
        # than matched means the selection was reinserted over the search --
        # the case where the reader most needs telling, and the one a single
        # `total > len(shown)` guard silently skips, because a search matching
        # nothing leaves total at 0 while the reinserted selection makes the
        # rendered list 1.
        if total > NODE_OPTION_LIMIT:
            st.caption(f"showing {NODE_OPTION_LIMIT} of {total} — type to narrow")
        elif len(shown) > total:
            st.caption("showing the current selection, which the search excludes")
```

and, after the `to` branch:

```python
    elif name == "gpu_median":
        st.toggle("Median across GPUs", key=GPU_MEDIAN_KEY)
```

- [ ] **Step 5: Run the filter tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters.py -v`

Expected: PASS, 20 tests.

- [ ] **Step 6: Run the whole suite**

Run: `make test`

Expected: PASS. The Histograms page's spec sets neither `node` nor `gpu_median_toggle`, so its bar is unchanged and `test_filter_widgets_are_not_in_the_sidebar` still counts two multiselects, two date inputs and one button.

- [ ] **Step 7: Commit**

```bash
git add filters.py tests/test_filters.py
git commit -m "feat: add the node picker, the GPU median toggle and filter seeding"
```

---

### Task 7: `charts.py` — `build_timeline`

**Files:**
- Modify: `charts.py` (add `build_timeline` and its constants)
- Create: `tests/test_timeline_chart.py`

**Interfaces:**
- Consumes: `stats.metric_stats`.
- Produces: `charts.build_timeline(df, metric_column, label, gpu_median=False) -> plotly.graph_objects.Figure`. `df` must carry `epoch_timestamp` and the metric column; `gpu_id` is optional and an empty string means "no GPU reported". Also `charts.ROLLING_WINDOW` (`5`), `charts.ROLLING_LINE_COLOR`, `charts.BAND_COLOR`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_timeline_chart.py`:

```python
import pandas as pd

import charts

# Two GPUs reporting at three timestamps. GPU0's last reading is a zero --
# a sensor that reported nothing, which stays on the chart but must not move
# the median.
GPU_ROWS = pd.DataFrame({
    "epoch_timestamp": [100, 100, 200, 200, 300, 300],
    "gpu_id": ["GPU0", "GPU1", "GPU0", "GPU1", "GPU0", "GPU1"],
    "temperature_c": [50.0, 52.0, 51.0, 55.0, 0.0, 54.0],
})

# A CPU benchmark: gpu_id is an empty string, one row per timestamp.
CPU_ROWS = pd.DataFrame({
    "epoch_timestamp": [100, 200, 300, 400],
    "gpu_id": ["", "", "", ""],
    "temperature_c": [40.0, 42.0, 41.0, 43.0],
})


def _named(fig):
    return [t.name for t in fig.data]


def test_one_trace_per_gpu_plus_the_rolling_median():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    assert "GPU0" in _named(fig)
    assert "GPU1" in _named(fig)
    assert any("rolling median" in (n or "") for n in _named(fig))


def test_gpu_traces_are_lines_with_markers():
    # Some nodes contribute a handful of runs; a six-point line without
    # markers reads as a continuous signal it is not.
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    gpu_traces = [t for t in fig.data if t.name in ("GPU0", "GPU1")]
    assert len(gpu_traces) == 2
    for trace in gpu_traces:
        assert trace.mode == "lines+markers"


def test_gpu_colours_come_from_viridis():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    by_name = {t.name: t for t in fig.data}
    assert by_name["GPU0"].line.color == "rgb(68, 1, 84)"
    assert by_name["GPU1"].line.color == "rgb(253, 231, 37)"


def test_median_toggle_collapses_the_gpus_to_one_trace_and_a_band():
    fig = charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature", gpu_median=True
    )
    assert "GPU0" not in _named(fig)
    assert "median across GPUs" in _named(fig)
    band = [t for t in fig.data if t.fill == "toself"]
    assert len(band) == 1


def test_the_band_spans_the_per_timestamp_min_and_max():
    fig = charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature", gpu_median=True
    )
    band = next(t for t in fig.data if t.fill == "toself")
    # One closed polygon: out along the per-timestamp minima (50, 51, 0) and
    # back along the maxima in reverse (54, 55, 52).
    assert list(band.y) == [50.0, 51.0, 0.0, 54.0, 55.0, 52.0]


def test_a_cpu_benchmark_draws_a_single_trace():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    data_traces = [t for t in fig.data if "rolling" not in (t.name or "")]
    assert len(data_traces) == 1
    assert data_traces[0].mode == "lines+markers"


def test_a_cpu_benchmark_hides_the_legend():
    # One line needs no key; the GPU case does.
    assert charts.build_timeline(
        CPU_ROWS, "temperature_c", "Temperature"
    ).layout.showlegend is False
    assert charts.build_timeline(
        GPU_ROWS, "temperature_c", "Temperature"
    ).layout.showlegend is True


def test_the_median_line_is_horizontal_dashed_and_ignores_zeros():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    # Non-zero values are 50, 52, 51, 55, 54 -> median 52.
    assert len(fig.layout.shapes) == 1
    shape = fig.layout.shapes[0]
    assert shape.y0 == 52.0
    assert shape.y1 == 52.0
    assert shape.line.dash == "dash"


def test_the_median_line_is_labelled():
    fig = charts.build_timeline(GPU_ROWS, "temperature_c", "Temperature")
    assert "median = 52.0" in [a.text for a in fig.layout.annotations]


def test_no_median_line_when_every_reading_is_zero():
    frame = pd.DataFrame({
        "epoch_timestamp": [100, 200],
        "gpu_id": ["", ""],
        "temperature_c": [0.0, 0.0],
    })
    fig = charts.build_timeline(frame, "temperature_c", "Temperature")
    assert len(fig.layout.shapes) == 0
    # The zeros are still drawn: they are real rows.
    assert list(fig.data[0].y) == [0.0, 0.0]


def test_the_x_axis_is_utc_time():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.xaxis.title.text == "Time (UTC)"
    assert str(fig.data[0].x[0]).startswith("1970-01-01")


def test_the_axes_and_title_carry_the_metric_label():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.title.text == "Temperature"
    assert fig.layout.yaxis.title.text == "Temperature"


def test_it_uses_the_light_plotly_template():
    fig = charts.build_timeline(CPU_ROWS, "temperature_c", "Temperature")
    assert fig.layout.template.layout.plot_bgcolor == "white"


def test_rows_are_drawn_in_time_order_whatever_order_they_arrive_in():
    shuffled = CPU_ROWS.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    fig = charts.build_timeline(shuffled, "temperature_c", "Temperature")
    assert list(fig.data[0].y) == [40.0, 42.0, 41.0, 43.0]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_timeline_chart.py -v`

Expected: FAIL — `AttributeError: module 'charts' has no attribute 'build_timeline'`

- [ ] **Step 3: Implement `build_timeline`**

At the top of `charts.py`, add `import pandas as pd` to the third-party imports. Add below `MEDIAN_LINE_COLOR`:

```python
ROLLING_WINDOW = 5
ROLLING_LINE_COLOR = "#21918c"          # viridis mid-teal
BAND_COLOR = "rgba(68, 1, 84, 0.15)"    # viridis dark, translucent
```

Add at the end of `charts.py`:

```python
def build_timeline(df, metric_column, label, gpu_median=False):
    """One metric's runs over time for a single node.

    GPU benchmarks store one row per GPU, so a node emits several rows at one
    timestamp, and those rows genuinely differ -- a single degrading GPU is
    visible in the data. With gpu_median off every GPU gets its own
    viridis-sampled trace; with it on they collapse to the per-timestamp
    median, with a shaded min-max band so the spread survives the collapse.
    A CPU benchmark stores an empty gpu_id and draws one line.

    The dashed horizontal line is the node's median for this metric -- the
    same number the paired histogram marks vertically, which is what ties the
    two panels together. The rolling median is drawn over the per-timestamp
    median regardless of mode: sampling is irregular, and slow drift is
    otherwise invisible against run-to-run noise.

    Zeros are plotted, because they are real rows, but never reach either
    median; see stats.metric_stats.
    """
    frame = df.assign(
        _t=pd.to_datetime(df["epoch_timestamp"], unit="s", utc=True)
    ).sort_values("_t")
    gpu_ids = _gpu_ids(frame)

    fig = go.Figure()
    if gpu_ids and gpu_median:
        grouped = frame.groupby("_t")[metric_column]
        lo, mid, hi = grouped.min(), grouped.median(), grouped.max()
        times = list(mid.index)
        # Out along the minima and back along the maxima: one closed polygon,
        # which is how a filled band is expressed as a single trace.
        fig.add_trace(go.Scatter(
            x=times + times[::-1],
            y=list(lo) + list(hi)[::-1],
            fill="toself", fillcolor=BAND_COLOR, line=dict(width=0),
            name="GPU min–max", hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=times, y=list(mid), mode="lines+markers",
            name="median across GPUs", line=dict(color=MEDIAN_LINE_COLOR),
        ))
    elif gpu_ids:
        colors = plotly.colors.sample_colorscale(
            COLORSCALE, list(np.linspace(0, 1, len(gpu_ids)))
        )
        for gpu, color in zip(gpu_ids, colors):
            part = frame[frame["gpu_id"] == gpu]
            fig.add_trace(go.Scatter(
                x=part["_t"], y=part[metric_column], mode="lines+markers",
                name=gpu, line=dict(color=color),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=frame["_t"], y=frame[metric_column], mode="lines+markers",
            name=label, line=dict(color=MEDIAN_LINE_COLOR), showlegend=False,
        ))

    per_timestamp = frame.groupby("_t")[metric_column].median()
    rolling = per_timestamp.rolling(ROLLING_WINDOW, min_periods=1).median()
    fig.add_trace(go.Scatter(
        x=list(rolling.index), y=list(rolling), mode="lines",
        name=f"rolling median ({ROLLING_WINDOW})",
        line=dict(dash="dot", color=ROLLING_LINE_COLOR),
    ))

    summary = stats.metric_stats(frame[metric_column].to_numpy(dtype="float64"))
    if summary["median"] is not None:
        fig.add_hline(
            y=summary["median"],
            line=dict(dash="dash", color=MEDIAN_LINE_COLOR),
            annotation_text=f"median = {summary['median']:,.1f}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=label,
        xaxis_title="Time (UTC)",
        yaxis_title=label,
        template="plotly_white",
        showlegend=bool(gpu_ids),
    )
    return fig


def _gpu_ids(frame):
    """Sorted distinct GPU ids, or [] for a benchmark that reports no GPUs.

    CPU benchmarks store an empty string, not NULL, so the emptiness test is
    on the string rather than on isna().
    """
    if "gpu_id" not in frame.columns:
        return []
    values = frame["gpu_id"].dropna().astype(str)
    return sorted(v for v in values.unique() if v.strip())
```

- [ ] **Step 4: Run the timeline tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_timeline_chart.py -v`

Expected: PASS, 14 tests.

- [ ] **Step 5: Run the whole suite**

Run: `make test`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add charts.py tests/test_timeline_chart.py
git commit -m "feat: add the per-node timeline chart"
```

---

### Task 8: `views/node.py` — the page

**Files:**
- Create: `views/node.py`
- Create: `tests/test_node_app.py`
- Modify: `app.py` (add the page)
- Modify: `Makefile:7` (`SOURCES`)
- Modify: `README.md` (describe the page)

**Interfaces:**
- Consumes: everything from Tasks 1–7.
- Produces: the `Node` page, reachable from the top nav and as the destination of `filters.seed` + `st.switch_page("views/node.py")`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_node_app.py`:

```python
"""AppTest-based integration tests for views/node.py.

These run against the real results.db (read-only) at the repo root, so every
assertion is structural: the dataset grows over time and space, and a test
that pinned a row count or a node name would start failing the next time the
cluster is re-benchmarked.
"""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db
import metrics


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/node.py")
    at.run(timeout=30)
    return at


def _first_cpu_selection():
    """A (partition, benchmark, node) triple that exists right now.

    Chosen from the database rather than hardcoded, and restricted to a
    benchmark with no per-GPU rows so the GPU toggle is predictably absent.
    """
    for partition in db.get_partitions("no_cap"):
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            if db.get_gpu_ids("no_cap", (partition,), (benchmark,)):
                continue
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if nodes:
                return partition, benchmark, nodes[0]
    raise AssertionError("results.db has no uncapped CPU-benchmark rows")


def _first_gpu_selection():
    """The same, but for a benchmark that does report per-GPU rows."""
    for partition in db.get_partitions("no_cap"):
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            if not db.get_gpu_ids("no_cap", (partition,), (benchmark,)):
                continue
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if nodes:
                return partition, benchmark, nodes[0]
    raise AssertionError("results.db has no uncapped GPU-benchmark rows")


def _select(at, partition, benchmark, node):
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)
    at.selectbox(key="filter_nodes").set_value(node)
    at.run(timeout=30)


def test_gate_message_until_all_three_filters_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition, Node and Benchmark to see data."
    ]


def test_a_full_selection_renders_a_timeline_and_a_histogram_per_metric():
    partition, benchmark, node = _first_cpu_selection()
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)


def test_the_gpu_toggle_is_absent_for_a_benchmark_with_no_gpu_rows():
    partition, benchmark, node = _first_cpu_selection()
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert len(at.toggle) == 0


def test_the_gpu_toggle_is_present_for_a_benchmark_with_gpu_rows():
    partition, benchmark, node = _first_gpu_selection()
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert [t.label for t in at.toggle] == ["Median across GPUs"]


def test_the_gpu_toggle_still_renders_every_chart():
    partition, benchmark, node = _first_gpu_selection()
    at = _run_app()
    _select(at, partition, benchmark, node)
    at.toggle(key="filter_gpu_median").set_value(True)
    at.run(timeout=30)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)


def test_node_search_narrows_the_rendered_options():
    partition, benchmark, node = _first_cpu_selection()
    at = _run_app()
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)

    before = at.selectbox(key="filter_nodes").options
    at.text_input(key="filter_node_search").set_value(node)
    at.run(timeout=30)
    after = at.selectbox(key="filter_nodes").options

    assert not at.exception
    # Searching the node's exact name leaves exactly that node. `before` is
    # either the whole cascaded list or the first 50 of it; either way the
    # search result is shorter unless the partition has a single node.
    assert after == [node]
    assert len(after) <= len(before)


def test_from_after_to_shows_the_warning():
    import datetime

    partition, benchmark, node = _first_cpu_selection()
    at = _run_app()
    _select(at, partition, benchmark, node)
    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=30)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]


def test_a_seeded_node_from_another_partition_is_dropped_not_rendered():
    """The Timeline page will hand off by writing the widget keys. A node that
    does not exist under the seeded partition must degrade to an unset filter,
    not to an empty chart with no explanation."""
    partition, benchmark, _node = _first_cpu_selection()
    at = _run_app()
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    at.session_state["filter_nodes"] = "definitely-not-a-node"
    at.run(timeout=30)

    assert not at.exception
    assert at.session_state["filter_nodes"] is None
    assert [i.value for i in at.info] == [
        "Select Partition, Node and Benchmark to see data."
    ]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_node_app.py -v`

Expected: FAIL — the page file does not exist.

- [ ] **Step 3: Write the page**

Create `views/node.py`:

```python
import logging

import duckdb
import streamlit as st

import charts
import db
import filters
import metrics
import stats

# Everything is single-select here. benchmark_score has no common scale across
# benchmarks -- HPL, STREAM and GPU_DGEMM sit orders of magnitude apart -- so
# overlaying them would flatten all but one into the axis. Cross-node and
# cross-benchmark comparison is what the Histograms and Timeline pages do.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    node="single",
    benchmark="single",
    dates=True,
    gpu_median_toggle=True,
    required=("partition", "node", "benchmark"),
)

# 70/30: the timeline is what is being read, the distribution is the reference
# it is read against.
TIMELINE_WIDTH = 7
HISTOGRAM_WIDTH = 3

st.title("Node")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition, Node and Benchmark to see data.")
else:
    selection = filters.get_selection(SPEC)

    if not db.is_valid_date_range(selection["date_from"], selection["date_to"]):
        st.warning("From date must be on or before To date.")
    else:
        try:
            df = db.get_rows(
                SPEC.cap_mode,
                (selection["partition"],),
                (selection["benchmark"],),
                nodes=(selection["node"],),
                date_from=selection["date_from"],
                date_to=selection["date_to"],
            )
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")

                for label, metric_column in metrics.METRICS:
                    timeline_column, histogram_column = st.columns(
                        [TIMELINE_WIDTH, HISTOGRAM_WIDTH]
                    )
                    with timeline_column:
                        st.plotly_chart(
                            charts.build_timeline(
                                df, metric_column, label,
                                gpu_median=selection["gpu_median"],
                            ),
                            key=f"timeline_{metric_column}",
                        )
                    with histogram_column:
                        st.plotly_chart(
                            charts.build_distribution(df, metric_column, label),
                            key=f"histogram_{metric_column}",
                        )

                        summary = stats.metric_stats(
                            df[metric_column].to_numpy()
                        )
                        # A single node contributes far fewer runs than a whole
                        # partition, so the bin count adapts -- say so, or a
                        # five-bar chart looks like a broken one.
                        st.caption(
                            f"{summary['total']:,} samples, "
                            f"{charts.bin_count(summary['total'])} bins"
                        )
                        # Zeros mean "no reading was reported". They stay in
                        # the bars, so the caption is what stops the median
                        # line looking wrong.
                        if summary["zero_count"]:
                            st.caption(
                                f"{summary['zero_count']:,} of "
                                f"{summary['total']:,} rows read 0 — shown in "
                                "the chart, excluded from the statistics."
                            )
```

- [ ] **Step 4: Add the page to the navigation**

In `app.py`, the page list becomes:

```python
pg = st.navigation(
    [
        st.Page("views/histograms.py", title="Histograms", default=True),
        st.Page("views/node.py", title="Node"),
    ],
    position="top",
)
```

- [ ] **Step 5: Add the page to `make check`**

In `Makefile`, line 7 becomes:

```make
SOURCES := app.py config.py db.py charts.py filters.py metrics.py stats.py views/histograms.py views/node.py
```

- [ ] **Step 6: Run the node tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_node_app.py -v`

Expected: PASS, 8 tests.

- [ ] **Step 7: Run everything**

Run: `make check test smoke`

Expected: byte-compile clean, every test PASS, `smoke OK: HTTP 200 for a gzip-accepting request`.

- [ ] **Step 8: Look at the page by hand**

Run `make serve` and check, in order:

1. Both tabs appear at the top; Histograms is the landing page.
2. On Node, nothing renders until all three filters are set.
3. Pick a partition with many nodes (`multinode`): the Node box shows 50 options with a `showing 50 of N — type to narrow` caption; typing a fragment narrows it.
4. Pick a GPU benchmark: the `Median across GPUs` toggle appears, one line per GPU is drawn, and switching the toggle on replaces them with one line and a shaded band.
5. Pick a CPU benchmark: the toggle is gone and one line is drawn.
6. Each metric row shows a wide timeline and a narrow histogram, and the timeline's dashed horizontal median sits at the same value as the histogram's dashed vertical median.

Stop the server.

- [ ] **Step 9: Update the README**

Add a short section describing the two pages: Histograms (distributions across a selection) and Node (one node's runs over time, with its distribution beside each timeline). Mention that "not power-capped" covers both the NULL era and the zero-cap era.

- [ ] **Step 10: Commit**

```bash
git add views/node.py tests/test_node_app.py app.py Makefile README.md
git commit -m "feat: add the Node page"
```

---

## Verification Summary

After Task 8, all of the following must hold:

- `make check test smoke` is clean.
- The top nav shows Histograms and Node; Histograms is the default.
- `db.py` is the only file containing cap SQL, and it contains exactly two predicates.
- No file outside `tests/test_db.py` asserts a row count against a database.
- No literal list of partitions, benchmarks, nodes, GPU ids or cap values appears in `db.py`, `filters.py`, `charts.py` or either view.
- `grep -rn "scheduler" --include="*.py" .` returns nothing.
- `grep -rn "get_filtered_rows\|get_all_partitions\|get_all_benchmarks" --include="*.py" .` returns nothing.

## Deferred to the later specs

Not built here, and not to be built here:

- The Correlation, Timeline, Powercap and Interconnect pages.
- The Plotly click handler (`st.plotly_chart(..., on_select="rerun")`) that calls `filters.seed` — it belongs to the Timeline page. `seed` and the pruning that protects it are built and tested in Task 6 so the Timeline plan has a settled contract to call.
