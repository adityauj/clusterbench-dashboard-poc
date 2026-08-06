# Distribution Stats & Layout Revision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add median lines, viridis density colouring and a fluctuation-from-median percentage to the Distributions charts, move the filters into a horizontal top bar, default the app to light mode, and delete the confusing single-letter cluster filter.

**Architecture:** A new pure `stats.py` owns every statistic and the zero-reading policy. `charts.py` is rewritten to bin with numpy and draw `go.Bar` directly, because Plotly Express cannot colour a bar by its own height. `filters.py` becomes a horizontal `st.columns` bar instead of a sidebar and loses the cluster widget; `db.py` loses the derived cluster column entirely. `views/distributions.py` derives its groups from the data instead of offering a "Color by" dropdown.

**Tech Stack:** Python, Streamlit 1.61, Plotly 6.9, numpy 2.5, pandas, DuckDB, pytest.

Spec: `docs/superpowers/specs/2026-08-06-distribution-stats-and-layout-design.md`.

## Global Constraints

- Interpreter is `$(HOME)/.venv/bin/python`. Never system python. `make test` and `make check` already use it.
- Run tests from the repo root as `$(HOME)/.venv/bin/python -m pytest`, or `make test`. The root `conftest.py` is what puts the repo root on `sys.path`; do not delete it.
- The app reads `results.db` **only**. Nothing in this plan may read, join, or `ATTACH` `scheduler.db`.
- Every query keeps the baseline filter `WHERE cpu_power_cap IS NULL`.
- Every query keeps the `epoch_timestamp > 0` condition whenever either date bound is set.
- Date bounds are built with `tzinfo=timezone.utc`. Never a naive `datetime`.
- Zero metric values are real rows: they stay in the histogram bars and are excluded from every statistic. All zero filtering lives in `stats.py` and nowhere else — this policy is provisional and must stay changeable in one file.
- 50 bins per chart (`BIN_COUNT = 50`). Not numpy's `'auto'`.
- Viridis is the only colourscale. Bright = dense.
- Error copy is exact: `Couldn't read results.db, retry in a moment.`
- Gate copy is exact: `Select Partition and Benchmark to see data.`
- No-data copy is exact: `No data for this selection.`
- Date-order copy is exact: `From date must be on or before To date.`

---

### Task 1: `stats.py` — median, range, and fluctuation percentage

Pure functions only. No Streamlit, no Plotly, no DB. This is where the zero-reading policy and the undefined-median rule live, which is why it is a separate module: it is the part with real edge cases, and it must be testable without rendering a figure.

**Files:**
- Create: `stats.py`
- Create: `tests/test_stats.py`
- Modify: `Makefile:7` (add `stats.py` to `SOURCES` so `make check` byte-compiles it)

**Interfaces:**
- Consumes: nothing.
- Produces: `stats.metric_stats(values) -> dict` with exactly the keys `median`, `lo`, `hi`, `fluct_pct`, `zero_count`, `total`. `median`, `lo`, `hi`, `fluct_pct` are `float` or `None`; `zero_count` and `total` are always `int`. Accepts anything `numpy.asarray(..., dtype="float64")` handles — a list, a numpy array, or a pandas Series.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_stats.py`:

```python
import numpy as np
import pytest

import stats


def test_zeros_are_excluded_from_every_statistic():
    # Zero means "this node reported no reading" (stored as 0.0, not NULL), so
    # the statistics must be computed over the non-zero values only.
    result = stats.metric_stats([0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0])
    assert result["median"] == 20.0
    assert result["lo"] == 10.0
    assert result["hi"] == 30.0
    assert result["fluct_pct"] == 50.0


def test_counts_cover_every_input_value_not_the_filtered_subset():
    # The caption reports "N of M rows read 0", so both counts describe the
    # input, not the subset the statistics used.
    result = stats.metric_stats([0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0])
    assert result["zero_count"] == 2
    assert result["total"] == 7


def test_all_zero_input_leaves_every_statistic_undefined():
    result = stats.metric_stats([0.0, 0.0, 0.0])
    assert result["median"] is None
    assert result["lo"] is None
    assert result["hi"] is None
    assert result["fluct_pct"] is None
    # The counts still have to be real -- the caption needs them even here.
    assert result["zero_count"] == 3
    assert result["total"] == 3


def test_single_non_zero_value_is_defined_with_zero_fluctuation():
    # One reading is not an undefined case: min == max == median, so nothing
    # deviates from the median at all.
    result = stats.metric_stats([0.0, 7.5])
    assert result["median"] == 7.5
    assert result["lo"] == 7.5
    assert result["hi"] == 7.5
    assert result["fluct_pct"] == 0.0


def test_reports_the_min_side_when_it_deviates_furthest():
    # median 100, min 90 below it, max 110 above it -> the min side wins.
    result = stats.metric_stats([10.0, 100.0, 110.0])
    assert result["median"] == 100.0
    assert result["fluct_pct"] == 90.0


def test_reports_the_max_side_when_it_deviates_furthest():
    result = stats.metric_stats([90.0, 100.0, 300.0])
    assert result["median"] == 100.0
    assert result["fluct_pct"] == 200.0


def test_percentage_on_a_hand_checked_case():
    # non-zero values 40, 46.5, 60 -> median 46.5; deviations 6.5 below and
    # 13.5 above; 13.5 / 46.5 * 100 = 29.032258...
    result = stats.metric_stats([0.0, 40.0, 46.5, 60.0])
    assert result["median"] == 46.5
    assert result["fluct_pct"] == pytest.approx(29.032258064516128)


def test_accepts_a_numpy_array():
    result = stats.metric_stats(np.array([0.0, 10.0, 20.0, 30.0]))
    assert result["median"] == 20.0


def test_empty_input_is_undefined_with_zero_counts():
    result = stats.metric_stats([])
    assert result["median"] is None
    assert result["fluct_pct"] is None
    assert result["zero_count"] == 0
    assert result["total"] == 0


def test_returns_exactly_the_documented_keys():
    result = stats.metric_stats([1.0, 2.0, 3.0])
    assert set(result) == {"median", "lo", "hi", "fluct_pct", "zero_count", "total"}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_stats.py -v`
Expected: collection error — `ModuleNotFoundError: No module named 'stats'`.

- [ ] **Step 3: Write the implementation**

Create `stats.py`:

```python
"""Summary statistics for one metric's distribution.

Pure functions: no Streamlit, no Plotly, no database. Every edge case in the
zero-reading policy lives here, so that policy can change without touching
chart or query code.
"""
import numpy as np


def metric_stats(values):
    """Summarises one metric's values for the median line and fluctuation badge.

    A zero means "this node reported no reading" -- the data stores that as 0.0
    rather than NULL. Per the 2026-08-06 spec, zeros stay in the histogram bars
    (they are real rows) but are excluded from every statistic computed here.
    The visible consequence is intended: a median line can sit far from the
    tallest bar when that bar is the spike at zero.

    Returns a dict with keys median, lo, hi, fluct_pct, zero_count and total.
    median/lo/hi/fluct_pct are None when no usable non-zero value exists;
    zero_count and total always describe the full input.
    """
    array = np.asarray(values, dtype="float64")
    total = int(array.size)
    known = array[~np.isnan(array)]
    zero_count = int((known == 0).sum())
    non_zero = known[known != 0]

    if non_zero.size == 0:
        return _undefined(zero_count, total)

    median = float(np.median(non_zero))
    if median == 0:
        # Unreachable on current data (no negative values exist, so a median
        # over non-zero values cannot be 0). Guarded anyway because the spec
        # requires N/A whenever the median is 0, and a future dataset with
        # values straddling zero would land here.
        return _undefined(zero_count, total)

    lo = float(non_zero.min())
    hi = float(non_zero.max())
    # Whichever of min and max sits furthest from the median, as a percentage
    # of the median -- a single magnitude, not a signed direction.
    fluct_pct = max(median - lo, hi - median) / median * 100

    return {
        "median": median,
        "lo": lo,
        "hi": hi,
        "fluct_pct": float(fluct_pct),
        "zero_count": zero_count,
        "total": total,
    }


def _undefined(zero_count, total):
    return {
        "median": None,
        "lo": None,
        "hi": None,
        "fluct_pct": None,
        "zero_count": zero_count,
        "total": total,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_stats.py -v`
Expected: PASS, 10 passed.

- [ ] **Step 5: Add `stats.py` to the Makefile's byte-compile list**

In `Makefile`, replace line 7:

```make
SOURCES := app.py config.py db.py charts.py filters.py views/distributions.py
```

with:

```make
SOURCES := app.py config.py db.py charts.py filters.py stats.py views/distributions.py
```

- [ ] **Step 6: Verify the whole suite and the byte-compile still pass**

Run: `make check test`
Expected: `py_compile` silent, then all tests pass (the pre-existing tests are untouched by this task).

- [ ] **Step 7: Commit**

```bash
git add stats.py tests/test_stats.py Makefile
git commit -m "feat: add stats.metric_stats for median and fluctuation percentage

Zeros in the metric columns mean "no reading was reported" rather than a
measured zero, and they are numerous: temperature_c is 0 on 20,980 of 44,904
baseline rows. They stay in the histogram but must not drag the median, so
all zero filtering is confined to this one module -- the policy is provisional
and a different treatment is planned.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: Remove the cluster dimension

Deletes the derived cluster column and its filter. Partition becomes the primary filter. The sidebar stays vertical in this task — moving it is Task 3, so a reviewer can accept this change and reject the layout, or vice versa. The suite must be green at the end of this task, which is why the call sites and the three affected test files change here too.

**Files:**
- Modify: `db.py:8` (delete `CLUSTER_EXPR`), `db.py:11-21` (replace `get_cluster_partition_map`), `db.py:40-88` (`get_filtered_rows`)
- Modify: `filters.py:8` (delete `CLUSTER_KEY`), `filters.py:26-62` (`render`), `filters.py:65-85` (`is_ready`, `get_selection`)
- Modify: `views/distributions.py:18-23` (`COLOR_OPTIONS`), `views/distributions.py:29-47` (gate copy, unpacking, query call)
- Modify: `tests/test_db.py`, `tests/test_filters_error_handling.py`, `tests/test_distributions_app.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `db.get_all_partitions() -> list[str]`; `db.get_filtered_rows(partitions, benchmarks, date_from, date_to) -> pandas.DataFrame` with columns `partition`, `benchmark_name`, `epoch_timestamp`, `benchmark_score`, `avg_freq_mhz`, `total_power_w`, `total_power_mem_w`, `temperature_c` — **no `cluster` column**; `filters.get_selection() -> (partitions, benchmarks, date_from, date_to)` where the first two are tuples; `filters.is_ready() -> bool`; `filters.PARTITION_KEY = "filter_partitions"`, `filters.BENCHMARK_KEY = "filter_benchmarks"`, `filters.DATE_FROM_KEY = "filter_date_from"`, `filters.DATE_TO_KEY = "filter_date_to"`.

- [ ] **Step 1: Rewrite the failing DB tests**

In `tests/test_db.py`, replace the two cluster-map tests (lines 79-85 and 95-103) with:

```python
def test_get_all_partitions(con):
    # Baseline rows only: the a100/a40 HPL rows, the uncapped h100 GPU_STREAM
    # row, and the multinode OSU row. Sorted, flat, no cluster grouping.
    result = db.get_all_partitions()
    assert result == ["a100", "a40", "h100", "multinode"]


def test_get_all_partitions_excludes_entirely_power_capped_partition(con):
    """The 'cpu' partition's only fixture row is power-capped (cpu_power_cap=0),
    so the baseline filter must keep it out of the options list entirely."""
    result = db.get_all_partitions()
    assert "cpu" not in result
```

Then update every `db.get_filtered_rows(...)` call in the file to drop its first (clusters) argument. The full list of call sites and their new form:

```python
# test_get_filtered_rows_requires_non_empty_selection
        db.get_filtered_rows((), ("HPL",), None, None)

# test_get_filtered_rows_excludes_power_capped_rows
    df = db.get_filtered_rows(("h100",), ("GPU_STREAM",), None, None)

# test_get_filtered_rows_includes_epoch_zero_when_no_date_filter
    df = db.get_filtered_rows(("h100",), ("GPU_STREAM",), None, None)

# test_get_filtered_rows_excludes_epoch_zero_when_date_filter_set
    df = db.get_filtered_rows(
        ("h100",), ("GPU_STREAM",), date(2025, 1, 1), date(2025, 12, 31)
    )

# test_get_filtered_rows_handles_multiple_partitions
    df = db.get_filtered_rows(("a100", "a40"), ("HPL",), None, None)

# test_get_filtered_rows_excludes_epoch_zero_when_only_date_to_set
    df = db.get_filtered_rows(("h100",), ("GPU_STREAM",), None, date(2025, 12, 31))

# test_get_filtered_rows_excludes_epoch_zero_when_only_date_from_set
    df = db.get_filtered_rows(("h100",), ("GPU_STREAM",), date(2025, 1, 1), None)

# test_get_filtered_rows_includes_real_row_when_only_date_to_set
    df = db.get_filtered_rows(("a100",), ("HPL",), None, date(2025, 1, 2))

# test_get_filtered_rows_includes_real_row_when_only_date_from_set
    df = db.get_filtered_rows(("a100",), ("HPL",), date(2025, 1, 1), None)

# test_get_filtered_rows_includes_real_row_when_both_bounds_set
    df = db.get_filtered_rows(("a100",), ("HPL",), date(2025, 1, 1), date(2025, 1, 2))

# test_get_filtered_rows_date_bounds_are_exact_utc_epoch_seconds
    df = db.get_filtered_rows(("a100",), ("HPL",), date(2026, 1, 1), date(2026, 1, 1))

# test_get_filtered_rows_date_bounds_stable_across_host_timezones (two calls)
        df = db.get_filtered_rows(("h100",), ("GPU_STREAM",), date(2025, 1, 1), None)
        df2 = db.get_filtered_rows(
            ("h100",), ("GPU_STREAM",), date(2025, 12, 25), date(2025, 12, 31)
        )
```

Replace `test_get_filtered_rows_keeps_multinode_row_under_its_cluster` (lines 150-154) with:

```python
def test_get_filtered_rows_returns_no_cluster_column(con):
    # The derived cluster column is gone: partition alone identifies the
    # machine group now, and the single-letter cluster was the confusing part.
    df = db.get_filtered_rows(("multinode",), ("OSU",), None, None)
    assert len(df) == 1
    assert df.iloc[0]["partition"] == "multinode"
    assert "cluster" not in df.columns
```

In `test_get_filtered_rows_concurrent_calls_all_return_correct_data`, replace the `combos` list and the `worker` body:

```python
    combos = [
        (("a100",), ("HPL",), None, None, 1),
        (("a40",), ("HPL",), None, None, 1),
        (("h100",), ("GPU_STREAM",), None, None, 1),
        (("multinode",), ("OSU",), None, None, 1),
        (("a100", "a40"), ("HPL",), None, None, 2),
        (("h100",), ("GPU_STREAM",), date(2025, 1, 1), None, 0),
    ]
```

```python
    def worker(i, args):
        partitions, benchmarks, date_from, date_to, _expected = args
        try:
            results[i] = db.get_filtered_rows(partitions, benchmarks, date_from, date_to)
        except Exception as e:  # noqa: BLE001 - capture anything for the assertion below
            errors[i] = e
```

Finally, in the `_write_fixture_db` docstring, replace the phrase `get_cluster_partition_map/get_all_benchmarks/get_filtered_rows` with `get_all_partitions/get_all_benchmarks/get_filtered_rows`, and do the same in the `_clear_caches` fixture comment.

- [ ] **Step 2: Run the DB tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_db.py -v`
Expected: FAIL — `AttributeError: module 'db' has no attribute 'get_all_partitions'`, plus `TypeError` on the `get_filtered_rows` calls (still expecting 5 positional arguments).

- [ ] **Step 3: Rewrite `db.py`**

Delete line 8 (`CLUSTER_EXPR = ...`). Replace `get_cluster_partition_map` (lines 11-21) with:

```python
@st.cache_data(ttl=300)
def get_all_partitions():
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        rows = con.execute(
            "SELECT DISTINCT partition FROM results "
            "WHERE cpu_power_cap IS NULL ORDER BY 1"
        ).fetchall()
    return [r[0] for r in rows]
```

Replace `get_filtered_rows` (lines 40-88) with:

```python
@st.cache_data(ttl=300)
def get_filtered_rows(partitions, benchmarks, date_from, date_to):
    if not partitions or not benchmarks:
        raise ValueError("partitions and benchmarks must each be non-empty")

    where = ["cpu_power_cap IS NULL"]
    params = []

    where.append(f"partition IN ({','.join(['?'] * len(partitions))})")
    params.extend(partitions)

    where.append(f"benchmark_name IN ({','.join(['?'] * len(benchmarks))})")
    params.extend(benchmarks)

    if date_from is not None or date_to is not None:
        where.append("epoch_timestamp > 0")
    # Date bounds are interpreted as UTC calendar days, not the host's local
    # timezone: datetime.combine(date, time.min/max) alone builds a naive
    # datetime, and .timestamp() reads a naive datetime as local time. That
    # made the row count for a given date depend on the timezone of whatever
    # machine is running the dashboard (verified: 2025-09-26 returns 442 rows
    # read as Europe/Berlin local time vs. 654 read as UTC). Pinning tzinfo
    # explicitly makes the bounds deterministic regardless of host TZ.
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(int(datetime.combine(date_from, time.min, tzinfo=timezone.utc).timestamp()))
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(int(datetime.combine(date_to, time.max, tzinfo=timezone.utc).timestamp()))

    sql = f"""
        SELECT
            partition,
            benchmark_name,
            epoch_timestamp,
            benchmark_score,
            avg_freq_mhz,
            total_power_w,
            total_power_mem_w,
            temperature_c
        FROM results
        WHERE {' AND '.join(where)}
    """
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return con.execute(sql, params).fetchdf()
```

- [ ] **Step 4: Run the DB tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_db.py -v`
Expected: PASS.

- [ ] **Step 5: Rewrite `filters.py` (widgets only — still the sidebar)**

Replace the whole file with:

```python
import logging

import duckdb
import streamlit as st

import db

PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"


def render():
    """Renders the filter widgets. Reads/writes st.session_state under
    PARTITION_KEY/BENCHMARK_KEY/DATE_FROM_KEY/DATE_TO_KEY.

    The partition/benchmark lookups run before the page's own try/except
    (they're needed to draw the widgets at all), so a DB read failure here is
    handled locally: show a friendly error and fall back to empty option lists
    rather than letting a raw traceback replace the whole page and leave the
    user with no way to retry.
    """
    try:
        all_partitions = db.get_all_partitions()
        all_benchmarks = db.get_all_benchmarks()
    except duckdb.Error:
        logging.exception("Failed to read results.db for the filter widgets")
        all_partitions = []
        all_benchmarks = []
        read_failed = True
    else:
        read_failed = False

    with st.sidebar:
        if read_failed:
            st.error("Couldn't read results.db, retry in a moment.")

        st.multiselect("Partition", all_partitions, key=PARTITION_KEY)
        st.multiselect("Benchmark", all_benchmarks, key=BENCHMARK_KEY)

        st.date_input("From", value=None, key=DATE_FROM_KEY)
        st.date_input("To", value=None, key=DATE_TO_KEY)

        if st.button("Refresh", key="filter_refresh"):
            st.cache_data.clear()


def is_ready():
    """True once Partition and Benchmark each have at least one selection."""
    return bool(
        st.session_state.get(PARTITION_KEY)
        and st.session_state.get(BENCHMARK_KEY)
    )


def get_selection():
    """Returns (partitions, benchmarks, date_from, date_to). The first two are
    tuples (hashable, for st.cache_data); the last two are datetime.date or None.
    """
    return (
        tuple(st.session_state.get(PARTITION_KEY, [])),
        tuple(st.session_state.get(BENCHMARK_KEY, [])),
        st.session_state.get(DATE_FROM_KEY),
        st.session_state.get(DATE_TO_KEY),
    )
```

Note the cascade is gone: there is no longer a parent filter to prune Partition against, so all baseline partitions are always offered.

- [ ] **Step 6: Update the `views/distributions.py` call sites**

Replace `COLOR_OPTIONS` (lines 18-23) with:

```python
COLOR_OPTIONS = {
    "None": None,
    "Partition": "partition",
    "Benchmark": "benchmark_name",
}
```

The `Cluster` entry must go now, not later: the DataFrame no longer has a `cluster` column, so colouring by it would raise.

Replace the gate message (line 30) and the selection unpacking and query call (lines 32 and 47):

```python
if not filters.is_ready():
    st.info("Select Partition and Benchmark to see data.")
else:
    partitions, benchmarks, date_from, date_to = filters.get_selection()
```

```python
            df = db.get_filtered_rows(partitions, benchmarks, date_from, date_to)
```

- [ ] **Step 7: Update the two AppTest files**

In `tests/test_filters_error_handling.py`, replace the assertions (lines 33-42) with:

```python
    # The filter widgets still render -- both multiselects present, just with
    # empty option lists (degraded, not vanished).
    assert len(at.multiselect) == 2
    for ms in at.multiselect:
        assert ms.options == []
    # is_ready() must be False in this state: no combination of empty-option
    # multiselects can produce a selection, so the gate message still shows
    # and no query is attempted.
    assert "Select Partition and Benchmark to see data." in [
        i.value for i in at.info
    ]
```

In `tests/test_distributions_app.py`, replace the helper (lines 30-36) with:

```python
def _select_filters(at, partition="a100", benchmark="HPL"):
    at.multiselect(key="filter_partitions").select(partition)
    at.run(timeout=30)
    at.multiselect(key="filter_benchmarks").select(benchmark)
    at.run(timeout=30)
```

Then update every caller and the cluster-specific expectations:

```python
def test_gate_message_when_nothing_selected():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_filters_selected_shows_row_count_and_five_charts():
    at = _run_app()
    _select_filters(at)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 5
    assert at.caption[0].value.endswith("rows")


def test_color_by_switches_to_non_none_option():
    at = _run_app()
    _select_filters(at)

    at.selectbox(key="color_by").select("Partition")
    at.run(timeout=30)

    assert not at.exception
    assert at.selectbox(key="color_by").value == "Partition"


def test_zero_row_selection_shows_no_data_message():
    at = _run_app()
    at.multiselect(key="filter_partitions").select("a100")
    at.run(timeout=30)
    # a100 never runs GPU_SGEMM (that's an a40-only benchmark) -> zero rows.
    at.multiselect(key="filter_benchmarks").select("GPU_SGEMM")
    at.run(timeout=30)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_warning():
    at = _run_app()
    _select_filters(at)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=30)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]
```

And in `test_color_by_selection_survives_zero_row_round_trip`, replace `_select_all_three(at)` with `_select_filters(at)` and every `"Cluster"` with `"Partition"`.

- [ ] **Step 8: Run the whole suite**

Run: `make check test`
Expected: PASS, all tests.

- [ ] **Step 9: Commit**

```bash
git add db.py filters.py views/distributions.py tests/test_db.py tests/test_filters_error_handling.py tests/test_distributions_app.py
git commit -m "refactor: drop the cluster dimension in favour of partition

The cluster filter showed a bare 'a'/'f'/'h' because results.db has no cluster
column and the value was the leading letter of node_name. Rather than
translating the letter, the dimension goes away: each partition maps to
exactly one cluster within results.db, so filtering by partition already pins
it. Removes CLUSTER_EXPR, the cascade that pruned Partition against Cluster,
and the derived cluster column from every query.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: Horizontal filter bar

Pure layout move: the sidebar becomes one horizontal row under the page tabs. No behaviour change, which is what makes it separately reviewable from Task 2.

**Files:**
- Modify: `filters.py` (the `with st.sidebar:` block inside `render`)
- Modify: `tests/test_filters_error_handling.py` (docstring and a no-sidebar assertion)

**Interfaces:**
- Consumes: `db.get_all_partitions()`, `db.get_all_benchmarks()` from Task 2.
- Produces: no signature changes. `filters.render()`, `filters.is_ready()`, `filters.get_selection()` keep the contracts from Task 2. Session-state keys unchanged.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_filters_error_handling.py`:

```python
def test_filter_widgets_are_not_in_the_sidebar():
    """The filters live in a horizontal bar at the top of the page now, so
    nothing may be rendered into the sidebar -- an empty sidebar is the proof
    the move actually happened rather than being duplicated.

    at.sidebar returns empty element lists (rather than raising) once the app
    has run, so this reads as 0 and not as an error.
    """
    at = AppTest.from_file("../views/distributions.py")
    at.run(timeout=30)

    assert not at.exception
    assert len(at.sidebar.multiselect) == 0
    assert len(at.sidebar.date_input) == 0
    assert len(at.sidebar.button) == 0
    # …and they do exist on the page itself.
    assert len(at.multiselect) == 2
    assert len(at.date_input) == 2
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters_error_handling.py::test_filter_widgets_are_not_in_the_sidebar -v`
Expected: FAIL — `assert 2 == 0` on `at.sidebar.multiselect`, because the widgets are still in the sidebar.

- [ ] **Step 3: Replace the sidebar block with a column row**

In `filters.py`, replace the entire `with st.sidebar:` block inside `render()` with:

```python
    if read_failed:
        st.error("Couldn't read results.db, retry in a moment.")

    # One horizontal row under the page tabs, in the order the reader scans:
    # what machine, what benchmark, what time span, then the action.
    # vertical_alignment="bottom" is what puts the button on the same baseline
    # as the inputs -- without it the button floats level with their labels.
    partition_col, benchmark_col, from_col, to_col, refresh_col = st.columns(
        [2, 2, 1.4, 1.4, 1], vertical_alignment="bottom"
    )
    with partition_col:
        st.multiselect("Partition", all_partitions, key=PARTITION_KEY)
    with benchmark_col:
        st.multiselect("Benchmark", all_benchmarks, key=BENCHMARK_KEY)
    with from_col:
        st.date_input("From", value=None, key=DATE_FROM_KEY)
    with to_col:
        st.date_input("To", value=None, key=DATE_TO_KEY)
    with refresh_col:
        if st.button("Refresh", key="filter_refresh"):
            st.cache_data.clear()
```

Also update `render()`'s docstring: replace `rather than letting a raw traceback replace the whole page and leave the user with no way to retry.` with:

```
    rather than letting a raw traceback replace the whole page and leave the
    user with no way to retry. The error renders inline above the bar -- there
    is no sidebar that could survive independently of the page body.
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_filters_error_handling.py -v`
Expected: PASS.

- [ ] **Step 5: Update the module docstring in the test file**

In `tests/test_filters_error_handling.py`, replace the module docstring's `a raw traceback with no sidebar at all -- the user couldn't even change filters to recover` with `a raw traceback with no filter widgets at all -- the user couldn't even change filters to recover`, and `a still-usable (if empty) sidebar` with `a still-usable (if empty) filter bar`.

- [ ] **Step 6: Run the whole suite**

Run: `make check test`
Expected: PASS, all tests.

- [ ] **Step 7: Commit**

```bash
git add filters.py tests/test_filters_error_handling.py
git commit -m "refactor: move the filters from the sidebar to a horizontal bar

Puts Partition, Benchmark, From, To and Refresh in one row under the page
tabs, so the page navigation reads as the top level and the per-page options
sit directly beneath it. st.columns(vertical_alignment=\"bottom\") is what
keeps the button on the inputs' baseline.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: Viridis density histogram with median line and fluctuation badge

Adds `charts.build_distribution` alongside the existing `build_histogram`. The old function and its tests stay untouched until Task 6 swaps the call site, so the suite stays green throughout.

**Files:**
- Modify: `charts.py` (add imports, constants, and the new function; leave `build_histogram` alone)
- Modify: `tests/test_charts.py` (append new tests; leave the existing three alone)

**Interfaces:**
- Consumes: `stats.metric_stats(values) -> dict` from Task 1.
- Produces: `charts.build_distribution(df, metric_column, label) -> plotly.graph_objects.Figure`, and the module constants `charts.BIN_COUNT = 50`, `charts.COLORSCALE = "Viridis"`, `charts.MEDIAN_LINE_COLOR = "#444444"`. Task 5 extends this function with a fourth parameter; Task 6 is its only caller.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_charts.py`. The file already has `import pandas as pd` and `import charts` at the top; add no new imports.

```python
def _dist_df(values):
    return pd.DataFrame({"temperature_c": values})


# Non-zero values 10, 20, 20, 20, 30 -> median 20, min 10, max 30, so the
# fluctuation is 10/20 = 50.0% and two of the seven rows are zero readings.
SAMPLE = [0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0]


def test_build_distribution_colours_bars_by_their_own_count():
    # This is the whole reason for hand-binning instead of px.histogram:
    # marker.color is the per-bin count, so a tall bin lands at the bright end
    # of viridis and a sparse bin at the dark end.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.type == "bar"
    assert list(trace.marker.color) == list(trace.y)
    assert trace.marker.colorscale[0][1] == "#440154"
    assert trace.marker.colorscale[-1][1] == "#fde725"
    # The colourbar is redundant furniture: bar height already says "count".
    assert trace.marker.showscale is False


def test_build_distribution_keeps_zero_rows_in_the_bars():
    # Zeros are real rows and stay visible, even though the statistics skip
    # them. All seven values must be binned.
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert sum(fig.data[0].y) == 7


def test_build_distribution_uses_fifty_bins():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert len(fig.data[0].y) == charts.BIN_COUNT


def test_build_distribution_draws_a_dashed_median_line_ignoring_zeros():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    # add_vline draws a layout shape, not a trace.
    assert len(fig.layout.shapes) == 1
    assert fig.layout.shapes[0].x0 == 20.0
    assert fig.layout.shapes[0].line.dash == "dash"


def test_build_distribution_labels_the_median_value():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert "median = 20.0" in [a.text for a in fig.layout.annotations]


def test_build_distribution_puts_the_fluctuation_badge_top_right():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")

    # The badge is the paper-anchored annotation; the median label is anchored
    # to the x axis, so xref tells them apart.
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    assert badges[0].text == "±50.0%"
    assert badges[0].x == 1
    assert badges[0].y == 1
    assert badges[0].xanchor == "right"


def test_build_distribution_reports_na_and_draws_no_line_when_all_zero():
    fig = charts.build_distribution(_dist_df([0.0, 0.0, 0.0]), "temperature_c", "Temperature")

    assert len(fig.layout.shapes) == 0
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert [b.text for b in badges] == ["N/A"]
    # The zero spike is still drawn -- three rows, all in one bin.
    assert sum(fig.data[0].y) == 3


def test_build_distribution_uses_the_light_plotly_template():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.template.layout.plot_bgcolor == "white"


def test_build_distribution_titles_and_labels_the_axes():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.title.text == "Temperature"
    assert fig.layout.xaxis.title.text == "Temperature"
    assert fig.layout.yaxis.title.text == "Count"


def test_build_distribution_hides_the_legend_for_a_single_distribution():
    fig = charts.build_distribution(_dist_df(SAMPLE), "temperature_c", "Temperature")
    assert fig.layout.showlegend is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`
Expected: FAIL — `AttributeError: module 'charts' has no attribute 'build_distribution'` on the ten new tests; the three existing `build_histogram` tests still pass.

- [ ] **Step 3: Add the implementation to `charts.py`**

Replace the import line at the top of `charts.py` (`import plotly.express as px`) with:

```python
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"
```

`plotly.express` stays for now because `build_histogram` still uses it; Task 6 removes both.

Append to `charts.py`:

```python
def build_distribution(df, metric_column, label):
    """Builds one metric's distribution figure with its median and fluctuation.

    Bars are coloured by their own count along viridis, so a dense region is
    bright and a sparse one dark. Plotly Express cannot express that -- a
    histogram trace has one colour per group, not per bar -- hence the explicit
    numpy binning.

    Zero values stay in the bars (they are real rows) but never reach the
    median or the percentage; see stats.metric_stats. A metric that is entirely
    zero has no median, so no line is drawn and the badge reads N/A.
    """
    values = df[metric_column].to_numpy(dtype="float64")
    # A fixed bin count, not numpy's 'auto': Freedman-Diaconis on 40k rows
    # yields hundreds of bins, which turns the shape into noise and makes the
    # per-bar colour meaningless.
    edges = np.histogram_bin_edges(values, bins=BIN_COUNT)
    counts, _ = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=centers,
        y=counts,
        width=np.diff(edges),
        marker=dict(color=counts, colorscale=COLORSCALE, showscale=False),
        hovertemplate="%{x:,.1f}<br>count %{y}<extra></extra>",
        showlegend=False,
    ))

    summary = stats.metric_stats(values)
    if summary["median"] is not None:
        fig.add_vline(
            x=summary["median"],
            line=dict(dash="dash", color=MEDIAN_LINE_COLOR),
            annotation_text=f"median = {summary['median']:,.1f}",
            annotation_position="top",
        )
    fig.add_annotation(
        xref="paper", yref="paper", x=1, y=1,
        xanchor="right", yanchor="bottom",
        showarrow=False, align="right",
        text=_fluctuation_text(summary),
    )

    fig.update_layout(
        title=label,
        xaxis_title=label,
        yaxis_title="Count",
        barmode="overlay",
        bargap=0,
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _fluctuation_text(summary):
    """The top-right badge: the widest deviation from the median, as a
    percentage of it. N/A when there is no median to deviate from."""
    if summary["fluct_pct"] is None:
        return "N/A"
    return f"±{summary['fluct_pct']:.1f}%"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`
Expected: PASS, 13 passed (3 old + 10 new).

- [ ] **Step 5: Run the whole suite**

Run: `make check test`
Expected: PASS, all tests.

- [ ] **Step 6: Commit**

```bash
git add charts.py tests/test_charts.py
git commit -m "feat: add viridis density histogram with median and fluctuation

Bars are coloured by their own bin count, which px.histogram cannot do (one
colour per group, not per bar), so the metric is binned explicitly with numpy.
50 fixed bins: Freedman-Diaconis on 40k rows produces hundreds of bins and the
per-bar colour stops meaning anything.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: Grouped overlay with shared bins and per-group stats

Extends `build_distribution` with a `group_column` parameter. One group keeps the density colouring from Task 4; two or more overlay, each a flat viridis sample, all sharing bin edges.

**Files:**
- Modify: `charts.py` (`build_distribution` and its helpers)
- Modify: `tests/test_charts.py` (append grouped tests)

**Interfaces:**
- Consumes: `stats.metric_stats` from Task 1; everything `charts.py` gained in Task 4.
- Produces: `charts.build_distribution(df, metric_column, label, group_column=None) -> Figure`. Three-argument calls behave exactly as in Task 4. Also `charts.MAX_STATS_BLOCK_GROUPS = 6`. Task 6 passes `group_column="group"`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_charts.py`:

```python
def _grouped_df(pairs):
    """pairs: list of (group_name, value)."""
    return pd.DataFrame(
        {"group": [p[0] for p in pairs], "temperature_c": [p[1] for p in pairs]}
    )


TWO_GROUPS = (
    [("a100 · HPL", v) for v in [10.0, 20.0, 20.0, 30.0]]
    + [("a40 · HPL", v) for v in [40.0, 50.0, 50.0, 60.0]]
)


def test_build_distribution_overlays_one_trace_per_group():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 2
    assert [t.name for t in fig.data] == ["a100 · HPL", "a40 · HPL"]
    assert fig.layout.barmode == "overlay"
    for trace in fig.data:
        assert trace.opacity is not None and trace.opacity < 1.0


def test_build_distribution_groups_share_bin_edges():
    """Without shared edges the overlaid bars differ in width and offset per
    group, which defeats the point of overlaying them."""
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    first, second = fig.data
    assert list(first.x) == list(second.x)
    assert list(first.width) == list(second.width)


def test_build_distribution_group_colours_come_from_viridis():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    # Two groups sample the ends of the scale: dark purple and bright yellow.
    assert fig.data[0].marker.color == "rgb(68, 1, 84)"
    assert fig.data[1].marker.color == "rgb(253, 231, 37)"


def test_build_distribution_draws_one_median_line_per_group():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.layout.shapes) == 2
    assert [s.x0 for s in fig.layout.shapes] == [20.0, 50.0]
    for shape in fig.layout.shapes:
        assert shape.line.dash == "dash"
    # Each line takes its group's colour so the legend identifies it.
    assert [s.line.color for s in fig.layout.shapes] == [
        "rgb(68, 1, 84)", "rgb(253, 231, 37)"
    ]


def test_build_distribution_lists_per_group_stats_in_one_block():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    # Group medians are 20 (dev 10 -> 50%) and 50 (dev 10 -> 20%).
    assert badges[0].text == (
        "a100 · HPL   med 20.0   ±50.0%<br>a40 · HPL   med 50.0   ±20.0%"
    )


def test_build_distribution_does_not_label_medians_on_the_lines_when_grouped():
    """Per-group labels collide once the distributions overlap, so the block is
    the only place group medians are written."""
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )

    assert [a.text for a in fig.layout.annotations if a.xref != "paper"] == []


def test_build_distribution_shows_the_legend_when_grouped():
    fig = charts.build_distribution(
        _grouped_df(TWO_GROUPS), "temperature_c", "Temperature", group_column="group"
    )
    assert fig.layout.showlegend is True


def test_build_distribution_reports_na_per_group_for_all_zero_groups():
    pairs = (
        [("a100 · HPL", v) for v in [10.0, 20.0, 30.0]]
        + [("a40 · HPL", 0.0), ("a40 · HPL", 0.0)]
    )
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    # Only the group with a median gets a line.
    assert len(fig.layout.shapes) == 1
    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert badges[0].text == "a100 · HPL   med 20.0   ±50.0%<br>a40 · HPL   N/A"


def test_build_distribution_keeps_the_density_path_for_one_group():
    """A group column with a single distinct value is not an overlay: it is one
    distribution, so it keeps the per-bar density colouring."""
    pairs = [("a100 · HPL", v) for v in [0.0, 0.0, 10.0, 20.0, 20.0, 20.0, 30.0]]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 1
    assert fig.data[0].marker.colorscale[0][1] == "#440154"
    assert list(fig.data[0].marker.color) == list(fig.data[0].y)
    assert fig.layout.showlegend is False


def test_build_distribution_omits_the_stats_block_past_six_groups():
    """Seven or more annotation lines overflow the plot area, so the block is
    dropped -- the lines stay, and the page-level caption tells the reader to
    narrow the filters."""
    pairs = [(f"p{i} · HPL", float(10 * (i + 1))) for i in range(7)]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    assert len(fig.data) == 7
    assert len(fig.layout.shapes) == 7
    assert [a for a in fig.layout.annotations if a.xref == "paper"] == []


def test_build_distribution_keeps_the_stats_block_at_exactly_six_groups():
    pairs = [(f"p{i} · HPL", float(10 * (i + 1))) for i in range(6)]
    fig = charts.build_distribution(
        _grouped_df(pairs), "temperature_c", "Temperature", group_column="group"
    )

    badges = [a for a in fig.layout.annotations if a.xref == "paper"]
    assert len(badges) == 1
    assert badges[0].text.count("<br>") == 5
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`
Expected: FAIL — `TypeError: build_distribution() got an unexpected keyword argument 'group_column'` on the eleven new tests.

- [ ] **Step 3: Rewrite `charts.py`'s `build_distribution` and helpers**

Replace everything in `charts.py` from `def build_distribution` to the end of the file with:

```python
def build_distribution(df, metric_column, label, group_column=None):
    """Builds one metric's distribution figure with its median(s) and fluctuation.

    One group (group_column=None, or a column with a single distinct value)
    gives a single histogram whose bars are coloured by their own count along
    viridis -- dense regions bright, sparse regions dark. Plotly Express cannot
    express that (a histogram trace has one colour per group, not per bar),
    hence the explicit numpy binning.

    Two or more groups overlay, each a flat viridis sample, all binned against
    shared edges so their shapes are comparable. Every group gets a dashed
    median line in its own colour, and their statistics are listed in one
    top-right block -- labels on the lines themselves collide once the
    distributions overlap.

    Zero values stay in the bars (they are real rows) but never reach the
    median or the percentage; see stats.metric_stats. A group that is entirely
    zero has no median, so it gets no line and reads N/A in the block.
    """
    # Edges span every value in the selection, zeros included, because zeros
    # remain in the chart. Fixed bin count, not numpy's 'auto': Freedman-
    # Diaconis on 40k rows yields hundreds of bins, which turns the shape into
    # noise and makes the per-bar colour meaningless.
    edges = np.histogram_bin_edges(
        df[metric_column].to_numpy(dtype="float64"), bins=BIN_COUNT
    )
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)

    groups = _groups(df, group_column)
    summaries = [
        (name, stats.metric_stats(frame[metric_column].to_numpy(dtype="float64")))
        for name, frame in groups
    ]
    grouped = len(groups) > 1

    fig = go.Figure()
    if grouped:
        colors = plotly.colors.sample_colorscale(
            COLORSCALE, list(np.linspace(0, 1, len(groups)))
        )
        for (name, frame), color in zip(groups, colors):
            counts, _ = np.histogram(
                frame[metric_column].to_numpy(dtype="float64"), bins=edges
            )
            fig.add_trace(go.Bar(
                x=centers,
                y=counts,
                width=widths,
                name=name,
                opacity=0.75,
                marker=dict(color=color),
                hovertemplate=f"{name}<br>%{{x:,.1f}}<br>count %{{y}}<extra></extra>",
            ))
    else:
        colors = [MEDIAN_LINE_COLOR]
        counts, _ = np.histogram(
            groups[0][1][metric_column].to_numpy(dtype="float64"), bins=edges
        )
        fig.add_trace(go.Bar(
            x=centers,
            y=counts,
            width=widths,
            marker=dict(color=counts, colorscale=COLORSCALE, showscale=False),
            hovertemplate="%{x:,.1f}<br>count %{y}<extra></extra>",
            showlegend=False,
        ))

    for (name, summary), color in zip(summaries, colors):
        if summary["median"] is None:
            continue
        if grouped:
            fig.add_vline(x=summary["median"], line=dict(dash="dash", color=color))
        else:
            fig.add_vline(
                x=summary["median"],
                line=dict(dash="dash", color=color),
                annotation_text=f"median = {summary['median']:,.1f}",
                annotation_position="top",
            )

    if not grouped:
        fig.add_annotation(**_STATS_BLOCK_POSITION, text=_fluctuation_text(summaries[0][1]))
    elif len(groups) <= MAX_STATS_BLOCK_GROUPS:
        fig.add_annotation(**_STATS_BLOCK_POSITION, text="<br>".join(
            f"{name}   {_group_stats_text(summary)}" for name, summary in summaries
        ))
    # Past MAX_STATS_BLOCK_GROUPS the block is dropped: seven or more lines
    # overflow the plot area. views/distributions.py captions the page instead.

    fig.update_layout(
        title=label,
        xaxis_title=label,
        yaxis_title="Count",
        barmode="overlay",
        bargap=0,
        template="plotly_white",
        showlegend=grouped,
    )
    return fig


def _groups(df, group_column):
    """[(name, frame)] sorted by name, or one unnamed entry when ungrouped.

    Sorting keeps colour assignment stable across reruns for an unchanged
    selection. Adding a group still re-samples the scale and can shift an
    existing group's colour -- the legend, not colour memory, is the reference.
    """
    if group_column is None:
        return [(None, df)]
    return list(df.groupby(group_column, sort=True))


def _fluctuation_text(summary):
    """The single-group badge: the widest deviation from the median, as a
    percentage of it. N/A when there is no median to deviate from."""
    if summary["fluct_pct"] is None:
        return "N/A"
    return f"±{summary['fluct_pct']:.1f}%"


def _group_stats_text(summary):
    """One group's entry in the multi-group block."""
    if summary["median"] is None:
        return "N/A"
    return f"med {summary['median']:,.1f}   ±{summary['fluct_pct']:.1f}%"
```

Then add the new constant and import. Replace the header block of `charts.py` (the imports and constants added in Task 4) with:

```python
import numpy as np
import plotly.colors
import plotly.express as px
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
MAX_STATS_BLOCK_GROUPS = 6
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"

# Top-right of the plot area, right-aligned, sitting just above the frame.
_STATS_BLOCK_POSITION = dict(
    xref="paper", yref="paper", x=1, y=1,
    xanchor="right", yanchor="bottom",
    showarrow=False, align="right",
)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_charts.py -v`
Expected: PASS, 24 passed (3 old `build_histogram` + 10 from Task 4 + 11 new).

- [ ] **Step 5: Run the whole suite**

Run: `make check test`
Expected: PASS, all tests.

- [ ] **Step 6: Commit**

```bash
git add charts.py tests/test_charts.py
git commit -m "feat: overlay grouped distributions with shared bins and per-group stats

Groups share one set of bin edges: without that, overlaid bars differ in width
and offset per group, which defeats the comparison the overlay exists for.
Colours are viridis samples and each group's median line matches its bars.
Median labels move off the lines into one top-right block, since per-line
labels collide once distributions overlap, and the block is dropped past six
groups because seven annotation lines overflow the plot.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: Wire the view up and delete "Color by"

Groups come from the data now, not a dropdown. This task is the only caller of `build_distribution` and the point where the old `build_histogram` dies.

**Files:**
- Modify: `views/distributions.py` (delete `COLOR_OPTIONS` and the selectbox; add grouping, captions)
- Modify: `charts.py` (delete `build_histogram` and the now-unused `plotly.express` import)
- Modify: `tests/test_charts.py` (delete the three `build_histogram` tests and the unused `_sample_df`)
- Modify: `tests/test_distributions_app.py` (delete both Color-by tests; add grouping and caption tests)

**Interfaces:**
- Consumes: `charts.build_distribution(df, metric_column, label, group_column)` from Tasks 4-5; `stats.metric_stats` from Task 1; `filters.get_selection()`/`is_ready()` from Task 2; `db.get_filtered_rows` from Task 2.
- Produces: the finished page. No module-level API for later tasks.

- [ ] **Step 1: Write the failing app tests**

In `tests/test_distributions_app.py`, delete `test_color_by_switches_to_non_none_option` and `test_color_by_selection_survives_zero_row_round_trip` (including the `# --- Fix 5: ...` comment above the latter), then append:

```python
def test_no_color_by_control_exists():
    """Grouping is implicit in the selection now -- one (partition, benchmark)
    pair is one distribution, several overlay -- so there is nothing to pick."""
    at = _run_app()
    _select_filters(at)

    assert not at.exception
    assert len(at.selectbox) == 0


def test_zero_reading_caption_appears_for_a_metric_full_of_zeros():
    at = _run_app()
    # a100/HPL has temperature_c = 0 on every row: the bars keep the spike at
    # zero, and the caption has to say the statistics ignored it.
    _select_filters(at, partition="a100", benchmark="HPL")

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "rows read 0 — shown in the chart, excluded from the statistics." in c
        for c in captions
    )


def test_many_groups_caption_tells_the_reader_to_narrow_the_filters():
    at = _run_app()
    at.multiselect(key="filter_partitions").select("a100")
    at.multiselect(key="filter_partitions").select("a40")
    at.multiselect(key="filter_partitions").select("h100")
    at.multiselect(key="filter_partitions").select("preempt")
    at.run(timeout=60)
    at.multiselect(key="filter_benchmarks").select("HPL")
    at.multiselect(key="filter_benchmarks").select("STREAM")
    at.multiselect(key="filter_benchmarks").select("GPU_DGEMM")
    at.run(timeout=60)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "narrow the Partition or Benchmark filter to compare fewer." in c
        for c in captions
    )


def test_five_charts_still_render_when_groups_overlay():
    at = _run_app()
    at.multiselect(key="filter_partitions").select("a100")
    at.multiselect(key="filter_partitions").select("a40")
    at.run(timeout=60)
    at.multiselect(key="filter_benchmarks").select("HPL")
    at.run(timeout=60)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 5
```

- [ ] **Step 2: Run the app tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_distributions_app.py -v`
Expected: FAIL — `test_no_color_by_control_exists` asserts `1 == 0` (the selectbox is still there), and the two caption tests find no matching caption.

- [ ] **Step 3: Rewrite `views/distributions.py`**

Replace the whole file with:

```python
import logging

import duckdb
import streamlit as st

import charts
import db
import filters
import stats

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

# A group is one (partition, benchmark) pair. There is no "Color by" control:
# the selection already says what to compare.
GROUP_COLUMN = "group"

st.title("Distributions")

filters.render()

if not filters.is_ready():
    st.info("Select Partition and Benchmark to see data.")
else:
    partitions, benchmarks, date_from, date_to = filters.get_selection()

    if not db.is_valid_date_range(date_from, date_to):
        st.warning("From date must be on or before To date.")
    else:
        try:
            df = db.get_filtered_rows(partitions, benchmarks, date_from, date_to)
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")

                df = df.assign(**{
                    GROUP_COLUMN: df["partition"] + " · " + df["benchmark_name"]
                })
                group_count = df[GROUP_COLUMN].nunique()
                if group_count > charts.MAX_STATS_BLOCK_GROUPS:
                    # Nothing is dropped from the charts, but viridis samples
                    # stop being distinguishable this far out and the in-chart
                    # stats block would overflow, so say so rather than
                    # silently rendering mush.
                    st.caption(
                        f"{group_count} groups overlaid — narrow the Partition "
                        "or Benchmark filter to compare fewer."
                    )

                columns = st.columns(2)
                for i, (label, metric_column) in enumerate(METRICS):
                    with columns[i % 2]:
                        fig = charts.build_distribution(
                            df, metric_column, label, GROUP_COLUMN
                        )
                        st.plotly_chart(fig)

                        # Zeros mean "no reading was reported" and are numerous
                        # on some metrics. They stay in the bars, so the caption
                        # is what stops the median line looking wrong.
                        summary = stats.metric_stats(df[metric_column].to_numpy())
                        if summary["zero_count"]:
                            st.caption(
                                f"{summary['zero_count']:,} of {summary['total']:,} "
                                "rows read 0 — shown in the chart, excluded from "
                                "the statistics."
                            )
```

- [ ] **Step 4: Delete `build_histogram` from `charts.py`**

Remove the entire `build_histogram` function and change the import block's `import plotly.express as px` line — the final import block is:

```python
import numpy as np
import plotly.colors
import plotly.graph_objects as go

import stats
```

- [ ] **Step 5: Delete the obsolete chart tests**

In `tests/test_charts.py`, delete `_sample_df` and the three `build_histogram` tests (`test_build_histogram_without_color_produces_one_trace`, `test_build_histogram_with_color_produces_one_trace_per_category`, `test_build_histogram_with_color_overlays_rather_than_stacks`). Keep `import pandas as pd` — the remaining helpers use it.

- [ ] **Step 6: Run the whole suite**

Run: `make check test`
Expected: PASS. `tests/test_charts.py` now reports 21 passed; `tests/test_distributions_app.py` reports 8 passed (4 surviving tests plus the 4 appended in Step 1).

- [ ] **Step 7: Commit**

```bash
git add views/distributions.py charts.py tests/test_charts.py tests/test_distributions_app.py
git commit -m "feat: derive chart groups from the selection, drop the Color by control

A group is one (partition, benchmark) pair: a single pair is one density-
coloured distribution, several overlay. The dropdown was asking the reader to
restate what the filters already said. Adds the zero-reading caption, without
which the median line looks misplaced whenever the tallest bar is the spike at
zero, and a warning past six groups.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 7: Light theme and end-to-end verification

**Files:**
- Modify: `.streamlit/config.toml`

**Interfaces:**
- Consumes: everything above.
- Produces: nothing consumed by later tasks.

- [ ] **Step 1: Add the theme block**

Append to `.streamlit/config.toml`:

```toml
# Light is the default regardless of the viewer's OS preference. Streamlit's
# own Settings dialog can still override it per user, which is what "by
# default" means here. Charts set template="plotly_white" to match.
[theme]
base = "light"
```

- [ ] **Step 2: Verify Streamlit reads the theme**

Run: `$(HOME)/.venv/bin/python -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('.streamlit/config.toml').read_text())['theme'])"`
Expected: `{'base': 'light'}`

- [ ] **Step 3: Run the full suite and byte-compile**

Run: `make check test`
Expected: PASS, all tests.

- [ ] **Step 4: Run the smoke target**

Run: `make smoke`
Expected: `smoke OK: HTTP 200 for a gzip-accepting request`

- [ ] **Step 5: Manual verification against the real database**

Run: `make serve`, open the printed Local URL, and confirm each item:

1. Page opens in light mode with a white background.
2. The filter row sits directly under the "Distributions" tab, in the order Partition, Benchmark, From, To, Refresh, with Refresh level with the input boxes. No sidebar.
3. Before any selection: `Select Partition and Benchmark to see data.`
4. Select Partition `a100`, Benchmark `HPL` (144 rows). Five charts appear in two columns. Benchmark Score, Power Draw and Average Frequency each have purple-to-yellow bars (bright where dense), a dashed median line labelled `median = <value>`, and a `±<value>%` badge at the top right.
5. On this selection Temperature and Memory Power Draw are **entirely** zero (all 144 rows), so both correctly show one bar at 0, **no** median line, a badge reading `N/A`, and a caption reading `144 of 144 rows read 0 — shown in the chart, excluded from the statistics.`
6. Add Benchmark `GPU_DGEMM` (a100/GPU_DGEMM has real temperatures, median ≈ 71.7). Two groups overlay, legend reading `a100 · GPU_DGEMM` and `a100 · HPL`, in dark-purple and bright-yellow. The Temperature chart's stats block now reads a median for the GPU_DGEMM group and `N/A` for the HPL group, with one dashed line — the mixed case. Its caption reports the partial zero count over the combined rows.
7. Swap back to Benchmark `HPL` only, then add Partition `a40`. Two overlaid distributions, legend `a100 · HPL` and `a40 · HPL`, two dashed lines in matching colours, and a two-line stats block at the top right.
8. Add Partitions `h100`, `preempt` and Benchmarks `STREAM`, `GPU_DGEMM`. That selection has 11 real pairs, so a caption reads `11 groups overlaid — narrow the Partition or Benchmark filter to compare fewer.`, the 11 dashed lines are still drawn, and no stats block appears in the charts.
9. Set From to a date after To. Warning: `From date must be on or before To date.`
10. Press Refresh. The page reloads without error.

- [ ] **Step 6: Commit**

```bash
git add .streamlit/config.toml
git commit -m "feat: default the dashboard to light mode

base = \"light\" makes light the startup theme regardless of the viewer's OS
setting, while leaving Streamlit's Settings dialog free to override it.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

## Verification Summary

Spec requirement → task:

| Spec section | Task |
|---|---|
| Change 6, cluster filter removed | 2 |
| Change 6, no `scheduler.db` join | enforced by Global Constraints; nothing added |
| Change 5, horizontal filter bar | 3 |
| Change 5, read-failure renders inline | 3 |
| Change 4, light theme + `plotly_white` | 7 (config), 4 (template) |
| Color by dropdown removed | 6 |
| Grouping by `(partition, benchmark)` pairs | 6 (grouping), 5 (rendering) |
| Viridis density colouring, 50 bins | 4 |
| Shared bin edges across groups | 5 |
| Viridis samples per group, sorted, stable | 5 |
| Caption past 6 groups | 6 |
| Zero policy: in bars, out of stats | 1 (policy), 4 and 5 (bars), 6 (caption) |
| `metric_stats` contract + undefined case | 1 |
| Median line + value, single group | 4 |
| Per-group median lines + stats block | 5 |
| Stats block omitted past 6 groups | 5 |
| Number formatting `{:,.1f}` / `±{:.1f}%` | 4, 5 |
| `tests/test_stats.py` | 1 |
| `tests/test_charts.py` updates | 4, 5, 6 |
| `tests/test_db.py` updates | 2 |
| `tests/test_filters_error_handling.py` updates | 2, 3 |
| `tests/test_distributions_app.py` updates | 2, 6 |
