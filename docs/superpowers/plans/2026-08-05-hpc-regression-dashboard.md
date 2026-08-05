# HPC Regression Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit dashboard, backed by a DuckDB `results` table, with cascading Cluster/Partition/Benchmark filters and 5 distribution histograms (score, power, memory power, frequency, temperature) for spotting regressions across HPC nodes.

**Architecture:** Flat module layout — `config.py` (DB path), `db.py` (all SQL, cached), `charts.py` (Plotly figure building), `filters.py` (sidebar widgets), `views/distributions.py` (the one page today), `app.py` (top-tab `st.navigation` entry point). Data flows one direction: `app.py` → `views/distributions.py` → `filters.render()` (writes `st.session_state`) → `db.get_filtered_rows()` (reads `st.session_state` via `filters.get_selection()`) → `charts.build_histogram()` (renders).

**Tech Stack:** Python, Streamlit 1.61.0, DuckDB 1.5.5 (`duckdb` package), Plotly 6.9.0, pandas 3.0.5, pytest 9.1.1. All 5 confirmed already installed in `/home/muit73amyc/.venv` at these exact versions — `requirements.txt` pins them for reproducibility elsewhere (e.g. production deployment).

Spec: `docs/superpowers/specs/2026-08-05-hpc-regression-dashboard-design.md`

## Global Constraints

- Streamlit ≥ 1.61 — `st.navigation(pages, position="top")` requires it (confirmed present: 1.61.0).
- `results.db` / `scheduler.db` are never committed — gitignored, provided externally by the user.
- DB path lives in exactly one place: `config.RESULTS_DB_PATH`, default `"results.db"`, overridable via the `RESULTS_DB_PATH` environment variable. No other file hardcodes a path.
- Every query against the `results` table applies `WHERE cpu_power_cap IS NULL` (baseline, non-power-capped data only).
- Cluster is never a stored/hardcoded column — always derived via `regexp_extract(node_name, '^[a-zA-Z]+')`.
- Cluster, Partition, and Benchmark are required multiselects — no query runs until all three have ≥1 value each.
- `epoch_timestamp = 0` rows are included only when neither date bound is set; excluded the instant either From or To is picked. This requires an explicit `epoch_timestamp > 0` condition whenever either bound is set — it does NOT fall out of the range bounds alone, because a To-only filter has no lower bound and `0 <= to` is trivially true.
- Tests run via `python -m pytest` from the `dashboard/` root, **not** bare `pytest` — root-level modules (`config`, `db`, `charts`) aren't importable from `tests/` otherwise (`python -m` prepends the current directory to `sys.path`; bare `pytest` does not). Every step below uses this form.
- A handful of `WARNING ... missing ScriptRunContext! This warning can be ignored when running in bare mode.` lines are expected and harmless when running these tests — Streamlit prints them whenever `st.cache_data`/`st.cache_resource`-decorated functions run outside a live app session.

---

### Task 1: Project Scaffolding & Configuration

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: `config.RESULTS_DB_PATH: str` — the DuckDB file path, read once at import time. Every later task that opens the database imports this.

- [x] **Step 1: Write `requirements.txt`**

```
streamlit==1.61.0
duckdb==1.5.5
plotly==6.9.0
pandas==3.0.5
pytest==9.1.1
```

- [x] **Step 2: Install and verify**

Run: `pip install -r requirements.txt`
Expected: no errors (these versions are already installed in this environment, so this should resolve instantly with "Requirement already satisfied" for each).

- [x] **Step 3: Write the failing test**

Create `tests/test_config.py`:

```python
import importlib
import os

import pytest

import config


@pytest.fixture(autouse=True)
def _reset_config_module():
    yield
    os.environ.pop("RESULTS_DB_PATH", None)
    importlib.reload(config)


def test_default_path_when_env_var_unset(monkeypatch):
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "results.db"


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RESULTS_DB_PATH", "/tmp/other.db")
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "/tmp/other.db"
```

- [x] **Step 4: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL/ERROR — `ModuleNotFoundError: No module named 'config'`

- [x] **Step 5: Write the implementation**

Create `config.py`:

```python
import os

RESULTS_DB_PATH = os.environ.get("RESULTS_DB_PATH", "results.db")
```

- [x] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py -v`
Expected: `2 passed`

- [x] **Step 7: Commit**

```bash
git add requirements.txt config.py tests/test_config.py
git commit -m "feat: add requirements.txt and configurable RESULTS_DB_PATH

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 2: Data Layer — Connection & Lookup Queries

**Files:**
- Create: `db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `config.RESULTS_DB_PATH` (Task 1).
- Produces:
  - `db.CLUSTER_EXPR: str` — the SQL expression `"regexp_extract(node_name, '^[a-zA-Z]+')"`. Task 3 reuses this exact constant; never re-derive it inline elsewhere.
  - `db.get_connection() -> duckdb.DuckDBPyConnection` — cached (`st.cache_resource`), read-only, opened from `config.RESULTS_DB_PATH`.
  - `db.get_cluster_partition_map(_con) -> dict[str, list[str]]` — e.g. `{"a": ["a100", "a40"], ...}`, baseline-filtered, sorted.
  - `db.get_all_benchmarks(_con) -> list[str]` — sorted distinct `benchmark_name`, baseline-filtered.

All three functions name their connection parameter `_con` (leading underscore) — this is a Streamlit convention that excludes the argument from the cache key, required because a `duckdb.DuckDBPyConnection` isn't something Streamlit knows how to hash. Do not rename it to `con`.

- [x] **Step 1: Write the failing tests**

Create `tests/test_db.py`:

```python
import duckdb
import pytest
import streamlit as st

import db


@pytest.fixture(autouse=True)
def _clear_caches():
    # get_filtered_rows/get_cluster_partition_map/get_all_benchmarks take the
    # connection as `_con`, which Streamlit's cache_data deliberately excludes
    # from the cache key. Without clearing between tests, two tests calling
    # the same function with the same non-connection arguments (e.g. the same
    # clusters/partitions/benchmarks tuple) would silently share a cache entry
    # even though they use different fixture connections/data.
    st.cache_data.clear()
    yield


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    connection.execute("""
        CREATE TABLE results (
            partition VARCHAR, node_name VARCHAR, benchmark_name VARCHAR,
            epoch_timestamp BIGINT, benchmark_score DOUBLE, avg_freq_mhz DOUBLE,
            total_power_w DOUBLE, total_power_mem_w DOUBLE, temperature_c DOUBLE,
            cpu_power_cap INTEGER, gpu_power_cap INTEGER
        )
    """)
    connection.execute("""
        INSERT INTO results VALUES
        ('a100', 'a0121', 'HPL', 1735689600, 100.0, 2000.0, 300.0, 50.0, 60.0, NULL, NULL),
        ('a40',  'a0221', 'HPL', 1735689600, 110.0, 2100.0, 310.0, 55.0, 61.0, NULL, NULL),
        ('h100', 'h22-04', 'GPU_STREAM', 0, 200.0, 1500.0, 400.0, 80.0, 70.0, NULL, NULL),
        ('h100', 'h22-05', 'GPU_STREAM', 1735689600, 999.0, 1500.0, 999.0, 999.0, 999.0, 0, 600),
        ('multinode', 'f0122,f0123', 'OSU', 1735689600, 50.0, 1200.0, 250.0, 40.0, 55.0, NULL, NULL)
    """)
    return connection


def test_get_cluster_partition_map(con):
    result = db.get_cluster_partition_map(con)
    assert result == {
        "a": ["a100", "a40"],
        "f": ["multinode"],
        "h": ["h100"],
    }


def test_get_all_benchmarks(con):
    # GPU_STREAM row with a non-null power cap is excluded by the baseline filter,
    # but GPU_STREAM still appears because one other GPU_STREAM row is uncapped.
    result = db.get_all_benchmarks(con)
    assert result == ["GPU_STREAM", "HPL", "OSU"]
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_db.py -v`
Expected: FAIL/ERROR — `ModuleNotFoundError: No module named 'db'`

- [x] **Step 3: Write the implementation**

Create `db.py`:

```python
import duckdb
import streamlit as st

from config import RESULTS_DB_PATH

CLUSTER_EXPR = "regexp_extract(node_name, '^[a-zA-Z]+')"


@st.cache_resource
def get_connection():
    return duckdb.connect(RESULTS_DB_PATH, read_only=True)


@st.cache_data(ttl=300)
def get_cluster_partition_map(_con):
    rows = _con.execute(
        f"SELECT DISTINCT {CLUSTER_EXPR} AS cluster, partition "
        "FROM results WHERE cpu_power_cap IS NULL ORDER BY 1, 2"
    ).fetchall()
    mapping = {}
    for cluster, partition in rows:
        mapping.setdefault(cluster, []).append(partition)
    return mapping


@st.cache_data(ttl=300)
def get_all_benchmarks(_con):
    rows = _con.execute(
        "SELECT DISTINCT benchmark_name FROM results "
        "WHERE cpu_power_cap IS NULL ORDER BY 1"
    ).fetchall()
    return [r[0] for r in rows]
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_db.py -v`
Expected: `2 passed`

- [x] **Step 5: Commit**

```bash
git add db.py tests/test_db.py
git commit -m "feat: add DB connection and cluster/benchmark lookup queries

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 3: Data Layer — Filtered Rows Query

**Files:**
- Modify: `db.py`
- Modify: `tests/test_db.py`

**Interfaces:**
- Consumes: `db.CLUSTER_EXPR` (Task 2).
- Produces:
  - `db.is_valid_date_range(date_from: date | None, date_to: date | None) -> bool` — `False` only when both are set and `date_from > date_to`.
  - `db.get_filtered_rows(_con, clusters: tuple[str, ...], partitions: tuple[str, ...], benchmarks: tuple[str, ...], date_from: date | None, date_to: date | None) -> pd.DataFrame` — columns `cluster, partition, benchmark_name, epoch_timestamp, benchmark_score, avg_freq_mhz, total_power_w, total_power_mem_w, temperature_c`. Raises `ValueError` if any of `clusters`/`partitions`/`benchmarks` is empty — callers (Task 6) must gate on `filters.is_ready()` first, never call this with an empty tuple.

- [x] **Step 1: Write the failing tests**

Append to `tests/test_db.py`:

```python
from datetime import date


def test_is_valid_date_range_accepts_open_ended():
    assert db.is_valid_date_range(None, None) is True
    assert db.is_valid_date_range(date(2026, 1, 1), None) is True
    assert db.is_valid_date_range(None, date(2026, 1, 1)) is True


def test_is_valid_date_range_rejects_from_after_to():
    assert db.is_valid_date_range(date(2026, 6, 1), date(2026, 1, 1)) is False


def test_is_valid_date_range_accepts_equal_bounds():
    assert db.is_valid_date_range(date(2026, 1, 1), date(2026, 1, 1)) is True


def test_get_filtered_rows_requires_non_empty_selection(con):
    with pytest.raises(ValueError):
        db.get_filtered_rows(con, (), ("a100",), ("HPL",), None, None)


def test_get_filtered_rows_excludes_power_capped_rows(con):
    df = db.get_filtered_rows(con, ("h",), ("h100",), ("GPU_STREAM",), None, None)
    # 2 h100/GPU_STREAM rows exist; the one with gpu_power_cap=600 must be excluded.
    assert len(df) == 1
    assert df.iloc[0]["benchmark_score"] == 200.0


def test_get_filtered_rows_includes_epoch_zero_when_no_date_filter(con):
    df = db.get_filtered_rows(con, ("h",), ("h100",), ("GPU_STREAM",), None, None)
    assert list(df["epoch_timestamp"]) == [0]


def test_get_filtered_rows_excludes_epoch_zero_when_date_filter_set(con):
    df = db.get_filtered_rows(
        con, ("h",), ("h100",), ("GPU_STREAM",), date(2025, 1, 1), date(2025, 12, 31)
    )
    assert len(df) == 0


def test_get_filtered_rows_keeps_multinode_row_under_its_cluster(con):
    df = db.get_filtered_rows(con, ("f",), ("multinode",), ("OSU",), None, None)
    assert len(df) == 1
    assert df.iloc[0]["cluster"] == "f"
    assert df.iloc[0]["partition"] == "multinode"


def test_get_filtered_rows_returns_only_matching_clusters(con):
    df = db.get_filtered_rows(con, ("a",), ("a100", "a40"), ("HPL",), None, None)
    assert sorted(df["partition"]) == ["a100", "a40"]
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_db.py -v`
Expected: FAIL — `AttributeError: module 'db' has no attribute 'is_valid_date_range'` (and similar for `get_filtered_rows`)

- [x] **Step 3: Write the implementation**

In `db.py`, add `from datetime import datetime, time` to the imports at the top, then append:

```python
def is_valid_date_range(date_from, date_to):
    if date_from is not None and date_to is not None:
        return date_from <= date_to
    return True


@st.cache_data(ttl=300)
def get_filtered_rows(_con, clusters, partitions, benchmarks, date_from, date_to):
    if not clusters or not partitions or not benchmarks:
        raise ValueError("clusters, partitions, and benchmarks must each be non-empty")

    where = ["cpu_power_cap IS NULL"]
    params = []

    where.append(f"({CLUSTER_EXPR}) IN ({','.join(['?'] * len(clusters))})")
    params.extend(clusters)

    where.append(f"partition IN ({','.join(['?'] * len(partitions))})")
    params.extend(partitions)

    where.append(f"benchmark_name IN ({','.join(['?'] * len(benchmarks))})")
    params.extend(benchmarks)

    if date_from is not None or date_to is not None:
        where.append("epoch_timestamp > 0")
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(int(datetime.combine(date_from, time.min).timestamp()))
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(int(datetime.combine(date_to, time.max).timestamp()))

    sql = f"""
        SELECT
            {CLUSTER_EXPR} AS cluster,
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
    return _con.execute(sql, params).fetchdf()
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_db.py -v`
Expected: `11 passed` (2 from Task 2 + 9 new)

- [x] **Step 5: Commit**

```bash
git add db.py tests/test_db.py
git commit -m "feat: add get_filtered_rows with baseline/date-range filtering

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 4: Histogram Chart Builder

**Files:**
- Create: `charts.py`
- Test: `tests/test_charts.py`

**Interfaces:**
- Consumes: a pandas DataFrame with the columns `db.get_filtered_rows` produces (Task 3) — but this module has no import-time dependency on `db`, it just expects matching column names at call time.
- Produces: `charts.build_histogram(df: pd.DataFrame, metric_column: str, label: str, color_column: str | None = None) -> plotly.graph_objects.Figure`.

- [x] **Step 1: Write the failing tests**

Create `tests/test_charts.py`:

```python
import pandas as pd

import charts


def _sample_df():
    return pd.DataFrame({
        "benchmark_score": [1.0, 2.0, 3.0, 4.0],
        "cluster": ["a", "a", "h", "h"],
    })


def test_build_histogram_without_color_produces_one_trace():
    fig = charts.build_histogram(_sample_df(), "benchmark_score", "Benchmark Score")
    assert len(fig.data) == 1
    assert fig.data[0].type == "histogram"
    assert list(fig.data[0].x) == [1.0, 2.0, 3.0, 4.0]
    assert fig.layout.title.text == "Benchmark Score"


def test_build_histogram_with_color_produces_one_trace_per_category():
    fig = charts.build_histogram(
        _sample_df(), "benchmark_score", "Benchmark Score", color_column="cluster"
    )
    assert len(fig.data) == 2
    names = {trace.name for trace in fig.data}
    assert names == {"a", "h"}
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_charts.py -v`
Expected: FAIL/ERROR — `ModuleNotFoundError: No module named 'charts'`

- [x] **Step 3: Write the implementation**

Create `charts.py`:

```python
import plotly.express as px


def build_histogram(df, metric_column, label, color_column=None):
    fig = px.histogram(df, x=metric_column, color=color_column, title=label)
    fig.update_layout(xaxis_title=label, yaxis_title="Count")
    return fig
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_charts.py -v`
Expected: `2 passed`

- [x] **Step 5: Commit**

```bash
git add charts.py tests/test_charts.py
git commit -m "feat: add Plotly histogram builder

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 5: Sidebar Filters

**Files:**
- Create: `filters.py`

**Interfaces:**
- Consumes: `db.get_connection`, `db.get_cluster_partition_map`, `db.get_all_benchmarks` (Task 2).
- Produces:
  - Session state keys: `filters.CLUSTER_KEY`, `filters.PARTITION_KEY`, `filters.BENCHMARK_KEY`, `filters.DATE_FROM_KEY`, `filters.DATE_TO_KEY`.
  - `filters.render() -> None` — draws the sidebar widgets.
  - `filters.is_ready() -> bool` — Task 6's gate check.
  - `filters.get_selection() -> tuple[tuple[str,...], tuple[str,...], tuple[str,...], date|None, date|None]` — `(clusters, partitions, benchmarks, date_from, date_to)`, ready to pass straight into `db.get_filtered_rows`.

No automated test for this file — it's pure Streamlit widget wiring with no logic that doesn't already live in (and get tested in) `db.py`. It's covered by the manual smoke test in Task 7.

- [x] **Step 1: Write the implementation**

Create `filters.py`:

```python
import streamlit as st

import db

CLUSTER_KEY = "filter_clusters"
PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"


def render():
    """Renders the sidebar filter widgets. Reads/writes st.session_state under
    CLUSTER_KEY/PARTITION_KEY/BENCHMARK_KEY/DATE_FROM_KEY/DATE_TO_KEY.
    """
    con = db.get_connection()
    cluster_map = db.get_cluster_partition_map(con)
    all_clusters = sorted(cluster_map.keys())
    all_benchmarks = db.get_all_benchmarks(con)

    with st.sidebar:
        selected_clusters = st.multiselect("Cluster", all_clusters, key=CLUSTER_KEY)

        valid_partitions = sorted({
            partition
            for cluster in selected_clusters
            for partition in cluster_map.get(cluster, [])
        })
        current_partitions = st.session_state.get(PARTITION_KEY, [])
        pruned_partitions = [p for p in current_partitions if p in valid_partitions]
        if pruned_partitions != current_partitions:
            st.session_state[PARTITION_KEY] = pruned_partitions

        st.multiselect("Partition", valid_partitions, key=PARTITION_KEY)
        st.multiselect("Benchmark", all_benchmarks, key=BENCHMARK_KEY)

        st.date_input("From", value=None, key=DATE_FROM_KEY)
        st.date_input("To", value=None, key=DATE_TO_KEY)

        if st.button("Refresh now"):
            st.cache_data.clear()


def is_ready():
    """True once Cluster, Partition, and Benchmark each have at least one selection."""
    return bool(
        st.session_state.get(CLUSTER_KEY)
        and st.session_state.get(PARTITION_KEY)
        and st.session_state.get(BENCHMARK_KEY)
    )


def get_selection():
    """Returns (clusters, partitions, benchmarks, date_from, date_to). The first
    three are tuples (hashable, for st.cache_data); the last two are
    datetime.date or None.
    """
    return (
        tuple(st.session_state.get(CLUSTER_KEY, [])),
        tuple(st.session_state.get(PARTITION_KEY, [])),
        tuple(st.session_state.get(BENCHMARK_KEY, [])),
        st.session_state.get(DATE_FROM_KEY),
        st.session_state.get(DATE_TO_KEY),
    )
```

Note on the partition-pruning order: `st.session_state[PARTITION_KEY]` is overwritten *before* the `st.multiselect("Partition", ...)` call that uses `key=PARTITION_KEY` runs later in the same script pass. Setting a widget's session-state value before that widget is instantiated in the same run is the supported pattern — doing it after would have no effect on what renders this pass. This ordering is what prevents Streamlit's "the default value is not part of the options" error when a Cluster change narrows the valid Partition list out from under an already-selected value.

- [x] **Step 2: Commit**

```bash
git add filters.py
git commit -m "feat: add sidebar filters with cascading cluster->partition options

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 6: Distributions View

**Files:**
- Create: `views/distributions.py`

**Interfaces:**
- Consumes: `filters.render`, `filters.is_ready`, `filters.get_selection` (Task 5); `db.get_connection`, `db.is_valid_date_range`, `db.get_filtered_rows` (Tasks 2–3); `charts.build_histogram` (Task 4).
- Produces: nothing further consumes this — it's a leaf page script, wired in by `app.py` (Task 7) via its file path.

This file is a Streamlit **page script** (not a module other code imports) — `st.navigation`/`st.Page` execute it directly when its tab is active, similar to how `app.py` itself runs. No automated test — covered by the manual smoke test in Task 7.

- [x] **Step 1: Write the implementation**

Create `views/distributions.py`:

```python
import logging

import duckdb
import streamlit as st

import charts
import db
import filters

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

COLOR_OPTIONS = {
    "None": None,
    "Cluster": "cluster",
    "Partition": "partition",
    "Benchmark": "benchmark_name",
}

st.title("Distributions")

filters.render()

if not filters.is_ready():
    st.info("Select Cluster, Partition, and Benchmark to see data.")
else:
    clusters, partitions, benchmarks, date_from, date_to = filters.get_selection()

    if not db.is_valid_date_range(date_from, date_to):
        st.warning("From date must be on or before To date.")
    else:
        con = db.get_connection()
        try:
            df = db.get_filtered_rows(con, clusters, partitions, benchmarks, date_from, date_to)
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")
                color_label = st.selectbox("Color by", list(COLOR_OPTIONS.keys()))
                color_column = COLOR_OPTIONS[color_label]

                columns = st.columns(2)
                for i, (label, metric_column) in enumerate(METRICS):
                    with columns[i % 2]:
                        fig = charts.build_histogram(df, metric_column, label, color_column)
                        st.plotly_chart(fig)
```

`views/` needs no `__init__.py` — `st.Page` loads it by file path, not as an importable package member.

- [x] **Step 2: Commit**

```bash
git add views/distributions.py
git commit -m "feat: add distributions page with 5-metric histogram grid

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 7: App Entry Point & Manual Smoke Test

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `views/distributions.py` (Task 6), by file path.
- Produces: the runnable application (`streamlit run app.py`).

- [x] **Step 1: Write the implementation**

Create `app.py`:

```python
import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

pg = st.navigation(
    [st.Page("views/distributions.py", title="Distributions", default=True)],
    position="top",
)
pg.run()
```

- [x] **Step 2: Commit**

```bash
git add app.py
git commit -m "feat: add app entry point with top-tab navigation

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

- [x] **Step 3: Run the full automated test suite**

Run: `python -m pytest -v`
Expected: `20 passed` (2 config + 16 db + 2 charts). The db count grew past this plan's original 11 during review: extra tests were added to prove the baseline power-cap filter actually excludes what it should, and to cover single-bound date filtering.

- [x] **Step 4: Manual smoke test**

`results.db` must already exist at the repo root (or point `RESULTS_DB_PATH` at it) before this step — it's provided externally, not part of this repo.

Run: `streamlit run app.py`, open the URL it prints, and confirm each of the following:

1. Page loads with the "Distributions" tab active at the top, sidebar shows Cluster/Partition/Benchmark/From/To/"Refresh now".
2. With nothing selected: main area shows "Select Cluster, Partition, and Benchmark to see data." — no chart grid.
3. Pick one Cluster: the Partition list updates to show only that cluster's partitions.
4. Pick a Partition value that only made sense for a previously-selected Cluster, then change Cluster to one that doesn't include it — confirm the Partition selection silently clears rather than erroring.
5. Pick one value in each of Cluster/Partition/Benchmark: the row count caption and all 5 histograms (Benchmark Score, Power Draw, Memory Power Draw, Average Frequency, Temperature) appear in a 2-column grid.
6. Change "Color by" to Cluster/Partition/Benchmark: histograms redraw with colored/overlaid bars and a legend.
7. Set From to a date after To: main area shows "From date must be on or before To date." instead of charts.
8. Pick a Cluster/Partition/Benchmark combination unlikely to have matching rows (e.g. a benchmark that doesn't run on that partition): confirm "No data for this selection." appears instead of broken/empty charts.
9. Click "Refresh now": no error, page re-renders.

If any check fails, fix the relevant file from Tasks 1–6 and re-run this checklist from the top.

---

## Self-Review Notes

**Spec coverage:** every spec section maps to a task — Data Source/derived cluster/baseline filter/epoch=0 rule → Tasks 2–3; Configuration → Task 1; Filters (required gate, cascading, date validation) → Tasks 3 & 5; Distributions View (color-by, 5 metrics, grid, row count, empty state) → Tasks 4 & 6; Error Handling (try/except, date warning) → Task 6; Testing → Tasks 1–4; Navigation/Architecture → Tasks 5–7. Out-of-scope items (Correlations view, bin-count control, per-node drill-down) intentionally have no task.

**Beyond the spec's literal test list:** the spec named only `tests/test_db.py`. This plan also adds `tests/test_config.py` and `tests/test_charts.py` — both are pure, fast, deterministic functions with no Streamlit-runtime dependency, consistent with the spec's stated testing philosophy (test pure logic, skip UI/browser machinery) even though the spec's illustrative file tree didn't spell them out individually.

**Type/signature consistency:** `db.get_filtered_rows`'s parameter order `(_con, clusters, partitions, benchmarks, date_from, date_to)` is identical everywhere it's called (tests in Task 3, `views/distributions.py` in Task 6). `filters.get_selection()`'s return tuple order matches that call site exactly. `charts.build_histogram(df, metric_column, label, color_column=None)` signature matches its Task 4 tests and its Task 6 call site.
