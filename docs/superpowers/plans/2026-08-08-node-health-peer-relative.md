# Node Health — Peer-Relative Straggler Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a seventh page, Health, that ranks the nodes of one (partition, benchmark) by how far they sit from their peers, with one z column per metric and a persistence count separating a chronic straggler from a bad afternoon.

**Architecture:** One new pure module, `health.py`, holding every statistic — GPU collapse, cohort center and scale, bucketing, per-run z, persistence, the worst-GPU lookup and the table assembly. It imports numpy and pandas and nothing from this repo except `metrics`. `views/health.py` is a thin page body that calls it. No new database query: `db.get_rows` already returns every column needed, and the module's own docstring argues against per-page query shapes.

**Tech Stack:** Python 3.12, numpy 2.5, pandas (via DuckDB `fetchdf`), Streamlit 1.61, DuckDB. Interpreter is `$(HOME)/.venv/bin/python` — **not** system python. Tests are pytest + `streamlit.testing.v1.AppTest`.

## Global Constraints

- **The dataset grows.** No node count, partition name, benchmark name, cap level or metric range may be written as a literal in source or tests. Every list is read from the database at query time. Tests use `tests/dbshapes.py` helpers to find a selection rather than naming one.
- **Interpreter:** `/home/muit73amyc/.venv/bin/python`. All commands below use `$(HOME)/.venv/bin/python` or `make`, never bare `python`.
- **`health.py` is pure:** no Streamlit, no Plotly, no database, in the manner of `stats.py`. Every function is unit-testable against hand-built frames.
- **Zeros are absent sensor readings stored as `0.0`**, not real measurements. Excluded from every median and MAD on this page.
- **Metric values are never negative.** Confirmed 2026-08-06.
- **Comment density matches the repo**, which is high: every non-obvious decision carries a comment saying *why*, and comments name the concrete data condition that forced the decision. Read `stats.py` before writing `health.py` — that file is the house style.
- **`AppTest` silent no-op trap:** `.select()` and `.set_value()` on a value absent from a widget's options do nothing and do **not** raise. Every app-level test pins its selection with `assert at.selectbox(key=...).value == expected` before asserting anything downstream. This has bitten this repo twice.
- **Constants, never inline numbers:** `MAD_SCALE = 1.4826`, `FLAG_THRESHOLD = 2.5`, `MIN_PEERS = 8`, `PERSISTENCE_RUNS = 10`, `BUCKET_WIDTHS_DAYS = (7, 30, 90)`.

## Layout note — read before Task 1

The spec (`docs/superpowers/specs/2026-08-08-node-health-peer-relative-design.md`) says this page lands *after* the package layout refactor and writes paths as `analysis/health.py`. **This plan reverses that** and targets the current root layout, because the refactor is approved but not implemented, and blocking a feature on an unstarted refactor is worse than adding one file to that refactor's move list.

If the package refactor **has** already landed when you read this, apply this mapping and change nothing else:

| this plan | after the refactor |
|---|---|
| `health.py` | `analysis/health.py` |
| `tests/test_health.py` | `tests/analysis/test_health.py` |
| `views/health.py` | `views/health.py` (unchanged) |
| `import health` | `from analysis import health` |

## File Structure

| file | responsibility |
|---|---|
| `health.py` | **new.** Every health statistic. Pure. ~10 public functions, no I/O. |
| `tests/test_health.py` | **new.** Unit tests for `health.py` against hand-built frames. No database. |
| `tests/test_health_app.py` | **new.** `AppTest` coverage for the page body, using `dbshapes` to find a live selection. |
| `views/health.py` | **new.** Page body: filter bar, query, table, captions, hand-off. |
| `filters.py` | **modify.** Add `Spec.cohort_toggle`, `COHORT_KEY`, the radio widget, and `cohort` in `get_selection`. |
| `app.py` | **modify.** Register the page. |
| `Makefile` | **modify.** Add both new source files to `SOURCES`. |
| `stats.py` | **unchanged.** `rank_by_deviation` is not this statistic and is not touched. |
| `db.py` | **unchanged.** `get_rows` already returns every column. |
| `charts.py` | **unchanged.** The table is `st.dataframe`, not a figure. |

---

### Task 1: The module skeleton and `runs()`

Collapses raw rows to one observation per (node, timestamp).

**Files:**
- Create: `health.py`
- Create: `tests/test_health.py`
- Modify: `Makefile` (add `health.py` to `SOURCES`)

**Interfaces:**
- Consumes: nothing.
- Produces: module constants `MAD_SCALE`, `FLAG_THRESHOLD`, `MIN_PEERS`, `PERSISTENCE_RUNS`, `BUCKET_WIDTHS_DAYS`, `SECONDS_PER_DAY`, `POOLED`, `BUCKETED`, `WORSE_LOWER`, `WORSE_HIGHER`, `WORSE_EITHER`, `DIRECTION`.
  `runs(frame, metric_column) -> pandas.DataFrame` with exactly the columns `node_name` (str), `epoch_timestamp` (int64), `value` (float64), one row per (node, timestamp), sorted by both.

- [ ] **Step 1: Write the failing test**

Create `tests/test_health.py`:

```python
"""Unit tests for health.py, the peer-relative health statistics.

No database and no Streamlit: every frame here is hand-built, so each test
pins one property of the statistic rather than one property of today's
results.db. The app-level tests live in tests/test_health_app.py.
"""
import numpy as np
import pandas as pd
import pytest

import health


def rows(records):
    """A raw-row frame in the shape db.get_rows returns.

    Only the columns health.py reads are present; every helper below names its
    metric explicitly, so a test never depends on a default column.
    """
    return pd.DataFrame.from_records(records)


def test_runs_collapses_per_gpu_rows_to_one_value_per_timestamp():
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "benchmark_score": 10.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "benchmark_score": 20.0},
        {"node_name": "n1", "epoch_timestamp": 200, "gpu_id": "0",
         "benchmark_score": 30.0},
    ])

    result = health.runs(frame, "benchmark_score")

    assert list(result.columns) == ["node_name", "epoch_timestamp", "value"]
    assert len(result) == 2
    assert result.loc[result["epoch_timestamp"] == 100, "value"].iloc[0] == 15.0
    assert result.loc[result["epoch_timestamp"] == 200, "value"].iloc[0] == 30.0


def test_runs_drops_zero_readings_before_collapsing():
    # A zero means the sensor reported nothing. Two of three GPUs silent must
    # leave the median of the one that reported, not a median dragged toward 0.
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "2",
         "temperature_c": 60.0},
    ])

    result = health.runs(frame, "temperature_c")

    assert len(result) == 1
    assert result["value"].iloc[0] == 60.0


def test_runs_emits_no_row_for_a_timestamp_that_read_all_zero():
    # Whole partition/benchmark combinations read 0 for a whole metric here,
    # so this is a populated case, not a defensive one.
    frame = rows([
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "0",
         "temperature_c": 0.0},
        {"node_name": "n1", "epoch_timestamp": 100, "gpu_id": "1",
         "temperature_c": 0.0},
    ])

    assert health.runs(frame, "temperature_c").empty


def test_direction_covers_every_shared_metric_and_nothing_else():
    # metrics.METRICS is the one metric list; a metric added there without a
    # direction would silently never flag.
    import metrics
    assert set(health.DIRECTION) == {
        column for _, column in metrics.METRICS
    }
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: FAIL — `ModuleNotFoundError: No module named 'health'` at collection.

- [ ] **Step 3: Write the minimal implementation**

Create `health.py`:

```python
"""Peer-relative health scoring for the Health page.

Pure functions: no Streamlit, no Plotly, no database, in the manner of
stats.py. Every judgement about what a cohort is and when it is too small to
support a statistic lives here, so those judgements can be argued with and
revised without touching query or page code.

The statistic in one line: a run is scored against where its peers sit and
against how much a peer's runs normally move. See cohort_stats for why those
two halves are drawn from different quantities.
"""
import numpy as np

import metrics

# Makes a MAD match a standard deviation for normally distributed data, so a
# threshold expressed in these units keeps its familiar meaning.
MAD_SCALE = 1.4826

# How far from its peers a run must sit to be called bad. 2.5 scaled MADs, the
# conventional robust-outlier cut.
FLAG_THRESHOLD = 2.5

# How many peer nodes a cohort needs before its center means anything. Counted
# after leave-one-out. Below this the row reads "insufficient peers" and is
# excluded from the ranking rather than ranked on noise -- the same treatment
# stats.MIN_RANK_SAMPLES gives a group too small for a spread.
#
# One consequence to expect rather than debug: the singlenode partition has
# three nodes and will always read insufficient. Peer-relative health is not
# defined for a population of two peers.
MIN_PEERS = 8

# How many of a node's most recent runs the persistence count and the
# displayed z are computed over. Run-count rather than a fixed number of days
# because cadence spreads over two orders of magnitude here -- singlenode
# nodes had 806 runs each and multinode nodes 15, over the same 350 days, on
# 2026-08-08. A 30-day window would give the dense partitions hundreds of runs
# and the sparse ones one, and a node flagged on its single run in the window
# would read 1/1, which is 100% and means nothing.
PERSISTENCE_RUNS = 10

# Bucketed cohorts start at the first of these and widen through the rest,
# then to the whole range, until MIN_PEERS peer nodes are in the window.
BUCKET_WIDTHS_DAYS = (7, 30, 90)

SECONDS_PER_DAY = 86400

POOLED = "Pooled"
BUCKETED = "Bucketed"
COHORT_MODES = (POOLED, BUCKETED)

# Which direction is bad. The metric list has no shared polarity, so this
# cannot be derived: a low benchmark_score is bad and a low temperature_c is
# not. Power is two-sided because neither direction is a fault on its own --
# a node drawing far less than its peers is as suspicious as one drawing far
# more, and which of the two it is gets decided by reading it beside the score.
WORSE_LOWER = "lower"
WORSE_HIGHER = "higher"
WORSE_EITHER = "either"

DIRECTION = {
    "benchmark_score": WORSE_LOWER,
    "avg_freq_mhz": WORSE_LOWER,
    "temperature_c": WORSE_HIGHER,
    "total_power_w": WORSE_EITHER,
    "total_power_mem_w": WORSE_EITHER,
}

# Pinned rather than trusted: a metric added to metrics.METRICS without a
# direction here would never flag, and would do so silently.
assert set(DIRECTION) == {column for _, column in metrics.METRICS}


def runs(frame, metric_column):
    """One row per (node, timestamp): the median of the real readings there.

    GPU benchmarks store one row per gpu_id, so a node emits 4 or 8 rows per
    timestamp -- real per-GPU spread, not duplicates. Collapsing them before
    any cohort statistic is what stops an 8-GPU node carrying twice the weight
    of a 4-GPU one, which is a property of the hardware inventory rather than
    of health.

    Zeros are dropped before the collapse rather than after. A zero means the
    sensor reported nothing, so a timestamp where two of eight GPUs are silent
    should be the median of the six that reported; averaging the silence in
    would drag it toward zero. A timestamp where every reading is zero yields
    no row at all, which is the honest answer and a common one -- whole
    partition/benchmark combinations read zero for a whole metric here.

    Returns a frame with exactly node_name, epoch_timestamp and value.
    """
    usable = frame.dropna(subset=[metric_column])
    usable = usable[usable[metric_column] != 0]
    collapsed = (
        usable
        .groupby(["node_name", "epoch_timestamp"], sort=True)[metric_column]
        .median()
        .reset_index()
        .rename(columns={metric_column: "value"})
    )
    return collapsed
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 4 passed.

- [ ] **Step 5: Add the module to `make check`**

In `Makefile`, change the `SOURCES` assignment so `health.py` is byte-compiled. Replace:

```make
SOURCES := app.py config.py db.py charts.py filters.py metrics.py pairs.py stats.py \
           views/histograms.py views/node.py views/correlation.py views/timeline.py \
           views/powercap.py views/interconnect.py
```

with:

```make
SOURCES := app.py config.py db.py charts.py filters.py health.py metrics.py pairs.py \
           stats.py \
           views/histograms.py views/node.py views/correlation.py views/timeline.py \
           views/powercap.py views/interconnect.py views/health.py
```

`views/health.py` is listed now, before it exists, only if you complete Task 9 in the same branch. If you are stopping between tasks, add `views/health.py` in Task 9 instead and leave it out here — `make check` fails on a missing file.

- [ ] **Step 6: Verify the whole suite still passes**

Run: `$(HOME)/.venv/bin/python -m pytest -q`

Expected: every previously passing test still passes; 4 new tests added.

- [ ] **Step 7: Commit**

```bash
git add health.py tests/test_health.py Makefile
git commit -m "feat: collapse per-GPU rows to one health observation per run

runs() is the first step of every health statistic: one value per (node,
timestamp), zeros dropped before the collapse so a timestamp where two of
eight GPUs are silent reads as the median of the six that reported.
Collapsing before any cohort statistic is what stops an 8-GPU node carrying
twice the weight of a 4-GPU one.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: `per_node_stats()` and `cohort_stats()`

The heart of the statistic: a between-node center and a within-node scale, leave-one-out, node-balanced.

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: `health.runs` output shape (`node_name`, `epoch_timestamp`, `value`); `MIN_PEERS`, `MAD_SCALE`.
- Produces:
  `per_node_stats(run_frame) -> list[dict]`, one dict per node with keys `node_name` (str), `median` (float), `mad` (float or None), `count` (int), sorted by `node_name`.
  `cohort_stats(per_node, exclude_node) -> dict` with keys `center` (float or None), `scale` (float or None), `peers` (int), `scale_peers` (int).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def run_rows(records):
    """A frame in the shape health.runs returns."""
    return pd.DataFrame.from_records(
        records, columns=["node_name", "epoch_timestamp", "value"]
    )


def evenly_spread_nodes(count, value, spread, start=1000):
    """`count` nodes, each with two runs `spread` apart, centred on `value`.

    Two runs per node is the minimum that gives every node a within-node MAD,
    which is what the scale is built from.
    """
    records = []
    for i in range(count):
        records.append((f"peer{i:02d}", start, value - spread))
        records.append((f"peer{i:02d}", start + 1, value + spread))
    return run_rows(records)


def test_per_node_stats_reports_one_entry_per_node_with_median_and_mad():
    frame = run_rows([
        ("n1", 1, 10.0), ("n1", 2, 20.0), ("n1", 3, 30.0),
        ("n2", 1, 5.0),
    ])

    table = health.per_node_stats(frame)

    assert [entry["node_name"] for entry in table] == ["n1", "n2"]
    assert table[0]["median"] == 20.0
    assert table[0]["mad"] == 10.0
    assert table[0]["count"] == 3
    # One run gives a position but not a spread.
    assert table[1]["median"] == 5.0
    assert table[1]["mad"] is None
    assert table[1]["count"] == 1


def test_cohort_stats_excludes_the_node_being_scored():
    # Nine peers at 100 and one wild node. Scored for the wild node, the
    # center must be the peers' 100 and not pulled toward the wild value.
    frame = evenly_spread_nodes(9, value=100.0, spread=1.0)
    frame = pd.concat([
        frame,
        run_rows([("wild", 1000, 1000.0), ("wild", 1001, 1000.0)]),
    ], ignore_index=True)

    result = health.cohort_stats(health.per_node_stats(frame), "wild")

    assert result["center"] == 100.0
    assert result["peers"] == 9


def test_cohort_stats_weights_every_peer_node_equally():
    # spr2tb held a node with 2,429 runs against a cohort median of 15 on
    # 2026-08-08. Pooling rows would let that one node define the center the
    # others are judged against; one contribution per node must not.
    busy = [("busy", t, 500.0) for t in range(2000, 2400)]
    quiet = []
    for i in range(8):
        quiet.append((f"peer{i}", 1000, 99.0))
        quiet.append((f"peer{i}", 1001, 101.0))
    frame = run_rows(quiet + busy)

    result = health.cohort_stats(health.per_node_stats(frame), "scored")

    # Nine peer nodes: eight at 100 and one at 500. Median of the nine is 100.
    assert result["peers"] == 9
    assert result["center"] == 100.0


def test_cohort_scale_comes_from_within_node_spread_not_between_node_spread():
    # Two cohorts with identical node medians but different run-to-run spread
    # must produce different scales. Dividing a single run by the spread of
    # peer node medians would make these identical, and inflate every z.
    tight = evenly_spread_nodes(9, value=100.0, spread=1.0)
    loose = evenly_spread_nodes(9, value=100.0, spread=10.0)

    tight_stats = health.cohort_stats(health.per_node_stats(tight), "scored")
    loose_stats = health.cohort_stats(health.per_node_stats(loose), "scored")

    assert tight_stats["center"] == loose_stats["center"] == 100.0
    assert loose_stats["scale"] == pytest.approx(10 * tight_stats["scale"])


def test_cohort_stats_reports_insufficient_peers_below_the_minimum():
    frame = evenly_spread_nodes(health.MIN_PEERS - 1, value=100.0, spread=1.0)

    result = health.cohort_stats(health.per_node_stats(frame), "scored")

    assert result["center"] is None
    assert result["scale"] is None
    assert result["peers"] == health.MIN_PEERS - 1


def test_a_one_run_peer_moves_the_center_but_not_the_scale():
    frame = evenly_spread_nodes(health.MIN_PEERS, value=100.0, spread=2.0)
    frame = pd.concat(
        [frame, run_rows([("lonely", 9999, 100.0)])], ignore_index=True
    )

    result = health.cohort_stats(health.per_node_stats(frame), "scored")

    assert result["peers"] == health.MIN_PEERS + 1
    assert result["scale_peers"] == health.MIN_PEERS


def test_cohort_scale_is_none_when_every_peer_is_identical():
    # Reachable today: temperature_c reads 0 on roughly half of baseline rows
    # and whole combinations read all-zero, so a cohort with no spread at all
    # is a populated case. It must not divide by zero or return inf.
    records = []
    for i in range(health.MIN_PEERS):
        records.append((f"peer{i}", 1000, 42.0))
        records.append((f"peer{i}", 1001, 42.0))

    result = health.cohort_stats(
        health.per_node_stats(run_rows(records)), "scored"
    )

    assert result["center"] == 42.0
    assert result["scale"] is None


def test_cohort_scale_is_none_when_no_peer_has_two_runs():
    records = [(f"peer{i}", 1000, float(i)) for i in range(health.MIN_PEERS)]

    result = health.cohort_stats(
        health.per_node_stats(run_rows(records)), "scored"
    )

    assert result["center"] is not None
    assert result["scale"] is None
    assert result["scale_peers"] == 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k "cohort or per_node or peer"`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'per_node_stats'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
def _mad(values):
    """Median absolute deviation, unscaled. None below two values.

    One value has a deviation of exactly zero from itself, which is not "this
    node is perfectly steady" but "this node was never measured twice" -- the
    same distinction stats.MIN_RANK_SAMPLES exists for. Returning None keeps
    such a node out of the scale estimate while leaving it in the center.
    """
    if values.size < 2:
        return None
    return float(np.median(np.abs(values - np.median(values))))


def per_node_stats(run_frame):
    """Each node's own median and MAD across its runs, sorted by node name.

    Computed once for the whole window and reused by every node's cohort:
    leave-one-out is then dropping one entry from this table rather than
    regrouping the frame once per node. With 993 nodes in the multinode
    partition the difference is a thousand groupbys against one.
    """
    table = []
    for name, values in run_frame.groupby("node_name", sort=True)["value"]:
        array = np.asarray(values, dtype="float64")
        table.append({
            "node_name": name,
            "median": float(np.median(array)),
            "mad": _mad(array),
            "count": int(array.size),
        })
    return table


def cohort_stats(per_node, exclude_node):
    """Where one node's peers sit, and how much a peer's runs normally move.

    The center is a BETWEEN-node quantity: the median over peer nodes of each
    peer's own median. The scale is a WITHIN-node one: MAD_SCALE times the
    median over peer nodes of each peer's own MAD across its runs. That
    asymmetry is deliberate and two properties of this data force it.

    A run must be scaled by run-level spread. The value being scored is one
    run; dividing it by the spread of peer node MEDIANS would divide run-level
    noise by a systematically smaller quantity and inflate every z on the page.

    Between-node spread also collapses on homogeneous hardware. A partition of
    identically-configured nodes has nearly identical node medians, so their
    MAD approaches zero and every trivial deviation reads as an enormous z. It
    is exactly zero whenever a metric reads all-zero, which happens here.
    Within-node run spread has neither failure mode: it is bounded below by
    real measurement noise.

    Both halves take one contribution per peer node rather than per peer row.
    On 2026-08-08 spr2tb held a node with 2,429 runs against a cohort median of
    15; pooling rows would let that one node define the center the other
    fourteen are judged against.

    Returns center, scale, and the two contributor counts. center is None below
    MIN_PEERS peers. scale is None when no peer has two runs, or when every
    peer's runs are identical -- either way there is no spread to divide by,
    and the page renders "no spread" rather than inf.
    """
    peers = [entry for entry in per_node if entry["node_name"] != exclude_node]
    medians = [entry["median"] for entry in peers]
    mads = [entry["mad"] for entry in peers if entry["mad"] is not None]

    if len(medians) < MIN_PEERS:
        return {
            "center": None, "scale": None,
            "peers": len(medians), "scale_peers": len(mads),
        }

    scale = MAD_SCALE * float(np.median(mads)) if mads else 0.0
    return {
        "center": float(np.median(medians)),
        "scale": scale if scale > 0 else None,
        "peers": len(medians),
        "scale_peers": len(mads),
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 12 passed.

- [ ] **Step 5: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: add the peer cohort center and scale

The center is between-node (median of peer node medians), the scale is
within-node (median of peer within-node MADs). Dividing a single run by the
spread of peer node medians would inflate every z, and that spread collapses
to zero on homogeneous hardware and on the all-zero metric columns this data
already has.

Both halves take one contribution per peer node: spr2tb holds a node with
2,429 runs against a cohort median of 15, which pooling rows would let define
the center for the other fourteen.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: Bucketing and adaptive widening

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: `per_node_stats`, `cohort_stats`, `BUCKET_WIDTHS_DAYS`, `SECONDS_PER_DAY`, `MIN_PEERS`.
- Produces:
  `bucket_index(timestamps, width_days, origin) -> numpy.ndarray[int64]`.
  `WHOLE_RANGE = None` — the sentinel `width_days` value meaning "the window was the whole frame".

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def test_bucket_index_counts_fixed_windows_from_the_origin():
    origin = 1_000_000
    day = health.SECONDS_PER_DAY
    timestamps = [origin, origin + day, origin + 7 * day, origin + 20 * day]

    result = health.bucket_index(timestamps, 7, origin)

    assert list(result) == [0, 0, 1, 2]


def test_bucket_index_is_independent_of_the_frame_order():
    origin = 500
    day = health.SECONDS_PER_DAY
    forward = health.bucket_index([origin, origin + 8 * day], 7, origin)
    backward = health.bucket_index([origin + 8 * day, origin], 7, origin)

    assert list(forward) == list(reversed(list(backward)))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k bucket`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'bucket_index'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
# The width reported for a run scored against the whole frame: pooled mode
# always, and bucketed mode once every width has been tried and none reached
# MIN_PEERS.
WHOLE_RANGE = None


def bucket_index(timestamps, width_days, origin):
    """Which fixed-width window each timestamp falls in, counted from origin.

    The origin is passed in rather than taken from the timestamps so that the
    same run lands in the same bucket regardless of which subset of the frame
    is being processed -- a bucket boundary that moved as rows were filtered
    out would make the widening loop below non-deterministic.
    """
    width = width_days * SECONDS_PER_DAY
    return (
        (np.asarray(timestamps, dtype="int64") - origin) // width
    ).astype("int64")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k bucket`

Expected: PASS, 2 passed.

- [ ] **Step 5: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: add fixed-width time bucketing for cohort windows

The origin is a parameter rather than the minimum of the timestamps handed in,
so a bucket boundary does not move as rows are filtered out -- which is what
keeps the widening loop deterministic.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: `score_runs()` — per-run z in both cohort modes

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: everything from Tasks 1-3.
- Produces: `score_runs(run_frame, mode) -> pandas.DataFrame` — a copy of `run_frame` with four added columns: `z` (float64, NaN where undefined), `width_days` (object: int or `WHOLE_RANGE`), `peers` (int64), `scale_peers` (int64). `mode` is `POOLED` or `BUCKETED`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def test_score_runs_gives_zero_to_a_run_sitting_on_the_cohort_center():
    frame = evenly_spread_nodes(health.MIN_PEERS, value=100.0, spread=2.0)
    frame = pd.concat(
        [frame, run_rows([("scored", 1000, 100.0)])], ignore_index=True
    )

    scored = health.score_runs(frame, health.POOLED)
    row = scored[scored["node_name"] == "scored"].iloc[0]

    assert row["z"] == pytest.approx(0.0)


def test_score_runs_gives_one_to_a_run_one_scale_above_the_center():
    frame = evenly_spread_nodes(health.MIN_PEERS, value=100.0, spread=2.0)
    cohort = health.cohort_stats(health.per_node_stats(frame), "scored")
    frame = pd.concat([
        frame,
        run_rows([("scored", 1000, 100.0 + cohort["scale"])]),
    ], ignore_index=True)

    scored = health.score_runs(frame, health.POOLED)
    row = scored[scored["node_name"] == "scored"].iloc[0]

    assert row["z"] == pytest.approx(1.0)


def test_score_runs_leaves_z_nan_when_the_cohort_has_no_spread():
    records = []
    for i in range(health.MIN_PEERS):
        records.append((f"peer{i}", 1000, 42.0))
        records.append((f"peer{i}", 1001, 42.0))
    records.append(("scored", 1000, 99.0))

    scored = health.score_runs(run_rows(records), health.POOLED)
    row = scored[scored["node_name"] == "scored"].iloc[0]

    assert np.isnan(row["z"])
    assert row["peers"] == health.MIN_PEERS


def test_score_runs_reports_peers_below_the_minimum_without_raising():
    frame = evenly_spread_nodes(3, value=100.0, spread=1.0)

    scored = health.score_runs(frame, health.POOLED)

    assert scored["z"].isna().all()
    assert (scored["peers"] < health.MIN_PEERS).all()


def test_pooled_mode_reports_the_whole_range_as_the_width():
    frame = evenly_spread_nodes(health.MIN_PEERS, value=100.0, spread=2.0)

    scored = health.score_runs(frame, health.POOLED)

    assert set(scored["width_days"]) == {health.WHOLE_RANGE}


def test_bucketed_mode_scores_within_the_narrowest_window_that_has_peers():
    # Every node runs twice inside one day, so the 7-day bucket already holds
    # MIN_PEERS peers and no widening is needed.
    day = health.SECONDS_PER_DAY
    records = []
    for i in range(health.MIN_PEERS + 1):
        records.append((f"peer{i}", day, 100.0 - 2.0))
        records.append((f"peer{i}", day + 1, 100.0 + 2.0))

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert set(scored["width_days"]) == {health.BUCKET_WIDTHS_DAYS[0]}
    assert scored["z"].notna().all()


def test_bucketed_mode_widens_when_a_bucket_is_too_thin():
    # One node per week: no 7-day bucket ever holds more than one node, so
    # every run must fall through to a wider window. spr1tb's 46 nodes at ~14
    # runs each over 350 days is this shape.
    day = health.SECONDS_PER_DAY
    records = []
    for i in range(health.MIN_PEERS + 1):
        base = i * 7 * day
        records.append((f"peer{i}", base, 100.0 - 2.0))
        records.append((f"peer{i}", base + 1, 100.0 + 2.0))

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert health.BUCKET_WIDTHS_DAYS[0] not in set(scored["width_days"])
    assert scored["z"].notna().all()


def test_bucketed_mode_falls_back_to_the_whole_range_when_no_width_works():
    # Nodes spread far enough apart that even the widest bucket is one node.
    day = health.SECONDS_PER_DAY
    widest = health.BUCKET_WIDTHS_DAYS[-1]
    records = []
    for i in range(health.MIN_PEERS + 1):
        base = i * (widest + 1) * day
        records.append((f"peer{i}", base, 100.0 - 2.0))
        records.append((f"peer{i}", base + 1, 100.0 + 2.0))

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert set(scored["width_days"]) == {health.WHOLE_RANGE}
    assert scored["z"].notna().all()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k score`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'score_runs'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
def _apply_cohort(scored, members, per_node, width_days):
    """Writes z and its provenance for one window's rows.

    Returns the row labels whose cohort was too thin, so the caller can try a
    wider window for exactly those and leave the rest alone.
    """
    thin = []
    for node, rows in scored.loc[members].groupby("node_name", sort=True):
        cohort = cohort_stats(per_node, node)
        scored.loc[rows.index, "peers"] = cohort["peers"]
        scored.loc[rows.index, "scale_peers"] = cohort["scale_peers"]
        if cohort["center"] is None:
            thin.extend(rows.index)
            continue
        scored.loc[rows.index, "width_days"] = width_days
        if cohort["scale"] is not None:
            scored.loc[rows.index, "z"] = (
                (rows["value"] - cohort["center"]) / cohort["scale"]
            )
    return thin


def score_runs(run_frame, mode):
    """Every run's z, with the window width it was scored in.

    Adds four columns and changes none: z (NaN wherever the cohort could not
    support the statistic), width_days, peers and scale_peers. The two counts
    are what let the page say WHY a cell is empty -- too few peers is a
    different sentence from a cohort with no spread.

    Widening is driven by peer count alone. A window that reached MIN_PEERS but
    whose peers happen to have no spread is not widened further: "no spread" is
    a real finding about that neighbourhood, and widening until some spread
    appears would report a scale borrowed from a period the run is not in.
    """
    scored = run_frame.copy()
    scored["z"] = np.nan
    scored["width_days"] = WHOLE_RANGE
    scored["peers"] = 0
    scored["scale_peers"] = 0
    if scored.empty:
        return scored

    if mode == POOLED:
        _apply_cohort(scored, scored.index, per_node_stats(scored), WHOLE_RANGE)
        return scored

    origin = int(scored["epoch_timestamp"].min())
    pending = list(scored.index)
    for width in BUCKET_WIDTHS_DAYS:
        if not pending:
            break
        buckets = bucket_index(
            scored.loc[pending, "epoch_timestamp"], width, origin
        )
        still_thin = []
        for bucket in np.unique(buckets):
            members = [
                label for label, b in zip(pending, buckets) if b == bucket
            ]
            window = scored.loc[members]
            still_thin.extend(
                _apply_cohort(scored, members, per_node_stats(window), width)
            )
        pending = still_thin

    if pending:
        # Every width was too thin for these. The whole frame is the last
        # window there is; if it is still short of MIN_PEERS the rows keep
        # their NaN z and the page reports insufficient peers.
        _apply_cohort(scored, pending, per_node_stats(scored), WHOLE_RANGE)
    return scored
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 22 passed.

- [ ] **Step 5: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: score every run against its cohort, widening thin buckets

Widening is driven by peer count alone. A window that reached MIN_PEERS but
whose peers have no spread is not widened further: no spread is a real finding
about that neighbourhood, and widening until some appears would report a scale
borrowed from a period the run is not in.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 5: The direction rule and `persistence()`

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: `DIRECTION`, `FLAG_THRESHOLD`, `PERSISTENCE_RUNS`, `score_runs` output.
- Produces:
  `is_flagged(z, metric_column) -> bool` — False for NaN.
  `recent(scored, node) -> pandas.DataFrame` — that node's last `PERSISTENCE_RUNS` runs, most recent last, sorted by `epoch_timestamp`.
  `persistence(scored, node, metric_column) -> dict` with keys `bad` (int), `total` (int), `first` (int epoch or None), `last` (int epoch or None), `z` (float or None — the median of those runs' z, None when all NaN).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def test_a_low_score_flags_and_a_low_temperature_does_not():
    below = -(health.FLAG_THRESHOLD + 1)

    assert health.is_flagged(below, "benchmark_score")
    assert health.is_flagged(below, "avg_freq_mhz")
    assert not health.is_flagged(below, "temperature_c")


def test_a_high_temperature_flags_and_a_high_score_does_not():
    above = health.FLAG_THRESHOLD + 1

    assert health.is_flagged(above, "temperature_c")
    assert not health.is_flagged(above, "benchmark_score")


def test_power_flags_in_either_direction():
    assert health.is_flagged(health.FLAG_THRESHOLD + 1, "total_power_w")
    assert health.is_flagged(-(health.FLAG_THRESHOLD + 1), "total_power_w")
    assert health.is_flagged(health.FLAG_THRESHOLD + 1, "total_power_mem_w")
    assert health.is_flagged(-(health.FLAG_THRESHOLD + 1), "total_power_mem_w")


def test_a_z_inside_the_threshold_never_flags():
    inside = health.FLAG_THRESHOLD - 0.01
    for column in health.DIRECTION:
        assert not health.is_flagged(inside, column)
        assert not health.is_flagged(-inside, column)


def test_an_undefined_z_never_flags():
    for column in health.DIRECTION:
        assert not health.is_flagged(float("nan"), column)


def scored_rows(records):
    """A frame in the shape score_runs returns."""
    frame = pd.DataFrame.from_records(
        records, columns=["node_name", "epoch_timestamp", "value", "z"]
    )
    frame["width_days"] = health.WHOLE_RANGE
    frame["peers"] = health.MIN_PEERS
    frame["scale_peers"] = health.MIN_PEERS
    return frame


def test_recent_takes_the_last_runs_in_timestamp_order():
    count = health.PERSISTENCE_RUNS + 5
    frame = scored_rows([("n1", t, 1.0, 0.0) for t in range(count)])

    result = health.recent(frame, "n1")

    assert len(result) == health.PERSISTENCE_RUNS
    assert result["epoch_timestamp"].iloc[0] == count - health.PERSISTENCE_RUNS
    assert result["epoch_timestamp"].iloc[-1] == count - 1


def test_persistence_counts_only_the_flagged_runs_among_the_recent_ones():
    bad = -(health.FLAG_THRESHOLD + 1)
    records = [("n1", t, 1.0, bad) for t in range(9)]
    records.append(("n1", 9, 1.0, 0.0))
    records.append(("n1", 10, 1.0, 0.0))

    result = health.persistence(scored_rows(records), "n1", "benchmark_score")

    # Runs 1..10 are the last ten; eight of them are flagged.
    assert result["total"] == health.PERSISTENCE_RUNS
    assert result["bad"] == 8
    assert result["first"] == 1
    assert result["last"] == 10


def test_persistence_reports_the_real_denominator_below_the_window():
    bad = -(health.FLAG_THRESHOLD + 1)
    frame = scored_rows([("n1", 1, 1.0, bad), ("n1", 2, 1.0, 0.0)])

    result = health.persistence(frame, "n1", "benchmark_score")

    assert result["total"] == 2
    assert result["bad"] == 1


def test_persistence_reports_the_median_z_of_the_recent_runs():
    frame = scored_rows([
        ("n1", 1, 1.0, -1.0), ("n1", 2, 1.0, -3.0), ("n1", 3, 1.0, -2.0),
    ])

    result = health.persistence(frame, "n1", "benchmark_score")

    assert result["z"] == pytest.approx(-2.0)


def test_persistence_reports_no_z_when_every_recent_run_is_undefined():
    nan = float("nan")
    frame = scored_rows([("n1", 1, 1.0, nan), ("n1", 2, 1.0, nan)])

    result = health.persistence(frame, "n1", "benchmark_score")

    assert result["z"] is None
    assert result["bad"] == 0
    assert result["total"] == 2
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k "flag or recent or persistence"`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'is_flagged'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
def is_flagged(z, metric_column):
    """Whether one run's z counts as bad for that metric.

    NaN never flags. An undefined z is "we could not tell", and counting it as
    bad would make a cohort too thin to score look like a fleet of stragglers.
    """
    if z is None or np.isnan(z):
        return False
    worse = DIRECTION[metric_column]
    if worse == WORSE_LOWER:
        return z <= -FLAG_THRESHOLD
    if worse == WORSE_HIGHER:
        return z >= FLAG_THRESHOLD
    return abs(z) >= FLAG_THRESHOLD


def recent(scored, node):
    """One node's last PERSISTENCE_RUNS runs, oldest first.

    Rows with epoch_timestamp = 0 sort to the front and so are the first to
    fall out of the window. That is the right way round: those 2,208 rows are
    real data with a broken timestamp, and a window meant to describe "lately"
    should prefer runs whose date is known.
    """
    mine = scored[scored["node_name"] == node].sort_values("epoch_timestamp")
    return mine.tail(PERSISTENCE_RUNS)


def persistence(scored, node, metric_column):
    """How many of a node's recent runs were bad, over what span, and its z.

    One window drives all three numbers, so the z, the count and the span on a
    row always describe the same set of runs. bad counts flags on this metric
    only: five persistence counts per row would be noise, and the reader is
    sorting by one metric, which is the one the count belongs to.

    total is the real number of runs found, never padded to PERSISTENCE_RUNS.
    A node with three runs reads 1/3, not 1/10.
    """
    window = recent(scored, node)
    if window.empty:
        return {"bad": 0, "total": 0, "first": None, "last": None, "z": None}

    values = np.asarray(window["z"], dtype="float64")
    defined = values[~np.isnan(values)]
    return {
        "bad": int(sum(is_flagged(z, metric_column) for z in values)),
        "total": int(len(window)),
        "first": int(window["epoch_timestamp"].iloc[0]),
        "last": int(window["epoch_timestamp"].iloc[-1]),
        "z": float(np.median(defined)) if defined.size else None,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 33 passed.

- [ ] **Step 5: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: add the per-metric direction rule and persistence window

Direction cannot be derived from the metric list: a low benchmark_score is bad
and a low temperature_c is not, and power is two-sided because neither
direction is a fault on its own. An undefined z never flags -- counting it as
bad would make a cohort too thin to score look like a fleet of stragglers.

One window drives the displayed z, the flag count and the span, so the three
numbers on a row always describe the same runs.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 6: `worst_gpu()`

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: raw `db.get_rows`-shaped frame.
- Produces: `worst_gpu(frame, node, metric_column) -> dict | None` with keys `gpu_id` (str) and `deviation` (float, signed, relative to that node's own median). `None` when the benchmark reports no GPU ids, or when the node has fewer than two GPUs with real readings.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def gpu_rows(records):
    return pd.DataFrame.from_records(
        records,
        columns=["node_name", "epoch_timestamp", "gpu_id", "benchmark_score"],
    )


def test_worst_gpu_names_the_gpu_furthest_from_its_own_node():
    frame = gpu_rows([
        ("n1", 100, "0", 100.0),
        ("n1", 100, "1", 100.0),
        ("n1", 100, "2", 100.0),
        ("n1", 100, "3", 60.0),
    ])

    result = health.worst_gpu(frame, "n1", "benchmark_score")

    assert result["gpu_id"] == "3"
    assert result["deviation"] == pytest.approx(-40.0)


def test_worst_gpu_ignores_other_nodes():
    frame = gpu_rows([
        ("n1", 100, "0", 100.0),
        ("n1", 100, "1", 100.0),
        ("n2", 100, "0", 1.0),
        ("n2", 100, "1", 500.0),
    ])

    result = health.worst_gpu(frame, "n1", "benchmark_score")

    assert result["deviation"] == pytest.approx(0.0)


def test_worst_gpu_is_none_for_a_benchmark_with_no_gpu_ids():
    # CPU benchmarks store an empty string, not NULL. That emptiness is how
    # the page knows there are no per-GPU rows to compare.
    frame = gpu_rows([
        ("n1", 100, "", 100.0),
        ("n1", 200, "", 110.0),
    ])

    assert health.worst_gpu(frame, "n1", "benchmark_score") is None


def test_worst_gpu_is_none_when_only_one_gpu_reported():
    frame = gpu_rows([
        ("n1", 100, "0", 100.0),
        ("n1", 100, "1", 0.0),
    ])

    assert health.worst_gpu(frame, "n1", "benchmark_score") is None
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k worst_gpu`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'worst_gpu'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
def worst_gpu(frame, node, metric_column):
    """The GPU furthest from its own node's median, and by how much.

    Deviation is WITHIN the node, not against the cohort: the question this
    answers is "is one of this node's GPUs dragging the rest", which is a
    comparison against its siblings. A node's cohort z already says how the
    node compares to its peers.

    None when the benchmark reports no GPU ids at all -- CPU benchmarks store
    an empty string rather than NULL, and that emptiness is the signal, not a
    naming convention like "GPU_*" that would be one more thing to keep in
    step as benchmarks are added. Also None with fewer than two reporting
    GPUs, where "furthest from the median" is either undefined or trivially
    zero.
    """
    mine = frame[frame["node_name"] == node].dropna(subset=[metric_column])
    mine = mine[(mine["gpu_id"].notna()) & (mine["gpu_id"] != "")]
    mine = mine[mine[metric_column] != 0]
    if mine.empty:
        return None

    per_gpu = mine.groupby("gpu_id", sort=True)[metric_column].median()
    if per_gpu.size < 2:
        return None

    node_median = float(per_gpu.median())
    deviations = per_gpu - node_median
    gpu_id = deviations.abs().idxmax()
    return {"gpu_id": str(gpu_id), "deviation": float(deviations.loc[gpu_id])}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 37 passed.

- [ ] **Step 5: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: name the GPU dragging its own node

Deviation is within the node, not against the cohort: the question is whether
one of this node's GPUs is dragging the rest, which is a comparison against
its siblings. Absence is detected from the empty gpu_id a CPU benchmark
stores, not from a GPU_* naming convention.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 7: `node_table()` — assemble the rows

**Files:**
- Modify: `health.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: everything from Tasks 1-6, plus `metrics.METRICS`.
- Produces: `node_table(frame, mode, sort_column) -> tuple[pandas.DataFrame, dict]`.
  The frame has one row per node with columns `node_name`, one `z_<column>` per entry in `metrics.METRICS`, `bad`, `total`, `first`, `last`, `width_days`, `peers`, `worst_gpu_id`, `worst_gpu_deviation`. Sorted worst-first on `sort_column` under the direction rule; rows whose sort-metric cohort was too thin sort last.
  The dict is `{"insufficient": int, "no_spread": int, "nodes": int}` — the disclosure counts the page captions.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health.py`:

```python
def full_rows(node_values, timestamps=(1000, 1001, 1002)):
    """A raw frame carrying every metric in metrics.METRICS.

    Each node gets the same value on every metric, which is enough for the
    assembly tests: the per-metric statistic is already pinned above.
    """
    import metrics
    records = []
    for node, value in node_values.items():
        for t in timestamps:
            record = {
                "node_name": node, "epoch_timestamp": t, "gpu_id": "",
            }
            for _, column in metrics.METRICS:
                record[column] = value
            records.append(record)
    return pd.DataFrame.from_records(records)


def test_node_table_has_one_row_per_node_and_a_z_column_per_metric():
    import metrics
    values = {f"peer{i:02d}": 100.0 + i for i in range(health.MIN_PEERS + 2)}

    table, counts = health.node_table(
        full_rows(values), health.POOLED, "benchmark_score"
    )

    assert len(table) == len(values)
    assert counts["nodes"] == len(values)
    for _, column in metrics.METRICS:
        assert f"z_{column}" in table.columns


def test_node_table_sorts_the_worst_node_first_for_a_lower_is_worse_metric():
    values = {f"peer{i:02d}": 100.0 for i in range(health.MIN_PEERS + 1)}
    # Give the peers some within-node spread so the scale is defined.
    frame = full_rows(values)
    frame.loc[frame["epoch_timestamp"] == 1000, "benchmark_score"] = 98.0
    frame.loc[frame["epoch_timestamp"] == 1002, "benchmark_score"] = 102.0
    slow = full_rows({"slow": 10.0})
    frame = pd.concat([frame, slow], ignore_index=True)

    table, _ = health.node_table(frame, health.POOLED, "benchmark_score")

    assert table["node_name"].iloc[0] == "slow"


def test_node_table_sorts_the_hottest_node_first_for_a_higher_is_worse_metric():
    values = {f"peer{i:02d}": 50.0 for i in range(health.MIN_PEERS + 1)}
    frame = full_rows(values)
    frame.loc[frame["epoch_timestamp"] == 1000, "temperature_c"] = 49.0
    frame.loc[frame["epoch_timestamp"] == 1002, "temperature_c"] = 51.0
    hot = full_rows({"hot": 90.0})
    frame = pd.concat([frame, hot], ignore_index=True)

    table, _ = health.node_table(frame, health.POOLED, "temperature_c")

    assert table["node_name"].iloc[0] == "hot"


def test_node_table_counts_the_nodes_it_could_not_score():
    values = {f"peer{i:02d}": 100.0 for i in range(3)}

    table, counts = health.node_table(
        full_rows(values), health.POOLED, "benchmark_score"
    )

    assert counts["insufficient"] == 3
    assert table["z_benchmark_score"].isna().all()


def test_node_table_counts_a_cohort_with_no_spread_separately():
    # Every node identical: peers are plentiful, spread is nil. That is a
    # different sentence from "too few peers" and the page says so.
    values = {f"peer{i:02d}": 100.0 for i in range(health.MIN_PEERS + 2)}

    _, counts = health.node_table(
        full_rows(values), health.POOLED, "benchmark_score"
    )

    assert counts["insufficient"] == 0
    assert counts["no_spread"] == counts["nodes"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v -k node_table`

Expected: FAIL — `AttributeError: module 'health' has no attribute 'node_table'`.

- [ ] **Step 3: Write the minimal implementation**

Append to `health.py`:

```python
import pandas as pd  # noqa: E402  -- placed here for the reason below


# pandas is imported beside the one function that needs it rather than at the
# top: every statistic above works on numpy arrays and the frames handed to it,
# and keeping the import local is a standing reminder that this module builds
# exactly one frame and is otherwise pure array work.


def _severity(z, metric_column):
    """How bad a z is, as a number that always sorts worst-first descending.

    The table displays the signed z, because the sign is what tells the reader
    which way a node is unusual. Sorting needs a single magnitude, and it has
    to respect direction: sorting signed values would answer "which is
    lowest", which is only the same question for the metrics where lower is
    worse.
    """
    if z is None or np.isnan(z):
        # Sorts last under a descending sort, so a node that could not be
        # scored never occupies the top of a worklist.
        return -np.inf
    worse = DIRECTION[metric_column]
    if worse == WORSE_LOWER:
        return -z
    if worse == WORSE_HIGHER:
        return z
    return abs(z)


def node_table(frame, mode, sort_column):
    """One row per node: a z per metric, a persistence count and a span.

    Returns (table, counts). counts carries the disclosures the page captions:
    how many nodes had too few peers to score, how many sat in a cohort with no
    spread, and how many nodes there were in total. Those two states are
    counted separately because they are different sentences -- "not enough
    neighbours" and "every neighbour identical" -- and collapsing them would
    leave the reader unable to tell a thin partition from a uniform one.

    The persistence count, the span and width_days all come from the SORT
    metric's scoring, because that is the metric the reader is ranking by.
    Changing the sort changes those columns, which the page states in its
    caption rather than leaving as a surprise.
    """
    scored = {
        column: score_runs(runs(frame, column), mode)
        for _, column in metrics.METRICS
    }
    nodes = sorted(frame["node_name"].unique())

    insufficient = 0
    no_spread = 0
    records = []
    for node in nodes:
        record = {"node_name": node}
        for _, column in metrics.METRICS:
            record[f"z_{column}"] = persistence(scored[column], node, column)["z"]

        sort_window = recent(scored[sort_column], node)
        counts = persistence(scored[sort_column], node, sort_column)
        record.update({
            "bad": counts["bad"],
            "total": counts["total"],
            "first": counts["first"],
            "last": counts["last"],
        })

        if sort_window.empty:
            record["width_days"] = WHOLE_RANGE
            record["peers"] = 0
        else:
            record["width_days"] = sort_window["width_days"].iloc[-1]
            record["peers"] = int(sort_window["peers"].iloc[-1])
            if record["peers"] < MIN_PEERS:
                insufficient += 1
            elif counts["z"] is None:
                no_spread += 1

        gpu = worst_gpu(frame, node, sort_column)
        record["worst_gpu_id"] = gpu["gpu_id"] if gpu else None
        record["worst_gpu_deviation"] = gpu["deviation"] if gpu else None

        records.append(record)

    table = pd.DataFrame.from_records(records)
    table["_severity"] = [
        _severity(z, sort_column) for z in table[f"z_{sort_column}"]
    ]
    table = (
        table.sort_values("_severity", ascending=False)
        .drop(columns="_severity")
        .reset_index(drop=True)
    )
    return table, {
        "insufficient": insufficient,
        "no_spread": no_spread,
        "nodes": len(nodes),
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health.py -v`

Expected: PASS, 42 passed.

- [ ] **Step 5: Verify it runs against the real database**

Run:

```bash
$(HOME)/.venv/bin/python -c "
import db, health, metrics
partition = db.get_partitions('no_cap')[0]
benchmark = db.get_benchmarks('no_cap', (partition,))[0]
frame = db.get_rows('no_cap', (partition,), (benchmark,))
for mode in health.COHORT_MODES:
    table, counts = health.node_table(frame, mode, 'benchmark_score')
    print(mode, partition, benchmark, len(frame), 'rows ->', len(table), 'nodes', counts)
    print(table.head(3).to_string())
"
```

Expected: two blocks print without raising, each showing a node count matching the partition and a `counts` dict. No `inf` and no `-inf` in any printed z.

- [ ] **Step 6: Commit**

```bash
git add health.py tests/test_health.py
git commit -m "feat: assemble the per-node health table

Sorting uses a direction-aware severity rather than the signed z: sorting
signed values answers 'which is lowest', which is only the same question for
the metrics where lower is worse. Nodes that could not be scored sort last so
an unscoreable node never tops a worklist.

Too-few-peers and no-spread are counted separately because they are different
sentences, and collapsing them would leave the reader unable to tell a thin
partition from a uniform one.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 8: The `Cohort` filter widget

**Files:**
- Modify: `filters.py` (add constant near line 17, `Spec` field near line 77, `get_selection` entry near line 252, `_slots` near line 374, `_render_slot` near line 435)
- Modify: `tests/test_config.py` — **read it first**; it pins `Spec` fields and widget wiring. If it enumerates `Spec` fields or slot names, add `cohort_toggle` / `cohort` there.

**Interfaces:**
- Consumes: `health.COHORT_MODES`, `health.POOLED`.
- Produces: `filters.COHORT_KEY = "filter_cohort"`; `Spec.cohort_toggle: bool = False`; `get_selection(spec)["cohort"]` returning a mode string, or `None` when the spec omits the widget.

- [ ] **Step 1: Read the existing filter tests**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_config.py -v` and read `tests/test_config.py`.

You are looking for any test that enumerates `Spec`'s fields, the slot list, or the `get_selection` keys. Those tests are the contract this task extends; a new field that is not in them is untested, and a new field that contradicts them will fail the suite.

- [ ] **Step 2: Write the failing test**

Create `tests/test_health_app.py`:

```python
"""AppTest coverage for the Health page and its Cohort filter.

Uses tests/dbshapes.py to find a live (partition, benchmark) rather than
naming one: which combinations exist changes as the cluster is re-benchmarked.

Every selection is pinned before anything downstream is asserted. AppTest's
.select() and .set_value() silently do nothing when the value is absent from
the widget's options -- they do not raise -- so a widget test can pass or fail
for a reason that never surfaces. This repo has been bitten by that twice.
"""
import pytest
from streamlit.testing.v1 import AppTest

import dbshapes
import health


def test_the_cohort_radio_offers_exactly_the_two_modes():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert len(at.radio) == 1
    assert list(at.radio[0].options) == list(health.COHORT_MODES)


def test_the_cohort_radio_defaults_to_pooled():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert at.radio[0].value == health.POOLED
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health_app.py -v`

Expected: FAIL — `views/health.py` does not exist yet, so `AppTest.from_file` raises. That is the correct failure for this step; the page arrives in Task 9 and these two tests pass then.

- [ ] **Step 4: Implement the widget**

In `filters.py`, add the key beside the others (after `SHOW_ZEROS_KEY`):

```python
COHORT_KEY = "filter_cohort"
```

Add the import at the top, beside `import db`:

```python
import health
```

Add the field to `Spec`, after `zero_toggle`:

```python
    cohort_toggle: bool = False
```

Extend the `Spec` docstring's paragraph about `top_x` and `zero_toggle` to name the third value widget:

```
    top_x adds the "Top X" count the ranking pages need, zero_toggle the
    "Show zeros" switch, and cohort_toggle the Health page's choice of which
    window a node's peers are drawn from. All three are plain values with
    defaults, so unlike the other widgets none is ever absent from a selection
    and none belongs in `required`.
```

Add to `get_selection`, after the `show_zeros` entry:

```python
        # None for a page that never declared the radio, so the key's value
        # cannot leak into a page that has no cohort to choose. Falls back to
        # health.POOLED rather than None for a page that did declare it,
        # matching how top_x falls back to its own widget default on the very
        # first run.
        "cohort": (
            st.session_state.get(COHORT_KEY, health.POOLED)
            if spec.cohort_toggle else None
        ),
```

Add to `_slots`, after the `zero_toggle` branch:

```python
    if spec.cohort_toggle:
        slots.append("cohort")
```

Add to `_render_slot`, before the `refresh` branch:

```python
    elif name == "cohort":
        # Horizontal so it occupies one filter-bar slot like every other
        # widget rather than stacking two rows and making the bar ragged.
        st.radio(
            "Cohort", health.COHORT_MODES, horizontal=True, key=COHORT_KEY,
            help=(
                "Which peers a node is compared against. Pooled uses every "
                "run in the date range; Bucketed compares a run only with "
                "runs from around the same time, which cancels fleet-wide "
                "drift and daily temperature swings."
            ),
        )
```

- [ ] **Step 5: Verify nothing existing broke**

Run: `$(HOME)/.venv/bin/python -m pytest -q --ignore=tests/test_health_app.py`

Expected: every previously passing test still passes. If a test in `tests/test_config.py` enumerates `Spec` fields or slot names, extend it to include `cohort_toggle` / `cohort` and re-run.

- [ ] **Step 6: Commit**

```bash
git add filters.py tests/
git commit -m "feat: add the Cohort filter widget

One radio, two modes, in the shared filter bar so the Health page's window
choice sits beside its other filters rather than in the page body. get_selection
returns None for a page that never declared it, so the shared session-state key
cannot leak into a page with no cohort to choose.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 9: The page body

**Files:**
- Create: `views/health.py`
- Modify: `app.py` (add the `st.Page` entry)
- Modify: `Makefile` (add `views/health.py` to `SOURCES` if Task 1 Step 5 left it out)
- Modify: `tests/test_health_app.py`

**Interfaces:**
- Consumes: `health.node_table`, `health.COHORT_MODES`, `health.MIN_PEERS`, `health.PERSISTENCE_RUNS`, `health.FLAG_THRESHOLD`, `health.WHOLE_RANGE`, `filters.Spec(cohort_toggle=True)`, `filters.seed`, `db.get_rows`, `metrics.METRICS`, `metrics.UNITS`.
- Produces: a page titled `Health` registered in `app.py`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_health_app.py`:

```python
def test_the_page_asks_for_a_selection_before_querying():
    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)

    assert at.title[0].value == "Health"
    assert any("Select" in info.value for info in at.info)
    assert not at.dataframe


def test_the_table_renders_for_a_live_selection():
    partition, benchmark = dbshapes.combination(min_nodes=health.MIN_PEERS + 1)

    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)
    at.selectbox(key="filter_partitions").select(partition)
    at.run(timeout=60)
    # Pinned before anything downstream: a .select() of an absent option is a
    # silent no-op, so without this the assertions below could pass or fail
    # for a reason that never appears in the output.
    assert at.selectbox(key="filter_partitions").value == partition

    at.selectbox(key="filter_benchmarks").select(benchmark)
    at.run(timeout=60)
    assert at.selectbox(key="filter_benchmarks").value == benchmark

    assert len(at.dataframe) == 1
    table = at.dataframe[0].value
    assert "Node" in table.columns
    assert len(table) > 0


def test_switching_to_bucketed_keeps_the_table_rendering():
    partition, benchmark = dbshapes.combination(min_nodes=health.MIN_PEERS + 1)

    at = AppTest.from_file("../views/health.py")
    at.run(timeout=60)
    at.selectbox(key="filter_partitions").select(partition)
    at.run(timeout=60)
    assert at.selectbox(key="filter_partitions").value == partition
    at.selectbox(key="filter_benchmarks").select(benchmark)
    at.run(timeout=60)
    assert at.selectbox(key="filter_benchmarks").value == benchmark

    at.radio(key="filter_cohort").set_value(health.BUCKETED)
    at.run(timeout=90)
    assert at.radio(key="filter_cohort").value == health.BUCKETED

    assert len(at.dataframe) == 1
    assert len(at.dataframe[0].value) > 0


def test_the_worst_gpu_column_appears_only_for_a_gpu_benchmark():
    import db
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if len(nodes) <= health.MIN_PEERS:
                continue
            has_gpus = bool(db.get_gpu_ids("no_cap", (partition,), (benchmark,)))

            at = AppTest.from_file("../views/health.py")
            at.run(timeout=60)
            at.selectbox(key="filter_partitions").select(partition)
            at.run(timeout=60)
            assert at.selectbox(key="filter_partitions").value == partition
            at.selectbox(key="filter_benchmarks").select(benchmark)
            at.run(timeout=60)
            assert at.selectbox(key="filter_benchmarks").value == benchmark

            columns = at.dataframe[0].value.columns
            assert ("Worst GPU" in columns) == has_gpus
            return
    pytest.skip(
        f"no (partition, benchmark) has more than {health.MIN_PEERS} nodes"
    )
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health_app.py -v`

Expected: FAIL — `views/health.py` not found.

- [ ] **Step 3: Write the page**

Create `views/health.py`:

```python
import logging
from datetime import datetime, timezone

import duckdb
import streamlit as st

import db
import filters
import health
import metrics

# Single-select on both, for the reason Timeline and Node already record:
# pooling two benchmarks or two partitions produces a figure describing which
# benchmark ran rather than how a node is behaving. That z is unitless and
# would PERMIT pooling here is true and was weighed; it was rejected because a
# node would then occupy one row per benchmark, and a triage list whose primary
# key is not the thing being triaged is harder to read, not easier.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    top_x=True,
    zero_toggle=True,
    cohort_toggle=True,
    required=("partition", "benchmark"),
)

# Which metric the table is ranked by, and therefore which one the bad/N count
# and the span describe. A selectbox rather than a sortable column header:
# st.dataframe's own sort is client-side and cannot change what bad/N counted,
# so a reader sorting by a header would see a persistence column that no longer
# matched the order in front of them.
SORT_KEY = "health_sort_metric"

st.title("Health")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition and Benchmark to see data.")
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
                sort_label = st.selectbox(
                    "Rank by",
                    [label for label, _ in metrics.METRICS],
                    key=SORT_KEY,
                )
                sort_column = dict(metrics.METRICS)[sort_label]
                mode = selection["cohort"]

                table, counts = health.node_table(df, mode, sort_column)
                shown = table.head(selection["top_x"])

                st.caption(
                    f"{len(df):,} rows · {counts['nodes']:,} nodes · "
                    f"z is {mode.lower()} against peers on the same partition "
                    f"and benchmark · bad / N and the span describe "
                    f"{sort_label}, the metric this table is ranked by"
                )

                display = shown.rename(columns={"node_name": "Node"})
                display["Recent"] = [
                    f"{row.bad:,}/{row.total:,}" if row.total else "—"
                    for row in shown.itertuples()
                ]
                display["Span"] = [
                    _span(row.first, row.last) for row in shown.itertuples()
                ]
                display["Window"] = [
                    "whole range" if width is health.WHOLE_RANGE
                    else f"{width}d"
                    for width in shown["width_days"]
                ]
                for label, column in metrics.METRICS:
                    unit = metrics.UNITS[column]
                    header = f"z {label}" + (f" ({unit})" if unit else "")
                    display[header] = [
                        _cell(z, peers)
                        for z, peers in zip(
                            shown[f"z_{column}"], shown["peers"]
                        )
                    ]

                columns = ["Node"] + [
                    f"z {label}"
                    + (f" ({metrics.UNITS[column]})"
                       if metrics.UNITS[column] else "")
                    for label, column in metrics.METRICS
                ] + ["Recent", "Span", "Window"]

                if shown["worst_gpu_id"].notna().any():
                    display["Worst GPU"] = [
                        "—" if gpu is None
                        else f"{gpu} ({deviation:+,.1f})"
                        for gpu, deviation in zip(
                            shown["worst_gpu_id"], shown["worst_gpu_deviation"]
                        )
                    ]
                    columns.append("Worst GPU")

                st.dataframe(
                    display[columns], hide_index=True, width="stretch",
                )

                if counts["insufficient"]:
                    st.caption(
                        f"{counts['insufficient']:,} of {counts['nodes']:,} "
                        f"nodes have fewer than {health.MIN_PEERS} peers to "
                        "compare against and are not scored — peer-relative "
                        "health is not defined for a handful of machines."
                    )
                if counts["no_spread"]:
                    st.caption(
                        f"{counts['no_spread']:,} of {counts['nodes']:,} "
                        "nodes sit in a cohort whose peers all read the same "
                        "value, so there is no spread to measure against."
                    )
```

Add the two helpers at the top of the file, after the `SORT_KEY` constant, because a page module cannot import a function defined in another page module:

```python
def _span(first, last):
    """The dates a persistence window covers, or an em dash.

    Printed because a node's "last N runs" may stretch back months at the
    cadence some partitions run at -- multinode nodes averaged 15 runs over
    350 days on 2026-08-08. A count of 9/10 means something different over a
    week than over nine months, and this is what lets the reader tell.

    epoch_timestamp = 0 is a timestamp-capture bug, not a run at the epoch, so
    it prints as "unknown" rather than as 1970.
    """
    if first is None or last is None:
        return "—"
    return f"{_day(first)} .. {_day(last)}"


def _day(epoch):
    if not epoch:
        return "unknown"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")


def _cell(z, peers):
    """One z cell: the number, or why there is not one.

    Two different absences, two different words. Too few peers is a property
    of the partition; no spread is a property of the readings. A single "N/A"
    for both would leave a reader unable to tell a three-node partition from a
    metric whose sensors all report the same number.
    """
    if peers < health.MIN_PEERS:
        return "insufficient peers"
    if z is None or z != z:
        return "no spread"
    return f"{z:+,.1f}"
```

- [ ] **Step 4: Register the page**

In `app.py`, add to the `st.Page` list after the Interconnect entry:

```python
        st.Page("views/health.py", title="Health"),
```

- [ ] **Step 5: Add the page to `make check`**

If `views/health.py` is not already in `Makefile`'s `SOURCES` from Task 1 Step 5, add it now.

Run: `make check`

Expected: no output and exit 0. A missing file here fails loudly.

- [ ] **Step 6: Run the new tests**

Run: `$(HOME)/.venv/bin/python -m pytest tests/test_health_app.py -v`

Expected: PASS, 6 passed (the two Cohort tests from Task 8 plus the four here).

- [ ] **Step 7: Run the whole suite and the smoke test**

Run: `make check test smoke`

Expected: `check` silent, every test passing, `smoke OK: HTTP 200 for a gzip-accepting request`.

`tests/test_app.py::test_every_registered_page_is_reachable_through_navigation` and `::test_every_page_renders_its_filter_bar_as_equal_columns` both enumerate the registered pages, so they now cover Health without being edited. If either fails, the failure is real — read it rather than adjusting the test.

- [ ] **Step 8: Look at the page**

Run: `make serve` and open the Health tab. Check by eye:

- Picking a partition and benchmark fills the table; before that, the info message shows and no table does.
- Switching `Cohort` to Bucketed changes the `Window` column away from "whole range" for at least one partition.
- Switching `Rank by` reorders the table and the caption names the new metric.
- The `singlenode` partition (or whichever has fewest nodes) shows the insufficient-peers caption rather than a table of numbers.
- No cell reads `inf`, `-inf`, `nan` or `None`.

- [ ] **Step 9: Commit**

```bash
git add views/health.py app.py Makefile tests/test_health_app.py
git commit -m "feat: add the Health page

A ranked worklist rather than a chart: one row per node, one z column per
metric so the row names the cause, and a bad/N count with the span of runs it
covers so a chronic straggler reads differently from a bad afternoon.

Rank-by is a selectbox rather than a sortable column header because
st.dataframe's sort is client-side and cannot change what bad/N counted -- a
reader sorting by a header would see a persistence column that no longer
matched the order in front of them.

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

### Task 10: Documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: nothing.
- Produces: nothing.

- [ ] **Step 1: Read how the README describes the existing pages**

Run: `grep -n "Interconnect\|Powercap\|tests\b\|test count" README.md | head -30`

The README is 31.8 KB and documents each page plus a test count. Both need the new page.

- [ ] **Step 2: Get the real test count**

Run: `$(HOME)/.venv/bin/python -m pytest -q 2>&1 | tail -3`

Note the exact number of passing tests. Do not estimate it — an earlier commit in this repo exists purely to fix a README test count that had drifted.

- [ ] **Step 3: Add the Health section**

Write a section matching the shape of the existing per-page sections. It must state:

- What the page answers: which nodes sit furthest from their peers on one (partition, benchmark), and what kind of far.
- That the z is peer-relative, with a between-node center and a within-node scale, and why: a run divided by the spread of peer node medians inflates every z, and that spread collapses to zero on homogeneous hardware and on all-zero metric columns.
- That every cohort statistic takes one contribution per peer node, because spr2tb held a node with 2,429 runs against a cohort median of 15.
- The two cohort modes and what each is blind to: pooled cannot see past fleet drift; bucketed cannot see a fleet-wide regression, which is Timeline's question.
- That `bad / N` and the span describe the rank-by metric only, and that the span exists because a node's last ten runs can span nine months at some partitions' cadence.
- That partitions with fewer than `health.MIN_PEERS` peers — `singlenode` today — read "insufficient peers" by design, not by failure.

- [ ] **Step 4: Update the test count**

Replace the old number with the one from Step 2.

- [ ] **Step 5: Verify**

Run: `make check test`

Expected: unchanged from Task 9 — this task touches no code.

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: describe the Health page and sync the test count

Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>"
```

---

## Self-Review

**Spec coverage.** Every section of `2026-08-08-node-health-peer-relative-design.md` maps to a task:

| spec section | task |
|---|---|
| Unit of observation, GPU collapse | 1 |
| Robust z, center/scale asymmetry, cohort membership, leave-one-out, node balancing | 2 |
| Degenerate cases (`scale == 0`, below `MIN_PEERS`, no two-run peer), singlenode note | 2, 7, 9 |
| Cohort window, two modes, bucket widening | 3, 4 |
| Direction table | 5 |
| Persistence, run-count window, real denominator, span, displayed z | 5, 7, 9 |
| Page identity, `filters.Spec`, Cohort control | 8, 9 |
| Table columns, default sort, `worst GPU` presence | 7, 9 |
| Hand-off to the Node page | see deviation below |
| Inherited data policy (zeros, cap mode, `epoch_timestamp = 0`, UTC) | 1, 9 |
| Modules | see deviation below |
| Testing | every task |
| Rejected alternatives | recorded in comments in 2, 6, 9 |

**Two deliberate deviations from the spec, both to be reflected back into it:**

1. **No new `db.py` query.** The spec's Modules table calls for one returning per-(node, timestamp) medians. `db.get_rows` already returns every column needed, its docstring argues explicitly against per-page query shapes, and the largest single (partition, benchmark) slice is roughly 15,000 rows — small enough that the collapse belongs in `health.runs`, where it is unit-testable without a database.
2. **Root layout, not the post-refactor package layout.** See the Layout note above. The mapping table there makes either layout a mechanical change.

**One spec requirement intentionally deferred, and it must not be lost:** the spec's `Node` column links to the Node page via `filters.seed()`. `st.dataframe` has no click-to-navigate event in Streamlit 1.61 — `on_select` returns selected rows, not a click target, and the hand-off pattern this repo already uses (`filters.clicked_category` in `views/timeline.py`) reads a Plotly selection, which a dataframe does not produce. Implementing it means either a row-selection handler on `st.dataframe` or a severity bar chart beside the table. **Task 9 does not implement it.** Raise it as the first follow-up after the page is live rather than inventing a mechanism mid-task.

**Placeholder scan.** No `TBD`, no "add error handling", no "similar to Task N". Task 10 Step 3 describes prose to write rather than quoting it, which is correct for a README section whose surrounding style must be matched by reading it.

**Type consistency.** Checked across tasks: `runs` emits `node_name`/`epoch_timestamp`/`value`; `per_node_stats` emits `node_name`/`median`/`mad`/`count`; `cohort_stats` emits `center`/`scale`/`peers`/`scale_peers`; `score_runs` adds `z`/`width_days`/`peers`/`scale_peers`; `persistence` emits `bad`/`total`/`first`/`last`/`z`; `worst_gpu` emits `gpu_id`/`deviation`; `node_table` emits `z_<column>` per metric plus `bad`/`total`/`first`/`last`/`width_days`/`peers`/`worst_gpu_id`/`worst_gpu_deviation`. `WHOLE_RANGE` is the single sentinel for "the window was the whole frame" and is compared with `is`, never `==`. `health.POOLED`/`BUCKETED` are the display strings the radio shows, so the widget needs no separate label mapping.
