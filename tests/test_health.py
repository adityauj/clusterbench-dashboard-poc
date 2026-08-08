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
