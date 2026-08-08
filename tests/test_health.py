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
    """`count` nodes sitting `spread` apart, centred on `value`, two runs each.

    Symmetric about `value`, so the cohort median is exactly `value` whichever
    node is left out. The two runs per node are identical: run-to-run noise is
    not what the scale measures, and giving it a value here would suggest it
    was.
    """
    middle = (count - 1) / 2.0
    records = []
    for i in range(count):
        position = value + (i - middle) * spread
        records.append((f"peer{i:02d}", start, position))
        records.append((f"peer{i:02d}", start + 1, position))
    return run_rows(records)


def test_per_node_stats_reports_one_median_per_node():
    frame = run_rows([
        ("n1", 1, 10.0), ("n1", 2, 20.0), ("n1", 3, 30.0),
        ("n2", 1, 5.0),
    ])

    table = health.per_node_stats(frame)

    assert table == [
        {"node_name": "n1", "median": 20.0},
        {"node_name": "n2", "median": 5.0},
    ]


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


def spread_out_nodes(count, value, apart):
    """`count` nodes sitting `apart` from each other, centred on `value`.

    One run each: the scale is between-node, so a node needs only a position.
    """
    middle = (count - 1) / 2.0
    return run_rows([
        (f"peer{i:02d}", 1000, value + (i - middle) * apart)
        for i in range(count)
    ])


def test_cohort_scale_comes_from_how_far_apart_the_peer_nodes_sit():
    # Two cohorts on the same center, one ten times as spread out. The scale
    # must follow the spread between nodes, because "is this node unusual among
    # nodes" is the question the page asks.
    tight = spread_out_nodes(9, value=100.0, apart=1.0)
    loose = spread_out_nodes(9, value=100.0, apart=10.0)

    tight_stats = health.cohort_stats(health.per_node_stats(tight), "scored")
    loose_stats = health.cohort_stats(health.per_node_stats(loose), "scored")

    assert tight_stats["center"] == loose_stats["center"] == 100.0
    assert loose_stats["scale"] == pytest.approx(10 * tight_stats["scale"])


def test_run_to_run_noise_does_not_set_the_scale():
    # The refuted design divided by this instead. Two cohorts whose nodes sit
    # in the same places, one measured far more noisily: same scale, because
    # the nodes are equally far apart either way.
    steady = spread_out_nodes(9, value=100.0, apart=2.0)
    noisy = pd.concat([
        steady,
        run_rows([
            (f"peer{i:02d}", 1001, steady["value"].iloc[i] + jitter)
            for i in range(9) for jitter in (-5.0, 5.0)
        ]),
    ], ignore_index=True)

    steady_stats = health.cohort_stats(health.per_node_stats(steady), "scored")
    noisy_stats = health.cohort_stats(health.per_node_stats(noisy), "scored")

    assert noisy_stats["scale"] == pytest.approx(steady_stats["scale"])


def test_cohort_stats_reports_insufficient_peers_below_the_minimum():
    frame = evenly_spread_nodes(health.MIN_PEERS - 1, value=100.0, spread=1.0)

    result = health.cohort_stats(health.per_node_stats(frame), "scored")

    assert result["center"] is None
    assert result["scale"] is None
    assert result["peers"] == health.MIN_PEERS - 1


def test_a_peer_that_ran_once_still_counts_as_a_peer():
    # The scale is a between-node quantity, so a peer needs only a position,
    # not a spread of its own. Under the earlier within-node scale this node
    # counted toward the center and not the scale; now there is one count.
    frame = evenly_spread_nodes(health.MIN_PEERS, value=100.0, spread=2.0)
    frame = pd.concat(
        [frame, run_rows([("lonely", 9999, 100.0)])], ignore_index=True
    )

    result = health.cohort_stats(health.per_node_stats(frame), "scored")

    assert result["peers"] == health.MIN_PEERS + 1
    assert result["scale"] is not None


def test_cohort_scale_is_none_when_every_peer_reads_the_same_value():
    # Reachable today: temperature_c reads 0 on roughly half of baseline rows.
    # It must not divide by zero or return inf.
    records = []
    for i in range(health.MIN_PEERS):
        records.append((f"peer{i}", 1000, 42.0))
        records.append((f"peer{i}", 1001, 42.0))

    result = health.cohort_stats(
        health.per_node_stats(run_rows(records)), "scored"
    )

    assert result["center"] == 42.0
    assert result["scale"] is None


def test_a_cohort_where_no_peer_ran_twice_still_has_a_scale():
    # The condition measured on h100/GPU_DGEMM: 92% of nodes have exactly one
    # run inside a 7-day bucket. Under the earlier within-node scale that left
    # nothing to divide by and two thirds of runs went unscored; nodes still
    # differ from each other, which is the spread this page is asking about.
    records = [(f"peer{i}", 1000, float(i)) for i in range(health.MIN_PEERS)]

    result = health.cohort_stats(
        health.per_node_stats(run_rows(records)), "scored"
    )

    assert result["center"] is not None
    assert result["scale"] is not None


def test_a_uniform_cohort_reports_no_spread_rather_than_widening_to_find_one():
    # Widening must not manufacture a spread that is not there, and "every
    # neighbour reads the same" is a real finding about that neighbourhood.
    day = health.SECONDS_PER_DAY
    records = []
    for i in range(health.MIN_PEERS + 2):
        for week in range(4):
            records.append((f"peer{i}", week * 7 * day + i, 100.0))

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert scored["z"].isna().all()
    assert (scored["peers"] >= health.MIN_PEERS).all()
    assert set(scored["width_days"]) == {health.BUCKET_WIDTHS_DAYS[0]}


def test_an_outliers_own_deviation_does_not_inflate_the_scale_it_faces():
    # Leave-one-out on the MAD as well as the center. A cohort of near-identical
    # peers plus one wild node: judged for the wild node, the scale must come
    # from how tightly the others sit, not be widened by its own distance.
    records = [(f"peer{i}", 1000, 100.0 + i * 0.1)
               for i in range(health.MIN_PEERS + 1)]
    records.append(("wild", 1000, 10_000.0))
    table = health.per_node_stats(run_rows(records))

    for_wild = health.cohort_stats(table, "wild")
    for_peer = health.cohort_stats(table, "peer00")

    # The wild node's own distance is in every other node's cohort, so their
    # scale is the inflated one; its own is not.
    assert for_wild["scale"] < for_peer["scale"]


def test_all_cohort_stats_matches_cohort_stats_for_every_node():
    # score_runs takes the batched path for speed; the two must not drift.
    # Mixed shapes on purpose: an even and an odd cohort size both exercise
    # the index-around-the-hole median, and a one-run node exercises the
    # branch where the excluded node contributes no MAD.
    for extra in ([], [("lonely", 9999, 123.0)]):
        frame = evenly_spread_nodes(health.MIN_PEERS + 1, 100.0, spread=2.0)
        frame = pd.concat(
            [frame, run_rows([("odd", 1000, 7.0), ("odd", 1001, 19.0)])]
            + ([run_rows(extra)] if extra else []),
            ignore_index=True,
        )
        table = health.per_node_stats(frame)

        batched = health.all_cohort_stats(table)

        for entry in table:
            node = entry["node_name"]
            assert batched[node] == health.cohort_stats(table, node), node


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
    # Every node runs inside one day, so the 7-day bucket already holds
    # MIN_PEERS peers and no widening is needed.
    day = health.SECONDS_PER_DAY
    records = [
        (f"peer{i}", day + i, 100.0 + i)
        for i in range(health.MIN_PEERS + 1)
    ]

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert set(scored["width_days"]) == {health.BUCKET_WIDTHS_DAYS[0]}
    assert scored["z"].notna().all()


def test_bucketed_mode_widens_when_a_bucket_is_too_thin():
    # One node per week: no 7-day bucket ever holds more than one node, so
    # every run must fall through to a wider window. spr1tb's 46 nodes at ~14
    # runs each over 350 days is this shape.
    day = health.SECONDS_PER_DAY
    records = [
        (f"peer{i}", i * 7 * day, 100.0 + i)
        for i in range(health.MIN_PEERS + 1)
    ]

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert health.BUCKET_WIDTHS_DAYS[0] not in set(scored["width_days"])
    assert scored["z"].notna().all()


def test_bucketed_mode_falls_back_to_the_whole_range_when_no_width_works():
    # Nodes spread far enough apart that even the widest bucket is one node.
    day = health.SECONDS_PER_DAY
    widest = health.BUCKET_WIDTHS_DAYS[-1]
    records = [
        (f"peer{i}", i * (widest + 1) * day, 100.0 + i)
        for i in range(health.MIN_PEERS + 1)
    ]

    scored = health.score_runs(run_rows(records), health.BUCKETED)

    assert set(scored["width_days"]) == {health.WHOLE_RANGE}
    assert scored["z"].notna().all()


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
    frame["width_days"] = pd.Series(
        [health.WHOLE_RANGE] * len(frame), index=frame.index, dtype="object"
    )
    frame["peers"] = health.MIN_PEERS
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


def test_recent_windows_matches_recent_for_every_node():
    # node_table takes the precomputed path for speed; the two must not drift.
    frame = scored_rows(
        [("n1", t, 1.0, 0.0) for t in range(health.PERSISTENCE_RUNS + 4)]
        + [("n2", t, 1.0, -1.0) for t in range(3)]
    )

    windows = health.recent_windows(frame)

    for node in ("n1", "n2"):
        expected = health.recent(frame, node)
        assert list(windows[node]["epoch_timestamp"]) == list(
            expected["epoch_timestamp"]
        )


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


def test_worst_gpus_matches_worst_gpu_for_every_node():
    # node_table takes the batched path for speed; the two must not drift.
    frame = gpu_rows([
        ("n1", 100, "0", 100.0), ("n1", 100, "1", 60.0),
        ("n2", 100, "0", 50.0), ("n2", 100, "1", 50.0),
        ("lonely", 100, "0", 10.0),
        ("cpu", 100, "", 10.0),
    ])

    batched = health.worst_gpus(frame, "benchmark_score")

    for node in ("n1", "n2", "lonely", "cpu"):
        single = health.worst_gpu(frame, node, "benchmark_score")
        assert batched.get(node) == single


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
    # Peers sit a little apart from each other, which is the spread the scale
    # is taken from, and one node sits far below all of them.
    values = {f"peer{i:02d}": 100.0 + i for i in range(health.MIN_PEERS + 1)}
    values["slow"] = 10.0

    table, _ = health.node_table(
        full_rows(values), health.POOLED, "benchmark_score"
    )

    assert table["node_name"].iloc[0] == "slow"


def test_node_table_sorts_the_hottest_node_first_for_a_higher_is_worse_metric():
    values = {f"peer{i:02d}": 50.0 + i for i in range(health.MIN_PEERS + 1)}
    values["hot"] = 90.0

    table, _ = health.node_table(
        full_rows(values), health.POOLED, "temperature_c"
    )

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


def test_node_table_never_reports_an_infinite_z():
    # The severity sort uses -inf as its "could not score" sentinel; that must
    # never reach a displayed column.
    values = {f"peer{i:02d}": 100.0 for i in range(health.MIN_PEERS + 2)}
    table, _ = health.node_table(
        full_rows(values), health.POOLED, "benchmark_score"
    )

    import metrics
    for _, column in metrics.METRICS:
        assert not np.isinf(
            np.asarray(table[f"z_{column}"], dtype="float64")
        ).any()
