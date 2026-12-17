"""Unit coverage for gpu.py, the within-node GPU deviation arithmetic.

Synthetic frames throughout, not results.db: every case here is a rule
(a zero is not a reading, a run with one GPU has no median to be far from)
and a rule is stated most clearly by a frame built to state it. The AppTest
suite in test_gpu_app.py is what exercises the same code against live data.

The frames carry only the columns gpu.py reads. db.get_rows returns more; a
helper that built all fourteen would make every test here harder to read
without testing anything extra.
"""
import numpy as np
import pandas as pd
import pytest

import gpu


def frame(rows):
    """A results-shaped frame from (node, job, time, gpu, value) tuples."""
    return pd.DataFrame(
        rows,
        columns=["node_name", "job_id", "epoch_timestamp", "gpu_id", "metric"],
    )


def test_usable_keeps_a_plain_gpu_reading():
    kept = gpu.usable(frame([("n1", 1, 100, "GPU0", 10.0)]), "metric")
    assert len(kept) == 1


def test_usable_drops_a_zero_reading():
    """A zero is "no reading was reported", not a value 100% below anything."""
    kept = gpu.usable(frame([("n1", 1, 100, "GPU0", 0.0)]), "metric")
    assert kept.empty


def test_usable_drops_a_nan_reading():
    kept = gpu.usable(frame([("n1", 1, 100, "GPU0", np.nan)]), "metric")
    assert kept.empty


def test_usable_drops_a_row_with_no_gpu_id():
    """A CPU row cannot take part in a comparison between GPUs."""
    kept = gpu.usable(frame([("n1", 1, 100, "", 10.0)]), "metric")
    assert kept.empty


def test_usable_drops_a_whitespace_gpu_id():
    kept = gpu.usable(frame([("n1", 1, 100, "   ", 10.0)]), "metric")
    assert kept.empty


def test_usable_drops_a_row_with_no_timestamp():
    """epoch_timestamp = 0 is a capture bug, and this page's x axis is time."""
    kept = gpu.usable(frame([("n1", 1, 0, "GPU0", 10.0)]), "metric")
    assert kept.empty


def test_usable_does_not_mutate_its_input():
    original = frame([("n1", 1, 100, "GPU0", 0.0), ("n1", 1, 100, "GPU1", 5.0)])
    before = len(original)
    gpu.usable(original, "metric")
    assert len(original) == before


def test_missing_timestamps_counts_rows_and_nodes():
    """Both numbers, because they answer different questions.

    552 rows is how much data left; 4 nodes is who it left from -- and a
    caption naming only the first invites the reader to assume it was spread
    evenly over the partition.
    """
    rows, nodes = gpu.missing_timestamps(frame([
        ("n1", 1, 0, "GPU0", 10.0),
        ("n1", 1, 0, "GPU1", 11.0),
        ("n2", 2, 0, "GPU0", 12.0),
        ("n3", 3, 100, "GPU0", 13.0),
    ]))
    assert (rows, nodes) == (3, 2)


def test_missing_timestamps_ignores_rows_with_no_gpu_id():
    """A CPU row was never this page's to lose."""
    rows, nodes = gpu.missing_timestamps(frame([("n1", 1, 0, "", 10.0)]))
    assert (rows, nodes) == (0, 0)


def test_gpu_order_is_sorted_and_deduplicated():
    order = gpu.gpu_order(frame([
        ("n1", 1, 100, "GPU2", 10.0),
        ("n1", 1, 100, "GPU0", 10.0),
        ("n2", 2, 200, "GPU2", 10.0),
    ]))
    assert order == ["GPU0", "GPU2"]


def test_gpu_order_ignores_blanks():
    order = gpu.gpu_order(frame([
        ("n1", 1, 100, "", 10.0),
        ("n1", 1, 100, "GPU0", 10.0),
    ]))
    assert order == ["GPU0"]


def test_gpu_order_keeps_a_gpu_whose_only_readings_are_zero():
    """The colour map is drawn from this list, and it has to cover every GPU
    the charts will plot. The charts plot zeros; the statistics do not."""
    order = gpu.gpu_order(frame([
        ("n1", 1, 100, "GPU0", 0.0),
        ("n1", 1, 100, "GPU1", 10.0),
    ]))
    assert order == ["GPU0", "GPU1"]


def test_defaults_are_the_documented_ones():
    assert gpu.DEFAULT_THRESHOLD_PCT == 5.0
    assert gpu.DEFAULT_RECENT_RUNS == 3
    assert gpu.MIN_GPUS_FOR_MEDIAN == 2


def test_run_reference_is_the_median_across_that_runs_gpus():
    runs = gpu.run_references(frame([
        ("n1", 1, 100, "GPU0", 10.0),
        ("n1", 1, 100, "GPU1", 20.0),
        ("n1", 1, 100, "GPU2", 30.0),
    ]), "metric")
    assert list(runs["reference"]) == [20.0]


def test_run_reference_excludes_a_zero_reading():
    """The reference is a statistic, so a missing reading cannot drag it."""
    runs = gpu.run_references(frame([
        ("n1", 1, 100, "GPU0", 0.0),
        ("n1", 1, 100, "GPU1", 20.0),
        ("n1", 1, 100, "GPU2", 30.0),
    ]), "metric")
    assert list(runs["reference"]) == [25.0]


def test_a_run_with_one_reporting_gpu_has_no_median_reference():
    """"Furthest from the median" over one value is trivially zero, which
    would rank a node with a single working GPU as its partition's calmest."""
    runs = gpu.run_references(frame([("n1", 1, 100, "GPU0", 10.0)]), "metric")
    assert runs.empty


def test_a_run_with_one_reporting_gpu_is_usable_against_a_typed_reference():
    """A comparison against an external constant needs no siblings."""
    runs = gpu.run_references(
        frame([("n1", 1, 100, "GPU0", 10.0)]), "metric", reference=12.0
    )
    assert list(runs["reference"]) == [12.0]


def test_a_typed_reference_replaces_the_median_on_every_run():
    runs = gpu.run_references(frame([
        ("n1", 1, 100, "GPU0", 10.0),
        ("n1", 1, 100, "GPU1", 90.0),
        ("n1", 2, 200, "GPU0", 11.0),
        ("n1", 2, 200, "GPU1", 91.0),
    ]), "metric", reference=50.0)
    assert list(runs["reference"]) == [50.0, 50.0]


def test_a_run_whose_median_is_zero_is_skipped():
    """There is no percentage of zero. Unreachable while every reading is
    positive -- usable() has already dropped the zeros -- but a dataset with
    values straddling zero would land here, and a 100% deviation invented for
    it would top every ranking."""
    runs = gpu.run_references(frame([
        ("n1", 1, 100, "GPU0", -10.0),
        ("n1", 1, 100, "GPU1", 10.0),
    ]), "metric")
    assert runs.empty


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_a_reference_of_zero_or_less_is_rejected(bad):
    with pytest.raises(ValueError):
        gpu.run_references(frame([("n1", 1, 100, "GPU0", 10.0)]), "metric", bad)


def test_run_deviations_names_the_furthest_gpu_and_keeps_its_sign():
    """The sign is what says which way the GPU is unusual; the ranking sorts
    on the magnitude. Both are needed, so both are returned."""
    runs = gpu.run_deviations(frame([
        ("n1", 1, 100, "GPU0", 100.0),
        ("n1", 1, 100, "GPU1", 100.0),
        ("n1", 1, 100, "GPU2", 80.0),
    ]), "metric")
    row = runs.iloc[0]
    assert row["worst_gpu_id"] == "GPU2"
    assert row["worst_value"] == 80.0
    assert row["worst_pct"] == pytest.approx(-20.0)


def test_run_deviations_is_a_percentage_of_the_reference():
    runs = gpu.run_deviations(frame([
        ("n1", 1, 100, "GPU0", 200.0),
        ("n1", 1, 100, "GPU1", 200.0),
        ("n1", 1, 100, "GPU2", 220.0),
    ]), "metric")
    assert runs.iloc[0]["worst_pct"] == pytest.approx(10.0)


def test_run_deviations_collapses_repeated_rows_for_one_gpu_to_its_median():
    """A GPU that reported twice in one job is one GPU, not two votes."""
    runs = gpu.run_deviations(frame([
        ("n1", 1, 100, "GPU0", 10.0),
        ("n1", 1, 100, "GPU0", 30.0),
        ("n1", 1, 100, "GPU1", 20.0),
    ]), "metric")
    assert runs.iloc[0]["reference"] == 20.0


def test_run_deviations_returns_one_row_per_run_sorted_by_time():
    runs = gpu.run_deviations(frame([
        ("n1", 2, 200, "GPU0", 10.0), ("n1", 2, 200, "GPU1", 12.0),
        ("n1", 1, 100, "GPU0", 10.0), ("n1", 1, 100, "GPU1", 11.0),
    ]), "metric")
    assert list(runs["job_id"]) == [1, 2]
    assert list(runs["epoch_timestamp"]) == [100, 200]


def test_run_deviations_on_an_empty_frame_has_the_declared_columns():
    """An empty result still has to be indexable by the page and the chart,
    which read these names without checking whether any row exists."""
    runs = gpu.run_deviations(frame([]), "metric")
    assert runs.empty
    assert tuple(runs.columns) == gpu.RUN_COLUMNS


def runs_frame(rows):
    """A run_deviations-shaped frame from (node, job, time, pct) tuples.

    The columns rank_nodes and trend actually read. Building them directly
    rather than round-tripping through run_deviations keeps a ranking test
    from failing for a reference-arithmetic reason.
    """
    return pd.DataFrame([
        {
            "node_name": node, "job_id": job, "epoch_timestamp": time,
            "reference": 100.0, "worst_gpu_id": "GPU0",
            "worst_value": 100.0 + pct, "worst_pct": pct,
        }
        for node, job, time, pct in rows
    ], columns=list(gpu.RUN_COLUMNS))


def test_trend_splits_off_the_last_n_runs():
    got = gpu.trend(
        runs_frame([
            ("n1", 1, 100, 9.0), ("n1", 2, 200, 9.0), ("n1", 3, 300, 9.0),
            ("n1", 4, 400, 0.0), ("n1", 5, 500, 0.0),
        ]),
        threshold_pct=5.0, recent_runs=2,
    )
    assert got == (3, 3, 0, 2)


def test_trend_orders_by_time_not_by_row_order():
    """The frame arrives sorted, but a caller slicing it must not be able to
    silently reverse which end is "recent"."""
    got = gpu.trend(
        runs_frame([
            ("n1", 2, 200, 0.0), ("n1", 1, 100, 9.0), ("n1", 3, 300, 0.0),
        ]),
        threshold_pct=5.0, recent_runs=1,
    )
    assert got == (1, 2, 0, 1)


def test_trend_is_none_when_the_node_has_exactly_n_runs():
    """N runs leaves an empty early half, and "0/0 early" reads as a finding
    rather than as an absence of one."""
    got = gpu.trend(
        runs_frame([("n1", 1, 100, 9.0), ("n1", 2, 200, 9.0)]),
        threshold_pct=5.0, recent_runs=2,
    )
    assert got is None


def test_trend_is_none_when_the_node_has_fewer_than_n_runs():
    got = gpu.trend(
        runs_frame([("n1", 1, 100, 9.0)]), threshold_pct=5.0, recent_runs=2
    )
    assert got is None


def test_a_deviation_exactly_at_the_threshold_is_not_flagged():
    """The threshold is a cut, not a floor: "more than 5%" is what the page
    says, and a page that flagged exactly 5% would be saying something else."""
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("n1", 1, 100, 5.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert ranked == []


def test_a_deviation_just_past_the_threshold_is_flagged():
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("n1", 1, 100, 5.01)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert [entry["name"] for entry in ranked] == ["n1"]


def test_a_negative_deviation_past_the_threshold_is_flagged():
    """A GPU dragging its siblings down is the case this page exists for."""
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("n1", 1, 100, -9.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert ranked[0]["worst_pct"] == -9.0


def test_nodes_rank_by_the_fraction_of_runs_flagged():
    """Not by the count: a node flagged on 2 of 2 runs is in worse shape than
    one flagged on 3 of 40, and a count would put them the other way round."""
    ranked, _counts = gpu.rank_nodes(
        runs_frame(
            [("busy", job, job, 9.0 if job <= 3 else 0.0) for job in range(1, 41)]
            + [("quiet", 1, 1, 9.0), ("quiet", 2, 2, 9.0)]
        ),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert [entry["name"] for entry in ranked] == ["quiet", "busy"]


def test_a_tie_on_fraction_breaks_on_the_worst_deviation():
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("mild", 1, 100, 6.0), ("wild", 1, 100, 40.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert [entry["name"] for entry in ranked] == ["wild", "mild"]


def test_a_tie_on_both_breaks_on_the_node_name():
    """Deterministic order, so the same selection renders the same page
    twice and a reader's scroll position still means something."""
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("b", 1, 100, 9.0), ("a", 1, 100, 9.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert [entry["name"] for entry in ranked] == ["a", "b"]


def test_an_unflagged_node_is_absent_from_the_ranking():
    ranked, counts = gpu.rank_nodes(
        runs_frame([("calm", 1, 100, 1.0), ("bad", 1, 100, 9.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert [entry["name"] for entry in ranked] == ["bad"]
    assert counts == {"nodes": 2, "flagged_nodes": 1}


def test_top_x_truncates_the_ranking_but_not_the_counts():
    """The caption has to describe the selection, not the slice of it drawn.
    A "1 of 1 nodes" beside a list the reader just shortened is a lie."""
    ranked, counts = gpu.rank_nodes(
        runs_frame([("a", 1, 100, 9.0), ("b", 1, 100, 8.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=1,
    )
    assert len(ranked) == 1
    assert counts["flagged_nodes"] == 2


def test_the_reported_worst_deviation_is_the_signed_extreme_over_all_runs():
    ranked, _counts = gpu.rank_nodes(
        runs_frame([("n1", 1, 100, 6.0), ("n1", 2, 200, -30.0)]),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert ranked[0]["worst_pct"] == -30.0
    assert ranked[0]["worst_gpu_id"] == "GPU0"


def test_a_ranked_entry_carries_its_trend():
    ranked, _counts = gpu.rank_nodes(
        runs_frame([
            ("n1", 1, 100, 9.0), ("n1", 2, 200, 9.0),
            ("n1", 3, 300, 0.0), ("n1", 4, 400, 0.0),
        ]),
        threshold_pct=5.0, recent_runs=2, top_x=10,
    )
    assert ranked[0]["trend"] == (2, 2, 0, 2)
    assert ranked[0]["flagged"] == 2
    assert ranked[0]["total"] == 4
    assert ranked[0]["score"] == pytest.approx(0.5)


def test_rank_nodes_on_an_empty_frame_returns_nothing_and_zero_counts():
    ranked, counts = gpu.rank_nodes(
        pd.DataFrame(columns=list(gpu.RUN_COLUMNS)),
        threshold_pct=5.0, recent_runs=3, top_x=10,
    )
    assert ranked == []
    assert counts == {"nodes": 0, "flagged_nodes": 0}
