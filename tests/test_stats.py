import numpy as np
import pandas as pd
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


def test_zero_note_reports_how_many_readings_were_missing():
    summary = stats.metric_stats([0.0, 0.0, 10.0, 20.0, 30.0])
    assert stats.zero_note(summary) == (
        "2 of 5 rows read 0 — shown in the chart, excluded from the statistics."
    )


def test_zero_note_is_none_when_every_reading_is_real():
    # Nothing to disclose, so the page renders no caption at all rather than
    # a caption saying zero.
    assert stats.zero_note(stats.metric_stats([10.0, 20.0])) is None


def test_zero_note_groups_thousands():
    summary = stats.metric_stats([0.0] * 2000 + [1.0] * 3000)
    assert stats.zero_note(summary).startswith("2,000 of 5,000 rows read 0")


# --- correlation ---


def test_correlation_is_one_for_a_perfect_positive_relationship():
    r, n = stats.correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    assert r == pytest.approx(1.0)
    assert n == 3


def test_correlation_is_minus_one_for_a_perfect_inverse_relationship():
    r, _n = stats.correlation([1.0, 2.0, 3.0], [6.0, 4.0, 2.0])
    assert r == pytest.approx(-1.0)


def test_correlation_drops_a_row_where_either_metric_read_zero():
    """Pairwise, not per column: dropping zeros column by column would pair a
    real reading against a missing one and correlate them."""
    r, n = stats.correlation([1.0, 2.0, 3.0, 0.0], [2.0, 4.0, 6.0, 99.0])
    assert n == 3
    assert r == pytest.approx(1.0)

    r_other, n_other = stats.correlation([1.0, 2.0, 3.0, 99.0], [2.0, 4.0, 6.0, 0.0])
    assert n_other == 3
    assert r_other == pytest.approx(1.0)


def test_correlation_is_none_for_a_constant_column():
    # No variance, so r is 0/0. The pages render this as "No data".
    assert stats.correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])[0] is None
    assert stats.correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])[0] is None


def test_correlation_is_none_when_fewer_than_two_rows_survive():
    r, n = stats.correlation([0.0, 1.0], [5.0, 0.0])
    assert (r, n) == (None, 0)


def test_correlation_is_unchanged_by_rescaling_either_axis():
    """Pearson's r is invariant under a linear rescaling, which is what lets
    the scatter panels put metrics with unrelated units on one 0-1 scale
    without changing the coefficient the heatmap reports for the same pair."""
    x = [3.0, 9.0, 4.0, 7.0, 5.0]
    y = [200.0, 900.0, 100.0, 400.0, 550.0]
    plain, _ = stats.correlation(x, y)
    rescaled, _ = stats.correlation(
        [value * 3 + 7 for value in x], [value / 50 + 2 for value in y]
    )
    assert rescaled == pytest.approx(plain)


def test_a_normalised_column_must_not_be_fed_back_into_correlation():
    """Pins the hazard the two functions create together, so nobody "tidies"
    charts.build_scatter into computing r from the coordinates it plots.

    normalise maps the minimum to exactly 0.0, and 0 means "never read" to
    correlation -- so correlating normalised columns silently discards each
    column's minimum row. build_scatter therefore normalises for the axes and
    correlates the RAW columns; this asserts the two genuinely differ, which
    is what makes that separation load-bearing rather than stylistic.
    """
    x = [3.0, 9.0, 4.0, 7.0, 5.0]
    y = [200.0, 900.0, 100.0, 400.0, 550.0]
    raw, raw_n = stats.correlation(x, y)
    normalised, normalised_n = stats.correlation(
        stats.normalise(x), stats.normalise(y)
    )
    assert raw_n == 5
    assert normalised_n == 3
    assert normalised != pytest.approx(raw)


# --- normalise ---


def test_normalise_maps_the_range_onto_zero_and_one():
    out = stats.normalise([10.0, 20.0, 30.0])
    assert list(out) == [0.0, 0.5, 1.0]


def test_normalise_keeps_zeros_because_a_point_is_a_chart():
    out = stats.normalise([0.0, 5.0, 10.0])
    assert list(out) == [0.0, 0.5, 1.0]


def test_normalise_is_none_for_a_constant_column():
    assert stats.normalise([7.0, 7.0, 7.0]) is None


def test_normalise_is_none_for_no_values():
    assert stats.normalise([]) is None


# --- rank_by_fluctuation ---


def _ranking_frame(rows):
    return pd.DataFrame(rows, columns=["g", "m"])


def test_rank_by_fluctuation_puts_the_widest_swing_first():
    # steady: 100, 101, 102 -> ~1%.  wild: 100, 150, 200 -> 33%.
    frame = _ranking_frame([
        ("steady", 100.0), ("steady", 101.0), ("steady", 102.0),
        ("wild", 100.0), ("wild", 150.0), ("wild", 200.0),
    ])
    ranked, skipped = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert [entry["name"] for entry in ranked] == ["wild", "steady"]
    assert skipped == 0


def test_rank_by_fluctuation_matches_the_number_the_histograms_show():
    """One definition of spread across the dashboard, not a second one that
    only the ranking page uses."""
    frame = _ranking_frame([("g", 10.0), ("g", 20.0), ("g", 20.0), ("g", 30.0)])
    ranked, _ = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert ranked[0]["value"] == pytest.approx(
        stats.metric_stats([10.0, 20.0, 20.0, 30.0])["fluct_pct"]
    )


def test_rank_by_fluctuation_honours_the_top_x_cut():
    frame = _ranking_frame(
        [(name, value) for name in "abcd" for value in (10.0, 20.0, 30.0)]
    )
    ranked, _ = stats.rank_by_fluctuation(frame, "g", "m", 2)
    assert len(ranked) == 2


def test_rank_by_fluctuation_skips_a_group_with_too_few_readings():
    """A single reading fluctuates by exactly 0%, which is not "stable" but
    "never measured twice" -- ranking it would put it at the calm end."""
    frame = _ranking_frame([
        ("once", 100.0),
        ("twice", 100.0), ("twice", 200.0),
        ("enough", 100.0), ("enough", 150.0), ("enough", 200.0),
    ])
    ranked, skipped = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert [entry["name"] for entry in ranked] == ["enough"]
    assert skipped == 2


def test_rank_by_fluctuation_counts_only_real_readings_towards_the_minimum():
    """Three rows, but two of them read zero: one real reading, so the group
    is skipped rather than ranked off a single measurement."""
    frame = _ranking_frame([("g", 0.0), ("g", 0.0), ("g", 50.0)])
    ranked, skipped = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert ranked == []
    assert skipped == 1


def test_rank_by_fluctuation_reports_the_real_reading_count():
    frame = _ranking_frame([("g", 0.0), ("g", 10.0), ("g", 20.0), ("g", 30.0)])
    ranked, _ = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert ranked[0]["samples"] == 3


def test_rank_by_fluctuation_skips_an_entirely_zero_group():
    frame = _ranking_frame([("dead", 0.0), ("dead", 0.0), ("dead", 0.0)])
    ranked, skipped = stats.rank_by_fluctuation(frame, "g", "m", 10)
    assert ranked == []
    assert skipped == 1


# --- rank_by_deviation ---


def test_rank_by_deviation_puts_the_furthest_from_the_median_first():
    frame = _ranking_frame([("near", 10.0), ("mid", 11.0), ("far", 90.0)])
    ranked, _skipped, reference = stats.rank_by_deviation(frame, "g", "m", 10)
    assert [entry["name"] for entry in ranked] == ["far", "near", "mid"]
    assert reference == pytest.approx(11.0)


def test_rank_by_deviation_sorts_on_magnitude_but_keeps_the_sign():
    """The metric list has no shared polarity -- a low benchmark_score is bad
    and a low temperature_c is not -- so the sort ignores direction while each
    bar still shows it."""
    frame = _ranking_frame([("low", 0.5), ("mid", 10.0), ("high", 14.0)])
    ranked, _skipped, _reference = stats.rank_by_deviation(frame, "g", "m", 10)
    assert ranked[0]["name"] == "low"
    assert ranked[0]["value"] < 0
    assert any(entry["value"] > 0 for entry in ranked)


def test_rank_by_deviation_ranks_a_group_measured_only_once():
    """Unlike a dispersion estimate, a single measurement is a real position
    relative to its peers."""
    frame = _ranking_frame([("once", 90.0), ("a", 10.0), ("b", 11.0)])
    ranked, skipped, _reference = stats.rank_by_deviation(frame, "g", "m", 10)
    assert "once" in [entry["name"] for entry in ranked]
    assert skipped == 0


def test_rank_by_deviation_measures_against_every_reading_not_the_top_slice():
    frame = _ranking_frame(
        [("g%d" % i, float(i)) for i in range(1, 10)]
    )
    _ranked, _skipped, reference = stats.rank_by_deviation(frame, "g", "m", 2)
    assert reference == pytest.approx(5.0)


def test_rank_by_deviation_gives_up_when_the_metric_is_entirely_zero():
    """temperature_c reads zero on every pair row in every partition, so this
    is the normal case for that metric on the Interconnect page."""
    frame = _ranking_frame([("a", 0.0), ("b", 0.0)])
    ranked, skipped, reference = stats.rank_by_deviation(frame, "g", "m", 10)
    assert (ranked, skipped, reference) == ([], 2, None)


def test_rank_by_deviation_excludes_zeros_from_a_group_median():
    frame = _ranking_frame([("g", 0.0), ("g", 100.0), ("other", 100.0)])
    ranked, _skipped, reference = stats.rank_by_deviation(frame, "g", "m", 10)
    assert reference == pytest.approx(100.0)
    assert {entry["value"] for entry in ranked} == {0.0}


# --- fit_line and bounds ---


def test_fit_line_recovers_a_known_slope_and_intercept():
    x = [1.0, 2.0, 3.0, 4.0]
    slope, intercept, lo, hi = stats.fit_line(x, [3.0 * v + 5 for v in x])
    assert slope == pytest.approx(3.0)
    assert intercept == pytest.approx(5.0)
    assert (lo, hi) == (1.0, 4.0)


def test_fit_line_uses_the_same_rows_as_correlation():
    """The line and the r printed beside it must describe the same data. A
    zero is "never read", so both drop the row -- and the reported span is of
    the usable rows, not of the frame."""
    x = [0.0, 1.0, 2.0, 3.0, 99.0]
    y = [55.0, 2.0, 4.0, 6.0, 0.0]
    slope, intercept, lo, hi = stats.fit_line(x, y)
    assert (lo, hi) == (1.0, 3.0)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(0.0)


def test_fit_line_slope_agrees_in_sign_with_r():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 8.0, 7.0, 4.0, 3.0]
    r, _n = stats.correlation(x, y)
    slope, _intercept, _lo, _hi = stats.fit_line(x, y)
    assert r < 0
    assert slope < 0


def test_fit_line_is_none_when_x_never_moves():
    """A vertical line has infinite slope and is not a function of x."""
    assert stats.fit_line([2.0, 2.0, 2.0], [1.0, 5.0, 9.0]) is None


def test_fit_line_is_flat_when_y_never_moves():
    """Unlike a constant x, this is drawable, and a flat line is the honest
    picture of a metric that did not move."""
    slope, intercept, _lo, _hi = stats.fit_line([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])
    assert slope == pytest.approx(0.0)
    assert intercept == pytest.approx(4.0)


def test_fit_line_is_none_with_fewer_than_two_usable_rows():
    assert stats.fit_line([0.0, 1.0], [5.0, 0.0]) is None


def test_bounds_is_the_scale_normalise_divides_by():
    values = [10.0, 20.0, 30.0]
    lo, hi = stats.bounds(values)
    assert (lo, hi) == (10.0, 30.0)
    # A value mapped by hand through these bounds lands where normalise puts
    # it -- which is what lets a fitted line share the points' axis.
    assert (20.0 - lo) / (hi - lo) == pytest.approx(stats.normalise(values)[1])


def test_bounds_is_none_for_a_constant_or_empty_column():
    assert stats.bounds([7.0, 7.0]) is None
    assert stats.bounds([]) is None


# --- the zero caption follows the toggle ---


def test_zero_note_says_the_zeros_are_hidden_when_they_are():
    summary = stats.metric_stats([0.0, 0.0, 10.0])
    assert stats.zero_note(summary, shown=False) == (
        "2 of 3 rows read 0 — hidden from the chart, excluded from the statistics."
    )


def test_zero_note_still_discloses_when_the_zeros_are_hidden():
    """Hiding them removes them from the picture, not from the dataset. A
    chart quietly missing rows is more misleading than a visible spike."""
    summary = stats.metric_stats([0.0, 10.0])
    assert stats.zero_note(summary, shown=False) is not None


def test_zero_note_claims_the_statistics_exclude_zeros_in_both_modes():
    summary = stats.metric_stats([0.0, 10.0, 20.0])
    for shown in (True, False):
        assert "excluded from the statistics." in stats.zero_note(summary, shown)


# --- unfanned: the ambiguous-label detector ---


def _sweep_frame(rows):
    """rows: (job, cap, value)."""
    return pd.DataFrame(rows, columns=["job", "cap", "v"])


def test_unfanned_keeps_a_run_with_one_row_per_level():
    frame = _sweep_frame([(1, 200, 10.0), (1, 300, 20.0), (1, 400, 30.0)])
    kept, dropped, total = stats.unfanned(frame, ("job",), "cap")
    assert (dropped, total) == (0, 3)
    assert len(kept) == 3


def test_unfanned_drops_a_run_holding_the_cross_product():
    """Every level carrying every measurement is what makes the label
    meaningless -- and what made all six power-cap violins identical."""
    rows = [(1, cap, value) for cap in (200, 300) for value in (10.0, 20.0)]
    kept, dropped, total = stats.unfanned(_sweep_frame(rows), ("job",), "cap")
    assert (len(kept), dropped, total) == (0, 4, 4)


def test_unfanned_judges_each_run_separately():
    """A clean run beside a fanned one keeps its rows: the corruption is
    per-run, and dropping the whole selection for it would discard the data
    that is still sound."""
    rows = (
        [(1, cap, value) for cap in (200, 300) for value in (10.0, 20.0)]
        + [(2, 200, 5.0), (2, 300, 6.0)]
    )
    kept, dropped, total = stats.unfanned(_sweep_frame(rows), ("job",), "cap")
    assert dropped == 4
    assert total == 6
    assert set(kept["job"]) == {2}


def test_unfanned_detects_a_doubling_not_only_a_six_fold_fan():
    """"More rows than distinct levels" is the property that matters, so the
    detector does not depend on the multiplier being the six seen in the
    real data."""
    rows = [(1, 200, 10.0), (1, 200, 11.0)]
    _kept, dropped, _total = stats.unfanned(_sweep_frame(rows), ("job",), "cap")
    assert dropped == 2


def test_unfanned_passes_an_empty_frame_through():
    frame = _sweep_frame([])
    kept, dropped, total = stats.unfanned(frame, ("job",), "cap")
    assert (len(kept), dropped, total) == (0, 0, 0)


def test_unfanned_groups_on_every_key_it_is_given():
    """Two GPUs of one job are two runs, not one -- grouping on the job alone
    would see twice as many rows as levels and drop both as ambiguous."""
    frame = pd.DataFrame(
        [(1, "GPU0", 200, 1.0), (1, "GPU0", 300, 2.0),
         (1, "GPU1", 200, 3.0), (1, "GPU1", 300, 4.0)],
        columns=["job", "gpu", "cap", "v"],
    )
    _kept, dropped, _total = stats.unfanned(frame, ("job", "gpu"), "cap")
    assert dropped == 0
    _kept, dropped_coarse, _total = stats.unfanned(frame, ("job",), "cap")
    assert dropped_coarse == 4


# --- pair_zero_note: the disclosure for a two-metric chart ---


def test_pair_zero_note_counts_rows_dropped_for_either_metric():
    """A scatter panel loses a row when EITHER metric reads zero, so the
    single-column zero_note would understate what left the panel."""
    note = stats.pair_zero_note([1.0, 2.0, 0.0, 4.0], [2.0, 4.0, 6.0, 0.0])
    assert note == (
        "2 of 4 rows read 0 on one or both metrics — shown in the chart, "
        "excluded from r."
    )


def test_pair_zero_note_counts_a_row_once_when_both_metrics_are_zero():
    note = stats.pair_zero_note([0.0, 1.0, 2.0], [0.0, 3.0, 4.0])
    assert note.startswith("1 of 3 rows")


def test_pair_zero_note_matches_the_rows_correlation_actually_used():
    """The disclosure and the coefficient must describe the same filter, or the
    caption is telling the reader about a different chart."""
    x = [1.0, 0.0, 3.0, 4.0, 0.0]
    y = [2.0, 5.0, 0.0, 8.0, 0.0]
    _r, n = stats.correlation(x, y)
    note = stats.pair_zero_note(x, y)
    assert note.startswith(f"{len(x) - n} of {len(x)} rows")


def test_pair_zero_note_follows_the_toggle():
    note = stats.pair_zero_note([1.0, 0.0], [2.0, 3.0], shown=False)
    assert "hidden from the chart" in note


def test_pair_zero_note_is_none_when_every_row_has_both_readings():
    assert stats.pair_zero_note([1.0, 2.0], [3.0, 4.0]) is None


def test_pair_zero_note_is_none_for_no_rows():
    assert stats.pair_zero_note([], []) is None


def _spread_frame():
    return pd.DataFrame({
        "node_name": ["a", "a", "a", "b", "c", "c"],
        "v": [10.0, 20.0, 60.0, 5.0, 0.0, 0.0],
    })


def test_group_spread_gives_each_group_its_median_and_its_extremes():
    rows, skipped = stats.group_spread(_spread_frame(), "node_name", "v")

    by_name = {row["name"]: row for row in rows}
    assert by_name["a"]["value"] == 20.0
    assert (by_name["a"]["lo"], by_name["a"]["hi"]) == (10.0, 60.0)
    assert by_name["a"]["samples"] == 3
    assert skipped == 1


def test_group_spread_takes_a_single_reading():
    """A median and a min/max over one value are that value, which is a true
    statement about the node. Only a dispersion estimate needs three."""
    rows, _skipped = stats.group_spread(_spread_frame(), "node_name", "v")

    single = next(row for row in rows if row["name"] == "b")
    assert (single["value"], single["lo"], single["hi"]) == (5.0, 5.0, 5.0)
    assert single["samples"] == 1


def test_group_spread_skips_the_group_that_reported_nothing():
    """Not ranked at 0: a minimum pinned to zero by a dead sensor would give
    the node the same whisker as one that genuinely read zero."""
    rows, skipped = stats.group_spread(_spread_frame(), "node_name", "v")

    assert [row["name"] for row in rows] == ["a", "b"]
    assert skipped == 1


def test_group_spread_excludes_zero_readings_from_a_groups_statistics():
    frame = pd.DataFrame({"node_name": ["a"] * 3, "v": [0.0, 10.0, 20.0]})
    rows, _skipped = stats.group_spread(frame, "node_name", "v")

    assert rows[0]["lo"] == 10.0
    assert rows[0]["samples"] == 2


def test_group_order_by_name_is_the_reset():
    frame = _spread_frame()

    assert stats.group_order(frame, "node_name") == ["a", "b", "c"]
    assert stats.group_order(frame, "node_name", descending=True) == ["c", "b", "a"]


def test_group_order_by_a_metric_ranks_on_its_median():
    frame = _spread_frame()

    ascending = stats.group_order(frame, "node_name", "v")
    descending = stats.group_order(frame, "node_name", "v", descending=True)
    # b's median is 5 and a's is 20; c has none.
    assert ascending[:2] == ["b", "a"]
    assert descending[:2] == ["a", "b"]


def test_group_order_puts_the_groups_with_no_median_last():
    """They cannot be placed among the sorted ones without inventing a value,
    and dropping them would make the axis depend on the sort metric."""
    order = stats.group_order(_spread_frame(), "node_name", "v")

    assert order[-1] == "c"
    assert len(order) == 3


def test_arranged_follows_the_order_it_is_given():
    rows = [{"name": "a"}, {"name": "b"}, {"name": "c"}]

    assert [r["name"] for r in stats.arranged(rows, ["c", "a", "b"])] == [
        "c", "a", "b"
    ]


def test_arranged_keeps_a_group_the_order_does_not_name():
    """One order is built from one metric and applied to all of them, so a node
    present for this metric and absent from that one is normal -- a dead
    temperature sensor must not delete the node from its score chart."""
    rows = [{"name": "a"}, {"name": "z"}, {"name": "b"}]

    assert [r["name"] for r in stats.arranged(rows, ["b", "a"])] == ["b", "a", "z"]


def test_arranged_without_an_order_changes_nothing():
    rows = [{"name": "b"}, {"name": "a"}]

    assert [r["name"] for r in stats.arranged(rows, [])] == ["b", "a"]
