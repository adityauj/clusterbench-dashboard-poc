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
