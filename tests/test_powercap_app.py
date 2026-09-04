"""AppTest-based integration tests for views/powercap.py.

The only page that reads the capped slice, and the only one that reads nothing
else: it used to fetch the uncapped runs as a second query and draw them as a
baseline, which was removed on 2026-08-08. What this file mostly pins is that
the sweep is grouped by a cap level that actually means something -- see
test_ambiguous_cap_rows_are_dropped_and_reported. Run against the real
results.db (read-only); see tests/dbshapes.py for why nothing here is
hardcoded.
"""
import datetime
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db
import dbshapes
import metrics
import stats

EXPECTED_CHARTS = len(metrics.METRICS)


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/powercap.py")
    at.run(timeout=60)
    return at


def _swept():
    """A (partition, benchmark) the power-cap sweep actually covers."""
    return dbshapes.combination(cap_mode="capped")


def _select(at, partition, benchmark):
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=60)
    assert at.selectbox(key="filter_partitions").value == partition

    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=60)
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    return at


def _figure(at, index):
    return json.loads(at.get("plotly_chart")[index].proto.spec)


def test_gate_message_until_partition_and_benchmark_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_the_option_lists_offer_only_what_the_sweep_covers():
    """This page reads the capped slice, so a partition that was never swept
    must not be offered -- picking one would leave the sweep half of the page
    empty with nothing to explain why."""
    at = _run_app()
    offered = at.selectbox(key="filter_partitions").options

    assert not at.exception
    assert offered == db.get_partitions("capped")
    uncapped_only = set(db.get_partitions("no_cap")) - set(offered)
    # The two slices differ somewhere, or this assertion proves nothing.
    assert uncapped_only


def test_a_full_selection_renders_one_violin_chart_per_metric():
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS


def test_every_violin_level_carries_its_own_trace():
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    spec = _figure(at, 0)
    order = spec["layout"]["xaxis"]["categoryarray"]
    assert len(spec["data"]) == len(order)
    assert all(trace["type"] == "violin" for trace in spec["data"])


def test_a_cap_level_the_new_selection_never_swept_is_dropped():
    """Arriving with a cap chosen for another partition. Streamlit would keep
    the stale value and the page would query for rows that cannot exist."""
    partition, benchmark = _swept()
    at = AppTest.from_file("../views/powercap.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    at.session_state["filter_power_caps"] = [-1]
    at.run(timeout=60)

    assert not at.exception
    assert at.session_state["filter_power_caps"] == []


def test_a_date_window_explains_that_the_sweep_carries_no_timestamps():
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=60)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=60)

    assert at.date_input(key="filter_date_from").value == datetime.date(2020, 1, 1)
    assert at.date_input(key="filter_date_to").value == datetime.date(2020, 12, 31)

    # Not "No data for this selection": every swept run whose cap level is
    # usable carries epoch_timestamp = 0, and db drops those as soon as either
    # bound is set -- so ANY date window empties this page, and a generic
    # message would send the reader hunting for a window that cannot exist.
    assert not at.exception
    assert [i.value for i in at.info] == []
    assert [w.value for w in at.warning] == [
        "No swept runs can be placed in a date window: the runs whose cap "
        "level is usable carry no timestamp (stored as 0), and a date filter "
        "excludes those. Clear both dates to see the sweep."
    ]


def test_from_after_to_shows_the_warning():
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=60)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=60)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From must be on or before To."
    ]


def test_shows_friendly_error_when_the_query_fails_after_filters_are_set(
    monkeypatch, tmp_path
):
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS

    db.get_rows.clear()
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(tmp_path / "does-not-exist.db"))
    at.run(timeout=60)

    assert not at.exception
    assert [e.value for e in at.error] == [
        "Couldn't read results.db, retry in a moment."
    ]
    assert at.selectbox(key="filter_partitions").value == partition
    assert [i.value for i in at.info] == []


def test_no_uncapped_level_appears_on_any_axis():
    """Every level on the axis is a cap that was actually set. The uncapped
    runs are a different question and were removed from this page."""
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    swept_caps = db.get_power_caps("capped", (partition,), (benchmark,))
    for index in range(EXPECTED_CHARTS):
        order = _figure(at, index)["layout"]["xaxis"].get("categoryarray")
        if order is None:
            continue
        assert set(order) <= set(swept_caps)
        # 0 is how the collector stores "no cap applied", and it must not be
        # drawn as though it were a 0 W setting either.
        assert 0 not in order


def test_the_page_issues_one_query_over_the_capped_slice_only():
    """A second query over the uncapped slice would put rows on the page that
    no cap level explains. Asserted by comparing the row count the page
    reports against the capped query alone."""
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    swept = db.get_rows("capped", (partition,), (benchmark,))
    kept, _dropped, _total = stats.unfanned(
        swept,
        ("partition", "benchmark_name", "job_id", "node_name", "gpu_id"),
        "gpu_power_cap",
    )
    assert f"{len(kept):,} rows" in [c.value for c in at.caption]

    uncapped = db.get_rows("no_cap", (partition,), (benchmark,))
    assert not uncapped.empty, "this selection has no uncapped rows to exclude"
    assert f"{len(swept) + len(uncapped):,} rows" not in [
        c.value for c in at.caption
    ]


def test_ambiguous_cap_rows_are_dropped_and_reported():
    """The bug this page was built on top of: 11,520 of 13,728 capped rows sat
    in (job, gpu) groups of 36 -- six cap levels crossed with six measurements
    -- so every level carried every measurement and all six violins came out
    identical, reading as "capping changes nothing".

    Found from the data, so it stops asserting the moment results.db is fixed
    upstream rather than failing.
    """
    partition, benchmark = _swept()
    swept = db.get_rows("capped", (partition,), (benchmark,))
    _kept, dropped, total = stats.unfanned(
        swept,
        ("partition", "benchmark_name", "job_id", "node_name", "gpu_id"),
        "gpu_power_cap",
    )
    if not dropped:
        pytest.skip("no run in this selection has an ambiguous cap level")

    at = _select(_run_app(), partition, benchmark)
    assert not at.exception
    assert (
        f"{dropped:,} of {total:,} rows dropped: their run holds more rows "
        "than cap levels, so the cap column does not say which measurement "
        "belongs to which cap."
    ) in [w.value for w in at.warning]
    # And the reader is told what that means, not just that rows went.
    assert any(
        "cross product" in c.value for c in at.caption
    )


def test_an_exclusion_that_empties_the_sweep_says_it_was_the_exclusion():
    """This page empties for three different reasons and each has its own
    message. Blaming an exclusion on the date window would send the reader to
    clear a filter they never set."""
    partition, benchmark = _swept()
    at = _select(_run_app(), partition, benchmark)

    swept = db.get_rows("capped", (partition,), (benchmark,))
    lowest = int(swept["job_id"].min())
    highest = int(swept["job_id"].max())

    at.text_input(key="filter_exclude_jobs").set_value(f"{lowest}-{highest}")
    at.run(timeout=60)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "Every swept run in this selection is in the excluded job ids. "
        "Clear the exclusion box to see the sweep."
    ]
