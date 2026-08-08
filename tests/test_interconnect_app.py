"""AppTest-based integration tests for views/interconnect.py.

The page that finds its own subject matter: pairs_only restricts its option
lists to rows naming two nodes, so the benchmark it is really about is never
written down. Run against the real results.db (read-only); see
tests/dbshapes.py for why nothing here is hardcoded.
"""
import datetime
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import charts
import db
import dbshapes
import filters
import metrics
import pairs
import stats

# One link ranking and one node ranking per metric, in that order.
CHARTS_PER_METRIC = 2
EXPECTED_CHARTS = CHARTS_PER_METRIC * len(metrics.METRICS)


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/interconnect.py")
    at.run(timeout=60)
    return at


def _linked():
    """A (partition, benchmark) that measured links, with more than one of
    them -- a single-link partition cannot show a ranking narrowing."""
    for partition in dbshapes.partitions(pairs_only=True):
        for benchmark in db.get_benchmarks("no_cap", (partition,), True):
            frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
            if frame[pairs.LINK].nunique() > 1:
                return partition, benchmark
    pytest.skip("no partition in results.db has more than one measured link")


def _rankable():
    """(partition, benchmark, metric_index) where that metric ranks two links.

    Distinct from _linked because measuring a link does not mean reading every
    metric on it: on 2026-08-07 temperature_c was zero on every pair row in
    every partition, and benchmark_score was zero on every one of a100's. A
    test that assumed metrics.METRICS[0] always ranks would assert over an
    empty ranking and pass vacuously, so the metric is found here rather than
    assumed -- and returned by index, since the chart position depends on it.
    """
    for partition in dbshapes.partitions(pairs_only=True):
        for benchmark in db.get_benchmarks("no_cap", (partition,), True):
            frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
            if frame.empty:
                continue
            for index, (_label, column) in enumerate(metrics.METRICS):
                ranked, _skipped, reference = stats.rank_by_deviation(
                    frame, pairs.LINK, column, filters.TOP_X_MAX
                )
                if reference is not None and len(ranked) > 1:
                    return partition, benchmark, index
    pytest.skip(
        "no (partition, benchmark) in results.db has a metric read on more "
        "than one link"
    )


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


def _bars(at, index):
    """The category labels on one ranking, widest first (build_ranking
    reverses its input so the widest draws at the top)."""
    spec = _figure(at, index)
    if not spec["data"]:
        return []
    return list(reversed(spec["data"][0]["y"]))


def test_gate_message_until_partition_and_benchmark_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_only_partitions_that_measured_a_link_are_offered():
    """How the page finds its subject matter without naming a benchmark. A
    partition that never ran one would otherwise offer an empty page."""
    at = _run_app()
    offered = at.selectbox(key="filter_partitions").options

    assert not at.exception
    assert offered == db.get_partitions("no_cap", pairs_only=True)
    # Strictly fewer than the unrestricted list, or the flag does nothing.
    assert set(offered) < set(db.get_partitions("no_cap"))


def test_only_benchmarks_that_measured_a_link_are_offered():
    partition, _benchmark = _linked()
    at = _run_app()
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=60)

    offered = at.selectbox(key="filter_benchmarks").options
    assert offered == db.get_benchmarks("no_cap", (partition,), True)
    assert set(offered) < set(db.get_benchmarks("no_cap", (partition,)))


def test_a_full_selection_renders_a_link_and_a_node_ranking_per_metric():
    partition, benchmark = _linked()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS


def test_the_caption_counts_links_rather_than_rows():
    """A link is measured up to five times, so a row count would invite the
    reader to expect one bar per row."""
    partition, benchmark = _linked()
    at = _select(_run_app(), partition, benchmark)

    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    expected = (
        f"{len(frame):,} rows · {frame[pairs.LINK].nunique():,} links · "
        "ranked by distance from the selection median"
    )
    assert expected in [c.value for c in at.caption]


def test_the_link_bars_name_both_endpoints():
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    link_bars = _bars(at, index * CHARTS_PER_METRIC)
    assert link_bars
    for label in link_bars:
        assert pairs.LINK_JOINER in label


def test_the_node_bars_name_one_node_each():
    """The roll-up counts each row at both of its ends, so its categories are
    single nodes, not links."""
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    node_bars = _bars(at, index * CHARTS_PER_METRIC + 1)
    assert node_bars
    for label in node_bars:
        assert pairs.LINK_JOINER not in label


def test_a_node_appears_in_the_roll_up_from_either_end_of_its_links():
    """Rolling up by the first endpoint alone would score whichever node was
    stored second on none of its links."""
    partition, benchmark = _linked()
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    rolled = pairs.endpoints(frame, metrics.METRICS[0][1])
    assert len(rolled) == 2 * len(frame)
    assert set(rolled["node"]) == set(frame[pairs.NODE_A]) | set(frame[pairs.NODE_B])


def test_the_rankings_are_capped_by_the_top_x_count():
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    at.number_input(key="filter_top_x").set_value(3)
    at.run(timeout=60)

    assert not at.exception
    assert at.number_input(key="filter_top_x").value == 3
    assert len(_bars(at, index * CHARTS_PER_METRIC)) <= 3
    assert len(_bars(at, index * CHARTS_PER_METRIC + 1)) <= 3


def test_raising_top_x_shows_more_links():
    """Two counts compared rather than one asserted, so the test cannot pass
    against a page that ignores the control."""
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    at.number_input(key="filter_top_x").set_value(1)
    at.run(timeout=60)
    few = _bars(at, index * CHARTS_PER_METRIC)

    at.number_input(key="filter_top_x").set_value(4)
    at.run(timeout=60)
    many = _bars(at, index * CHARTS_PER_METRIC)

    assert not at.exception
    assert len(few) == 1
    assert len(many) > len(few)
    # The furthest-out link does not change when the cut moves, so the
    # shorter ranking must be a prefix of the longer one.
    assert many[:len(few)] == few


def test_the_link_ranking_order_matches_the_statistic():
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    expected, _skipped, _reference = stats.rank_by_deviation(
        frame, pairs.LINK, metrics.METRICS[index][1], filters.TOP_X_DEFAULT
    )
    assert _bars(at, index * CHARTS_PER_METRIC) == [
        entry["name"] for entry in expected
    ]


def test_the_bars_keep_the_sign_even_though_the_sort_ignores_it():
    """The metric list has no shared polarity, so the ranking is by distance
    while each bar still shows which way it is unusual."""
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    labels = _figure(at, index * CHARTS_PER_METRIC)["data"][0]["text"]
    assert labels
    assert all(label.startswith(("+", "-")) for label in labels)


def test_the_caption_reports_the_median_the_bars_are_measured_against():
    partition, benchmark, index = _rankable()
    at = _select(_run_app(), partition, benchmark)

    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    label, column = metrics.METRICS[index]
    _ranked, _skipped, reference = stats.rank_by_deviation(
        frame, pairs.LINK, column, filters.TOP_X_DEFAULT
    )
    unit = metrics.UNITS[column]
    suffix = f" {unit}" if unit else ""
    assert (
        f"{label}: selection median {reference:,.1f}{suffix} — "
        "bars show each link's and node's distance from it."
    ) in [c.value for c in at.caption]


def test_a_metric_with_no_readings_says_so_and_keeps_its_panels():
    """temperature_c reads zero on every pair row in every partition, so this
    is the normal case for it rather than an exotic one."""
    partition, benchmark = _linked()
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    dead = [
        label for label, column in metrics.METRICS
        if stats.metric_stats(frame[column].to_numpy())["median"] is None
    ]
    if not dead:
        pytest.skip("every metric has a reading for this selection")

    at = _select(_run_app(), partition, benchmark)
    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS

    captions = [c.value for c in at.caption]
    for label in dead:
        assert f"No readings for {label} in this selection." in captions

    index = [label for label, _ in metrics.METRICS].index(dead[0])
    spec = _figure(at, index * CHARTS_PER_METRIC)
    assert [a["text"] for a in spec["layout"]["annotations"]] == [
        charts.NO_DATA_TEXT
    ]


def test_an_empty_date_window_shows_the_no_data_message():
    partition, benchmark = _linked()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=60)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=60)

    assert at.date_input(key="filter_date_from").value == datetime.date(2020, 1, 1)
    assert at.date_input(key="filter_date_to").value == datetime.date(2020, 12, 31)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_the_warning():
    partition, benchmark = _linked()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=60)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=60)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]


def test_shows_friendly_error_when_the_query_fails_after_filters_are_set(
    monkeypatch, tmp_path
):
    partition, benchmark = _linked()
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


def test_this_page_has_no_zero_toggle():
    """Deliberate, not an omission. Every chart here is a ranking of medians
    and deviations -- statistics, which have always excluded zeros -- so a
    "Show zeros" switch would be a control that visibly does nothing."""
    partition, benchmark = _linked()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert [t.label for t in at.toggle] == []
