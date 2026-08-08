"""AppTest-based integration tests for views/timeline.py.

Run against the real results.db (read-only) -- see tests/dbshapes.py for why
nothing here is hardcoded.
"""
import datetime
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import charts
import db
import dbshapes
import figures
import filters
import metrics
import stats

# The page draws a timeline and a ranking for each metric, in that order, so
# an even index is a timeline and an odd one the ranking beside it.
CHARTS_PER_METRIC = 2
EXPECTED_CHARTS = CHARTS_PER_METRIC * len(metrics.METRICS)
RANKED_METRIC = metrics.METRICS[0][1]


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/timeline.py")
    at.run(timeout=60)
    return at


def _rankable():
    """A (partition, benchmark) whose first metric actually produces a ranking.

    A combination where every node has fewer than MIN_RANK_SAMPLES readings
    ranks nobody -- correct behaviour, but useless for asserting that a
    ranking has bars in it. Found rather than named: which combinations are
    deeply sampled changes as the cluster is re-benchmarked.
    """
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            frame = db.get_rows("no_cap", (partition,), (benchmark,))
            if frame.empty:
                continue
            ranked, _skipped = stats.rank_by_fluctuation(
                frame, "node_name", RANKED_METRIC, filters.TOP_X_MAX
            )
            if len(ranked) >= 2:
                return partition, benchmark
    pytest.skip(
        "no (partition, benchmark) in results.db has two nodes with enough "
        "readings to rank"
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


def _ranking_names(at, metric_index=0):
    """The node names on a ranking's bars, top of the chart first.

    build_ranking reverses its input so the widest entry draws at the top, so
    the y array runs bottom-up and is reversed back here.
    """
    spec = _figure(at, metric_index * CHARTS_PER_METRIC + 1)
    if not spec["data"]:
        return []
    return list(reversed(spec["data"][0]["y"]))


def test_gate_message_until_partition_and_benchmark_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_a_full_selection_renders_a_timeline_and_a_ranking_per_metric():
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS


def test_only_the_ranking_charts_accept_a_click():
    """The handoff hangs off the ranking bars alone. A timeline in selection
    mode would make a stray drag over the lines navigate away."""
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    modes = [list(c.proto.selection_mode) for c in at.get("plotly_chart")]
    assert all(mode == [] for mode in modes[0::CHARTS_PER_METRIC])
    assert all(mode != [] for mode in modes[1::CHARTS_PER_METRIC])


def test_the_ranking_is_capped_by_the_top_x_count():
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    at.number_input(key="filter_top_x").set_value(2)
    at.run(timeout=60)

    assert not at.exception
    assert at.number_input(key="filter_top_x").value == 2
    assert len(_ranking_names(at)) <= 2


def test_raising_top_x_shows_more_nodes():
    """Two counts compared rather than one asserted, so the test cannot pass
    against a page that ignores the control and always draws the same bars."""
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    at.number_input(key="filter_top_x").set_value(1)
    at.run(timeout=60)
    few = _ranking_names(at)

    at.number_input(key="filter_top_x").set_value(5)
    at.run(timeout=60)
    many = _ranking_names(at)

    assert not at.exception
    assert len(few) == 1
    assert len(many) > len(few)
    # The widest swing does not change when the cut moves, so the shorter
    # ranking must be a prefix of the longer one.
    assert many[:len(few)] == few


def test_the_ranking_order_matches_the_statistic():
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    frame = db.get_rows("no_cap", (partition,), (benchmark,))
    expected, _skipped = stats.rank_by_fluctuation(
        frame, "node_name", RANKED_METRIC, filters.TOP_X_DEFAULT
    )
    assert _ranking_names(at) == [entry["name"] for entry in expected]


def test_the_timeline_draws_exactly_the_ranked_nodes():
    """The two panels are one reading: the lines are the bars, over time."""
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    timeline = _figure(at, 0)
    drawn = [trace.get("name") for trace in timeline["data"]]
    assert drawn == _ranking_names(at)


def test_nodes_with_too_few_readings_are_counted_rather_than_ranked():
    """A single reading fluctuates by 0%, which would sort it to the calm end
    of a ranking of instability. Found from the data rather than named."""
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            frame = db.get_rows("no_cap", (partition,), (benchmark,))
            if frame.empty:
                continue
            _ranked, skipped = stats.rank_by_fluctuation(
                frame, "node_name", RANKED_METRIC, filters.TOP_X_DEFAULT
            )
            if skipped:
                at = _select(_run_app(), partition, benchmark)
                assert not at.exception
                expected = (
                    f"{skipped:,} nodes not ranked — fewer than "
                    f"{stats.MIN_RANK_SAMPLES} readings, which is too few "
                    "for a spread."
                )
                assert expected in [c.value for c in at.caption]
                return
    pytest.skip(
        "every node in results.db has at least "
        f"{stats.MIN_RANK_SAMPLES} readings for {RANKED_METRIC}"
    )


def test_a_metric_nobody_can_be_ranked_on_still_keeps_its_panels():
    """A missing panel and a broken one look identical on screen, so an
    unrankable metric renders an empty labelled chart rather than nothing."""
    partition, benchmark, _label = dbshapes.combination_with_an_all_zero_metric(
        metrics.METRICS
    )
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS
    specs = [_figure(at, i) for i in range(EXPECTED_CHARTS)]
    assert any(
        charts.NO_DATA_TEXT in [a.get("text") for a in s["layout"].get("annotations", [])]
        for s in specs
    )


def test_clicking_a_bar_seeds_that_node_for_the_node_page():
    """The handoff, minus the navigation itself.

    A click arrives as a selection written into the chart's own session-state
    key, which is what is injected here -- AppTest has no click API for a
    Plotly chart. st.switch_page then raises in this suite and only in this
    suite: AppTest.from_file makes views/timeline.py the *main* script, so
    "views/node.py" resolves relative to views/ rather than to the repo root.
    Under the real app.py it resolves correctly, which test_app.py proves by
    reaching every page through st.navigation.

    So what is asserted here is the part that is real either way: the click
    was decoded and the node was written where the Node page reads it.
    """
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)
    target = _ranking_names(at)[0]

    at.session_state[f"ranking_{RANKED_METRIC}"] = {
        "selection": {"points": [{"y": target, "x": 1.0}]}
    }
    at.run(timeout=60)

    assert at.session_state[filters.NODE_KEY] == target
    assert at.session_state["timeline_handled_clicks"] == {
        f"ranking_{RANKED_METRIC}": target
    }


def test_a_rerun_that_is_not_a_click_seeds_nothing():
    """An empty selection is the normal state on every rerun, so the handoff
    must not fire on one."""
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    at.run(timeout=60)

    assert not at.exception
    assert filters.NODE_KEY not in at.session_state


def test_the_row_and_node_caption_matches_the_data():
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    df = db.get_rows("no_cap", (partition,), (benchmark,))
    expected = (
        f"{len(df):,} rows · {df['node_name'].nunique():,} nodes · "
        "click a bar to open that node"
    )
    assert expected in [c.value for c in at.caption]


def test_an_empty_date_window_shows_the_no_data_message():
    partition, benchmark = _rankable()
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
    partition, benchmark = _rankable()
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
    partition, benchmark = _rankable()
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


def test_the_fluctuation_axis_is_the_same_on_every_metric():
    """The point of pinning it: a bar's width means one thing across all five
    rankings, so a jittery Power Draw can be weighed against a jittery
    Temperature."""
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    ranges = []
    for index in range(len(metrics.METRICS)):
        spec = _figure(at, index * CHARTS_PER_METRIC + 1)
        # A metric nobody can be ranked on renders an empty labelled panel,
        # which has no value axis to pin. Those are covered by their own test;
        # what matters here is that every ranking that does have bars agrees.
        if not spec["data"]:
            continue
        ranges.append(tuple(spec["layout"]["xaxis"]["range"]))

    assert ranges, "no metric produced a ranking to compare"
    assert set(ranges) == {(0, charts.FLUCTUATION_AXIS_MAX)}


def _metric_with_a_bar_past_the_axis():
    """A (partition, benchmark, metric index) whose top bar exceeds the axis.

    Fluctuation is a percentage of the node's own median, so a near-zero
    median sends it far past 100 -- 1.3e13% on 2026-08-07. Found rather than
    named, because which node has a near-zero median changes with the data.
    """
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            frame = db.get_rows("no_cap", (partition,), (benchmark,))
            if frame.empty:
                continue
            for index, (_label, column) in enumerate(metrics.METRICS):
                ranked, _skipped = stats.rank_by_fluctuation(
                    frame, "node_name", column, filters.TOP_X_DEFAULT
                )
                if any(
                    entry["value"] > charts.FLUCTUATION_AXIS_MAX
                    for entry in ranked
                ):
                    return partition, benchmark, index, ranked
    pytest.skip(
        "no node in results.db fluctuates past "
        f"{charts.FLUCTUATION_AXIS_MAX}%, so clipping cannot be observed"
    )


def test_a_bar_past_the_axis_is_counted_rather_than_silently_pinned():
    """A shared axis is only honest if the bars it cannot contain are named --
    a bar drawn to the edge would otherwise read as "exactly at the maximum"."""
    partition, benchmark, index, ranked = _metric_with_a_bar_past_the_axis()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    clipped = [
        entry for entry in ranked
        if entry["value"] > charts.FLUCTUATION_AXIS_MAX
    ]
    widest = max(entry["value"] for entry in clipped)
    assert (
        f"{len(clipped):,} of {len(ranked):,} bars run past "
        f"{charts.FLUCTUATION_AXIS_MAX}% and are drawn to the edge — "
        f"the widest is {widest:,.0f}%."
    ) in [c.value for c in at.caption]

    # The bar itself stops at the axis, but the hover still reports the truth.
    spec = _figure(at, index * CHARTS_PER_METRIC + 1)
    drawn = figures.trace_values(spec, "x")
    assert max(drawn) == charts.FLUCTUATION_AXIS_MAX
    assert any(row[1] > charts.FLUCTUATION_AXIS_MAX for row in spec["data"][0]["customdata"])


def test_a_selection_on_every_ranking_can_be_handled_at_once():
    """Regression: the handled-click marker used to be one (chart, node) tuple
    for the whole page, but there are five rankings and each keeps its own
    Plotly selection. A single tuple can only ever match one of them, so with
    two charts selected the other always looked unhandled and navigated -- and
    the reader ping-ponged between two nodes, unable to stay on Timeline at
    all.

    Asserted by handing the page a state it can only sit still in if the marker
    is per-chart: every ranking holding a selection, and every one of those
    already recorded as handled. st.switch_page raises in this suite (see
    test_clicking_a_bar_seeds_that_node_for_the_node_page), so "did it try to
    navigate" is observable as at.exception -- and under the single-tuple bug
    it navigated here every time.

    Note this cannot be driven by clicking twice across two runs: switch_page
    aborts the script, so the later rankings never render and Streamlit
    discards their selections. The real app navigates for real and keeps them.
    """
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    selected = {
        f"ranking_{column}": _ranking_names(at, index)[0]
        for index, (_label, column) in enumerate(metrics.METRICS)
        if _ranking_names(at, index)
    }
    if len(selected) < 2:
        pytest.skip("this selection ranks nobody on two different metrics")

    at = AppTest.from_file("../views/timeline.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    for chart_key, node in selected.items():
        at.session_state[chart_key] = {
            "selection": {"points": [{"y": node, "x": 1.0}]}
        }
    at.session_state["timeline_handled_clicks"] = dict(selected)
    at.run(timeout=60)

    assert not at.exception, (
        "the page navigated away with every selection already handled"
    )
    assert at.session_state["timeline_handled_clicks"] == selected
    # And it really did render, rather than passing by never reaching the loop.
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS


def test_an_unhandled_selection_on_a_later_ranking_still_navigates():
    """The other half: the per-chart marker must not become a blanket "already
    navigated once" flag. A fresh click on a ranking whose entry is absent has
    to be acted on even when another chart's click is recorded.
    """
    partition, benchmark = _rankable()
    at = _select(_run_app(), partition, benchmark)

    selected = {
        f"ranking_{column}": _ranking_names(at, index)[0]
        for index, (_label, column) in enumerate(metrics.METRICS)
        if _ranking_names(at, index)
    }
    if len(selected) < 2:
        pytest.skip("this selection ranks nobody on two different metrics")

    keys = list(selected)
    at = AppTest.from_file("../views/timeline.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    at.session_state[keys[1]] = {
        "selection": {"points": [{"y": selected[keys[1]], "x": 1.0}]}
    }
    # The FIRST chart's click is already recorded; the second's is not.
    at.session_state["timeline_handled_clicks"] = {keys[0]: selected[keys[0]]}
    at.run(timeout=60)

    assert at.session_state[filters.NODE_KEY] == selected[keys[1]]
    assert at.session_state["timeline_handled_clicks"] == {
        keys[0]: selected[keys[0]],
        keys[1]: selected[keys[1]],
    }
