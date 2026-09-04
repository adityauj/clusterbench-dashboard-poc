"""AppTest-based integration tests for views/cluster.py.

The page that draws every node at once: one bar per node per metric, on an
axis wider than the page, in one order shared by all five charts. Run against
the real results.db (read-only); see tests/dbshapes.py for why nothing here is
hardcoded -- the node count in particular is a moving number, 991 on
multinode on 2026-08-18 and growing.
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

EXPECTED_CHARTS = len(metrics.METRICS)


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/cluster.py")
    at.run(timeout=60)
    return at


def _select(at, partition, benchmark):
    at.selectbox(key=filters.PARTITION_KEY).select(partition)
    at.run(timeout=90)
    at.selectbox(key=filters.BENCHMARK_KEY).select(benchmark)
    at.run(timeout=120)
    return at


def _sortable():
    """A (partition, benchmark) with several nodes and a metric read on more
    than one of them -- a one-node selection cannot show an order at all."""
    for partition in dbshapes.partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            frame = db.get_rows("no_cap", (partition,), (benchmark,))
            if frame.empty:
                continue
            for _label, column in metrics.METRICS:
                rows, _skipped = stats.group_spread(frame, "node_name", column)
                if len({row["value"] for row in rows}) > 1:
                    return partition, benchmark
    pytest.skip("no (partition, benchmark) in results.db has two nodes to order")


def _bars(at, index=0):
    """One chart's node names, in the order they are drawn."""
    spec = json.loads(at.get("plotly_chart")[index].proto.spec)
    return list(figures.trace_values(spec, "x")) or list(spec["data"][0]["x"])


def test_gate_message_when_nothing_is_selected():
    at = _run_app()

    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_a_full_selection_draws_one_chart_per_metric():
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS


def test_the_caption_counts_the_rows_and_the_nodes_it_drew():
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)
    frame = db.get_rows("no_cap", (partition,), (benchmark,))

    caption = at.caption[0].value
    assert f"{len(frame):,} rows" in caption
    assert f"{frame['node_name'].nunique():,} nodes" in caption


def test_the_page_opens_in_node_order_which_is_the_reset():
    """(Node name, Ascending) is the state the page has to open in: an
    untouched axis running backwards would read as a broken node ordering."""
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)

    assert at.selectbox(key="cluster_sort_by").value == "Node name"
    assert at.radio(key="cluster_sort_order").value == "Ascending"
    assert _bars(at) == sorted(_bars(at))


def test_sorting_by_a_metric_reorders_every_chart_on_the_page():
    """One shared order, not five independent sorts: reading down a column is
    how a reader asks whether the slow node is also the hot one."""
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)
    before = _bars(at)

    at.selectbox(key="cluster_sort_by").set_value("Benchmark Score")
    at.run(timeout=120)

    after = _bars(at)
    assert not at.exception
    assert after != before
    for index in range(1, EXPECTED_CHARTS):
        assert _bars(at, index) == after


def test_the_order_switch_reverses_the_axis():
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)
    ascending = _bars(at)

    at.radio(key="cluster_sort_order").set_value("Descending")
    at.run(timeout=120)

    assert not at.exception
    assert _bars(at) == list(reversed(ascending))


def test_selecting_bars_lists_their_nodes_and_nothing_selected_lists_none():
    """A click arrives as a selection written into the chart's own
    session-state key; AppTest has no click API for a Plotly chart."""
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)
    assert not [c.value for c in at.caption if "selected bars" in c.value]

    names = _bars(at)[:2]
    at.session_state[f"cluster_chart_{metrics.METRICS[0][1]}"] = {
        "selection": {"points": [{"x": name} for name in names]}
    }
    at.run(timeout=120)

    assert not at.exception
    headings = [c.value for c in at.caption if "selected bars" in c.value]
    assert headings == [f"{metrics.METRICS[0][0]} — selected bars · 2 nodes"]
    listed = [m.value for m in at.markdown if m.value.startswith("- ")]
    assert listed and all(name in listed[0] for name in names)


def test_a_metric_nobody_reported_is_still_a_chart_with_every_node_on_it():
    """Drawn flat at zero rather than dropped, so this chart's axis holds the
    same nodes as the one above it -- and the caption says how many."""
    partition, benchmark, label = dbshapes.combination_with_an_all_zero_metric(
        metrics.METRICS
    )
    at = _select(_run_app(), partition, benchmark)
    nodes = db.get_nodes("no_cap", (partition,), (benchmark,), singles_only=True)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS
    captions = [c.value for c in at.caption]
    assert any(
        f"reported no {label} reading" in caption and "drawn at zero" in caption
        for caption in captions
    )
    index = [lbl for lbl, _ in metrics.METRICS].index(label)
    assert len(_bars(at, index)) == len(nodes)


def test_hiding_zeros_drops_the_nodes_that_reported_nothing():
    partition, benchmark, label = dbshapes.combination_with_an_all_zero_metric(
        metrics.METRICS
    )
    at = _select(_run_app(), partition, benchmark)

    at.toggle(key=filters.SHOW_ZEROS_KEY).set_value(False)
    at.run(timeout=120)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        f"reported no {label} reading" in caption and "not drawn" in caption
        for caption in captions
    )
    index = [lbl for lbl, _ in metrics.METRICS].index(label)
    spec = json.loads(at.get("plotly_chart")[index].proto.spec)
    assert charts.NO_DATA_TEXT in [
        a.get("text") for a in spec["layout"].get("annotations", [])
    ]


def test_every_chart_can_be_selected_on():
    """The node panel hangs off a selection, so every chart has to be a widget
    -- one chart left in "ignore" mode would be silently unclickable."""
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)

    modes = [list(c.proto.selection_mode) for c in at.get("plotly_chart")]
    assert all(modes)
    assert len(modes) == EXPECTED_CHARTS


def test_zero_row_selection_shows_no_data_message():
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key=filters.DATE_FROM_KEY).set_value(datetime.date(2020, 1, 1))
    at.run(timeout=90)
    at.date_input(key=filters.DATE_TO_KEY).set_value(datetime.date(2020, 12, 31))
    at.run(timeout=90)

    assert at.date_input(key=filters.DATE_FROM_KEY).value == datetime.date(2020, 1, 1)
    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_warning():
    partition, benchmark = _sortable()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key=filters.DATE_FROM_KEY).set_value(datetime.date(2026, 1, 1))
    at.run(timeout=90)
    at.date_input(key=filters.DATE_TO_KEY).set_value(datetime.date(2025, 1, 1))
    at.run(timeout=90)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From must be on or before To."
    ]
