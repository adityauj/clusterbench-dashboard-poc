"""AppTest-based integration tests for views/heatmap.py.

The link matrix: one cell per measured pair, node_a across and node_b down.
Like Interconnect it finds its own subject matter through pairs_only, so the
benchmark it is really about is never written down here either. Run against the
real results.db (read-only); see tests/dbshapes.py.

The thing these tests pin hardest is that the emptiness is reported. This grid
is sparse by nature -- 290 links over a 217x219 grid on cpu/OSU on 2026-08-18,
0.51% filled -- and a reader who cannot see that number has no way to tell a
mostly-empty matrix from a mostly-broken page.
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

EXPECTED_CHARTS = len(metrics.METRICS)


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/heatmap.py")
    at.run(timeout=60)
    return at


def _select(at, partition, benchmark):
    at.selectbox(key=filters.PARTITION_KEY).select(partition)
    at.run(timeout=90)
    at.selectbox(key=filters.BENCHMARK_KEY).select(benchmark)
    at.run(timeout=120)
    return at


def _measured():
    """A (partition, benchmark) with a metric read on at least one link."""
    for partition in dbshapes.partitions(pairs_only=True):
        for benchmark in db.get_benchmarks("no_cap", (partition,), True):
            frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
            if frame.empty:
                continue
            for index, (_label, column) in enumerate(metrics.METRICS):
                _x, _y, _z, filled = pairs.matrix(frame, column)
                if filled:
                    return partition, benchmark, index
    pytest.skip("no link in results.db has a metric read on it")


def test_gate_message_when_nothing_is_selected():
    at = _run_app()

    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_only_the_partitions_that_measured_a_link_are_offered():
    """pairs_only, so the page offers exactly what measured a link and names
    no benchmark of its own."""
    at = _run_app()

    assert at.selectbox(key=filters.PARTITION_KEY).options == dbshapes.partitions(
        pairs_only=True
    )


def test_a_full_selection_draws_one_matrix_per_metric():
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_CHARTS
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert spec["data"][0]["type"] == "heatmap"


def test_the_caption_counts_the_links_it_drew():
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))

    caption = at.caption[0].value
    assert f"{len(frame):,} rows" in caption
    assert f"{frame[pairs.LINK].nunique():,} links" in caption


def test_every_drawn_matrix_states_how_much_of_it_is_filled():
    """The emptiness is the finding, not a rendering fault, so it is said out
    loud on the panel rather than left for the reader to infer."""
    partition, benchmark, index = _measured()
    at = _select(_run_app(), partition, benchmark)
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    x_labels, y_labels, _z, filled = pairs.matrix(
        frame, metrics.METRICS[index][1]
    )

    captions = [c.value for c in at.caption]
    assert any(
        f"{filled:,} of {len(x_labels) * len(y_labels):,} cells measured" in c
        and f"{len(x_labels):,} × {len(y_labels):,} grid" in c
        for c in captions
    )


def test_a_metric_no_link_reported_says_so_instead_of_drawing_zeros():
    """The normal case for some metrics: temperature_c read 0 on every pair row
    in every partition on 2026-08-18. An empty grid means "not measured"; a
    grid of zeros would mean "measured 0"."""
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))

    empty = [
        (index, label) for index, (label, column) in enumerate(metrics.METRICS)
        if not pairs.matrix(frame, column)[3]
    ]
    if not empty:
        pytest.skip("every metric was read on a link in this selection")

    index, label = empty[0]
    captions = [c.value for c in at.caption]
    assert any(f"No {label} readings for this selection" in c for c in captions)
    spec = json.loads(at.get("plotly_chart")[index].proto.spec)
    assert any(
        charts.NO_DATA_TEXT in a.get("text", "")
        for a in spec["layout"].get("annotations", [])
    )


def test_a_grid_too_wide_to_label_says_where_the_names_are():
    partition, benchmark, index = _measured()
    at = _select(_run_app(), partition, benchmark)
    frame = pairs.split(db.get_rows("no_cap", (partition,), (benchmark,)))
    x_labels, y_labels, _z, _filled = pairs.matrix(
        frame, metrics.METRICS[index][1]
    )

    spec = json.loads(at.get("plotly_chart")[index].proto.spec)
    labelled = spec["layout"]["xaxis"].get("showticklabels")
    captions = [c.value for c in at.caption]
    if max(len(x_labels), len(y_labels)) > charts.HEATMAP_TICK_LIMIT:
        assert labelled is False
        assert any("Axis names are in the hover" in c for c in captions)
    else:
        assert labelled is not False


def test_the_page_offers_no_top_x_and_no_zero_toggle():
    """A matrix is not a ranking, so there is nothing to take the top of; and
    every cell is a median, which has always excluded the readings that were
    never taken -- the switch would visibly do nothing."""
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)

    assert not at.get("number_input")
    assert not at.toggle


def test_from_after_to_shows_warning():
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key=filters.DATE_FROM_KEY).set_value(datetime.date(2026, 1, 1))
    at.run(timeout=90)
    at.date_input(key=filters.DATE_TO_KEY).set_value(datetime.date(2025, 1, 1))
    at.run(timeout=90)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From must be on or before To."
    ]


def test_zero_row_selection_shows_no_data_message():
    partition, benchmark, _index = _measured()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key=filters.DATE_FROM_KEY).set_value(datetime.date(2020, 1, 1))
    at.run(timeout=90)
    at.date_input(key=filters.DATE_TO_KEY).set_value(datetime.date(2020, 12, 31))
    at.run(timeout=90)

    assert at.date_input(key=filters.DATE_TO_KEY).value == datetime.date(2020, 12, 31)
    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]
