"""AppTest-based integration tests for views/correlation.py.

Run against the real results.db (read-only), so every assertion is
structural -- see tests/dbshapes.py for why nothing here is hardcoded.
"""
import datetime
import itertools
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import charts
import db
import dbshapes
import figures
import stats
import metrics

METRIC_LIST = metrics.METRICS + [metrics.UPTIME]
EXPECTED_PANELS = 1 + len(list(itertools.combinations(METRIC_LIST, 2)))

# Written out rather than imported from views/correlation.py -- a page module
# is a Streamlit script and executes its whole body on import, so its
# constants are not reachable from here. This is the requirement itself
# ("two to a row"), not a mirror of the constant that implements it.
PANELS_PER_ROW = 2


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/correlation.py")
    at.run(timeout=60)
    return at


def _select(at, partition, benchmark):
    """Partition then benchmark, one rerun each.

    Each is pinned because .set_value() on a value absent from the widget's
    options is a silent no-op in AppTest, which would leave a later assertion
    failing for a reason that never raised.
    """
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=60)
    assert at.selectbox(key="filter_partitions").value == partition

    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=60)
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    return at


def _figure(at, index):
    """One rendered figure's spec. AppTest cannot return a Plotly figure
    through .value -- chart elements are not stateful widgets -- but the
    element proto carries the spec as JSON. On this pinned Streamlit (1.61.0)
    that JSON lives directly on `proto.spec`."""
    return json.loads(at.get("plotly_chart")[index].proto.spec)


def test_gate_message_until_partition_and_benchmark_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_the_node_filter_does_not_gate_the_page():
    """Unlike the Node page, a node here is a refinement of the population,
    not a requirement -- the whole partition is the default view."""
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert [i.value for i in at.info] == []
    assert at.multiselect(key="filter_nodes").value == []


def test_a_full_selection_renders_the_heatmap_and_every_scatter_panel():
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    assert len(at.get("plotly_chart")) == EXPECTED_PANELS


def test_the_heatmap_covers_all_six_metrics_including_uptime():
    """Uptime is appended by this page alone -- it is a property of the node
    rather than a result of the benchmark, which is why metrics.py exports it
    apart from METRICS."""
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    heatmap = _figure(at, 0)["data"][0]
    assert heatmap["type"] == "heatmap"
    assert heatmap["x"] == [label for label, _ in METRIC_LIST]
    assert metrics.UPTIME[0] in heatmap["x"]


def test_the_heatmap_scale_spans_the_whole_range_of_a_correlation():
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    heatmap = _figure(at, 0)["data"][0]
    assert (heatmap["zmin"], heatmap["zmid"], heatmap["zmax"]) == (-1, 0, 1)


def test_a_metric_with_no_readings_is_named_once_at_the_top():
    """Whole metrics read zero for whole (partition, benchmark) combinations
    here, so this caption is the normal case rather than an alarm."""
    partition, benchmark, label = dbshapes.combination_with_an_all_zero_metric(
        METRIC_LIST
    )
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        c.startswith("No readings for") and label in c for c in captions
    )


def test_a_metric_with_no_readings_leaves_its_heatmap_cells_labelled():
    """The cells that need an explanation must not be the only blank ones."""
    partition, benchmark, label = dbshapes.combination_with_an_all_zero_metric(
        METRIC_LIST
    )
    at = _select(_run_app(), partition, benchmark)

    spec = _figure(at, 0)
    texts = [a.get("text") for a in spec["layout"]["annotations"]]
    assert charts.NO_DATA_TEXT in texts
    # One whole row and one whole column of the matrix, minus the shared
    # diagonal cell counted twice.
    assert texts.count(charts.NO_DATA_TEXT) >= 2 * len(METRIC_LIST) - 1


def test_the_row_count_caption_matches_the_data():
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    df = db.get_rows("no_cap", (partition,), (benchmark,))
    assert f"{len(df):,} rows" in [c.value for c in at.caption]


def test_choosing_nodes_narrows_the_rows_the_page_reads():
    partition, benchmark = dbshapes.combination(min_nodes=2)
    nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
    at = _select(_run_app(), partition, benchmark)

    everything = db.get_rows("no_cap", (partition,), (benchmark,))
    at.multiselect(key="filter_nodes").set_value([nodes[0]])
    at.run(timeout=60)

    assert not at.exception
    assert at.multiselect(key="filter_nodes").value == [nodes[0]]
    narrowed = db.get_rows("no_cap", (partition,), (benchmark,), nodes=(nodes[0],))
    assert len(narrowed) < len(everything)
    assert f"{len(narrowed):,} rows" in [c.value for c in at.caption]


def test_an_empty_date_window_shows_the_no_data_message():
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=60)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=60)

    # st.date_input has no min_value here, so Streamlit's floor is today minus
    # ten years and it slides forward. A date below it is coerced to None with
    # no exception, which would leave this asserting the right message for the
    # wrong reason.
    assert at.date_input(key="filter_date_from").value == datetime.date(2020, 1, 1)
    assert at.date_input(key="filter_date_to").value == datetime.date(2020, 12, 31)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_the_warning():
    partition, benchmark = dbshapes.combination()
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
    """This page's own `except duckdb.Error`, distinct from filters.py's.
    Filters are set against a working DB first so the option lookups stay
    cache hits; only get_rows's cache is cleared, so it is specifically the
    page's query that hits the broken path."""
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)
    assert len(at.get("plotly_chart")) == EXPECTED_PANELS

    db.get_rows.clear()
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(tmp_path / "does-not-exist.db"))
    at.run(timeout=60)

    assert not at.exception
    assert [e.value for e in at.error] == [
        "Couldn't read results.db, retry in a moment."
    ]
    # The page's branch and the filter bar's emit byte-identical copy. The
    # filters still holding their values, with no gate message showing, is
    # what pins that the page got past is_ready to its own query.
    assert at.selectbox(key="filter_partitions").value == partition
    assert [i.value for i in at.info] == []


def _scatter_grid(at):
    """The column row the scatter panels are laid into.

    Found by looking for a column container that actually holds charts: the
    filter bar is a column container too, and matching on the block type
    alone picks it up and reports the wrong width.
    """
    grids = []
    for block in at.main.children.values():
        columns = [
            child for child in getattr(block, "children", {}).values()
            if getattr(child, "type", None) == "column"
        ]
        if columns and any(
            getattr(element, "type", None) == "plotly_chart"
            for column in columns
            for element in column.children.values()
        ):
            grids.append(columns)
    assert len(grids) == 1, f"expected one chart grid, found {len(grids)}"
    return grids[0]


def test_the_panels_are_laid_out_two_to_a_row():
    """A triangular grid grouped each row by its x-axis metric, which read
    well in principle and badly in practice: five panels across a page left
    each too narrow to see the cloud in. Panel size wins.

    Asserted on the layout tree, because the flat chart list cannot tell one
    row of five from five rows of one.
    """
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    assert not at.exception
    columns = _scatter_grid(at)
    assert len(columns) == PANELS_PER_ROW

    panels = EXPECTED_PANELS - 1  # the heatmap sits above the grid
    # Charts only: each column also holds the per-panel zero-disclosure
    # captions, so a raw child count is roughly double the panel count.
    drawn = [
        sum(
            1 for element in column.children.values()
            if getattr(element, "type", None) == "plotly_chart"
        )
        for column in columns
    ]
    assert sum(drawn) == panels
    # Filled left to right, so the columns differ by at most one.
    assert max(drawn) - min(drawn) <= 1


def test_every_metric_pair_gets_exactly_one_panel():
    """Coverage rather than order: Streamlit fills one column fully before the
    next, so the flat element list is column-major and is not the order the
    panels are read in. What must hold is that all fifteen pairs are present
    and none is drawn twice.
    """
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    columns = [column for _label, column in METRIC_LIST]
    expected = {
        f"scatter_{x_col}_{y_col}"
        for i, x_col in enumerate(columns[:-1])
        for y_col in columns[i + 1:]
    }
    # A chart's proto id is "$$ID-<hash>-<key>"; the key carries the pair.
    keys = [
        chart.proto.id.split("-", 2)[2] for chart in at.get("plotly_chart")
    ][1:]  # skip the heatmap

    assert len(keys) == len(expected)
    assert set(keys) == expected


def test_every_panel_carries_a_fitted_line_where_one_exists():
    """The line r is the standardised slope of. A panel showing one without
    the other asks the reader to imagine the fit."""
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    fitted = 0
    for index in range(1, EXPECTED_PANELS):
        spec = _figure(at, index)
        lines = [t for t in spec["data"] if t.get("mode") == "lines"]
        assert len(lines) <= 1
        fitted += len(lines)
    assert fitted, "no panel in this selection drew a fit"


def test_hiding_zeros_changes_what_the_panels_draw():
    """Two states compared rather than one asserted, so the test cannot pass
    against a page that ignores the toggle."""
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    def point_counts():
        counts = []
        for index in range(1, EXPECTED_PANELS):
            data = _figure(at, index)["data"]
            markers = [t for t in data if t.get("mode") == "markers"]
            counts.append(len(figures.values(markers[0]["x"])) if markers else 0)
        return counts

    # A drop is only observable where the thinning cap is not already flattening
    # both counts to SCATTER_POINT_LIMIT. Worked out from the data rather than
    # assumed, because row counts grow: today's widest selection is under the
    # cap, tomorrow's may not be, and the naive "some panel lost points" check
    # would then fail on data growth rather than on a real regression.
    df = db.get_rows("no_cap", (partition,), (benchmark,))
    observable = False
    for (_xl, x_col), (_yl, y_col) in itertools.combinations(METRIC_LIST, 2):
        usable = len(stats.paired(df[x_col], df[y_col])[0])
        if min(usable, charts.SCATTER_POINT_LIMIT) < min(
            len(df), charts.SCATTER_POINT_LIMIT
        ):
            observable = True
            break
    if not observable:
        pytest.skip(
            "every panel in this selection is at the point cap in both modes, "
            "so hiding zeros cannot change a drawn count"
        )

    assert at.toggle(key="filter_show_zeros").value is True
    before = point_counts()

    at.toggle(key="filter_show_zeros").set_value(False)
    at.run(timeout=60)
    assert not at.exception
    after = point_counts()

    assert any(a < b for a, b in zip(after, before)), (
        "no panel lost points when zeros were hidden"
    )
    assert all(a <= b for a, b in zip(after, before)), (
        "hiding zeros added points to a panel"
    )


def test_every_panel_that_dropped_rows_says_so():
    """The project's rule, quoted in stats.zero_note: a chart quietly missing a
    third of its rows is more misleading than one showing a spike at zero. This
    page honoured the toggle but disclosed nothing until 2026-08-08.
    """
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)
    assert not at.exception

    df = db.get_rows("no_cap", (partition,), (benchmark,))
    expected = [
        note for note in (
            stats.pair_zero_note(df[x_col], df[y_col])
            for (_xl, x_col), (_yl, y_col) in itertools.combinations(METRIC_LIST, 2)
        ) if note
    ]
    if not expected:
        pytest.skip("no metric pair in this selection has a zero reading")

    captions = [c.value for c in at.caption]
    for note in expected:
        assert note in captions


def test_the_disclosure_follows_the_toggle():
    partition, benchmark = dbshapes.combination()
    at = _select(_run_app(), partition, benchmark)

    shown = [c.value for c in at.caption if "one or both metrics" in c.value]
    if not shown:
        pytest.skip("no metric pair in this selection has a zero reading")
    assert all("shown in the chart" in note for note in shown)

    at.toggle(key="filter_show_zeros").set_value(False)
    at.run(timeout=60)

    assert not at.exception
    hidden = [c.value for c in at.caption if "one or both metrics" in c.value]
    assert hidden
    assert all("hidden from the chart" in note for note in hidden)
    # The claim that must not drift: r never included them.
    assert all("excluded from r." in note for note in hidden)
