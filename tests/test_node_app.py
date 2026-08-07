"""AppTest-based integration tests for views/node.py.

These run against the real results.db (read-only) at the repo root, so every
assertion is structural: the dataset grows over time and space, and a test
that pinned a row count or a node name would start failing the next time the
cluster is re-benchmarked.
"""
import datetime
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import charts
import db
import filters
import metrics


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/node.py")
    at.run(timeout=30)
    return at


_NO_CAP_ROWS_MSG = (
    "db.get_partitions('no_cap') returned nothing -- results.db has data (see "
    "test_db.py), so this points at the no_cap predicate in db.py, not at a "
    "genuine gap in the dataset. This is the exact shape of the regression "
    "the README records: a broken cap predicate silently hides every row."
)


def _selection(with_gpus):
    """A (partition, benchmark, node) triple that exists right now.

    Chosen from the database rather than hardcoded, because which partitions
    ran which benchmarks changes as the cluster is re-benchmarked. with_gpus
    picks between a benchmark that reports per-GPU rows and one that does not,
    which is what decides whether the median toggle should be on screen.

    Failure here has two very different causes, and they must not be
    confused: a genuinely empty database (an environment gap -- fine to skip)
    versus a broken no_cap predicate hiding rows that are actually there (a
    regression -- must fail loudly). db.get_partitions('no_cap') returning
    nothing is never the first case on a populated results.db, so it is
    asserted up front rather than folded into the same skip as "no benchmark
    of this GPU-shape happened to be found".
    """
    partitions = db.get_partitions("no_cap")
    assert partitions, _NO_CAP_ROWS_MSG
    for partition in partitions:
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            has_gpus = bool(db.get_gpu_ids("no_cap", (partition,), (benchmark,)))
            if has_gpus is not with_gpus:
                continue
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if nodes:
                return partition, benchmark, nodes[0]
    raise AssertionError(
        f"results.db has no uncapped rows for a benchmark with "
        f"{'' if with_gpus else 'no '}per-GPU readings"
    )


def _select(at, partition, benchmark, node):
    """Sets the three required filters, one rerun at a time.

    Each has to land before the next is set: the option lists cascade, so the
    Node box has nothing in it until a partition and a benchmark are chosen.
    Each selection is pinned because .select()/.set_value() on a value absent
    from the widget's options is a silent no-op in AppTest, which would leave
    a later assertion failing for a reason that never raised.
    """
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    assert at.selectbox(key="filter_partitions").value == partition

    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)
    assert at.selectbox(key="filter_benchmarks").value == benchmark

    at.selectbox(key="filter_nodes").set_value(node)
    at.run(timeout=30)
    assert at.selectbox(key="filter_nodes").value == node


def _timeline_trace_names(at, index=0):
    """The trace names of one rendered timeline figure.

    AppTest cannot return a Plotly figure through .value -- chart elements are
    not stateful widgets -- but the element proto carries the figure spec as
    JSON, which is enough to see which traces the page asked for. On this
    pinned Streamlit (1.61.0) that JSON lives directly on `proto.spec`, not on
    a nested `proto.figure.spec` -- there is no `figure` field on
    PlotlyChart_pb2.PlotlyChart.
    """
    charts_ = at.get("plotly_chart")
    spec = json.loads(charts_[index].proto.spec)
    return [t.get("name") for t in spec["data"]]


def test_gate_message_until_all_three_filters_are_set():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition, Node and Benchmark to see data."
    ]


def test_a_full_selection_renders_a_timeline_and_a_histogram_per_metric():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)


def test_the_gpu_toggle_is_absent_for_a_benchmark_with_no_gpu_rows():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert len(at.toggle) == 0


def test_the_gpu_toggle_is_present_for_a_benchmark_with_gpu_rows():
    partition, benchmark, node = _selection(with_gpus=True)
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    assert [t.label for t in at.toggle] == ["Median across GPUs"]


def test_the_gpu_toggle_still_renders_every_chart():
    """Also the toggle's only real test: the chart *count* is identical in
    both modes (build_timeline always emits one figure per metric), so it
    alone cannot tell a working toggle from a deleted one. Reading the
    rendered figures' trace names is what actually observes gpu_median doing
    something -- per-GPU traces named after db.get_gpu_ids(...) off, one
    "median across GPUs" trace on.
    """
    partition, benchmark, node = _selection(with_gpus=True)
    gpu_ids = db.get_gpu_ids("no_cap", (partition,), (benchmark,))
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    off_traces = _timeline_trace_names(at)
    assert set(gpu_ids) <= set(off_traces)
    assert "median across GPUs" not in off_traces

    at.toggle(key="filter_gpu_median").set_value(True)
    at.run(timeout=30)

    assert not at.exception
    assert at.toggle(key="filter_gpu_median").value is True
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)

    on_traces = _timeline_trace_names(at)
    assert not set(gpu_ids) & set(on_traces)
    assert "median across GPUs" in on_traces


def test_node_search_narrows_the_rendered_options():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    # Pinned per the file's discipline: .set_value() on an option absent from
    # the widget is a silent no-op, so an unpinned partition selection could
    # fail quietly and leave `before` built from the uncascaded node list --
    # the cascade would be broken and this test would still pass.
    assert at.selectbox(key="filter_partitions").value == partition
    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)
    assert at.selectbox(key="filter_benchmarks").value == benchmark

    before = at.selectbox(key="filter_nodes").options
    at.text_input(key="filter_node_search").set_value(node)
    at.run(timeout=30)
    after = at.selectbox(key="filter_nodes").options

    assert not at.exception
    # Not `after == [node]`: the search matches with a plain substring test
    # (see filters.visible_nodes), and real node names can contain one
    # another -- results.db stores some rows with a comma-joined node_name
    # ("a0122,a0123"), so a search for "a0122" legitimately also matches that
    # row's node. Assert the search's actual behaviour instead of a
    # singleton result that only holds by coincidence of today's data.
    assert node in after
    assert all(node in n for n in after)
    assert len(after) <= len(before)


def test_an_empty_date_window_shows_the_no_data_message():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=30)

    # st.date_input has no min_value here, so Streamlit's floor is today minus
    # ten years and it slides forward. A date below it is coerced to None with
    # no exception, which would leave this asserting the right message for the
    # wrong reason. Pin the bounds so that day fails loudly instead.
    assert at.date_input(key="filter_date_from").value == datetime.date(2020, 1, 1)
    assert at.date_input(key="filter_date_to").value == datetime.date(2020, 12, 31)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_the_warning():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=30)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]


def test_a_seeded_node_from_another_partition_is_dropped_not_rendered():
    """The Timeline page will hand off by writing the widget keys. A node that
    does not exist under the seeded partition must degrade to an unset filter,
    not to an empty chart with no explanation."""
    partition, benchmark, _node = _selection(with_gpus=False)
    at = AppTest.from_file("../views/node.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    at.session_state["filter_nodes"] = "definitely-not-a-node"
    at.run(timeout=30)

    assert not at.exception
    assert at.session_state["filter_nodes"] is None
    assert [i.value for i in at.info] == [
        "Select Partition, Node and Benchmark to see data."
    ]


def test_a_multi_partition_selection_narrows_the_node_list_to_the_one_kept():
    """Arriving from Histograms, which stores a LIST of partitions.

    This page is single-select, so prune() keeps one of them. The cascade has
    to narrow from the partition that survives, not from the raw stored list --
    otherwise the Node box offers nodes belonging to a partition this page has
    already discarded, and picking one produces "No data for this selection."
    with nothing on screen to explain why.
    """
    partitions = db.get_partitions("no_cap")
    # An empty result here is the no_cap predicate breaking, not a genuinely
    # tiny dataset -- see _selection's docstring. Only "exactly one partition"
    # is a real environment gap worth skipping over.
    assert partitions, _NO_CAP_ROWS_MSG
    if len(partitions) < 2:
        pytest.skip("needs at least two partitions to cross")

    at = AppTest.from_file("../views/node.py")
    at.session_state["filter_partitions"] = list(partitions[:2])
    at.run(timeout=30)

    assert not at.exception
    kept = at.session_state["filter_partitions"]
    assert kept in partitions

    offered = at.selectbox(key="filter_nodes").options
    assert offered
    assert set(offered) <= set(db.get_nodes("no_cap", (kept,)))


def test_a_multi_benchmark_selection_narrows_the_toggle_to_the_one_kept():
    """Arriving from Histograms, which stores a LIST of benchmarks.

    This page is single-select, so prune() keeps one of them. The GPU-id
    lookup that decides whether the toggle appears has to narrow from the
    benchmark that survives, not from the raw stored pair -- otherwise the
    lookup is the union of both benchmarks' GPU ids, and the toggle can appear
    for a benchmark that itself has no per-GPU rows at all. A partition that
    runs both a GPU benchmark and a non-GPU one is what makes the two cases
    distinguishable; picked from the database, never hardcoded.
    """
    shared = None
    for partition in db.get_partitions("no_cap"):
        benchmarks = db.get_benchmarks("no_cap", (partition,))
        gpu_bench = next(
            (b for b in benchmarks if db.get_gpu_ids("no_cap", (partition,), (b,))),
            None,
        )
        nogpu_bench = next(
            (
                b
                for b in benchmarks
                if not db.get_gpu_ids("no_cap", (partition,), (b,))
            ),
            None,
        )
        if gpu_bench and nogpu_bench:
            shared = (partition, gpu_bench, nogpu_bench)
            break
    if shared is None:
        pytest.skip(
            "no partition in results.db runs both a GPU benchmark and a "
            "non-GPU one"
        )
    partition, gpu_bench, nogpu_bench = shared

    at = AppTest.from_file("../views/node.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = [gpu_bench, nogpu_bench]
    at.run(timeout=30)

    assert not at.exception
    kept = at.session_state["filter_benchmarks"]
    assert kept in (gpu_bench, nogpu_bench)

    has_gpus = bool(db.get_gpu_ids("no_cap", (partition,), (kept,)))
    assert (len(at.toggle) == 1) == has_gpus


def test_the_samples_and_bins_caption_matches_the_data():
    """Unique to this page (Histograms has no per-node bin count): the sample
    count adapts to how few runs a single node contributes, and the caption
    is what stops a five-bar chart from reading as broken.
    """
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    df = db.get_rows("no_cap", (partition,), (benchmark,), nodes=(node,))
    expected = f"{len(df):,} samples, {charts.bin_count(len(df))} bins"
    assert expected in [c.value for c in at.caption]


def _selection_with_an_all_zero_metric():
    """A (partition, benchmark, node, label) where every row's value for that
    metric is 0 -- not merely small, but the exact condition that triggers
    the zero-reading caption (zero_count == total, see stats.metric_stats).
    Chosen from the database rather than hardcoded, and returns the first
    match so the search stays fast.
    """
    for partition in db.get_partitions("no_cap"):
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            for node in db.get_nodes("no_cap", (partition,), (benchmark,)):
                df = db.get_rows(
                    "no_cap", (partition,), (benchmark,), nodes=(node,)
                )
                if df.empty:
                    continue
                for label, column in metrics.METRICS:
                    if (df[column] == 0).all():
                        return partition, benchmark, node, label
    pytest.skip(
        "no (partition, benchmark, node) in results.db has a metric that "
        "reads 0 on every row"
    )


def test_the_zero_reading_caption_appears_for_a_metric_full_of_zeros():
    partition, benchmark, node, _label = _selection_with_an_all_zero_metric()
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "rows read 0 — shown in the chart, excluded from the statistics." in c
        for c in captions
    )


def test_shows_friendly_error_when_the_query_fails_after_filters_are_set(
    monkeypatch, tmp_path
):
    """Regression coverage for views/node.py's own `except duckdb.Error` --
    distinct from filters.py's, which test_filters_error_handling.py already
    covers via views/histograms.py. Filters are set against a working DB
    first, so filters.render()'s option lookups stay cache hits once the DB
    breaks; only db.get_rows's cache is cleared, so it is specifically the
    page's own query -- not the filter bar's option lookups -- that hits the
    broken path.
    """
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)

    db.get_rows.clear()
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(tmp_path / "does-not-exist.db"))
    at.run(timeout=30)

    assert not at.exception
    assert [e.value for e in at.error] == [
        "Couldn't read results.db, retry in a moment."
    ]


def test_the_node_truncation_caption_matches_the_rendered_count():
    """A (partition, benchmark) pair whose node list exceeds NODE_OPTION_LIMIT,
    chosen from the database, so the truncation caption is the branch that
    renders. Asserted against the actual rendered option count rather than
    the NODE_OPTION_LIMIT constant, so a caption that printed the wrong
    number (the bug fixed in filters.py's _render_slot) would fail this test
    even though the constant itself is still correct.
    """
    found = None
    for partition in db.get_partitions("no_cap"):
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if len(nodes) > filters.NODE_OPTION_LIMIT:
                found = (partition, benchmark)
                break
        if found:
            break
    if found is None:
        pytest.skip(
            "no (partition, benchmark) pair in results.db has more nodes "
            "than NODE_OPTION_LIMIT"
        )
    partition, benchmark = found

    at = _run_app()
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    assert at.selectbox(key="filter_partitions").value == partition
    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)
    assert at.selectbox(key="filter_benchmarks").value == benchmark

    assert not at.exception
    rendered = len(at.selectbox(key="filter_nodes").options)
    total = len(db.get_nodes("no_cap", (partition,), (benchmark,)))
    assert rendered == filters.NODE_OPTION_LIMIT
    captions = [c.value for c in at.caption]
    assert f"showing {rendered} of {total} — type to narrow" in captions
