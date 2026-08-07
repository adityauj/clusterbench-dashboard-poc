"""AppTest-based integration tests for views/node.py.

These run against the real results.db (read-only) at the repo root, so every
assertion is structural: the dataset grows over time and space, and a test
that pinned a row count or a node name would start failing the next time the
cluster is re-benchmarked.
"""
import datetime
import json
import os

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
    "db.get_partitions('no_cap') returned nothing -- most likely this points "
    "at the no_cap predicate in db.py, not at a genuine gap in the dataset "
    "(test_db.py pins the query logic against a fixture database, not this "
    "real results.db, so an openable-but-empty file can't be ruled out from "
    "here alone). This is the exact shape of the regression the README "
    "records: a broken cap predicate silently hides every row."
)


def _no_cap_partitions():
    """Every partition in the uncapped slice, or a loud failure.

    An empty list here does not mean "this database has an unusual shape", it
    means the cap predicate stopped matching anything -- the regression this
    project has already had once, where filtering on cpu_power_cap IS NULL
    alone hid the whole cpu partition, all of OSU, and everything recorded
    after January 2026. Skipping on it would delete this file's coverage at
    exactly the moment it is needed. Every scan over db.get_partitions("no_cap")
    in this file goes through here rather than repeating the assertion, so a
    fourth site can't be added later without it.
    """
    partitions = db.get_partitions("no_cap")
    assert partitions, _NO_CAP_ROWS_MSG
    return partitions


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
    for partition in _no_cap_partitions():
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


def _expected_gpu_ids(partition, benchmark, node):
    """The GPU ids this specific node actually reports for this benchmark.

    Not db.get_gpu_ids(cap_mode, partitions, benchmarks), which takes no node
    argument and so answers a wider question -- every GPU id present
    anywhere in that partition and benchmark. A partition with a
    heterogeneous node (a 4-GPU node beside 8-GPU ones) would then demand
    that the one node chosen for this test report ids it never had, which is
    exactly the kind of false failure "the dataset grows" rule forbids.
    Derived from the same rows the page itself draws.
    """
    rows = db.get_rows("no_cap", (partition,), (benchmark,), nodes=(node,))
    return sorted(
        v for v in rows["gpu_id"].fillna("").astype(str).str.strip().unique() if v
    )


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
    gpu_ids = _expected_gpu_ids(partition, benchmark, node)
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
    # An empty result from _no_cap_partitions() is the no_cap predicate
    # breaking, not a genuinely tiny dataset -- see its docstring. Only
    # "exactly one partition" is a real environment gap worth skipping over.
    partitions = _no_cap_partitions()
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
    for partition in _no_cap_partitions():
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
    for partition in _no_cap_partitions():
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
    # A genuine environment-shape gap, distinct from an empty
    # _no_cap_partitions(): a dataset where no metric happens to be all-zero
    # for any node is a plausible dataset, not a broken predicate.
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
    # views/node.py and filters.py's own except duckdb.Error branches emit
    # byte-identical copy, so the assertion above passes whether the page's
    # branch ran or the filter bar's did and the page never got that far.
    # Pin the two apart: the filters still hold their values (a filter-bar
    # failure that actually reached prune() with no options would clear
    # them, per filters.prune's "leave it alone if the option list is
    # missing" rule -- these staying set is expected either way, but a gate
    # message would NOT be, since is_ready reads straight from these same
    # values) and no gate message is showing (is_ready(SPEC) is still True),
    # together proving the page got past filters.is_ready to its own query
    # rather than stopping at the gate.
    assert at.selectbox(key="filter_partitions").value == partition
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    assert at.selectbox(key="filter_nodes").value == node
    assert [i.value for i in at.info] == []


def _partition_benchmark_over_the_node_cap():
    """A (partition, benchmark, all_nodes) triple whose node list exceeds
    NODE_OPTION_LIMIT, chosen from the database.

    "no (partition, benchmark) pair has more nodes than the cap" is a
    genuine dataset shape a smaller results.db may have, so it is fine to
    skip on -- unlike an empty _no_cap_partitions(), which is asserted before
    this loop even starts.
    """
    for partition in _no_cap_partitions():
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if len(nodes) > filters.NODE_OPTION_LIMIT:
                return partition, benchmark, nodes
    pytest.skip(
        "no (partition, benchmark) pair in results.db has more nodes "
        "than NODE_OPTION_LIMIT"
    )


def test_the_node_truncation_caption_matches_the_rendered_count():
    """With no search and no reinserted selection, len(shown) IS
    NODE_OPTION_LIMIT -- the old `showing {NODE_OPTION_LIMIT}` and the fixed
    `showing {len(shown)}` print the identical string either way, so that
    case cannot tell the fix from the bug. The reinserted selection is what
    does: `reinserted` is a real node past the first NODE_OPTION_LIMIT
    matches of `search_term` (the nodes' own shared prefix, so it matches
    every one of them and total > NODE_OPTION_LIMIT), so it gets prepended
    onto the capped list and the rendered count becomes
    NODE_OPTION_LIMIT + 1 -- 51, not 50 -- which is what distinguishes the
    two versions.
    """
    partition, benchmark, all_nodes = _partition_benchmark_over_the_node_cap()
    search_term = os.path.commonprefix(all_nodes)
    reinserted = all_nodes[filters.NODE_OPTION_LIMIT]  # past the first 50

    # All four written before the first run, not via set_value() across
    # several reruns: AppTest's Selectbox.index lookup requires a widget's
    # session-state value to already be a member of its *previous* render's
    # options, so writing `reinserted` in after the node widget has already
    # rendered once with the capped list raises ValueError. Setting it before
    # any script run at all sidesteps that -- the cascade in filters._options
    # still resolves partition -> benchmark -> node in the right order within
    # this one run.
    at = AppTest.from_file("../views/node.py")
    at.session_state["filter_partitions"] = partition
    at.session_state["filter_benchmarks"] = benchmark
    at.session_state["filter_nodes"] = reinserted
    at.session_state["filter_node_search"] = search_term
    at.run(timeout=30)

    assert not at.exception
    assert at.selectbox(key="filter_partitions").value == partition
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    assert at.selectbox(key="filter_nodes").value == reinserted
    shown = at.selectbox(key="filter_nodes").options
    assert len(shown) == filters.NODE_OPTION_LIMIT + 1
    assert reinserted in shown

    captions = [c.value for c in at.caption]
    assert (
        f"showing {filters.NODE_OPTION_LIMIT + 1} of {len(all_nodes)} — "
        "type to narrow"
    ) in captions


def test_the_node_search_exclusion_caption_appears_when_the_search_drops_the_selection():
    """The sibling branch: `elif len(shown) > total`. It fires when the
    search matches nothing at all (total == 0) but the current selection is
    still reinserted (kept == [node], so len(shown) == 1 > 0) -- the case a
    single `total > len(shown)` guard would miss, per filters.visible_nodes's
    docstring. Any partition/benchmark/node works; the node cap is not the
    thing under test here.
    """
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    at.text_input(key="filter_node_search").set_value(
        "no-real-node-name-contains-this-marker"
    )
    at.run(timeout=30)

    assert not at.exception
    assert at.selectbox(key="filter_nodes").value == node
    assert at.selectbox(key="filter_nodes").options == [node]
    captions = [c.value for c in at.caption]
    assert "showing the current selection, which the search excludes" in captions


def test_the_row_count_caption_matches_the_data():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    _select(at, partition, benchmark, node)

    assert not at.exception
    df = db.get_rows("no_cap", (partition,), (benchmark,), nodes=(node,))
    assert f"{len(df):,} rows" in [c.value for c in at.caption]
