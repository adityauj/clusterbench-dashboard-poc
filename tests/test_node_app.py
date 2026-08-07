"""AppTest-based integration tests for views/node.py.

These run against the real results.db (read-only) at the repo root, so every
assertion is structural: the dataset grows over time and space, and a test
that pinned a row count or a node name would start failing the next time the
cluster is re-benchmarked.
"""
import datetime

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db
import metrics


@pytest.fixture(autouse=True)
def _clear_state():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/node.py")
    at.run(timeout=30)
    return at


def _selection(with_gpus):
    """A (partition, benchmark, node) triple that exists right now.

    Chosen from the database rather than hardcoded, because which partitions
    ran which benchmarks changes as the cluster is re-benchmarked. with_gpus
    picks between a benchmark that reports per-GPU rows and one that does not,
    which is what decides whether the median toggle should be on screen.
    """
    for partition in db.get_partitions("no_cap"):
        for benchmark in db.get_benchmarks("no_cap", (partition,)):
            has_gpus = bool(db.get_gpu_ids("no_cap", (partition,), (benchmark,)))
            if has_gpus is not with_gpus:
                continue
            nodes = db.get_nodes("no_cap", (partition,), (benchmark,))
            if nodes:
                return partition, benchmark, nodes[0]
    pytest.skip(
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
    partition, benchmark, node = _selection(with_gpus=True)
    at = _run_app()
    _select(at, partition, benchmark, node)
    at.toggle(key="filter_gpu_median").set_value(True)
    at.run(timeout=30)

    assert not at.exception
    assert at.toggle(key="filter_gpu_median").value is True
    assert len(at.get("plotly_chart")) == 2 * len(metrics.METRICS)


def test_node_search_narrows_the_rendered_options():
    partition, benchmark, node = _selection(with_gpus=False)
    at = _run_app()
    at.selectbox(key="filter_partitions").set_value(partition)
    at.run(timeout=30)
    at.selectbox(key="filter_benchmarks").set_value(benchmark)
    at.run(timeout=30)

    before = at.selectbox(key="filter_nodes").options
    at.text_input(key="filter_node_search").set_value(node)
    at.run(timeout=30)
    after = at.selectbox(key="filter_nodes").options

    assert not at.exception
    assert after == [node]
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
