"""AppTest coverage for the GPU page.

Uses tests/dbshapes.py to find a live GPU (partition, benchmark) rather than
naming one: which benchmarks report per-GPU rows changes as the cluster is
re-benchmarked.

Every selection is pinned before anything downstream is asserted. AppTest's
.select() and .set_value() silently do nothing when the value is absent from
the widget's options -- they do not raise -- so a widget test can pass or
fail for a reason that never surfaces. This repo has been bitten by that
twice.
"""
import pytest
from streamlit.testing.v1 import AppTest

import db
import dbshapes
import filters
import gpu

# The grid renders up to fifty Plotly figures, which is slower than any other
# page's first paint.
SLOW = 180


def gpu_combination():
    return dbshapes.combination(gpu_only=True, min_nodes=2)


def pinned(partition, benchmark, timeout=SLOW):
    """The page with both filters chosen, each pinned before it is used."""
    at = AppTest.from_file("../views/gpu.py")
    at.run(timeout=timeout)
    at.selectbox(key="filter_partitions").select(partition)
    at.run(timeout=timeout)
    assert at.selectbox(key="filter_partitions").value == partition
    at.selectbox(key="filter_benchmarks").select(benchmark)
    at.run(timeout=timeout)
    assert at.selectbox(key="filter_benchmarks").value == benchmark
    return at


def nothing_flagged(at):
    return any("No node has a GPU" in i.value for i in at.info)


def charts_drawn(at):
    """How many cells the grid rendered.

    at.get("plotly_chart") rather than an at.plotly_chart accessor: AppTest
    exposes no attribute for chart elements, and the rest of this suite's
    siblings already reach for them this way.
    """
    return len(at.get("plotly_chart"))


def test_the_page_asks_for_a_selection_before_querying():
    at = AppTest.from_file("../views/gpu.py")
    at.run(timeout=SLOW)
    assert not at.exception
    assert any("Select Partition and Benchmark" in i.value for i in at.info)


def test_the_partition_box_offers_only_gpu_partitions():
    """The page's subject matter, read from the data rather than named."""
    at = AppTest.from_file("../views/gpu.py")
    at.run(timeout=SLOW)
    offered = set(at.selectbox(key="filter_partitions").options)
    assert offered == set(db.get_partitions("no_cap", gpu_only=True))
    assert offered


def test_the_benchmark_box_offers_only_gpu_benchmarks():
    partition, _benchmark = gpu_combination()
    at = AppTest.from_file("../views/gpu.py")
    at.run(timeout=SLOW)
    at.selectbox(key="filter_partitions").select(partition)
    at.run(timeout=SLOW)
    offered = set(at.selectbox(key="filter_benchmarks").options)
    assert offered == set(
        db.get_benchmarks("no_cap", (partition,), gpu_only=True)
    )
    assert offered


def test_the_four_page_controls_are_present_with_their_defaults():
    at = pinned(*gpu_combination())
    assert not at.exception
    assert at.selectbox(key="gpu_rank_metric").value is not None
    assert at.number_input(key="gpu_reference").value is None
    assert at.number_input(key="gpu_threshold").value == gpu.DEFAULT_THRESHOLD_PCT
    assert at.number_input(key="gpu_recent_runs").value == gpu.DEFAULT_RECENT_RUNS


def test_the_page_renders_charts_for_a_live_selection():
    at = pinned(*gpu_combination())
    assert not at.exception
    # Either a grid or the honest "nothing deviated" message, never both and
    # never neither -- an empty page with no explanation is the failure this
    # asserts against.
    assert bool(charts_drawn(at)) != nothing_flagged(at)


def test_a_reference_of_zero_is_refused_rather_than_dividing_by_it():
    at = pinned(*gpu_combination())
    at.number_input(key="gpu_reference").set_value(0.0)
    at.run(timeout=SLOW)
    assert not at.exception
    assert any("greater than 0" in w.value for w in at.warning)


def test_raising_the_threshold_can_only_shorten_the_list():
    """A wider band cannot flag a run a narrower one did not."""
    at = pinned(*gpu_combination())
    at.number_input(key="gpu_threshold").set_value(1.0)
    at.run(timeout=SLOW)
    narrow = charts_drawn(at)
    at.number_input(key="gpu_threshold").set_value(400.0)
    at.run(timeout=SLOW)
    assert not at.exception
    assert charts_drawn(at) <= narrow


def test_lowering_top_x_below_the_current_page_does_not_raise():
    """Streamlit raises on a session-state value above a number_input's
    max_value, so the page number is clamped before its widget is built --
    the idiom filters.prune already uses. Without the clamp, walking to a
    second page and then narrowing the ranking crashes the page.

    The page widget is only drawn when something was flagged, and a threshold
    of 0.1% is what makes that near-certain on live data without naming a
    partition: every metric here varies by more than a tenth of a percent
    between a node's GPUs.
    """
    at = pinned(*gpu_combination())
    at.number_input(key="filter_top_x").set_value(filters.TOP_X_MAX)
    at.number_input(key="gpu_threshold").set_value(0.1)
    at.run(timeout=SLOW)
    # WidgetList(key) raises KeyError on a widget that was not rendered, so
    # membership is checked over the keys rather than caught as an exception.
    if "gpu_page" not in {widget.key for widget in at.number_input}:
        pytest.skip("nothing flagged in this selection, so there is no grid")

    # Page 2 rather than the last page: AppTest's NumberInput exposes only
    # value and set_value -- there is no way to read max_value back -- and a
    # set_value above the widget's maximum is itself the error this test is
    # trying to provoke from the other direction.
    at.number_input(key="gpu_page").set_value(2)
    at.run(timeout=SLOW)
    if at.number_input(key="gpu_page").value != 2:
        pytest.skip("fewer than two pages of flagged nodes in this selection")

    at.number_input(key="filter_top_x").set_value(1)
    at.run(timeout=SLOW)
    assert not at.exception
    assert at.number_input(key="gpu_page").value == 1


def test_the_export_button_is_present():
    at = pinned(*gpu_combination())
    assert at.download_button
