"""AppTest-based integration tests for views/histograms.py.

streamlit.testing.v1.AppTest runs the page script through Streamlit's real
ScriptRunner -- no browser involved, it's Python-level script/widget-tree
simulation -- exercising the actual widget wiring, session-state, and
error-handling branches end to end, which the pure-function tests in
test_db.py/test_charts.py don't reach. These run against the real
results.db (read-only) at the repo root by default, the same way the
manual smoke test in the plan does.
"""
import datetime

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/histograms.py")
    at.run(timeout=30)
    return at


def _select_filters(at, partition="a100", benchmark="HPL"):
    at.multiselect(key="filter_partitions").select(partition)
    at.run(timeout=30)
    at.multiselect(key="filter_benchmarks").select(benchmark)
    at.run(timeout=30)


def test_gate_message_when_nothing_selected():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Partition and Benchmark to see data."
    ]


def test_filters_selected_shows_row_count_and_five_charts():
    at = _run_app()
    _select_filters(at)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 5
    assert at.caption[0].value.endswith("rows")


def test_zero_row_selection_shows_no_data_message():
    at = _run_app()
    _select_filters(at)
    # Cascading means an offered partition+benchmark pair always has rows, so
    # picking a benchmark the partition never ran is no longer possible. A date
    # window predating the dataset is the remaining route to zero rows, and it
    # stays empty as the database grows forward.
    at.date_input(key="filter_date_from").set_value(datetime.date(2020, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2020, 12, 31))
    at.run(timeout=30)

    # st.date_input has no min_value here, so Streamlit's floor is today minus
    # ten years and it slides forward. A date below it is coerced to None with
    # no exception, which would leave this test asserting the right message for
    # the wrong reason. Pin the bounds so that day fails loudly instead.
    assert at.date_input(key="filter_date_from").value == datetime.date(2020, 1, 1)
    assert at.date_input(key="filter_date_to").value == datetime.date(2020, 12, 31)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_warning():
    at = _run_app()
    _select_filters(at)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=30)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]


def test_no_color_by_control_exists():
    """Grouping is implicit in the selection now -- one (partition, benchmark)
    pair is one distribution, several overlay -- so there is nothing to pick."""
    at = _run_app()
    _select_filters(at)

    assert not at.exception
    assert len(at.selectbox) == 0


def test_zero_reading_caption_appears_for_a_metric_full_of_zeros():
    at = _run_app()
    # a100/HPL has temperature_c = 0 on every row: the bars keep the spike at
    # zero, and the caption has to say the statistics ignored it.
    _select_filters(at, partition="a100", benchmark="HPL")

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "rows read 0 — shown in the chart, excluded from the statistics." in c
        for c in captions
    )


def test_many_groups_caption_tells_the_reader_to_narrow_the_filters():
    at = _run_app()
    at.multiselect(key="filter_partitions").select("a100")
    at.multiselect(key="filter_partitions").select("a40")
    at.multiselect(key="filter_partitions").select("h100")
    at.multiselect(key="filter_partitions").select("preempt")
    at.run(timeout=60)
    at.multiselect(key="filter_benchmarks").select("HPL")
    at.multiselect(key="filter_benchmarks").select("STREAM")
    at.multiselect(key="filter_benchmarks").select("GPU_DGEMM")
    at.run(timeout=60)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any(
        "narrow the Partition or Benchmark filter to compare fewer." in c
        for c in captions
    )


def test_five_charts_still_render_when_groups_overlay():
    at = _run_app()
    at.multiselect(key="filter_partitions").select("a100")
    at.multiselect(key="filter_partitions").select("a40")
    at.run(timeout=60)
    at.multiselect(key="filter_benchmarks").select("HPL")
    at.run(timeout=60)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 5


def test_benchmark_options_cascade_from_the_chosen_partition():
    """Most (partition, benchmark) combinations do not exist, so an uncascaded
    list offers dead ends.

    The partition is chosen from the database, and chosen specifically as one
    whose benchmark list is shorter than the full list -- otherwise the
    assertion could not tell cascading from no cascading at all. A non-strict
    subset assertion is vacuous here: if the partition were ignored entirely,
    the narrowed list would equal the full list and still be a subset of it.
    Nothing is asserted against a literal benchmark name, because which
    benchmarks exist changes as the cluster is re-benchmarked.
    """
    all_benchmarks = db.get_benchmarks("no_cap")
    partition = next(
        (
            p
            for p in db.get_partitions("no_cap")
            if len(db.get_benchmarks("no_cap", (p,))) < len(all_benchmarks)
        ),
        None,
    )
    if partition is None:
        pytest.skip(
            "every partition runs every benchmark, so cascading is unobservable"
        )

    at = _run_app()
    everything = at.multiselect(key="filter_benchmarks").options

    at.multiselect(key="filter_partitions").select(partition)
    at.run(timeout=30)

    assert not at.exception
    # .select() on an option that is not in the list is a silent no-op in
    # AppTest, so pin that the selection actually landed before reading
    # anything that depends on it.
    assert at.multiselect(key="filter_partitions").value == [partition]
    narrowed = at.multiselect(key="filter_benchmarks").options
    assert narrowed
    assert set(narrowed) < set(everything)
