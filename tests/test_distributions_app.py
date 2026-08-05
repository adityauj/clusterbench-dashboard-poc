"""AppTest-based integration tests for views/distributions.py.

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


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield


def _run_app():
    at = AppTest.from_file("../views/distributions.py")
    at.run(timeout=30)
    return at


def _select_all_three(at, cluster="a", partition="a100", benchmark="HPL"):
    at.multiselect(key="filter_clusters").select(cluster)
    at.run(timeout=30)
    at.multiselect(key="filter_partitions").select(partition)
    at.run(timeout=30)
    at.multiselect(key="filter_benchmarks").select(benchmark)
    at.run(timeout=30)


def test_gate_message_when_nothing_selected():
    at = _run_app()
    assert not at.exception
    assert [i.value for i in at.info] == [
        "Select Cluster, Partition, and Benchmark to see data."
    ]


def test_all_three_selected_shows_row_count_and_five_charts():
    at = _run_app()
    _select_all_three(at)

    assert not at.exception
    assert len(at.get("plotly_chart")) == 5
    assert at.caption[0].value.endswith("rows")


def test_color_by_switches_to_non_none_option():
    at = _run_app()
    _select_all_three(at)

    at.selectbox(key="color_by").select("Cluster")
    at.run(timeout=30)

    assert not at.exception
    assert at.selectbox(key="color_by").value == "Cluster"


def test_zero_row_selection_shows_no_data_message():
    at = _run_app()
    at.multiselect(key="filter_clusters").select("a")
    at.run(timeout=30)
    at.multiselect(key="filter_partitions").select("a100")
    at.run(timeout=30)
    # a100 never runs GPU_SGEMM (that's an a40-only benchmark) -> zero rows.
    at.multiselect(key="filter_benchmarks").select("GPU_SGEMM")
    at.run(timeout=30)

    assert not at.exception
    assert [i.value for i in at.info] == ["No data for this selection."]


def test_from_after_to_shows_warning():
    at = _run_app()
    _select_all_three(at)

    at.date_input(key="filter_date_from").set_value(datetime.date(2026, 1, 1))
    at.run(timeout=30)
    at.date_input(key="filter_date_to").set_value(datetime.date(2025, 1, 1))
    at.run(timeout=30)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "From date must be on or before To date."
    ]


# --- Fix 5: Color-by selection survives a zero-row round trip ---


def test_color_by_selection_survives_zero_row_round_trip():
    at = _run_app()
    _select_all_three(at)

    at.selectbox(key="color_by").select("Cluster")
    at.run(timeout=30)
    assert at.selectbox(key="color_by").value == "Cluster"

    # Swap to a zero-row combination (a100 doesn't run GPU_SGEMM) and back.
    # Unselect+select are queued together before a single .run() so the
    # three required filters stay non-empty throughout -- otherwise
    # is_ready() would briefly go False and the widget simply wouldn't be
    # instantiated that pass, which is a separate, expected reset and not
    # what this test is protecting against.
    at.multiselect(key="filter_benchmarks").unselect("HPL")
    at.multiselect(key="filter_benchmarks").select("GPU_SGEMM")
    at.run(timeout=30)
    assert [i.value for i in at.info] == ["No data for this selection."]
    assert at.selectbox(key="color_by").value == "Cluster"

    at.multiselect(key="filter_benchmarks").unselect("GPU_SGEMM")
    at.multiselect(key="filter_benchmarks").select("HPL")
    at.run(timeout=30)
    assert not at.exception
    assert at.selectbox(key="color_by").value == "Cluster"
