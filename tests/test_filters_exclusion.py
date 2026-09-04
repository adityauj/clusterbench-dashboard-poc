"""AppTest coverage for the exclusion box: that it is in the bar, that what
it holds reaches the selection, and that a token nobody can read stops the
charts instead of quietly narrowing them.
"""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

# charts and filters are imported for their side effect as much as their API,
# and every other AppTest suite in here does the same. AppTest prepends the
# page script's own directory to sys.path, and views/ holds files whose names
# collide with root modules -- views/gpu.py with gpu.py, views/health.py with
# health.py. A page script importing charts or filters first would therefore
# resolve `import gpu` and `import health` to the view rather than the module,
# and views/health.py importing filters back reaches it half-initialised.
# Importing them here, from tests/ with the repo root on the path, binds the
# root modules in sys.modules before any page script runs.
import charts  # noqa: F401
import db
import dbshapes
import filters  # noqa: F401


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield


def _selected():
    """A page with data on it, so the charts are there to be stopped."""
    partition, benchmark = dbshapes.combination()
    at = AppTest.from_file("../views/histograms.py")
    at.session_state["filter_partitions"] = [partition]
    at.session_state["filter_benchmarks"] = [benchmark]
    at.run(timeout=60)
    return at


def test_the_box_is_on_the_page_and_starts_empty():
    at = _selected()
    assert not at.exception
    box = at.text_input(key="filter_exclude_jobs")
    assert box.label == "Exclude job IDs"
    assert box.value == ""


def test_an_unreadable_token_stops_the_charts():
    """Not a narrowed chart and a warning below it: the reader believes the
    box, and a chart filtered some other way than the box says is the one
    outcome worth blocking for."""
    at = _selected()
    assert at.get("plotly_chart"), "the page had no charts to stop"

    at.text_input(key="filter_exclude_jobs").set_value("2100-2200,21OO")
    at.run(timeout=60)

    assert not at.exception
    assert at.get("plotly_chart") == []
    assert [w.value for w in at.warning] == [
        'Can\'t read "21OO" as a job id or range.'
        " Charts unchanged until it's fixed."
    ]


def test_a_readable_exclusion_leaves_the_charts_standing():
    at = _selected()
    at.text_input(key="filter_exclude_jobs").set_value("2100-2200,2300")
    at.run(timeout=60)

    assert not at.exception
    assert [w.value for w in at.warning] == []
    assert at.get("plotly_chart")


def test_a_reversed_range_is_refused_by_name():
    at = _selected()
    at.text_input(key="filter_exclude_jobs").set_value("2200-2100")
    at.run(timeout=60)

    assert not at.exception
    assert [w.value for w in at.warning] == [
        '"2200-2100" counts down — write the lower id first.'
        " Charts unchanged until it's fixed."
    ]


def test_an_exclusion_removes_rows_from_the_row_count():
    """Compared against a get_rows call rather than a literal: which job ids
    results.db holds changes as the cluster is re-benchmarked."""
    partition, benchmark = dbshapes.combination()
    everything = db.get_rows("no_cap", (partition,), (benchmark,))
    victim = int(everything["job_id"].iloc[0])
    expected_rows = len(everything[everything["job_id"] != victim])
    expected_dropped = len(everything) - expected_rows

    at = AppTest.from_file("../views/histograms.py")
    at.session_state["filter_partitions"] = [partition]
    at.session_state["filter_benchmarks"] = [benchmark]
    at.run(timeout=60)
    at.text_input(key="filter_exclude_jobs").set_value(str(victim))
    at.run(timeout=60)

    assert not at.exception
    captions = [c.value for c in at.caption]
    assert f"{expected_rows:,} rows" in captions
    assert f"1 job, {expected_dropped:,} rows excluded" in captions


def test_ranges_that_match_nothing_say_so_on_the_page():
    partition, benchmark = dbshapes.combination()
    everything = db.get_rows("no_cap", (partition,), (benchmark,))
    beyond = int(everything["job_id"].max()) + 1

    at = AppTest.from_file("../views/histograms.py")
    at.session_state["filter_partitions"] = [partition]
    at.session_state["filter_benchmarks"] = [benchmark]
    at.run(timeout=60)
    at.text_input(key="filter_exclude_jobs").set_value(f"{beyond}-{beyond + 10}")
    at.run(timeout=60)

    assert not at.exception
    assert "No rows matched the excluded job ids." in [
        c.value for c in at.caption
    ]
    assert f"{len(everything):,} rows" in [c.value for c in at.caption]
