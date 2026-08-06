"""AppTest-based regression test for Fix 2: filters.render() reads the DB
(partition list, benchmark list) before views/distributions.py's own
try/except duckdb.Error even runs, so a DB read failure there used to show a
raw traceback with no filter widgets at all -- the user couldn't even change
filters to recover. This exercises the real page script end to end (via
Streamlit's ScriptRunner, no browser) to prove the degraded state renders
a friendly error and a still-usable (if empty) filter bar instead.
"""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import db


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    yield


def test_shows_friendly_error_when_db_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(tmp_path / "does-not-exist.db"))

    at = AppTest.from_file("../views/distributions.py")
    at.run(timeout=30)

    assert not at.exception
    assert [e.value for e in at.error] == [
        "Couldn't read results.db, retry in a moment."
    ]
    # The filter widgets still render -- both multiselects present, just with
    # empty option lists (degraded, not vanished).
    assert len(at.multiselect) == 2
    for ms in at.multiselect:
        assert ms.options == []
    # is_ready() must be False in this state: no combination of empty-option
    # multiselects can produce a selection, so the gate message still shows
    # and no query is attempted.
    assert "Select Partition and Benchmark to see data." in [
        i.value for i in at.info
    ]


def test_filter_widgets_are_not_in_the_sidebar():
    """The filters live in a horizontal bar at the top of the page now, so
    nothing may be rendered into the sidebar -- an empty sidebar is the proof
    the move actually happened rather than being duplicated.

    at.sidebar returns empty element lists (rather than raising) once the app
    has run, so this reads as 0 and not as an error.
    """
    at = AppTest.from_file("../views/distributions.py")
    at.run(timeout=30)

    assert not at.exception
    assert len(at.sidebar.multiselect) == 0
    assert len(at.sidebar.date_input) == 0
    assert len(at.sidebar.button) == 0
    # …and they do exist on the page itself, Refresh included -- otherwise a
    # bug that dropped the button entirely would still satisfy the assertions
    # above.
    assert len(at.multiselect) == 2
    assert len(at.date_input) == 2
    assert len(at.button) == 1
