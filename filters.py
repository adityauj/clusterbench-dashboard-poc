import logging

import duckdb
import streamlit as st

import db

PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"


def render():
    """Renders the filter widgets. Reads/writes st.session_state under
    PARTITION_KEY/BENCHMARK_KEY/DATE_FROM_KEY/DATE_TO_KEY.

    The partition/benchmark lookups run before the page's own try/except
    (they're needed to draw the widgets at all), so a DB read failure here is
    handled locally: show a friendly error and fall back to empty option lists
    rather than letting a raw traceback replace the whole page and leave the
    user with no way to retry. The error renders inline above the bar -- there
    is no sidebar that could survive independently of the page body.
    """
    try:
        all_partitions = db.get_partitions("no_cap")
        all_benchmarks = db.get_benchmarks("no_cap", tuple(
            st.session_state.get(PARTITION_KEY, [])
        ))
    except duckdb.Error:
        logging.exception("Failed to read results.db for the filter widgets")
        all_partitions = []
        all_benchmarks = []
        read_failed = True
    else:
        read_failed = False

    if read_failed:
        st.error("Couldn't read results.db, retry in a moment.")

    # One horizontal row under the page tabs, in the order the reader scans:
    # what machine, what benchmark, what time span, then the action.
    # vertical_alignment="bottom" is what puts the button on the same baseline
    # as the inputs -- without it the button floats level with their labels.
    partition_col, benchmark_col, from_col, to_col, refresh_col = st.columns(
        [2, 2, 1.4, 1.4, 1], vertical_alignment="bottom"
    )
    with partition_col:
        st.multiselect("Partition", all_partitions, key=PARTITION_KEY)
    with benchmark_col:
        st.multiselect("Benchmark", all_benchmarks, key=BENCHMARK_KEY)
    with from_col:
        st.date_input("From", value=None, key=DATE_FROM_KEY)
    with to_col:
        st.date_input("To", value=None, key=DATE_TO_KEY)
    with refresh_col:
        if st.button("Refresh", key="filter_refresh"):
            st.cache_data.clear()


def is_ready():
    """True once Partition and Benchmark each have at least one selection."""
    return bool(
        st.session_state.get(PARTITION_KEY)
        and st.session_state.get(BENCHMARK_KEY)
    )


def get_selection():
    """Returns (partitions, benchmarks, date_from, date_to). The first two are
    tuples (hashable, for st.cache_data); the last two are datetime.date or None.
    """
    return (
        tuple(st.session_state.get(PARTITION_KEY, [])),
        tuple(st.session_state.get(BENCHMARK_KEY, [])),
        st.session_state.get(DATE_FROM_KEY),
        st.session_state.get(DATE_TO_KEY),
    )
