import logging

import duckdb
import streamlit as st

import db

CLUSTER_KEY = "filter_clusters"
PARTITION_KEY = "filter_partitions"
BENCHMARK_KEY = "filter_benchmarks"
DATE_FROM_KEY = "filter_date_from"
DATE_TO_KEY = "filter_date_to"


def render():
    """Renders the sidebar filter widgets. Reads/writes st.session_state under
    CLUSTER_KEY/PARTITION_KEY/BENCHMARK_KEY/DATE_FROM_KEY/DATE_TO_KEY.

    The cluster/partition/benchmark lookups run before the page's own
    try/except (they're needed to draw the widgets at all), so a DB read
    failure here is handled locally: show a friendly error and fall back to
    empty option lists rather than letting a raw traceback replace the whole
    page (which would also take the sidebar down with it, leaving the user
    with no way to retry).
    """
    try:
        cluster_map = db.get_cluster_partition_map()
        all_clusters = sorted(cluster_map.keys())
        all_benchmarks = db.get_all_benchmarks()
    except duckdb.Error:
        logging.exception("Failed to read results.db for sidebar filters")
        cluster_map = {}
        all_clusters = []
        all_benchmarks = []
        read_failed = True
    else:
        read_failed = False

    with st.sidebar:
        if read_failed:
            st.error("Couldn't read results.db, retry in a moment.")

        selected_clusters = st.multiselect("Cluster", all_clusters, key=CLUSTER_KEY)

        valid_partitions = sorted({
            partition
            for cluster in selected_clusters
            for partition in cluster_map.get(cluster, [])
        })
        current_partitions = st.session_state.get(PARTITION_KEY, [])
        pruned_partitions = [p for p in current_partitions if p in valid_partitions]
        if pruned_partitions != current_partitions:
            st.session_state[PARTITION_KEY] = pruned_partitions

        st.multiselect("Partition", valid_partitions, key=PARTITION_KEY)
        st.multiselect("Benchmark", all_benchmarks, key=BENCHMARK_KEY)

        st.date_input("From", value=None, key=DATE_FROM_KEY)
        st.date_input("To", value=None, key=DATE_TO_KEY)

        if st.button("Refresh now"):
            st.cache_data.clear()


def is_ready():
    """True once Cluster, Partition, and Benchmark each have at least one selection."""
    return bool(
        st.session_state.get(CLUSTER_KEY)
        and st.session_state.get(PARTITION_KEY)
        and st.session_state.get(BENCHMARK_KEY)
    )


def get_selection():
    """Returns (clusters, partitions, benchmarks, date_from, date_to). The first
    three are tuples (hashable, for st.cache_data); the last two are
    datetime.date or None.
    """
    return (
        tuple(st.session_state.get(CLUSTER_KEY, [])),
        tuple(st.session_state.get(PARTITION_KEY, [])),
        tuple(st.session_state.get(BENCHMARK_KEY, [])),
        st.session_state.get(DATE_FROM_KEY),
        st.session_state.get(DATE_TO_KEY),
    )
