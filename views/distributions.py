import logging

import duckdb
import streamlit as st

import charts
import db
import filters

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

COLOR_OPTIONS = {
    "None": None,
    "Cluster": "cluster",
    "Partition": "partition",
    "Benchmark": "benchmark_name",
}

st.title("Distributions")

filters.render()

if not filters.is_ready():
    st.info("Select Cluster, Partition, and Benchmark to see data.")
else:
    clusters, partitions, benchmarks, date_from, date_to = filters.get_selection()

    # Rendered as soon as filters are ready, regardless of date validity or
    # query outcome — a stable key keeps the choice in st.session_state so it
    # survives reruns. Previously this selectbox only existed inside the
    # non-empty-results branch below, so a selection that returned zero rows
    # made Streamlit drop the widget's state and the choice silently reverted
    # to "None" the next time results came back.
    color_label = st.selectbox("Color by", list(COLOR_OPTIONS.keys()), key="color_by")
    color_column = COLOR_OPTIONS[color_label]

    if not db.is_valid_date_range(date_from, date_to):
        st.warning("From date must be on or before To date.")
    else:
        try:
            df = db.get_filtered_rows(clusters, partitions, benchmarks, date_from, date_to)
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")

                columns = st.columns(2)
                for i, (label, metric_column) in enumerate(METRICS):
                    with columns[i % 2]:
                        fig = charts.build_histogram(df, metric_column, label, color_column)
                        st.plotly_chart(fig)
