import logging

import duckdb
import streamlit as st

import charts
import db
import filters
import stats

METRICS = [
    ("Benchmark Score", "benchmark_score"),
    ("Power Draw", "total_power_w"),
    ("Memory Power Draw", "total_power_mem_w"),
    ("Average Frequency", "avg_freq_mhz"),
    ("Temperature", "temperature_c"),
]

# A group is one (partition, benchmark) pair. There is no "Color by" control:
# the selection already says what to compare.
GROUP_COLUMN = "group"

st.title("Distributions")

filters.render()

if not filters.is_ready():
    st.info("Select Partition and Benchmark to see data.")
else:
    partitions, benchmarks, date_from, date_to = filters.get_selection()

    if not db.is_valid_date_range(date_from, date_to):
        st.warning("From date must be on or before To date.")
    else:
        try:
            df = db.get_filtered_rows(partitions, benchmarks, date_from, date_to)
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")

                df = df.assign(**{
                    GROUP_COLUMN: df["partition"] + " · " + df["benchmark_name"]
                })
                group_count = df[GROUP_COLUMN].nunique()
                if group_count > charts.MAX_STATS_BLOCK_GROUPS:
                    # Nothing is dropped from the charts, but viridis samples
                    # stop being distinguishable this far out and the in-chart
                    # stats block would overflow, so say so rather than
                    # silently rendering mush.
                    st.caption(
                        f"{group_count} groups overlaid — narrow the Partition "
                        "or Benchmark filter to compare fewer."
                    )

                columns = st.columns(2)
                for i, (label, metric_column) in enumerate(METRICS):
                    with columns[i % 2]:
                        fig = charts.build_distribution(
                            df, metric_column, label, GROUP_COLUMN
                        )
                        st.plotly_chart(fig)

                        # Zeros mean "no reading was reported" and are numerous
                        # on some metrics. They stay in the bars, so the caption
                        # is what stops the median line looking wrong.
                        summary = stats.metric_stats(df[metric_column].to_numpy())
                        if summary["zero_count"]:
                            st.caption(
                                f"{summary['zero_count']:,} of {summary['total']:,} "
                                "rows read 0 — shown in the chart, excluded from "
                                "the statistics."
                            )
