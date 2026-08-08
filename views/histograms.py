import logging

import duckdb
import streamlit as st

import charts
import db
import export
import filters
import metrics
import stats

# A group is one (partition, benchmark) pair. There is no "Color by" control:
# the selection already says what to compare.
GROUP_COLUMN = "group"

SPEC = filters.Spec(
    cap_mode="no_cap", partition="multi", benchmark="multi", dates=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)

st.title("Histograms")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition and Benchmark to see data.")
else:
    selection = filters.get_selection(SPEC)
    partitions = selection["partition"]
    benchmarks = selection["benchmark"]
    date_from = selection["date_from"]
    date_to = selection["date_to"]

    if not db.is_valid_date_range(date_from, date_to):
        st.warning("From date must be on or before To date.")
    else:
        try:
            df = db.get_rows(
                "no_cap", partitions, benchmarks,
                date_from=date_from, date_to=date_to,
            )
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")
                # Exported before the group label is assigned, so the file
                # carries results.db's columns and nothing this page invented.
                # export.to_csv would drop `group` either way; taking the
                # frame here says why it is not in the file.
                export.button("histograms", df, selection)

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
                for i, (label, metric_column) in enumerate(metrics.METRICS):
                    with columns[i % 2]:
                        fig = charts.build_distribution(
                            df, metric_column, label, GROUP_COLUMN,
                            hide_zeros=not selection["show_zeros"],
                        )
                        st.plotly_chart(fig, config=charts.PLOT_CONFIG)

                        # Zeros mean "no reading was reported" and are numerous
                        # on some metrics. They stay in the bars, so the caption
                        # is what stops the median line looking wrong.
                        note = stats.zero_note(
                            stats.metric_stats(df[metric_column].to_numpy()),
                            shown=selection["show_zeros"],
                        )
                        if note:
                            st.caption(note)
