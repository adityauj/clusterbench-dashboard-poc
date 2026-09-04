import logging

import duckdb
import streamlit as st

import charts
import db
import export
import filters
import jobs
import metrics
import panels
import stats

# Everything is single-select here. benchmark_score has no common scale across
# benchmarks -- HPL, STREAM and GPU_DGEMM sit orders of magnitude apart -- so
# overlaying them would flatten all but one into the axis. Cross-node and
# cross-benchmark comparison is what the Histograms and Timeline pages do.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    node="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    gpu_median_toggle=True,
    zero_toggle=True,
    required=("partition", "node", "benchmark"),
)

# 70/30: the timeline is what is being read, the distribution is the reference
# it is read against.
TIMELINE_WIDTH = 7
HISTOGRAM_WIDTH = 3

st.title("Node")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition, Node and Benchmark to see data.")
else:
    selection = filters.get_selection(SPEC)

    problem = filters.selection_problem(selection)
    if problem:
        st.warning(problem)
    else:
        try:
            df = db.get_rows(
                SPEC.cap_mode,
                (selection["partition"],),
                (selection["benchmark"],),
                nodes=(selection["node"],),
                date_from=selection["date_from"],
                date_to=selection["date_to"],
            )
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            # Before anything is derived from the frame and before the
            # export button takes it, so the file holds exactly the rows
            # that were drawn. The note is above the empty check on
            # purpose: a selection an exclusion emptied says so, rather
            # than reading as a filter that found nothing for reasons of
            # its own.
            df, excluded = jobs.exclude(df, selection["exclude_jobs"])
            panels.exclusion_note(excluded)

            if df.empty:
                st.info("No data for this selection.")
            else:
                st.caption(f"{len(df):,} rows")
                # Every row for this node, per-GPU. The "Median across GPUs"
                # toggle collapses the timeline, not the selection, so the
                # file holds the readings the median was taken over.
                export.button("node", df, selection)

                for label, metric_column in metrics.METRICS:
                    timeline_column, histogram_column = st.columns(
                        [TIMELINE_WIDTH, HISTOGRAM_WIDTH]
                    )
                    with timeline_column:
                        st.plotly_chart(
                            charts.build_timeline(
                                df, metric_column, label,
                                gpu_median=selection["gpu_median"],
                                hide_zeros=not selection["show_zeros"],
                            ),
                            key=f"timeline_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )
                    with histogram_column:
                        st.plotly_chart(
                            charts.build_distribution(
                                df, metric_column, label,
                                hide_zeros=not selection["show_zeros"],
                            ),
                            key=f"histogram_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )

                        summary = stats.metric_stats(
                            df[metric_column].to_numpy()
                        )
                        # A single node contributes far fewer runs than a whole
                        # partition, so the bin count adapts -- say so, or a
                        # five-bar chart looks like a broken one.
                        st.caption(
                            f"{summary['total']:,} samples, "
                            f"{charts.bin_count(summary['total'])} bins"
                        )
                        # Zeros mean "no reading was reported". They stay in
                        # the bars, so the caption is what stops the median
                        # line looking wrong.
                        note = stats.zero_note(
                            summary, shown=selection["show_zeros"]
                        )
                        if note:
                            st.caption(note)
