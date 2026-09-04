import itertools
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

# Partition and Benchmark are single-select for the reason already settled on
# the Node and Timeline pages: benchmark_score has no common scale across
# benchmarks, so a coefficient computed over two of them pooled describes which
# benchmark ran, not how two metrics move together. Node is multi because
# narrowing to a few nodes refines one comparable population rather than
# pooling two, and it is optional -- the whole partition is the default view.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    node="multi",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)

# Uptime is appended here and nowhere else. It is a property of the node
# rather than a result of the benchmark, which is why metrics.py exports it
# apart from METRICS -- but "does this node's score sag the longer it has been
# up" is exactly the question this page exists to answer.
METRIC_LIST = metrics.METRICS + [metrics.UPTIME]

# Two to a row. A triangular grid grouped each row by its x-axis metric,
# which read well in principle and badly in practice: the widest row was five
# panels, and five panels across a page leaves each one too narrow to see the
# cloud in. Panel size wins -- a scatter is only worth drawing at a size where
# the shape is legible.
#
# The pairs still come out of itertools.combinations, so they remain ordered
# by x metric even though the rows no longer align to it: the first five are
# METRIC_LIST[0] against the rest, the next four METRIC_LIST[1], and so on.
SCATTER_COLUMNS = 2

st.title("Correlation")

filters.render(SPEC)

if not filters.is_ready(SPEC):
    st.info("Select Partition and Benchmark to see data.")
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
                nodes=selection["node"],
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
                export.button("correlation", df, selection)

                # Which metrics were never read at all, said once at the top
                # rather than repeated by every cell and panel that had to give
                # up on them. Whole metrics read zero for whole
                # (partition, benchmark) combinations in this dataset, so this
                # caption is the normal case and not an alarm.
                dead = [
                    label for label, column in METRIC_LIST
                    if stats.metric_stats(df[column].to_numpy())["median"] is None
                ]
                if dead:
                    st.caption(
                        f"No readings for {', '.join(dead)} in this selection — "
                        "their cells and panels read No data."
                    )

                st.plotly_chart(
                    charts.build_correlation_heatmap(df, METRIC_LIST),
                    key="correlation_heatmap",
                    config=charts.PLOT_CONFIG,
                )

                columns = st.columns(SCATTER_COLUMNS)
                pairs_of_metrics = itertools.combinations(METRIC_LIST, 2)
                for i, ((x_label, x_col), (y_label, y_col)) in enumerate(
                    pairs_of_metrics
                ):
                    with columns[i % SCATTER_COLUMNS]:
                        st.plotly_chart(
                            charts.build_scatter(
                                df, x_label, x_col, y_label, y_col,
                                hide_zeros=not selection["show_zeros"],
                            ),
                            key=f"scatter_{x_col}_{y_col}",
                            config=charts.PLOT_CONFIG,
                        )
                        # Per panel, because a panel's rows are dropped when
                        # either of ITS two metrics reads zero -- so how many
                        # went differs from pair to pair, and a single figure
                        # at the top would be wrong for most of them.
                        note = stats.pair_zero_note(
                            df[x_col], df[y_col],
                            shown=selection["show_zeros"],
                        )
                        if note:
                            st.caption(note)
