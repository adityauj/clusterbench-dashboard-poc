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

# Single-select on both, per the 2026-08-06 spec: pooling HPL (median score
# 3,811) and STREAM (median 305) into one per-node dispersion figure ranks
# nodes by which benchmark they ran, and pooling partitions ranks them by which
# hardware they are. Neither is the question this page asks.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    top_x=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)

# 60/40 rather than the Node page's 70/30: a ranking's bars carry node names
# and value labels, which need more room than a histogram's axis.
TIMELINE_WIDTH = 6
RANKING_WIDTH = 4

# Which node this page has already navigated for, PER ranking chart. A plotly
# selection lives in session state under its own chart's key and survives the
# trip to the Node page, so without this the return trip would re-read the old
# selection and bounce the reader straight out again.
#
# One entry per chart, not one marker for the page: there are five rankings and
# each keeps its own selection. A single (chart, node) marker could only ever
# match one of them, so once two charts had been clicked the other always
# looked unhandled and the reader ping-ponged between two nodes, unable to stay
# on Timeline at all. Clicking a different bar on the same chart still
# navigates; clicking the identical bar again does not, because an unchanged
# selection does not rerun the script.
HANDLED_CLICKS_KEY = "timeline_handled_clicks"

st.title("Timeline")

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
                top_x = selection["top_x"]
                st.caption(
                    f"{len(df):,} rows · "
                    f"{df['node_name'].nunique():,} nodes · "
                    "click a bar to open that node"
                )
                # Every node in the selection, not the Top X the rankings
                # draw: the ranking narrows what is shown, and a file holding
                # ten of the partition's nodes because a display control said
                # ten would be a trap for anyone recomputing from it.
                export.button("timeline", df, selection)

                for label, metric_column in metrics.METRICS:
                    ranked, skipped = stats.rank_by_fluctuation(
                        df, "node_name", metric_column, top_x
                    )
                    ranked_nodes = [entry["name"] for entry in ranked]

                    timeline_column, ranking_column = st.columns(
                        [TIMELINE_WIDTH, RANKING_WIDTH]
                    )
                    with timeline_column:
                        st.plotly_chart(
                            charts.build_multi_node_timeline(
                                df, metric_column, label, ranked_nodes,
                                hide_zeros=not selection["show_zeros"],
                            ),
                            key=f"timeline_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )
                    with ranking_column:
                        chart_key = f"ranking_{metric_column}"
                        event = st.plotly_chart(
                            charts.build_ranking(
                                ranked,
                                f"Top {top_x} by fluctuation — {label}",
                                value_suffix="%",
                                value_range=(0, charts.FLUCTUATION_AXIS_MAX),
                            ),
                            key=chart_key,
                            config=charts.PLOT_CONFIG,
                            on_select="rerun",
                        )
                        # A shared axis is only honest if the bars it cannot
                        # contain are named. Fluctuation is a percentage of
                        # the node's own median, so a near-zero median sends
                        # it far past the end -- and a bar pinned to the edge
                        # would otherwise read as "exactly at the maximum".
                        clipped = [
                            entry for entry in ranked
                            if entry["value"] > charts.FLUCTUATION_AXIS_MAX
                        ]
                        if clipped:
                            widest = max(entry["value"] for entry in clipped)
                            st.caption(
                                f"{len(clipped):,} of {len(ranked):,} bars run "
                                f"past {charts.FLUCTUATION_AXIS_MAX}% and are "
                                f"drawn to the edge — the widest is "
                                f"{widest:,.0f}%."
                            )
                        if skipped:
                            st.caption(
                                f"{skipped:,} nodes not ranked — fewer than "
                                f"{stats.MIN_RANK_SAMPLES} readings, which is "
                                "too few for a spread."
                            )

                        node = filters.clicked_category(event)
                        handled = st.session_state.setdefault(
                            HANDLED_CLICKS_KEY, {}
                        )
                        if node and handled.get(chart_key) != node:
                            handled[chart_key] = node
                            # Only the node is seeded. Partition and Benchmark
                            # already hold exactly what the Node page needs --
                            # they are this page's own selection, in the same
                            # single-select shape -- and writing them here
                            # would raise: Streamlit forbids assigning to a
                            # session-state key whose widget has already been
                            # instantiated this run, which filters.render did
                            # at the top of the page. Node has no widget here,
                            # so it is the one key this page may write.
                            filters.seed(node=node)
                            st.switch_page("views/node.py")
