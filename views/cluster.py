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

# Single-select on both, for the reason views/timeline.py records: one bar per
# node only means something if every bar measured the same thing. Pooling HPL
# (median score 3,811) with STREAM (305) ranks nodes by which benchmark they
# ran, and pooling partitions ranks them by which hardware they are. Neither is
# the question a per-node chart asks.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)

# How much horizontal room one node's bar gets, and the floor the chart will
# not shrink below however few nodes there are. The page width is fixed and the
# node count is not -- 991 nodes on multinode on 2026-08-18, and the partition
# grows -- so the chart is drawn at its natural width and its container
# scrolls. The alternative, fitting 991 bars into a thousand pixels, gives each
# node one pixel and collapses the axis labels into a grey smear.
NODE_SLOT_PX = 16
MIN_CHART_PX = 700
CHART_HEIGHT_PX = 420

# The box the chart sits in. Taller than the chart by enough to clear the
# horizontal scrollbar, so the bar does not cover the axis labels it is there
# to let the reader reach.
SCROLL_BOX_PX = CHART_HEIGHT_PX + 40

# What makes the axis scroll instead of squeezing 991 bars into the page width.
#
# Both halves are needed and neither is optional. The container rule turns the
# box into a horizontal scroller; the chart rule is what gives it something to
# scroll, by forcing the chart's own element wider than the page. Plotly inside
# Streamlit measures its container and redraws to fit it, so the width has to be
# set on the element rather than on the figure or the chart call: verified in a
# real browser on 2026-08-18, a figure carrying layout.width is resized back
# down to the container (Streamlit relayouts it on every resize, and
# config={"responsive": False} does not stop that), and st.plotly_chart's own
# `width` in pixels lands on an element whose CSS caps it at 100% of the page.
# Forcing the element and letting Plotly follow it is the one arrangement that
# produced a scrollbar -- a 4,800px chart in a 1,238px box, scrolled to 3,592.
#
# flex: 0 0 auto because the element sits in a flex column that would otherwise
# shrink it back to the page width. The classes are the st-key- ones Streamlit
# derives from a container's or a widget's key, matched on their shared prefix
# so one rule covers all five metrics.
SCROLL_CSS = """
<style>
div[class*="st-key-cluster_scroll_"] {{ overflow-x: auto; }}
div[class*="st-key-cluster_chart_"] {{
    width: {width}px !important;
    max-width: {width}px !important;
    flex: 0 0 auto !important;
}}
</style>
"""

# What the sort control offers besides the metrics, and the reset it doubles
# as: node name is the order the axis has before anybody asks for another one.
NAME_ORDER = "Node name"
SORT_KEY = "cluster_sort_by"
ORDER_KEY = "cluster_sort_order"
ASCENDING = "Ascending"
DESCENDING = "Descending"

# Ascending first, so it is the default. The pair (Node name, Ascending) has to
# be the state the page opens in, because that pair is the reset -- a page whose
# untouched axis ran from h35-60 backwards to h31-01 would read as a bug in the
# node ordering rather than as a sort nobody asked for.
ORDERS = [ASCENDING, DESCENDING]

SORT_HELP = (
    "Sorting by a metric reorders every chart on the page, not just that "
    "one, so reading down a column stays about a single node. "
    f"\"{NAME_ORDER}\" is the reset."
)

st.title("Cluster")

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
                sort_slot, order_slot = st.columns(2, vertical_alignment="bottom")
                with sort_slot:
                    sort_label = st.selectbox(
                        "Sort by",
                        [NAME_ORDER] + [label for label, _ in metrics.METRICS],
                        key=SORT_KEY, help=SORT_HELP,
                    )
                with order_slot:
                    order_label = st.radio(
                        "Order", ORDERS,
                        horizontal=True, key=ORDER_KEY,
                    )

                sort_column = dict(metrics.METRICS).get(sort_label)
                descending = order_label == DESCENDING
                node_order = stats.group_order(
                    df, "node_name", sort_column, descending=descending
                )
                chart_px = max(
                    MIN_CHART_PX, NODE_SLOT_PX * max(len(node_order), 1)
                )
                # After the node count is known: the width is a property of the
                # selection, not of the page.
                st.markdown(
                    SCROLL_CSS.format(width=chart_px), unsafe_allow_html=True
                )

                st.caption(
                    f"{len(df):,} rows · {len(node_order):,} nodes · "
                    "scroll sideways for the rest of them · drag a box across "
                    "the bars to list the nodes under it"
                )
                # Every row for every node in the selection: the sort reorders
                # the bars and "Show zeros" decides whether a node that
                # reported nothing gets one, and neither is a filter. See
                # export.py, which makes the same promise on every page.
                export.button("cluster", df, selection)

                for label, metric_column in metrics.METRICS:
                    unit = metrics.UNITS[metric_column]
                    suffix = f" {unit}" if unit else ""

                    # The skipped count is recomputed below as `silent`, from
                    # the page's own node order rather than from this frame, so
                    # that the caption counts the same nodes the axis holds.
                    rows, _skipped = stats.group_spread(
                        df, "node_name", metric_column
                    )
                    measured = {row["name"] for row in rows}
                    silent = [
                        name for name in node_order if name not in measured
                    ]
                    if selection["show_zeros"]:
                        # A node whose every reading on this metric is 0 has no
                        # median, so there is no bar to draw -- but it was
                        # measured, and dropping it silently would make this
                        # chart's node count differ from the one above it for a
                        # reason nothing on screen explains. Drawn flat at zero
                        # instead, which is what the reading says.
                        rows = rows + [
                            {"name": name, "value": 0.0, "lo": 0.0, "hi": 0.0,
                             "samples": int((df["node_name"] == name).sum())}
                            for name in silent
                        ]
                    ordered = stats.arranged(rows, node_order)

                    # Outside the box, because the box scrolls: the figure's
                    # own title and its value axis both slide out of view once
                    # the reader is a few hundred nodes along, and a chart
                    # naming no metric is not readable. The exact numbers are
                    # in each bar's hover, which travels with the bar.
                    st.markdown(f"**{label}** — median, whiskered to min–max")
                    with st.container(
                        key=f"cluster_scroll_{metric_column}",
                        height=SCROLL_BOX_PX,
                    ):
                        event = st.plotly_chart(
                            charts.build_node_bars(
                                ordered, label, value_suffix=suffix
                            ),
                            key=f"cluster_chart_{metric_column}",
                            height=CHART_HEIGHT_PX,
                            config=charts.PLOT_CONFIG,
                            on_select="rerun",
                        )

                    # Only what the reader selected. A bar is one node here, so
                    # a single click names one -- the panel earns its place on a
                    # box drag across a stretch of the axis, which is how a
                    # reader asks "which nodes are in this dip" on a chart that
                    # is hundreds of bars wide.
                    panels.node_list(
                        filters.selected_categories(event),
                        f"{label} — selected bars",
                    )

                    if silent:
                        shown = (
                            "drawn at zero" if selection["show_zeros"]
                            else "not drawn"
                        )
                        st.caption(
                            f"{len(silent):,} of {len(node_order):,} nodes "
                            f"reported no {label} reading — every value 0 — "
                            f"and are {shown}."
                        )
