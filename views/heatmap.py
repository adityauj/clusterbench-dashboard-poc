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
import pairs

# The same pairs_only spec the Interconnect page uses, and for the same reason:
# it restricts the Partition and Benchmark lists to rows whose node_name names
# two nodes, so this page offers exactly the benchmarks that measured a link
# without naming one. Today that is OSU; a second link benchmark would appear
# here by itself.
#
# No Top X: a matrix is not a ranking, and there is nothing to take the top of.
# No "Show zeros" either, for the reason Interconnect has none -- every cell is
# a median, medians have always excluded the readings that were never taken, so
# the switch would visibly do nothing.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    pairs_only=True,
    required=("partition", "benchmark"),
)

# Two panels a row, as the Histograms page lays its metrics out. The point of
# two rather than one is the size: a link matrix at half the page width is
# small enough that the whole grid is on screen at once, which is what makes
# the shape of it -- a thin diagonal of measured cells in a mostly empty
# square -- the first thing a reader sees.
COLUMNS = 2

st.title("Heatmap")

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
            # Before pairs.split, so the link rows this page draws are
            # drawn from the runs that survived the exclusion, and before
            # the export button takes pair_rows.
            df, excluded = jobs.exclude(df, selection["exclude_jobs"])
            panels.exclusion_note(excluded)

            pair_rows = pairs.split(df)

            if pair_rows.empty:
                st.info("No data for this selection.")
            else:
                st.caption(
                    f"{len(pair_rows):,} rows · "
                    f"{pair_rows[pairs.LINK].nunique():,} links · "
                    "one cell per measured link, hover for its two nodes"
                )
                dropped = len(df) - len(pair_rows)
                if dropped:
                    # Silent on today's data: every pair row in results.db
                    # splits into exactly two endpoints. Kept for the reason
                    # views/interconnect.py keeps it -- a shape nobody has
                    # specified a meaning for must be visibly excluded rather
                    # than quietly placed in a cell.
                    st.caption(
                        f"{dropped:,} rows do not name exactly two nodes and "
                        "are not shown."
                    )

                # pair_rows, so the file matches the grid: rows that do not
                # name two nodes are excluded here exactly as they are on
                # screen. node_a, node_b and link are this page's own split and
                # export.to_csv drops them -- node_name still carries both
                # endpoints comma-joined, as results.db stores it.
                export.button("heatmap", pair_rows, selection)

                columns = st.columns(COLUMNS)
                for i, (label, metric_column) in enumerate(metrics.METRICS):
                    unit = metrics.UNITS[metric_column]
                    suffix = f" {unit}" if unit else ""
                    x_labels, y_labels, z, filled = pairs.matrix(
                        pair_rows, metric_column
                    )

                    with columns[i % COLUMNS]:
                        st.plotly_chart(
                            charts.build_pair_heatmap(
                                x_labels, y_labels, z, label,
                                value_suffix=suffix,
                            ),
                            key=f"heatmap_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )

                        if not filled:
                            # The normal case for some metrics rather than an
                            # exotic one: temperature_c read 0 on every pair
                            # row in every partition on 2026-08-18.
                            st.caption(
                                f"No {label} readings for this selection — "
                                "every link read 0."
                            )
                            continue

                        cells = len(x_labels) * len(y_labels)
                        # Said out loud on every panel, because the emptiness
                        # is the finding and not a rendering fault. A link
                        # benchmark measures the pairs somebody chose to run,
                        # which is a handful of the pairs that exist: the grid
                        # grows with the square of the node count while the
                        # measured cells grow linearly, so it gets emptier as
                        # the cluster grows.
                        st.caption(
                            f"{filled:,} of {cells:,} cells measured "
                            f"({filled / cells * 100:.2f}%) · "
                            f"{len(x_labels):,} × {len(y_labels):,} grid"
                        )
                        if max(len(x_labels), len(y_labels)) > charts.HEATMAP_TICK_LIMIT:
                            st.caption(
                                "Axis names are in the hover — there are too "
                                "many nodes to label every row and column."
                            )
