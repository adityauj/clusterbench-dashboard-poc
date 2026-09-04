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
import stats

# pairs_only is what makes this page find its own subject matter. It restricts
# the Partition and Benchmark lists to rows whose node_name names two nodes, so
# the page offers exactly the benchmarks that measure a link -- today only OSU,
# but the name "OSU" appears nowhere in this file. A partition that never ran
# one never appears, and a second pair-reporting benchmark would appear by
# itself.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    top_x=True,
    pairs_only=True,
    required=("partition", "benchmark"),
)

st.title("Interconnect")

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
                top_x = selection["top_x"]
                # Links, not rows: a link is measured up to five times, and
                # "1,241 rows" invites the reader to expect 1,241 bars.
                st.caption(
                    f"{len(pair_rows):,} rows · "
                    f"{pair_rows[pairs.LINK].nunique():,} links · "
                    "ranked by distance from the selection median"
                )
                dropped = len(df) - len(pair_rows)
                if dropped:
                    # Every row in results.db split into exactly two endpoints
                    # on 2026-08-07, so this caption is silent today. It exists
                    # because a shape nobody has specified a meaning for must
                    # be visibly excluded rather than quietly averaged in.
                    st.caption(
                        f"{dropped:,} rows do not name exactly two nodes and "
                        "are not shown."
                    )

                # `pair_rows`, so the file matches the rankings: rows that do
                # not name exactly two nodes are excluded here exactly as they
                # are on screen. node_a, node_b and link are this page's own
                # split and export.to_csv drops them -- node_name still holds
                # both endpoints, comma-joined, as results.db stores it.
                export.button("interconnect", pair_rows, selection)

                for label, metric_column in metrics.METRICS:
                    unit = metrics.UNITS[metric_column]
                    suffix = f" {unit}" if unit else ""

                    link_ranked, link_skipped, reference = stats.rank_by_deviation(
                        pair_rows, pairs.LINK, metric_column, top_x
                    )
                    node_ranked, node_skipped, _ref = stats.rank_by_deviation(
                        pairs.endpoints(pair_rows, metric_column),
                        "node", metric_column, top_x,
                    )

                    link_column, node_column = st.columns(2)
                    with link_column:
                        st.plotly_chart(
                            charts.build_ranking(
                                link_ranked,
                                f"Top {top_x} links — {label}",
                                value_suffix=suffix,
                                signed=True,
                            ),
                            key=f"links_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )
                    with node_column:
                        st.plotly_chart(
                            charts.build_ranking(
                                node_ranked,
                                f"Top {top_x} nodes — {label}",
                                value_suffix=suffix,
                                signed=True,
                            ),
                            key=f"nodes_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )

                    if reference is None:
                        # The metric was never read for this selection --
                        # temperature_c reads zero on every pair row in every
                        # partition, so this is the normal case for it.
                        st.caption(f"No readings for {label} in this selection.")
                    else:
                        st.caption(
                            f"{label}: selection median {reference:,.1f}{suffix} — "
                            "bars show each link's and node's distance from it."
                        )
                        # Every other page reports what it left out; without
                        # this, a link measured only on a dead sensor vanished
                        # from the ranking with nothing said. reference is not
                        # None here, so this is the partial case -- some links
                        # read zero on this metric while others did not.
                        if link_skipped or node_skipped:
                            st.caption(
                                f"Not ranked for {label}: {link_skipped:,} "
                                f"links and {node_skipped:,} nodes, whose "
                                "every reading was 0."
                            )
