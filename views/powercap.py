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

# The only page that reads the capped slice, and it reads nothing else. The
# uncapped runs used to be fetched as a second query and drawn beside the sweep
# as a baseline; that was removed on 2026-08-08 at the reader's request. This
# page answers "what did each cap level do", and an uncapped violin on the same
# axis is a different question wearing the same shape.
#
# Option lists therefore offer only what the sweep covers (2026-08-08: two
# partitions, two benchmarks, six cap levels, four nodes each -- all read from
# the database, since the sweep is expected to widen).
SPEC = filters.Spec(
    cap_mode="capped",
    partition="single",
    node="multi",
    benchmark="single",
    power_cap="multi",
    dates=True,
    exclude_jobs=True,
    zero_toggle=True,
    required=("partition", "benchmark"),
)

# The violins group on the cap that was actually set, straight off the column.
# No synthesised label: with the uncapped baseline gone there is nothing on the
# axis that is not a real cap level.
CAP_COLUMN = "gpu_power_cap"

# What identifies one run of one GPU. Rows sharing these should differ only by
# the cap that was set -- where they do not, the cap column does not say which
# measurement belongs to which level. See stats.unfanned.
RUN_KEYS = ("partition", "benchmark_name", "job_id", "node_name", "gpu_id")

# Says what the reader is looking at rather than only that rows went missing.
# Measured on 2026-08-08: 11,520 of 13,728 capped rows sat in (job, gpu) groups
# of 36 -- six cap levels crossed with six measurements -- so every level
# carried every measurement and all six violins came out identical.
AMBIGUOUS_CAP_NOTE = (
    "A run should hold one row per cap level. Where it holds the cross product "
    "of every level with every measurement instead, the cap column cannot say "
    "which reading came from which cap, and grouping by it would draw "
    "identical violins that read as \"capping changes nothing\". Those rows "
    "are excluded rather than guessed at. This is a property of results.db, "
    "not of the dashboard."
)

st.title("Powercap")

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
            swept = db.get_rows(
                SPEC.cap_mode,
                (selection["partition"],),
                (selection["benchmark"],),
                nodes=selection["node"],
                power_caps=selection["power_cap"],
                date_from=selection["date_from"],
                date_to=selection["date_to"],
            )
        except duckdb.Error:
            logging.exception("Failed to read results.db")
            st.error("Couldn't read results.db, retry in a moment.")
        else:
            # Before stats.unfanned, so an excluded run cannot make a
            # surviving run's cap label look ambiguous by leaving its
            # measurements behind, and before the export button takes
            # `frame`.
            swept, excluded = jobs.exclude(swept, selection["exclude_jobs"])
            panels.exclusion_note(excluded)

            # Rows whose cap level cannot be trusted are dropped before
            # anything is drawn. Grouping by a label that carries every
            # measurement produces six identical violins that look like a
            # finding -- "capping changes nothing" -- when they are an artefact
            # of the table, not a property of the hardware.
            frame, dropped, total = stats.unfanned(swept, RUN_KEYS, CAP_COLUMN)

            dated = selection["date_from"] is not None or (
                selection["date_to"] is not None
            )

            if frame.empty:
                if dated:
                    # Not a coincidence worth leaving unexplained. Every swept
                    # row that survives stats.unfanned carries
                    # epoch_timestamp = 0 -- the timestamp-capture bug -- and
                    # db drops those as soon as either bound is set, because a
                    # run with no timestamp cannot honestly be placed in a
                    # window. So on this slice ANY date window empties the
                    # page, and "No data for this selection" would send the
                    # reader hunting for a window that does not exist.
                    st.warning(
                        "No swept runs can be placed in a date window: the "
                        "runs whose cap level is usable carry no timestamp "
                        "(stored as 0), and a date filter excludes those. "
                        "Clear both dates to see the sweep."
                    )
                elif excluded.rows:
                    # Third reason this page can be empty, and each has its
                    # own message: a reader told "no data for this selection"
                    # would go looking at the filters they can see rather
                    # than the exclusion they just typed. The date window
                    # stays ahead of it, because on this slice any window
                    # empties the page whatever else is set, which makes it
                    # the more complete explanation when both are true.
                    st.warning(
                        "Every swept run in this selection is in the excluded "
                        "job ids. Clear the exclusion box to see the sweep."
                    )
                elif dropped:
                    st.warning(
                        f"All {total:,} rows for this selection have an "
                        "ambiguous power cap, so none can be grouped by it."
                    )
                    st.caption(AMBIGUOUS_CAP_NOTE)
                else:
                    st.info("No data for this selection.")
            else:
                st.caption(f"{len(frame):,} rows")
                if dropped:
                    st.warning(
                        f"{dropped:,} of {total:,} rows dropped: their run "
                        "holds more rows than cap levels, so the cap column "
                        "does not say which measurement belongs to which cap."
                    )
                    st.caption(AMBIGUOUS_CAP_NOTE)

                # `frame`, not `swept`: the ambiguous rows are off the screen
                # and the warning above has just said so, and a file holding
                # rows the page reported as unusable would be a second,
                # contradictory answer. The count in the caption is the count
                # in the file.
                export.button("powercap", frame, selection)

                columns = st.columns(2)
                for i, (label, metric_column) in enumerate(metrics.METRICS):
                    with columns[i % 2]:
                        st.plotly_chart(
                            charts.build_cap_violin(
                                frame, metric_column, label, CAP_COLUMN,
                                hide_zeros=not selection["show_zeros"],
                            ),
                            key=f"violin_{metric_column}",
                            config=charts.PLOT_CONFIG,
                        )
                        # Zeros stay in the violins -- a violin is a
                        # distribution chart -- so the caption is what stops a
                        # lobe sitting on the axis from reading as a real
                        # measurement of nothing.
                        note = stats.zero_note(
                            stats.metric_stats(frame[metric_column].to_numpy()),
                            shown=selection["show_zeros"],
                        )
                        if note:
                            st.caption(note)
