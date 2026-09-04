import logging
from datetime import datetime, timezone

import duckdb
import streamlit as st

import db
import export
import filters
import jobs
import health
import metrics
import panels

# Single-select on both, for the reason Timeline and Node already record:
# pooling two benchmarks or two partitions produces a figure describing which
# benchmark ran rather than how a node is behaving. That z is unitless and
# would PERMIT pooling here is true and was weighed; it was rejected because a
# node would then occupy one row per benchmark, and a triage list whose primary
# key is not the thing being triaged is harder to read, not easier.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    top_x=True,
    zero_toggle=True,
    cohort_toggle=True,
    required=("partition", "benchmark"),
)

# Which metric the table is ranked by, and therefore which one the bad/N count
# and the span describe. A selectbox rather than a sortable column header:
# st.dataframe's own sort is client-side and cannot change what bad/N counted,
# so a reader sorting by a header would see a persistence column that no longer
# matched the order in front of them.
SORT_KEY = "health_sort_metric"


def _day(epoch):
    """One date, or "unknown" for the timestamp-capture bug.

    epoch_timestamp = 0 marks a run whose timestamp was not captured, not a run
    at the epoch. Printing it as 1970 would invite the reader to believe a date
    the data does not have.
    """
    if not epoch:
        return "unknown"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")


def _span(first, last):
    """The dates a persistence window covers, or an em dash.

    Printed because a node's "last N runs" may stretch back months at the
    cadence some partitions run at -- multinode nodes averaged 15 runs over
    350 days on 2026-08-08. A count of 9/10 means something different over a
    week than over nine months, and this column is what lets the reader tell.
    """
    if first is None or last is None:
        return "—"
    return f"{_day(first)} .. {_day(last)}"


def _cell(z, peers):
    """One z cell: the number, or why there is not one.

    Two different absences, two different words. Too few peers is a property
    of the partition; no spread is a property of the readings. A single "N/A"
    for both would leave a reader unable to tell a three-node partition from a
    metric whose sensors all report the same number.
    """
    if peers < health.MIN_PEERS:
        return "insufficient peers"
    if z is None or z != z:
        return "no spread"
    return f"{z:+,.1f}"


def _header(label, column):
    unit = metrics.UNITS[column]
    return f"z {label}" + (f" ({unit})" if unit else "")


st.title("Health")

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
                sort_label = st.selectbox(
                    "Rank by",
                    [label for label, _ in metrics.METRICS],
                    key=SORT_KEY,
                )
                sort_column = dict(metrics.METRICS)[sort_label]
                mode = selection["cohort"]

                table, counts = health.node_table(df, mode, sort_column)
                shown = table.head(selection["top_x"])

                st.caption(
                    f"{len(df):,} rows · {counts['nodes']:,} nodes · "
                    f"z is {mode.lower()} against peers on the same partition "
                    f"and benchmark · the recent count and the span describe "
                    f"{sort_label}, the metric this table is ranked by"
                )

                # The runs the table was computed from, not the table. The z
                # scores, the recent count and the span are this page's
                # arithmetic over peers, and none of them is a column of
                # results.db -- exporting them would break the one promise the
                # button makes on every other page, that the file loads back
                # against the table it came from. It is also the whole
                # selection rather than the Top X rows on screen, for the
                # reason Timeline records: a ranking narrows what is drawn.
                export.button("health", df, selection)

                display = shown[["node_name"]].rename(
                    columns={"node_name": "Node"}
                )
                for label, column in metrics.METRICS:
                    display[_header(label, column)] = [
                        _cell(z, peers)
                        for z, peers in zip(
                            shown[f"z_{column}"], shown["peers"]
                        )
                    ]
                display["Recent"] = [
                    f"{row.bad:,}/{row.total:,}" if row.total else "—"
                    for row in shown.itertuples()
                ]
                display["Span"] = [
                    _span(row.first, row.last) for row in shown.itertuples()
                ]
                display["Window"] = [
                    "whole range" if width is health.WHOLE_RANGE else f"{width}d"
                    for width in shown["width_days"]
                ]
                # Present only when the benchmark reports GPU ids at all, and
                # absent rather than blank otherwise: an all-em-dash column
                # beside a CPU benchmark reads as missing data instead of as a
                # question that does not apply.
                if shown["worst_gpu_id"].notna().any():
                    display["Worst GPU"] = [
                        "—" if gpu is None else f"{gpu} ({deviation:+,.1f})"
                        for gpu, deviation in zip(
                            shown["worst_gpu_id"], shown["worst_gpu_deviation"]
                        )
                    ]

                st.dataframe(display, hide_index=True, width="stretch")

                if counts["insufficient"]:
                    st.caption(
                        f"{counts['insufficient']:,} of {counts['nodes']:,} "
                        f"nodes have fewer than {health.MIN_PEERS} peers to "
                        "compare against and are not scored — peer-relative "
                        "health is not defined for a handful of machines."
                    )
                if counts["no_spread"]:
                    st.caption(
                        f"{counts['no_spread']:,} of {counts['nodes']:,} "
                        "nodes sit in a cohort whose peers all read the same "
                        "value, so there is no spread to measure against."
                    )
