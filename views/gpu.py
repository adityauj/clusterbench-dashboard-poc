import logging
import math

import duckdb
import streamlit as st

import charts
import db
import export
import filters
import jobs
import gpu
import metrics
import panels

# Single-select on both, for the reason Timeline, Health and Node all record:
# pooling two benchmarks puts two unrelated value scales inside one node's
# cell, and pooling partitions ranks nodes by which hardware they are.
#
# gpu_only is what makes this page find its own subject matter: the option
# lists hold only combinations that reported a GPU id, so a CPU benchmark
# never appears here and a GPU benchmark added later appears on its own.
SPEC = filters.Spec(
    cap_mode="no_cap",
    partition="single",
    benchmark="single",
    dates=True,
    exclude_jobs=True,
    top_x=True,
    zero_toggle=True,
    gpu_only=True,
    required=("partition", "benchmark"),
)

RANK_KEY = "gpu_rank_metric"
REFERENCE_KEY = "gpu_reference"
THRESHOLD_KEY = "gpu_threshold"
RECENT_KEY = "gpu_recent_runs"
PAGE_KEY = "gpu_page"

# How many nodes one page of the grid draws. Ten rows of five metrics is
# fifty Plotly figures, each with up to eight traces, and Streamlit renders
# every figure on every rerun -- the whole Top X at fifty would be 250. The
# ranking still runs over the whole Top X, so page 3 is genuinely nodes 21-30
# of it rather than the top ten of a re-ranked remainder.
ROWS_PER_PAGE = 10


def _reference_label(column):
    """The reference box's label, carrying the metric's unit.

    Without it the box reads "Reference" beside a metric picker and says
    nothing about what of -- and the unit changes under the reader every time
    they change the ranking metric, which is exactly when they need telling.
    """
    unit = metrics.UNITS[column]
    return f"Reference ({unit})" if unit else "Reference"


def _trend_text(entry):
    """A node's early/recent counts, or why there are none.

    Raw counts rather than percentages: with a median of 8-10 runs per node
    the halves are thin, and "3/4 early, 0/5 recent" rendered as "75% to 0%"
    would overstate what four runs can support.
    """
    if entry["trend"] is None:
        return "too few runs"
    early_bad, early_all, late_bad, late_all = entry["trend"]
    return f"{early_bad}/{early_all} early · {late_bad}/{late_all} recent"


def _headline(entry):
    return (
        f"**{entry['name']}** · flagged {entry['flagged']:,}/{entry['total']:,} "
        f"runs ({entry['score'] * 100:,.0f}%) · worst "
        f"{entry['worst_pct']:+,.1f}% on {entry['worst_gpu_id']} · "
        f"{_trend_text(entry)}"
    )


def _page_number(pages):
    """The grid's page, clamped into range before its widget is built.

    Streamlit raises StreamlitAPIException on a session-state value above a
    number_input's max_value, so lowering Top X or widening the threshold
    while parked on a high page would crash the page rather than move the
    reader to the last one. This is the same "fix the stored value before the
    widget reads it" order filters.prune uses, and for the same reason.
    """
    stored = int(st.session_state.get(PAGE_KEY) or 1)
    st.session_state[PAGE_KEY] = min(max(stored, 1), pages)
    return st.number_input(
        "Page", min_value=1, max_value=pages, step=1, key=PAGE_KEY,
    )


st.title("GPU")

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
                rank_label = st.selectbox(
                    "Rank by",
                    [label for label, _ in metrics.METRICS],
                    key=RANK_KEY,
                )
                rank_column = dict(metrics.METRICS)[rank_label]

                controls = st.columns(3)
                with controls[0]:
                    reference = st.number_input(
                        _reference_label(rank_column),
                        value=None, key=REFERENCE_KEY,
                        help=(
                            "Leave blank to compare each GPU against the "
                            "median of its own node's GPUs on that run. Give "
                            "a value to compare against it instead. It "
                            "applies to the ranking metric only — the other "
                            "columns keep their per-run node median."
                        ),
                    )
                with controls[1]:
                    threshold = st.number_input(
                        "Threshold %", min_value=0.1,
                        value=gpu.DEFAULT_THRESHOLD_PCT, step=0.5,
                        key=THRESHOLD_KEY,
                    )
                with controls[2]:
                    recent_runs = st.number_input(
                        "Recent runs", min_value=1,
                        value=gpu.DEFAULT_RECENT_RUNS, step=1,
                        key=RECENT_KEY,
                        help=(
                            "How many of a node's last runs count as "
                            "'recent' in the trend column. Everything before "
                            "them is 'early'."
                        ),
                    )

                if reference is not None and reference <= 0:
                    st.warning(
                        "Reference must be greater than 0 — there is no "
                        "percentage of zero. Comparing against each run's "
                        "node median instead."
                    )
                    reference = None

                lost_rows, lost_nodes = gpu.missing_timestamps(df)
                gpu_ids = gpu.gpu_order(df)

                runs = gpu.run_deviations(df, rank_column, reference)
                ranked, counts = gpu.rank_nodes(
                    runs, threshold, int(recent_runs), selection["top_x"]
                )

                basis = (
                    f"{reference:,.4g}" if reference is not None
                    else "each run's node median"
                )
                st.caption(
                    f"{len(df):,} rows · {counts['nodes']:,} nodes with "
                    f"usable GPU runs · {counts['flagged_nodes']:,} have a "
                    f"GPU more than {threshold:,.4g}% from {basis} on "
                    f"{rank_label} · colours are {', '.join(gpu_ids)} in order"
                )
                if lost_rows:
                    st.caption(
                        f"{lost_rows:,} GPU rows across {lost_nodes:,} nodes "
                        "carry no timestamp and are not drawn — this page's "
                        "x axis is time and they cannot be placed on it."
                    )

                # The runs the ranking was computed from, not the ranking.
                # The score, the trend and the deviations are this page's
                # arithmetic and none of them is a column of results.db; and
                # it is the whole selection rather than the page of rows on
                # screen, for the reason Timeline records -- a ranking
                # narrows what is drawn.
                export.button("gpu", df, selection)

                if not ranked:
                    st.info(
                        f"No node has a GPU more than {threshold:,.4g}% from "
                        f"{basis} on {rank_label} in this selection."
                    )
                else:
                    pages = math.ceil(len(ranked) / ROWS_PER_PAGE)
                    page = _page_number(pages)
                    start = (int(page) - 1) * ROWS_PER_PAGE
                    shown = ranked[start:start + ROWS_PER_PAGE]
                    st.caption(
                        f"rows {start + 1:,}–{start + len(shown):,} of "
                        f"{len(ranked):,}"
                    )

                    for entry in shown:
                        st.markdown(_headline(entry))
                        node_rows = df[df["node_name"] == entry["name"]]
                        columns = st.columns(len(metrics.METRICS))
                        for column, (label, metric_column) in zip(
                            columns, metrics.METRICS
                        ):
                            with column:
                                # The typed reference and the chosen threshold
                                # belong to the ranking metric alone: one
                                # number cannot serve five columns whose units
                                # are a unitless score, watts, megahertz and
                                # degrees. Every other column falls back to
                                # its own per-run node median at the default
                                # cut, so at the page's defaults every column
                                # including this one uses the identical rule.
                                is_rank = metric_column == rank_column
                                st.plotly_chart(
                                    charts.build_gpu_timeline(
                                        node_rows, metric_column, label,
                                        gpu_ids,
                                        reference=reference if is_rank else None,
                                        threshold_pct=(
                                            threshold if is_rank
                                            else gpu.DEFAULT_THRESHOLD_PCT
                                        ),
                                        hide_zeros=not selection["show_zeros"],
                                    ),
                                    key=f"gpu_{entry['name']}_{metric_column}",
                                    config=charts.PLOT_CONFIG,
                                )
