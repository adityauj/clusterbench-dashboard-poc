import math

import numpy as np
import plotly.colors
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
MIN_BIN_COUNT = 5
MAX_STATS_BLOCK_GROUPS = 6
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"


def bin_count(n):
    """Bins for n values: ceil(sqrt(n)), clamped to [MIN_BIN_COUNT, BIN_COUNT].

    A single node contributes on the order of ten runs, and ten values across
    fifty bins is ten count-1 bars -- a picket fence, not a distribution.

    The rule applies to every caller, not just the Node page: the problem
    belongs to the sample size, not to the page asking, and two binning rules
    would stop the Node page's histogram matching the Histograms page it is
    supposed to mirror. Fifty bins are still reached at 2,500 samples, which
    any wide selection clears.
    """
    if n <= 0:
        return MIN_BIN_COUNT
    return int(min(BIN_COUNT, max(MIN_BIN_COUNT, math.ceil(math.sqrt(n)))))


# Top-right of the plot area, right-aligned, sitting just above the frame.
_STATS_BLOCK_POSITION = dict(
    xref="paper", yref="paper", x=1, y=1,
    xanchor="right", yanchor="bottom",
    showarrow=False, align="right",
)


def build_distribution(df, metric_column, label, group_column=None):
    """Builds one metric's distribution figure with its median(s) and fluctuation.

    One group (group_column=None, or a column with a single distinct value)
    gives a single histogram whose bars are coloured by their own count along
    viridis -- dense regions bright, sparse regions dark. Plotly Express cannot
    express that (a histogram trace has one colour per group, not per bar),
    hence the explicit numpy binning.

    Two or more groups overlay, each a flat viridis sample, all binned against
    shared edges so their shapes are comparable. Every group gets a dashed
    median line in its own colour, and their statistics are listed in one
    top-right block -- labels on the lines themselves collide once the
    distributions overlap.

    Zero values stay in the bars (they are real rows) but never reach the
    median or the percentage; see stats.metric_stats. A group that is entirely
    zero has no median, so it gets no line and reads N/A in the block.
    """
    # Edges span every value in the selection, zeros included, because zeros
    # remain in the chart. An explicit count, not numpy's 'auto': Freedman-
    # Diaconis on 40k rows yields hundreds of bins, which turns the shape into
    # noise and makes the per-bar colour meaningless. See bin_count for why
    # the count is not simply fixed at fifty.
    edges = np.histogram_bin_edges(
        df[metric_column].to_numpy(dtype="float64"), bins=bin_count(len(df))
    )
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)

    groups = _groups(df, group_column)
    summaries = [
        (name, stats.metric_stats(frame[metric_column].to_numpy(dtype="float64")))
        for name, frame in groups
    ]
    grouped = len(groups) > 1

    fig = go.Figure()
    if grouped:
        colors = plotly.colors.sample_colorscale(
            COLORSCALE, list(np.linspace(0, 1, len(groups)))
        )
        for (name, frame), color in zip(groups, colors):
            counts, _ = np.histogram(
                frame[metric_column].to_numpy(dtype="float64"), bins=edges
            )
            fig.add_trace(go.Bar(
                x=centers,
                y=counts,
                width=widths,
                name=name,
                opacity=0.75,
                marker=dict(color=color),
                hovertemplate=f"{name}<br>%{{x:,.1f}}<br>count %{{y}}<extra></extra>",
            ))
    else:
        colors = [MEDIAN_LINE_COLOR]
        counts, _ = np.histogram(
            groups[0][1][metric_column].to_numpy(dtype="float64"), bins=edges
        )
        fig.add_trace(go.Bar(
            x=centers,
            y=counts,
            width=widths,
            marker=dict(color=counts, colorscale=COLORSCALE, showscale=False),
            hovertemplate="%{x:,.1f}<br>count %{y}<extra></extra>",
            showlegend=False,
        ))

    for (name, summary), color in zip(summaries, colors):
        if summary["median"] is None:
            continue
        if grouped:
            fig.add_vline(x=summary["median"], line=dict(dash="dash", color=color))
        else:
            fig.add_vline(
                x=summary["median"],
                line=dict(dash="dash", color=color),
                annotation_text=f"median = {summary['median']:,.1f}",
                annotation_position="top",
            )

    if not grouped:
        fig.add_annotation(**_STATS_BLOCK_POSITION, text=_fluctuation_text(summaries[0][1]))
    elif len(groups) <= MAX_STATS_BLOCK_GROUPS:
        fig.add_annotation(**_STATS_BLOCK_POSITION, text="<br>".join(
            f"{name}   {_group_stats_text(summary)}" for name, summary in summaries
        ))
    # Past MAX_STATS_BLOCK_GROUPS the block is dropped: seven or more lines
    # overflow the plot area. views/histograms.py captions the page instead.

    fig.update_layout(
        title=label,
        xaxis_title=label,
        yaxis_title="Count",
        barmode="overlay",
        bargap=0,
        template="plotly_white",
        showlegend=grouped,
    )
    return fig


def _groups(df, group_column):
    """[(name, frame)] sorted by name, or one unnamed entry when ungrouped.

    Sorting keeps colour assignment stable across reruns for an unchanged
    selection. Adding a group still re-samples the scale and can shift an
    existing group's colour -- the legend, not colour memory, is the reference.
    """
    if group_column is None:
        return [(None, df)]
    return list(df.groupby(group_column, sort=True))


def _fluctuation_text(summary):
    """The single-group badge: the widest deviation from the median, as a
    percentage of it. N/A when there is no median to deviate from."""
    if summary["fluct_pct"] is None:
        return "N/A"
    return f"±{summary['fluct_pct']:.1f}%"


def _group_stats_text(summary):
    """One group's entry in the multi-group block."""
    if summary["median"] is None:
        return "N/A"
    return f"med {summary['median']:,.1f}   ±{summary['fluct_pct']:.1f}%"
