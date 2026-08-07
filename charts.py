import math

import numpy as np
import pandas as pd
import plotly.colors
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
MIN_BIN_COUNT = 5
MAX_STATS_BLOCK_GROUPS = 6
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"
ROLLING_WINDOW = 5
ROLLING_LINE_COLOR = "#21918c"          # viridis mid-teal
BAND_COLOR = "rgba(68, 1, 84, 0.15)"    # viridis dark, translucent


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


def build_timeline(df, metric_column, label, gpu_median=False):
    """One metric's runs over time for a single node.

    GPU benchmarks store one row per GPU, so a node emits several rows at one
    timestamp, and those rows genuinely differ -- a single degrading GPU is
    visible in the data. With gpu_median off every GPU gets its own
    viridis-sampled trace; with it on they collapse to the per-timestamp
    median, with a shaded min-max band so the spread survives the collapse.
    A CPU benchmark stores an empty gpu_id and draws one line.

    The dashed horizontal line is the node's median for this metric -- the
    same number the paired histogram marks vertically, which is what ties the
    two panels together. The rolling median is drawn over the per-timestamp
    median regardless of mode: sampling is irregular, and slow drift is
    otherwise invisible against run-to-run noise.

    Zeros are plotted, because they are real rows, but never reach either
    median; see stats.metric_stats.
    """
    frame = df.assign(
        _t=pd.to_datetime(df["epoch_timestamp"], unit="s", utc=True)
    ).sort_values("_t")
    gpu_ids = _gpu_ids(frame)

    fig = go.Figure()
    if gpu_ids and gpu_median:
        grouped = frame.groupby("_t")[metric_column]
        lo, mid, hi = grouped.min(), grouped.median(), grouped.max()
        times = list(mid.index)
        # Out along the minima and back along the maxima: one closed polygon,
        # which is how a filled band is expressed as a single trace.
        fig.add_trace(go.Scatter(
            x=times + times[::-1],
            y=list(lo) + list(hi)[::-1],
            fill="toself", fillcolor=BAND_COLOR, line=dict(width=0),
            name="GPU min–max", hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=times, y=list(mid), mode="lines+markers",
            name="median across GPUs", line=dict(color=MEDIAN_LINE_COLOR),
        ))
    elif gpu_ids:
        colors = plotly.colors.sample_colorscale(
            COLORSCALE, list(np.linspace(0, 1, len(gpu_ids)))
        )
        for gpu, color in zip(gpu_ids, colors):
            part = frame[frame["gpu_id"] == gpu]
            fig.add_trace(go.Scatter(
                x=part["_t"], y=part[metric_column], mode="lines+markers",
                name=gpu, line=dict(color=color),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=frame["_t"], y=frame[metric_column], mode="lines+markers",
            name=label, line=dict(color=MEDIAN_LINE_COLOR), showlegend=False,
        ))

    per_timestamp = frame.groupby("_t")[metric_column].median()
    rolling = per_timestamp.rolling(ROLLING_WINDOW, min_periods=1).median()
    fig.add_trace(go.Scatter(
        x=list(rolling.index), y=list(rolling), mode="lines",
        name=f"rolling median ({ROLLING_WINDOW})",
        line=dict(dash="dot", color=ROLLING_LINE_COLOR),
    ))

    summary = stats.metric_stats(frame[metric_column].to_numpy(dtype="float64"))
    if summary["median"] is not None:
        fig.add_hline(
            y=summary["median"],
            line=dict(dash="dash", color=MEDIAN_LINE_COLOR),
            annotation_text=f"median = {summary['median']:,.1f}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=label,
        xaxis_title="Time (UTC)",
        yaxis_title=label,
        template="plotly_white",
        showlegend=bool(gpu_ids),
    )
    return fig


def _gpu_ids(frame):
    """Sorted distinct GPU ids, or [] for a benchmark that reports no GPUs.

    CPU benchmarks store an empty string, not NULL, so the emptiness test is
    on the string rather than on isna().
    """
    if "gpu_id" not in frame.columns:
        return []
    values = frame["gpu_id"].dropna().astype(str)
    return sorted(v for v in values.unique() if v.strip())
