import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"


def build_histogram(df, metric_column, label, color_column=None):
    fig = px.histogram(df, x=metric_column, color=color_column, title=label)
    # Plotly's default barmode is "relative" (stacked), which hides each
    # group's individual shape. The point of "Color by" is to compare
    # per-group distributions against each other, so groups must overlay
    # with partial opacity rather than stack. Harmless (and simpler than
    # conditioning on color_column) to set this even for the single-color
    # case, since there's nothing else to overlay there.
    fig.update_layout(xaxis_title=label, yaxis_title="Count", barmode="overlay")
    fig.update_traces(opacity=0.75)
    return fig


def build_distribution(df, metric_column, label):
    """Builds one metric's distribution figure with its median and fluctuation.

    Bars are coloured by their own count along viridis, so a dense region is
    bright and a sparse one dark. Plotly Express cannot express that -- a
    histogram trace has one colour per group, not per bar -- hence the explicit
    numpy binning.

    Zero values stay in the bars (they are real rows) but never reach the
    median or the percentage; see stats.metric_stats. A metric that is entirely
    zero has no median, so no line is drawn and the badge reads N/A.
    """
    values = df[metric_column].to_numpy(dtype="float64")
    # A fixed bin count, not numpy's 'auto': Freedman-Diaconis on 40k rows
    # yields hundreds of bins, which turns the shape into noise and makes the
    # per-bar colour meaningless.
    edges = np.histogram_bin_edges(values, bins=BIN_COUNT)
    counts, _ = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=centers,
        y=counts,
        width=np.diff(edges),
        marker=dict(color=counts, colorscale=COLORSCALE, showscale=False),
        hovertemplate="%{x:,.1f}<br>count %{y}<extra></extra>",
        showlegend=False,
    ))

    summary = stats.metric_stats(values)
    if summary["median"] is not None:
        fig.add_vline(
            x=summary["median"],
            line=dict(dash="dash", color=MEDIAN_LINE_COLOR),
            annotation_text=f"median = {summary['median']:,.1f}",
            annotation_position="top",
        )
    fig.add_annotation(
        xref="paper", yref="paper", x=1, y=1,
        xanchor="right", yanchor="bottom",
        showarrow=False, align="right",
        text=_fluctuation_text(summary),
    )

    fig.update_layout(
        title=label,
        xaxis_title=label,
        yaxis_title="Count",
        barmode="overlay",
        bargap=0,
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _fluctuation_text(summary):
    """The top-right badge: the widest deviation from the median, as a
    percentage of it. N/A when there is no median to deviate from."""
    if summary["fluct_pct"] is None:
        return "N/A"
    return f"±{summary['fluct_pct']:.1f}%"
