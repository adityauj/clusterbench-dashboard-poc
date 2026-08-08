import math

import numpy as np
import pandas as pd
import plotly.colors
import plotly.graph_objects as go

import stats

BIN_COUNT = 50
MIN_BIN_COUNT = 5
MAX_STATS_BLOCK_GROUPS = 6

# Passed to every st.plotly_chart on every page.
#
# doubleClick is Plotly's own default, pinned here rather than left implicit:
# it is the only way back from a zoom or a pan, every page depends on it, and
# a future config dict that omitted it would silently strip the escape hatch.
# "reset+autosize" restores the original axis ranges AND refits the plot to
# its container, which is what makes it work after a window resize too.
PLOT_CONFIG = {
    "doubleClick": "reset+autosize",
    "displaylogo": False,
}

# How many points one scatter panel draws.
#
# The Correlation page renders fifteen panels at once. Drawing them with
# Scattergl put fifteen WebGL contexts on one page, and browsers cap how many
# they will keep alive (Chrome drops the oldest past roughly sixteen) -- the
# dropped ones render as Plotly's "context lost" sad face, with their
# annotation and hover data still intact because those are not WebGL. So the
# panels are plain SVG, and this cap is what keeps SVG affordable: fifteen
# panels of a 17.5k-row selection would otherwise be a quarter of a million
# DOM nodes.
SCATTER_POINT_LIMIT = 2000
COLORSCALE = "Viridis"
MEDIAN_LINE_COLOR = "#444444"

# The box drawn around every plot area. Light enough to separate one panel
# from the next without competing with the data -- the pages lay charts out
# two and three to a row, and without a frame the eye has to use the axis
# labels to work out where one panel ends.
PLOT_BORDER_COLOR = "#d4d4d4"
PLOT_BORDER_WIDTH = 1

# The fluctuation rankings share one x axis so their bars mean the same width
# on every metric and every page.
#
# It has to clip rather than fit, because fluctuation is a percentage of the
# group's own median and a near-zero median sends it to absurd heights: on
# 2026-08-07 the worst node reached 1.3e13% on h100 Power Draw. An axis fitted
# to that renders every other bar as a single pixel -- which is the problem
# this range exists to fix, not a reason to widen it. Bars past the end are
# drawn to the edge, keep their true value on the label and in the hover, and
# are counted in a caption, so nothing is hidden by the clip.
FLUCTUATION_AXIS_MAX = 100
ROLLING_WINDOW = 5
ROLLING_LINE_COLOR = "#21918c"          # viridis mid-teal
BAND_COLOR = "rgba(68, 1, 84, 0.15)"    # viridis dark, translucent

# The one deliberate departure from viridis in this dashboard. A correlation
# coefficient is diverging -- -1 and +1 are opposite findings and 0 is neither
# -- and a sequential scale renders them as merely two different colours.
# RdBu centred on 0 makes the sign readable without consulting the number.
CORRELATION_COLORSCALE = "RdBu"

# What a cell, panel or bar says when the statistic behind it is undefined:
# a constant column has no correlation, and a metric that reads zero
# everywhere has no ranking. Never a blank and never an empty plot -- both
# read as "the chart is broken" rather than "this was never measured".
NO_DATA_TEXT = "No data"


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


# Just above the plot frame, flush with one edge of it.
#
# The distributions' fluctuation readout sits on the LEFT: it is the number
# the reader is looking for, and the eye reaches the left edge first. The
# scatter panels' r keeps the RIGHT, because those panels are read as a grid
# and a left-hand annotation would sit directly under the previous row's
# x-axis label.
_STATS_BLOCK_LEFT = dict(
    xref="paper", yref="paper", x=0, y=1,
    xanchor="left", yanchor="bottom",
    showarrow=False, align="left",
)
_STATS_BLOCK_RIGHT = dict(
    xref="paper", yref="paper", x=1, y=1,
    xanchor="right", yanchor="bottom",
    showarrow=False, align="right",
)


def build_distribution(df, metric_column, label, group_column=None,
                       hide_zeros=False):
    """Builds one metric's distribution figure with its median(s) and fluctuation.

    One group (group_column=None, or a column with a single distinct value)
    gives a single histogram whose bars are coloured by their own count along
    viridis -- dense regions bright, sparse regions dark. Plotly Express cannot
    express that (a histogram trace has one colour per group, not per bar),
    hence the explicit numpy binning.

    Two or more groups overlay, each a flat viridis sample, all binned against
    shared edges so their shapes are comparable. Every group gets a dashed
    median line in its own colour, and their statistics are listed in one
    top-left block -- labels on the lines themselves collide once the
    distributions overlap.

    Zero values stay in the bars (they are real rows) but never reach the
    median or the percentage; see stats.metric_stats. A group that is entirely
    zero has no median, so it gets no line and reads N/A in the block. With
    hide_zeros they leave the bars too, and the bin edges are recomputed over
    what remains -- keeping the old edges would leave the chart mostly empty
    space where the zero spike used to be.
    """
    if hide_zeros:
        df = _drop_zeros(df, (metric_column,))
        if df.empty:
            return _no_data_figure(label, f"{NO_DATA_TEXT} — every row read 0")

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
        fig.add_annotation(**_STATS_BLOCK_LEFT, text=_fluctuation_text(summaries[0][1]))
    elif len(groups) <= MAX_STATS_BLOCK_GROUPS:
        fig.add_annotation(**_STATS_BLOCK_LEFT, text="<br>".join(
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
    return _framed(fig)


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


def _per_timestamp(frame, metric_column):
    """Per-timestamp lo/median/hi over the readings that are real.

    A zero means "no reading was reported", and these three are statistics, so
    they exclude zeros exactly as stats.metric_stats does everywhere else --
    otherwise one dead GPU halves the median across GPUs while the horizontal
    line beside it, which does exclude zeros, says something different. A
    timestamp where every GPU reported nothing has no median, and becomes a gap
    in the line rather than a dive to the axis. The per-GPU traces still plot
    their zeros: those are the chart, not a statistic.

    Returns (times, lo, mid, hi) as plain lists, with None wherever a timestamp
    has no usable reading.
    """
    # A plain loop, not groupby(...).apply(...): apply() on a SeriesGroupBy
    # unstacks a dict return value into a MultiIndexed Series of its fields
    # on this pandas version, rather than keeping one dict per group.
    groups = list(frame.groupby("_t")[metric_column])
    times = [t for t, _ in groups]
    summaries = [
        stats.metric_stats(series.to_numpy(dtype="float64")) for _, series in groups
    ]
    return (
        times,
        [s["lo"] for s in summaries],
        [s["median"] for s in summaries],
        [s["hi"] for s in summaries],
    )


def _band_runs(times, lo, hi, mid):
    """(times, lo, hi) sliced into contiguous runs wherever mid is None.

    A fill="toself" trace closes each contiguous run of non-null vertices
    into its own polygon; feeding it one long series with None gaps does not
    draw a single band with a hole in it, it draws two open polylines (one
    per side of the gap), each closed on itself with zero enclosed area --
    which is how the band used to vanish at a real gap instead of just
    breaking there. Splitting into one run per timestamp that has a median
    keeps the band's gaps aligned with the median line's: a gap means "not
    measured", and bridging it would draw a spread for a timestamp that
    never had one.

    lo/hi are None at exactly the indices mid is None (see stats.metric_stats
    and _per_timestamp), so mid alone is enough to decide where a run ends.
    """
    runs = []
    start = 0
    for i, m in enumerate(mid):
        if m is None:
            if i > start:
                runs.append((times[start:i], lo[start:i], hi[start:i]))
            start = i + 1
    if start < len(mid):
        runs.append((times[start:], lo[start:], hi[start:]))
    return runs


def build_timeline(df, metric_column, label, gpu_median=False, hide_zeros=False):
    """One metric's runs over time for a single node.

    GPU benchmarks store one row per GPU, so a node emits several rows at one
    timestamp, and those rows genuinely differ -- a single degrading GPU is
    visible in the data. With gpu_median off every GPU gets its own
    viridis-sampled trace; with it on they collapse to the per-timestamp
    median, with a shaded min-max band so the spread survives the collapse.
    A CPU benchmark stores an empty gpu_id and draws one line.

    The band is drawn as one closed polygon per contiguous run of timestamps
    that have a median (see _band_runs) rather than one polygon for the whole
    series, so a gap in the median line is a gap in the band too instead of
    erasing it. A run of a single timestamp is a valid, if visually inert,
    case: its polygon has zero width (out and straight back at the same x)
    and so draws nothing -- there is no spread to show between one point and
    itself. All band traces are kept out of the legend (showlegend=False), so
    a frame with several runs still contributes zero legend entries rather
    than one per run.

    The dashed horizontal line is the node's median for this metric -- the
    same number the paired histogram marks vertically, which is what ties the
    two panels together. The rolling median is drawn over the per-timestamp
    median regardless of mode: sampling is irregular, and slow drift is
    otherwise invisible against run-to-run noise. It is masked wherever the
    per-timestamp median is None, so it gaps in step with the median line
    instead of bridging a timestamp that was never measured.

    Zeros are plotted in the per-GPU traces -- they are the chart, not a
    statistic -- but every aggregate (the per-timestamp median, the min-max
    band, the rolling median and the horizontal median line) excludes them;
    see stats.metric_stats and _per_timestamp.

    The value axis starts at zero (rangemode="tozero"). Left to fit its data,
    it would zoom into whatever narrow band a stable node happens to occupy,
    and half a percent of drift would fill the panel and read as a collapse.
    Anchoring at zero makes the size of a wobble legible against the size of
    the number it is a wobble in, which is the whole question a regression
    dashboard asks. The time axis is untouched: it is a date, and there is no
    zero on it worth showing -- 1970 is not a baseline. Double-click restores
    this view after any zoom (see PLOT_CONFIG).

    hide_zeros is the one control that changes this chart's shape, because the
    per-GPU traces are the only part that plots zeros at all: every aggregate
    already excludes them. With it on, the dives to the axis disappear and the
    traces gap there instead.
    """
    if hide_zeros:
        df = _drop_zeros(df, (metric_column,))
        if df.empty:
            return _no_data_figure(label, f"{NO_DATA_TEXT} — every row read 0")

    raw_gpu = df["gpu_id"] if "gpu_id" in df.columns else pd.Series("", index=df.index)
    frame = df.assign(
        _t=pd.to_datetime(df["epoch_timestamp"], unit="s", utc=True),
        _gpu=raw_gpu.fillna("").astype(str).str.strip(),
    ).sort_values("_t")
    gpu_ids = _gpu_ids(frame)

    # A row whose _gpu is blank on a frame that otherwise has real GPU ids
    # doesn't say which GPU it came from, so it is excluded from every
    # aggregate below as well as from the per-GPU traces. A CPU benchmark,
    # where _gpu is blank on every row, has nothing to exclude it in favour
    # of, so it keeps all of its rows.
    stats_frame = frame[frame["_gpu"] != ""] if gpu_ids else frame

    times, lo, mid, hi = _per_timestamp(stats_frame, metric_column)

    fig = go.Figure()
    if gpu_ids and gpu_median:
        # Out along the minima and back along the maxima within each run: one
        # closed polygon per run, which is how a filled band with gaps is
        # expressed without Plotly fabricating a fill across a gap (see
        # _band_runs).
        for run_times, run_lo, run_hi in _band_runs(times, lo, hi, mid):
            fig.add_trace(go.Scatter(
                x=run_times + run_times[::-1],
                y=run_lo + run_hi[::-1],
                fill="toself", fillcolor=BAND_COLOR, line=dict(width=0),
                name="GPU min–max", hoverinfo="skip", showlegend=False,
            ))
        fig.add_trace(go.Scatter(
            x=times, y=mid, mode="lines+markers",
            name="median across GPUs", line=dict(color=MEDIAN_LINE_COLOR),
        ))
    elif gpu_ids:
        colors = plotly.colors.sample_colorscale(
            COLORSCALE, list(np.linspace(0, 1, len(gpu_ids)))
        )
        for gpu, color in zip(gpu_ids, colors):
            part = frame[frame["_gpu"] == gpu]
            fig.add_trace(go.Scatter(
                x=part["_t"], y=part[metric_column], mode="lines+markers",
                name=gpu, line=dict(color=color),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=frame["_t"], y=frame[metric_column], mode="lines+markers",
            name=label, line=dict(color=MEDIAN_LINE_COLOR), showlegend=False,
        ))

    # A pd.Series turns the None gaps into NaN, which .rolling().median() skips
    # when computing each window -- that is what lets the window reach across
    # a gap and keep going. But the result at the gap's own timestamp is then
    # a value computed from neighbouring points, not a measurement, so it is
    # masked back to None afterwards: the rolling trace should gap exactly
    # where the median line gaps, not plot a point where nothing was measured.
    rolling = pd.Series(mid, index=times).rolling(ROLLING_WINDOW, min_periods=1).median()
    rolling_y = [None if m is None else r for m, r in zip(mid, rolling)]
    fig.add_trace(go.Scatter(
        x=times, y=rolling_y, mode="lines",
        name=f"rolling median ({ROLLING_WINDOW})",
        line=dict(dash="dot", color=ROLLING_LINE_COLOR),
    ))

    summary = stats.metric_stats(stats_frame[metric_column].to_numpy(dtype="float64"))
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
        yaxis=dict(rangemode="tozero"),
    )
    return _framed(fig)


def _framed(fig):
    """Draws the box around a figure's plot area, and returns it.

    Applied by every builder rather than by the pages, so a new chart is
    framed by being a chart and not by someone remembering. Built from the
    axis lines (showline + mirror) rather than from a paper-anchored
    rectangle: a rectangle would land in layout.shapes, which is where the
    median lines live, and every "one dashed median line" assertion counts
    that list.
    """
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(
            showline=True, mirror=True,
            linewidth=PLOT_BORDER_WIDTH, linecolor=PLOT_BORDER_COLOR,
        )
    return fig


def _thinned(count, limit):
    """Evenly spaced row indices, or None when everything fits.

    None rather than an all-rows index array so callers can tell "nothing was
    dropped" from "everything happened to be kept", which is what decides
    whether the panel discloses a subset.
    """
    if count <= limit:
        return None
    return np.linspace(0, count - 1, limit).astype(int)


def _no_data_figure(title, note=NO_DATA_TEXT):
    """An empty panel that says why it is empty, keeping its slot in the grid.

    Returned instead of None so a page's chart count does not depend on how
    much of the selection happened to be measured. A missing panel and a
    broken one look identical on screen; a labelled one does not.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=note, xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font=dict(color="#888888"),
    )
    # The axes stay "visible" so the frame draws, but carry nothing: an
    # unframed empty panel in a row of framed ones reads as a rendering
    # failure rather than as a measurement that was never taken.
    blank = dict(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_layout(
        title=title, template="plotly_white",
        xaxis=blank, yaxis=blank,
    )
    return _framed(fig)


def build_correlation_heatmap(df, metric_list):
    """Pearson's r between every pair of metrics, as one matrix.

    Each cell is computed over the rows where both of its metrics were
    actually read; see stats.correlation for why that filter is pairwise
    rather than per column. A cell whose statistic is undefined -- either
    metric constant across the selection, or fewer than two usable rows --
    is left out of the colouring entirely and annotated NO_DATA_TEXT, so a
    dead metric reads as unmeasured rather than as uncorrelated. That is the
    common case here, not the exotic one: total_power_mem_w was entirely zero
    on 17 of 22 (partition, benchmark) combinations on 2026-08-07.

    Every cell is annotated explicitly rather than through the heatmap's own
    texttemplate, because the undefined cells carry NaN and a NaN cell draws
    no text of its own -- which would leave exactly the cells that need an
    explanation as the only blank ones.
    """
    labels = [label for label, _ in metric_list]
    z = []
    annotations = []
    for row, (_y_label, y_column) in enumerate(metric_list):
        z_row = []
        for column, (_x_label, x_column) in enumerate(metric_list):
            r, _n = stats.correlation(df[x_column], df[y_column])
            z_row.append(np.nan if r is None else r)
            annotations.append(dict(
                x=column, y=row, xref="x", yref="y",
                text=NO_DATA_TEXT if r is None else f"{r:.2f}",
                showarrow=False,
                font=dict(
                    size=10,
                    # White on the saturated ends of RdBu, dark in the pale
                    # middle where black would vanish.
                    color="#888888" if r is None
                    else ("#ffffff" if abs(r) > 0.55 else "#111111"),
                ),
            ))
        z.append(z_row)

    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        colorscale=CORRELATION_COLORSCALE,
        # Pinned to the full range of a correlation rather than to the range
        # present: a matrix whose strongest pair is r = 0.3 must not colour
        # that pair as if it were 1.0.
        zmin=-1, zmax=1, zmid=0,
        hoverongaps=False,
        hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
        colorbar=dict(title="r"),
    ))
    fig.update_layout(
        title="Correlation between metrics (Pearson r)",
        template="plotly_white",
        annotations=annotations,
        # Top-left origin, so the diagonal reads the way a matrix is written.
        yaxis=dict(autorange="reversed"),
    )
    return _framed(fig)


def _drop_zeros(df, columns):
    """df without the rows reading 0 on any of `columns`.

    Behind the pages' "Show zeros" toggle. A zero is "no reading was
    reported", so hiding them is hiding rows that were never measured -- but
    only for the metric being drawn: a row can be a real temperature and a
    missing memory-power reading at once, and dropping it from every chart
    because one sensor failed would throw away the readings that worked. So
    the columns to test are the ones that particular chart draws, not the
    whole metric list.
    """
    keep = df[list(columns)].ne(0).all(axis=1)
    return df[keep]


def build_scatter(df, x_label, x_column, y_label, y_column, hide_zeros=False):
    """One metric against another, both rescaled to 0-1.

    The rescaling is what puts panels over metrics with unrelated units --
    watts against megahertz against seconds of uptime -- on one comparable
    scale. It does not move the coefficient: Pearson's r is invariant under
    linear rescaling (see stats.normalise).

    Zeros are plotted. They are a chart, not a statistic, and the same policy
    that keeps them in the histogram bars keeps them here; the r in the corner
    is the thing that excludes them.

    A constant metric cannot be rescaled -- every point would land on the same
    coordinate -- so the panel is replaced by a labelled empty one rather than
    by a stripe of points implying a relationship.

    Plain SVG markers, thinned to SCATTER_POINT_LIMIT -- see that constant for
    why Scattergl was abandoned. The thinning takes evenly spaced rows rather
    than a random sample: it needs no seed to stay reproducible across reruns,
    and spacing the picks across the whole frame keeps every period of the
    selection represented instead of favouring whichever end a slice would
    take. Only the drawing is thinned; r is computed over every usable row, so
    the coefficient does not move when the cap bites -- which is what makes it
    safe for the panel to no longer report either count.

    The dashed line is the least-squares fit -- the line r is the standardised
    slope of. It is fitted in the metrics' own units over exactly the rows r
    uses (stats.fit_line), then its two endpoints are mapped onto the 0-1 axes
    with the same bounds as the points. Fitting the normalised coordinates
    directly would be wrong in a way that is easy to miss: normalise sends the
    smallest value to exactly 0.0, and 0 means "never read", so the fit would
    silently drop each column's minimum row.
    """
    title = f"{y_label} vs {x_label}"
    if hide_zeros:
        df = _drop_zeros(df, (x_column, y_column))
        if df.empty:
            return _no_data_figure(title, f"{NO_DATA_TEXT} — every row read 0")

    x = stats.normalise(df[x_column].to_numpy(dtype="float64"))
    y = stats.normalise(df[y_column].to_numpy(dtype="float64"))
    if x is None or y is None:
        constant = x_label if x is None else y_label
        return _no_data_figure(title, f"{NO_DATA_TEXT} — {constant} is constant")

    r, _n = stats.correlation(df[x_column], df[y_column])
    keep = _thinned(len(df), SCATTER_POINT_LIMIT)
    if keep is not None:
        x, y = x[keep], y[keep]

    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=4, color=ROLLING_LINE_COLOR, opacity=0.5),
        hovertemplate=f"{x_label} %{{x:.3f}}<br>{y_label} %{{y:.3f}}<extra></extra>",
        showlegend=False,
    ))

    fit = stats.fit_line(df[x_column], df[y_column])
    x_span = stats.bounds(df[x_column].to_numpy(dtype="float64"))
    y_span = stats.bounds(df[y_column].to_numpy(dtype="float64"))
    if fit is not None and x_span is not None and y_span is not None:
        slope, intercept, fit_lo, fit_hi = fit
        x_lo, x_hi = x_span
        y_lo, y_hi = y_span
        # Drawn only across the range the fit was computed over, not the full
        # width of the panel: extending it through a region with no usable
        # readings would extrapolate a relationship nothing measured.
        ends = [fit_lo, fit_hi]
        fig.add_trace(go.Scatter(
            x=[(value - x_lo) / (x_hi - x_lo) for value in ends],
            y=[
                (slope * value + intercept - y_lo) / (y_hi - y_lo)
                for value in ends
            ],
            mode="lines",
            line=dict(color=MEDIAN_LINE_COLOR, dash="dash", width=2),
            hoverinfo="skip",
            showlegend=False,
        ))

    # The coefficient alone. Row counts -- both the rows behind r and the
    # thinning's drawn-of-total -- were removed at the reader's request: they
    # are bookkeeping about the query, not a finding about the metrics, and
    # they were the noisiest thing on a panel whose whole content is one
    # number and a cloud. Both are still recorded in the README.
    fig.add_annotation(
        **_STATS_BLOCK_RIGHT,
        text="r = N/A" if r is None else f"r = {r:.2f}",
    )
    # The axes are rescaled to 0-1 and say only the metric's name. The scale
    # is deliberately not spelled out per axis: it repeated on thirty axis
    # titles, and the panels exist to show the shape of a relationship rather
    # than to be read off for values.
    #
    # Both are pinned to exactly 0-1 and cannot be left. range sets the view,
    # minallowed/maxallowed bound where zooming and panning may go -- so the
    # box always means the same thing on all fifteen panels, and a drag cannot
    # wander into empty space outside the normalised data. Zooming *within*
    # the box is unaffected, and double-click restores the full square.
    #
    # A fitted line can leave the box: it is a prediction at the ends of the
    # usable x range, and that prediction may fall outside the y range the
    # whole column spans (7 of 51 panels on 2026-08-07, one reaching -0.30).
    # Plotly clips it at the boundary, which is the honest picture -- the line
    # genuinely leaves the region the data occupies.
    square = dict(range=[0, 1], minallowed=0, maxallowed=1)
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis=dict(title=x_label, **square),
        yaxis=dict(title=y_label, **square),
    )
    return _framed(fig)


def build_ranking(ranked, title, value_suffix="", signed=False,
                  value_range=None):
    """A horizontal bar per ranked entry, widest at the top.

    `ranked` is what stats.rank_by_fluctuation or stats.rank_by_deviation
    returned. The list arrives sorted, and Plotly draws a horizontal bar
    chart's first category at the bottom, so it is reversed here -- the
    ranking's own order is not the drawing order.

    signed keeps a deviation's direction visible: bars run either side of zero
    and the label carries the sign. The sort behind them is by magnitude (see
    stats.rank_by_deviation), because the metric list has no shared polarity
    to sort by.

    value_range pins the value axis instead of letting it fit the data, so
    that several charts drawn with the same range can be compared bar for bar
    -- see FLUCTUATION_AXIS_MAX. A value outside it is drawn to the edge but
    keeps its true number on the label and in the hover, and the colour scale
    is pinned to the range too, so a bar's shade means the same thing on every
    chart sharing it. Without a range, both fall back to fitting the data.
    """
    if not ranked:
        return _no_data_figure(title)

    entries = list(reversed(ranked))
    values = [entry["value"] for entry in entries]
    names = [str(entry["name"]) for entry in entries]
    magnitudes = [abs(v) for v in values]

    if value_range is None:
        drawn = values
        scale_by = max(magnitudes) or 1
    else:
        low, high = value_range
        drawn = [min(max(value, low), high) for value in values]
        scale_by = max(abs(low), abs(high)) or 1
    colors = plotly.colors.sample_colorscale(
        COLORSCALE, [min(m / scale_by, 1.0) for m in magnitudes]
    )
    fmt = "{:+,.1f}" if signed else "{:,.1f}"
    labels = [fmt.format(v) + value_suffix for v in values]

    fig = go.Figure(go.Bar(
        # x is the clipped position, customdata the true value: the bar cannot
        # run off the axis, and the hover still reports what was measured.
        x=drawn, y=names, orientation="h",
        marker=dict(color=colors),
        text=labels, textposition="outside", cliponaxis=False,
        customdata=[[entry["samples"], value] for entry, value
                    in zip(entries, values)],
        hovertemplate=(
            "%{y}<br>%{customdata[1]:,.2f}" + value_suffix
            + "<br>%{customdata[0]:,} readings<extra></extra>"
        ),
        showlegend=False,
    ))
    if signed:
        fig.add_vline(x=0, line=dict(color=MEDIAN_LINE_COLOR, width=1))
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis=dict(
            title=("deviation" if signed else "fluctuation") + (value_suffix or ""),
            range=list(value_range) if value_range else None,
        ),
        # Names are node names, and a long one must not be truncated into
        # another node's name.
        yaxis=dict(type="category", automargin=True),
    )
    return _framed(fig)


def build_cap_violin(df, metric_column, label, cap_column, hide_zeros=False):
    """One violin per power-cap level.

    The x axis is ordered numerically rather than by the alphabetical order
    Plotly would otherwise choose for a categorical axis -- a sweep drawn as
    1000, 200, 300 is not a sweep. The levels themselves come from the frame,
    so a widened sweep appears without a code change.

    Zeros stay in the violins for the same reason they stay in the histogram
    bars: a violin is a distribution chart. The page captions them via
    stats.zero_note, and hide_zeros drops them.

    Every level on the axis is a cap that was actually set. The page used to
    prepend an uncapped baseline; that was removed on 2026-08-08.

    A cap level whose every reading was zero disappears from the axis entirely
    once they are hidden -- correctly, since there is nothing left to draw for
    it, and an empty slot on the axis would read as a level that was swept and
    scored nothing rather than one that was never measured.
    """
    if hide_zeros:
        df = _drop_zeros(df, (metric_column,))
        if df.empty:
            return _no_data_figure(label, f"{NO_DATA_TEXT} — every row read 0")

    order = _cap_order(df[cap_column])
    colors = plotly.colors.sample_colorscale(
        COLORSCALE, list(np.linspace(0, 1, len(order))) if len(order) > 1 else [0.5]
    )

    fig = go.Figure()
    for level, color in zip(order, colors):
        values = df.loc[df[cap_column] == level, metric_column]
        fig.add_trace(go.Violin(
            x=[level] * len(values), y=values,
            name=str(level), line=dict(color=color),
            box_visible=True, meanline_visible=False, points=False,
            showlegend=False,
        ))
    fig.update_layout(
        title=label,
        yaxis_title=label,
        template="plotly_white",
        # type="category" is what makes categoryarray load-bearing. Left to
        # infer, Plotly sees numeric x values, picks a linear axis, and ignores
        # the ordering entirely -- which happened to look right (a linear axis
        # is already in numeric order) while the ordering below did nothing at
        # all. A categorical axis also spaces the levels evenly, so an uneven
        # sweep does not leave gaps between violins.
        xaxis=dict(
            title="Power cap", type="category",
            categoryorder="array", categoryarray=order,
        ),
    )
    return _framed(fig)


def _cap_order(series):
    """The cap levels present, ascending.

    Sorted numerically, not as text, so 1000 W follows 700 W instead of
    preceding 200 W once the sweep widens past three digits -- which it is
    expected to. The values are integers today; float() rather than int()
    because a watt is a physical quantity and nothing here needs it whole.

    There is no "uncapped" entry to place first: the page draws the sweep and
    only the sweep (see views/powercap.py).
    """
    levels = list(dict.fromkeys(series))
    return sorted(levels, key=lambda level: float(level))


def build_multi_node_timeline(df, metric_column, label, nodes, hide_zeros=False):
    """One line per node over time, against the whole selection's median.

    Each node's line is its per-timestamp median over real readings, so a
    GPU node's several rows at one timestamp collapse the same way they do on
    the Node page with the median toggle on, and a timestamp where nothing was
    read becomes a gap rather than a dive to the axis (see _per_timestamp).

    `nodes` is the ranking's top slice, not every node in the partition: a
    thousand traces is not a chart. The dashed horizontal line is the median
    across the entire selection, including the nodes not drawn -- it is the
    baseline the drawn ones are unusual against, so restricting it to them
    would move the baseline towards whatever was already selected as extreme.

    The value axis starts at zero, and the time axis does not, for the reasons
    in build_timeline. It matters more here: these are the nodes selected for
    swinging widest, so an auto-fitted axis would magnify exactly the lines
    already known to be the most extreme in the partition.

    hide_zeros barely shows here, and that is expected: each line is already a
    per-timestamp median over real readings, so a hidden zero only removes the
    timestamps where every reading was zero -- which were drawn as gaps
    anyway. The toggle is still honoured rather than ignored, so that "no
    chart on this page contains a zero reading" stays true page-wide.
    """
    if not nodes:
        return _no_data_figure(label)

    if hide_zeros:
        df = _drop_zeros(df, (metric_column,))
        if df.empty:
            return _no_data_figure(label, f"{NO_DATA_TEXT} — every row read 0")

    frame = df.assign(
        _t=pd.to_datetime(df["epoch_timestamp"], unit="s", utc=True)
    ).sort_values("_t")

    colors = plotly.colors.sample_colorscale(
        COLORSCALE, list(np.linspace(0, 1, len(nodes))) if len(nodes) > 1 else [0.5]
    )
    fig = go.Figure()
    for node, color in zip(nodes, colors):
        part = frame[frame["node_name"] == node]
        if part.empty:
            continue
        times, _lo, mid, _hi = _per_timestamp(part, metric_column)
        fig.add_trace(go.Scatter(
            x=times, y=mid, mode="lines+markers",
            name=str(node), line=dict(color=color),
        ))

    summary = stats.metric_stats(frame[metric_column].to_numpy(dtype="float64"))
    if summary["median"] is not None:
        fig.add_hline(
            y=summary["median"],
            line=dict(dash="dash", color=MEDIAN_LINE_COLOR),
            annotation_text=f"selection median = {summary['median']:,.1f}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=label,
        xaxis_title="Time (UTC)",
        yaxis_title=label,
        template="plotly_white",
        yaxis=dict(rangemode="tozero"),
    )
    return _framed(fig)


def _gpu_ids(frame):
    """Sorted distinct, non-blank ids from the frame's normalised _gpu column.

    [] means the benchmark reports no GPUs at all (a CPU benchmark, where
    _gpu is blank on every row). A blank _gpu on a frame that does have real
    GPU ids means that particular row doesn't say which GPU it came from --
    it is excluded from this list, from every per-GPU trace, and from every
    aggregate build_timeline computes, because a reading that can't be placed
    on a GPU can't be placed on a per-GPU statistic either.
    """
    return sorted(v for v in frame["_gpu"].unique() if v)
