"""Summary statistics for one metric's distribution.

Pure functions: no Streamlit, no Plotly, no database. Every edge case in the
zero-reading policy lives here, so that policy can change without touching
chart or query code.
"""
import numpy as np


# How many real readings a group needs before its spread means anything.
# Over one reading the fluctuation is exactly 0 -- which is not "stable", it is
# "never measured twice", and it would sort such a group to the calm end of a
# ranking of instability. Over two it is half the range. Three is the smallest
# count at which the statistic describes a spread rather than an artefact.
# Nodes with fewer are excluded and counted, never silently ranked; runs per
# node in results.db ranged from 1 to 2,430 on 2026-08-07, so this is a
# populated case, not a defensive one.
MIN_RANK_SAMPLES = 3


def metric_stats(values):
    """Summarises one metric's values for the median line and fluctuation badge.

    A zero means "this node reported no reading" -- the data stores that as 0.0
    rather than NULL. Per the 2026-08-06 spec, zeros stay in the histogram bars
    (they are real rows) but are excluded from every statistic computed here.
    The visible consequence is intended: a median line can sit far from the
    tallest bar when that bar is the spike at zero.

    Returns a dict with keys median, lo, hi, fluct_pct, zero_count and total.
    median/lo/hi/fluct_pct are None when no usable non-zero value exists.
    total counts every input value; zero_count counts the zeros among those
    that are not NaN, so the two differ by the NaN count if a caller ever
    passes NaN (the current data never does -- a missing reading is 0.0).
    """
    array = np.asarray(values, dtype="float64")
    total = int(array.size)
    known = array[~np.isnan(array)]
    zero_count = int((known == 0).sum())
    non_zero = known[known != 0]

    if non_zero.size == 0:
        return _undefined(zero_count, total)

    median = float(np.median(non_zero))
    if median == 0:
        # Unreachable on current data (no negative values exist, so a median
        # over non-zero values cannot be 0). Guarded anyway because the spec
        # requires N/A whenever the median is 0, and a future dataset with
        # values straddling zero would land here.
        return _undefined(zero_count, total)

    lo = float(non_zero.min())
    hi = float(non_zero.max())
    # Whichever of min and max sits furthest from the median, as a percentage
    # of the median -- a single magnitude, not a signed direction.
    fluct_pct = max(median - lo, hi - median) / median * 100

    return {
        "median": median,
        "lo": lo,
        "hi": hi,
        "fluct_pct": float(fluct_pct),
        "zero_count": zero_count,
        "total": total,
    }


def _undefined(zero_count, total):
    return {
        "median": None,
        "lo": None,
        "hi": None,
        "fluct_pct": None,
        "zero_count": zero_count,
        "total": total,
    }


def _usable(frame, group_column, metric_column):
    """(name, values-with-zeros-removed) per group, in no particular order.

    Zeros go here rather than in each ranking below because both rankings are
    statistics, and the zero policy is that statistics exclude the readings
    that were never taken.
    """
    for name, series in frame.groupby(group_column, sort=True)[metric_column]:
        array = np.asarray(series, dtype="float64")
        known = array[~np.isnan(array)]
        yield name, known[known != 0]


def rank_by_fluctuation(frame, group_column, metric_column, top_x,
                        min_samples=MIN_RANK_SAMPLES):
    """The top_x groups whose readings swing widest, and how many were skipped.

    Ranks on the same fluctuation percentage the histograms display --
    max(median - min, max - median) / median * 100 -- so the dashboard has one
    definition of spread rather than a second one that only the ranking page
    uses. Being a percentage of the group's own median, it is comparable
    across metrics whose units are not; a standard deviation would rank the
    metric with the biggest numbers.

    Returns (ranked, skipped). ranked is a list of
    {"name", "value", "samples"} sorted widest first. skipped counts the
    groups that had fewer than min_samples real readings, so the page can say
    so -- see MIN_RANK_SAMPLES for why they cannot simply be ranked as 0%.
    """
    ranked = []
    skipped = 0
    for name, values in _usable(frame, group_column, metric_column):
        if values.size < min_samples:
            skipped += 1
            continue
        summary = metric_stats(values)
        if summary["fluct_pct"] is None:
            # No usable median to be a percentage of. Unreachable while
            # values.size >= 3 and every value is non-zero and positive, but a
            # median of 0 over values straddling zero would land here, and
            # ranking that group at 0% would read as the steadiest in the
            # partition.
            skipped += 1
            continue
        ranked.append({
            "name": name,
            "value": summary["fluct_pct"],
            "samples": int(values.size),
        })

    ranked.sort(key=lambda entry: entry["value"], reverse=True)
    return ranked[:top_x], skipped


def rank_by_deviation(frame, group_column, metric_column, top_x):
    """The top_x groups furthest from the overall median, and that median.

    Sorted by distance, but each entry's `value` keeps its sign: the sort is
    metric-agnostic because the metric list has no shared polarity -- a low
    benchmark_score is bad and a low temperature_c is not -- while the sign is
    what tells the reader which way an entry is unusual. A ranking that sorted
    signed values would answer "which is lowest", which is only the same
    question for the metrics where lower is worse.

    One reading is enough to be ranked here, unlike rank_by_fluctuation: a
    single measurement is a real position relative to its peers, it is only a
    dispersion estimate that needs several.

    Returns (ranked, skipped, reference). reference is the median over every
    real reading in the frame, and is None when the metric is entirely zero --
    in which case there is nothing to deviate from and ranked is empty.
    """
    overall = metric_stats(
        np.asarray(frame[metric_column], dtype="float64")
    )
    reference = overall["median"]
    if reference is None:
        # Every reading is zero or missing. Not an error: whole metrics read
        # zero for whole (partition, benchmark) combinations in this dataset.
        return [], int(frame[group_column].nunique()), None

    ranked = []
    skipped = 0
    for name, values in _usable(frame, group_column, metric_column):
        if values.size == 0:
            skipped += 1
            continue
        ranked.append({
            "name": name,
            "value": float(np.median(values)) - reference,
            "samples": int(values.size),
        })

    ranked.sort(key=lambda entry: abs(entry["value"]), reverse=True)
    return ranked[:top_x], skipped, reference


def paired(x_values, y_values):
    """The (x, y) rows where BOTH metrics were actually read.

    Zeros mean "no reading was reported", so a row is used only if neither of
    its two values is zero -- dropping them per column independently would
    pair a real reading against a missing one. Shared by correlation and
    fit_line so the coefficient and the line it describes are always computed
    over the same rows; two separate masks could disagree and draw a line that
    contradicts the r printed beside it.
    """
    x = np.asarray(x_values, dtype="float64")
    y = np.asarray(y_values, dtype="float64")
    usable = ~np.isnan(x) & ~np.isnan(y) & (x != 0) & (y != 0)
    return x[usable], y[usable]


def correlation(x_values, y_values):
    """Pearson's r over the rows where BOTH metrics were actually read.

    Returns (r, n): n is how many rows survived that filter. r is None when
    there is nothing to correlate -- fewer than two usable rows, or either
    column constant across them. A constant column has no variance, so r is
    0/0; the pages render that as "No data" rather than as a blank cell,
    because a whole metric reading zero for a whole (partition, benchmark)
    combination is common in this dataset, not exceptional.
    """
    x, y = paired(x_values, y_values)
    n = int(x.size)
    if n < 2 or x.min() == x.max() or y.min() == y.max():
        return None, n
    return float(np.corrcoef(x, y)[0, 1]), n


def fit_line(x_values, y_values):
    """Least-squares slope and intercept, over the same rows as correlation.

    The line r describes: r is the standardised version of this slope, so a
    panel showing one without the other asks the reader to imagine the fit.
    Returned in the input's own units, not rescaled -- the caller maps the two
    endpoints into whatever coordinates it is plotting in, which keeps this
    function usable for anything that is not a 0-1 scatter.

    Returns (slope, intercept, x_lo, x_hi), or None when there is no line to
    draw: fewer than two usable rows, or a constant x, where the least-squares
    fit is a vertical line with infinite slope rather than a function of x. A
    constant y is fine and yields a flat line, which is the honest picture of
    a metric that never moved.
    """
    x, y = paired(x_values, y_values)
    if x.size < 2 or x.min() == x.max():
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), float(x.min()), float(x.max())


def bounds(values):
    """(min, max) of values, or None when they are all the same or absent.

    The scale normalise divides by, exposed so a caller can map a value that
    is not in the array -- the endpoint of a fitted line, say -- onto exactly
    the same 0-1 axis as the plotted points.
    """
    array = np.asarray(values, dtype="float64")
    if array.size == 0 or not np.any(np.isfinite(array)):
        return None
    lo = float(np.nanmin(array))
    hi = float(np.nanmax(array))
    # isfinite as well as lo == hi: an all-NaN column makes nanmin return NaN,
    # and NaN == NaN is False, so the equality guard alone lets it through and
    # normalise hands back an all-NaN array instead of None -- an empty panel
    # with no "No data" label on it. Unreachable while every metric column is
    # fully populated; see the NaN entry in the README's known gaps.
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo == hi:
        return None
    return lo, hi


def normalise(values):
    """values rescaled to 0-1, or None when they are all the same.

    Pearson's r is invariant under this rescaling, so it changes the scatter
    panels' axes and not their coefficients -- which is the point: it is what
    puts panels over metrics with unrelated units on one comparable scale.

    Unlike the statistics above, this keeps zeros. The scatter points are a
    chart, and a reading of zero is a real row.
    """
    array = np.asarray(values, dtype="float64")
    span = bounds(array)
    if span is None:
        return None
    lo, hi = span
    return (array - lo) / (hi - lo)


def pair_zero_note(x_values, y_values, shown=True):
    """zero_note for a chart drawn from two metrics at once, or None.

    A scatter panel's rows are dropped when EITHER metric reads zero -- the
    same pairwise rule correlation and fit_line use -- so the single-column
    zero_note would understate what left the panel. The wording is here beside
    it for the reason that module comment gives: the disclosure is the
    user-facing half of the zero policy, and two copies would drift.
    """
    total = int(np.asarray(x_values).size)
    if not total:
        return None
    usable = int(paired(x_values, y_values)[0].size)
    missing = total - usable
    if not missing:
        return None
    fate = "shown in the chart" if shown else "hidden from the chart"
    return (
        f"{missing:,} of {total:,} rows read 0 on one or both metrics — "
        f"{fate}, excluded from r."
    )


def unfanned(frame, keys, label_column):
    """frame with the groups whose label is ambiguous removed.

    Detects one specific corruption: a group that should hold one row per
    label instead holds the cross product of labels and measurements, so every
    label carries every measurement and the label stops meaning anything.
    Found in the power-cap sweep on 2026-08-08 -- 11,520 of 13,728 capped rows
    were (job, gpu) groups of 36, being 6 cap levels x 6 measurements, which
    made all six cap violins identical.

    Detected structurally rather than by matching a row count: "more rows than
    distinct labels" is the property that makes a label ambiguous, and it holds
    whether the multiplier is 6 or 2. A group with one row per label survives.

    A group with genuinely repeated measurements at one label -- the same cap
    run twice -- also has more rows than labels, and is dropped too. That is
    the conservative direction: it discards data that might be sound rather
    than plotting data that provably is not, and the caller reports the count
    so the loss is never silent.

    Returns (kept, dropped, total).
    """
    total = int(len(frame))
    if not total:
        return frame, 0, 0
    sizes = frame.groupby(list(keys), sort=False)[label_column].transform("size")
    labels = frame.groupby(list(keys), sort=False)[label_column].transform("nunique")
    keep = sizes <= labels
    kept = frame[keep]
    return kept, total - int(len(kept)), total


def zero_note(summary, shown=True):
    """The caption disclosing missing readings, or None when there are none.

    The sentence lives here rather than in each page because it is the
    user-facing half of the zero-reading policy, and this module's whole
    reason for existing is that the policy changes in one place. Six pages
    each holding their own copy would mean six edits and six chances to let
    the wording drift from what the statistics actually did.

    `shown` follows the pages' "Show zeros" toggle and changes only the second
    half of the sentence. The disclosure itself is not optional either way:
    hiding the zeros removes them from the picture but not from the dataset,
    and a chart quietly missing a third of its rows is more misleading than
    one showing a spike at zero, not less. What must never drift is the claim
    about the statistics -- those exclude zeros in both modes.

    Returns None rather than an empty string so a caller can write
    `if note:` and render nothing at all -- a caption reading "0 of N rows
    read 0" is noise on every chart whose sensors all worked.
    """
    if not summary["zero_count"]:
        return None
    fate = "shown in the chart" if shown else "hidden from the chart"
    return (
        f"{summary['zero_count']:,} of {summary['total']:,} rows read 0 — "
        f"{fate}, excluded from the statistics."
    )


def group_spread(frame, group_column, metric_column):
    """Every group's median, with the extremes it sits between.

    Returns (rows, skipped). rows is a list of
    {"name", "value", "lo", "hi", "samples"} in name order -- deliberately
    not in drawing order, because the Cluster page draws all five metrics on
    one shared node order chosen by the reader, so the ordering decision is
    the page's and not this function's.

    `value` is the median and lo/hi the extremes, all over the readings that
    are real: a zero is "no reading was reported" everywhere else in this
    module, and a minimum pinned to 0 by a dead sensor would give every node
    in the partition the same whisker. A group whose every reading is zero
    therefore has no median at all and is counted in `skipped` rather than
    ranked at 0 -- see rank_by_deviation, which counts the same case the same
    way.

    One reading is enough here, unlike rank_by_fluctuation: a median and a
    min/max over a single value are that value, which is a true statement
    about the node. It is only a *dispersion* estimate that needs three.
    """
    rows = []
    skipped = 0
    for name, values in _usable(frame, group_column, metric_column):
        summary = metric_stats(values) if values.size else None
        if summary is None or summary["median"] is None:
            skipped += 1
            continue
        rows.append({
            "name": name,
            "value": summary["median"],
            "lo": summary["lo"],
            "hi": summary["hi"],
            "samples": int(values.size),
        })
    return rows, skipped


def group_order(frame, group_column, metric_column=None, descending=False):
    """The order to draw a page's groups in, as a list of names.

    metric_column=None orders by name, which is the order an axis has when
    nobody has asked for another one -- so it is also the reset. Otherwise the
    order is by that metric's median, which is what makes a sort control able
    to reorder every chart on a page at once instead of each chart sorting
    itself: the same node has to sit in the same place on all of them, or
    reading down a column stops being about one node.

    Groups with no median on the sort metric -- every reading zero -- come
    last, in name order. They cannot be placed among the sorted ones without
    inventing a value for them, and leaving them out would make the axis of
    every chart depend on which metric the reader happened to sort by.
    """
    names = sorted(frame[group_column].dropna().unique())
    if metric_column is None:
        return sorted(names, reverse=descending)

    rows, _skipped = group_spread(frame, group_column, metric_column)
    rows.sort(key=lambda row: row["value"], reverse=descending)
    ordered = [row["name"] for row in rows]
    ranked = set(ordered)
    return ordered + [name for name in names if name not in ranked]


def arranged(rows, order):
    """`rows` in `order`, with anything `order` does not name after it, by name.

    Not a plain sort by an index lookup: `order` is built from one metric and
    applied to all of them, so a group present here and absent from `order`
    is the normal case rather than an error -- a node whose temperature sensor
    is dead still has a benchmark score, and it must not silently vanish from
    the chart of the metric it does have.
    """
    if not order:
        return list(rows)
    at = {name: index for index, name in enumerate(order)}
    return sorted(
        rows, key=lambda row: (at.get(row["name"], len(at)), str(row["name"]))
    )
