"""Summary statistics for one metric's distribution.

Pure functions: no Streamlit, no Plotly, no database. Every edge case in the
zero-reading policy lives here, so that policy can change without touching
chart or query code.
"""
import numpy as np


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
