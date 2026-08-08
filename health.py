"""Peer-relative health scoring for the Health page.

Pure functions: no Streamlit, no Plotly, no database, in the manner of
stats.py. Every judgement about what a cohort is and when it is too small to
support a statistic lives here, so those judgements can be argued with and
revised without touching query or page code.

The statistic in one line: a run is scored against where its peers sit and
against how much a peer's runs normally move. See cohort_stats for why those
two halves are drawn from different quantities.
"""
import numpy as np
import pandas as pd

import metrics

# Makes a MAD match a standard deviation for normally distributed data, so a
# threshold expressed in these units keeps its familiar meaning.
MAD_SCALE = 1.4826

# How far from its peers a run must sit to be called bad. 2.5 scaled MADs, the
# conventional robust-outlier cut.
FLAG_THRESHOLD = 2.5

# How many peer nodes a cohort needs before its center means anything. Counted
# after leave-one-out. Below this the row reads "insufficient peers" and is
# excluded from the ranking rather than ranked on noise -- the same treatment
# stats.MIN_RANK_SAMPLES gives a group too small for a spread.
#
# One consequence to expect rather than debug: the singlenode partition has
# three nodes and will always read insufficient. Peer-relative health is not
# defined for a population of two peers.
MIN_PEERS = 8

# How many of a node's most recent runs the persistence count and the
# displayed z are computed over. Run-count rather than a fixed number of days
# because cadence spreads over two orders of magnitude here -- singlenode
# nodes had 806 runs each and multinode nodes 15, over the same 350 days, on
# 2026-08-08. A 30-day window would give the dense partitions hundreds of runs
# and the sparse ones one, and a node flagged on its single run in the window
# would read 1/1, which is 100% and means nothing.
PERSISTENCE_RUNS = 10

# Bucketed cohorts start at the first of these and widen through the rest,
# then to the whole range, until MIN_PEERS peer nodes are in the window.
BUCKET_WIDTHS_DAYS = (7, 30, 90)

SECONDS_PER_DAY = 86400

POOLED = "Pooled"
BUCKETED = "Bucketed"
COHORT_MODES = (POOLED, BUCKETED)

# Which direction is bad. The metric list has no shared polarity, so this
# cannot be derived: a low benchmark_score is bad and a low temperature_c is
# not. Power is two-sided because neither direction is a fault on its own --
# a node drawing far less than its peers is as suspicious as one drawing far
# more, and which of the two it is gets decided by reading it beside the score.
WORSE_LOWER = "lower"
WORSE_HIGHER = "higher"
WORSE_EITHER = "either"

DIRECTION = {
    "benchmark_score": WORSE_LOWER,
    "avg_freq_mhz": WORSE_LOWER,
    "temperature_c": WORSE_HIGHER,
    "total_power_w": WORSE_EITHER,
    "total_power_mem_w": WORSE_EITHER,
}

# Pinned rather than trusted: a metric added to metrics.METRICS without a
# direction here would never flag, and would do so silently.
assert set(DIRECTION) == {column for _, column in metrics.METRICS}


def runs(frame, metric_column):
    """One row per (node, timestamp): the median of the real readings there.

    GPU benchmarks store one row per gpu_id, so a node emits 4 or 8 rows per
    timestamp -- real per-GPU spread, not duplicates. Collapsing them before
    any cohort statistic is what stops an 8-GPU node carrying twice the weight
    of a 4-GPU one, which is a property of the hardware inventory rather than
    of health.

    Zeros are dropped before the collapse rather than after. A zero means the
    sensor reported nothing, so a timestamp where two of eight GPUs are silent
    should be the median of the six that reported; averaging the silence in
    would drag it toward zero. A timestamp where every reading is zero yields
    no row at all, which is the honest answer and a common one -- whole
    partition/benchmark combinations read zero for a whole metric here.

    Returns a frame with exactly node_name, epoch_timestamp and value.
    """
    usable = frame.dropna(subset=[metric_column])
    usable = usable[usable[metric_column] != 0]
    collapsed = (
        usable
        .groupby(["node_name", "epoch_timestamp"], sort=True)[metric_column]
        .median()
        .reset_index()
        .rename(columns={metric_column: "value"})
    )
    return collapsed
