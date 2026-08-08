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


def _mad(values):
    """Median absolute deviation, unscaled. None below two values.

    One value has a deviation of exactly zero from itself, which is not "this
    node is perfectly steady" but "this node was never measured twice" -- the
    same distinction stats.MIN_RANK_SAMPLES exists for. Returning None keeps
    such a node out of the scale estimate while leaving it in the center.
    """
    if values.size < 2:
        return None
    return float(np.median(np.abs(values - np.median(values))))


def per_node_stats(run_frame):
    """Each node's own median and MAD across its runs, sorted by node name.

    Computed once for the whole window and reused by every node's cohort:
    leave-one-out is then dropping one entry from this table rather than
    regrouping the frame once per node. With 993 nodes in the multinode
    partition the difference is a thousand groupbys against one.
    """
    table = []
    for name, values in run_frame.groupby("node_name", sort=True)["value"]:
        array = np.asarray(values, dtype="float64")
        table.append({
            "node_name": name,
            "median": float(np.median(array)),
            "mad": _mad(array),
            "count": int(array.size),
        })
    return table


def cohort_stats(per_node, exclude_node):
    """Where one node's peers sit, and how much a peer's runs normally move.

    The center is a BETWEEN-node quantity: the median over peer nodes of each
    peer's own median. The scale is a WITHIN-node one: MAD_SCALE times the
    median over peer nodes of each peer's own MAD across its runs. That
    asymmetry is deliberate and two properties of this data force it.

    A run must be scaled by run-level spread. The value being scored is one
    run; dividing it by the spread of peer node MEDIANS would divide run-level
    noise by a systematically smaller quantity and inflate every z on the page.

    Between-node spread also collapses on homogeneous hardware. A partition of
    identically-configured nodes has nearly identical node medians, so their
    MAD approaches zero and every trivial deviation reads as an enormous z. It
    is exactly zero whenever a metric reads all-zero, which happens here.
    Within-node run spread has neither failure mode: it is bounded below by
    real measurement noise.

    Both halves take one contribution per peer node rather than per peer row.
    On 2026-08-08 spr2tb held a node with 2,429 runs against a cohort median of
    15; pooling rows would let that one node define the center the other
    fourteen are judged against.

    Returns center, scale, and the two contributor counts. center is None below
    MIN_PEERS peers. scale is None when no peer has two runs, or when every
    peer's runs are identical -- either way there is no spread to divide by,
    and the page renders "no spread" rather than inf.
    """
    peers = [entry for entry in per_node if entry["node_name"] != exclude_node]
    medians = [entry["median"] for entry in peers]
    mads = [entry["mad"] for entry in peers if entry["mad"] is not None]

    if len(medians) < MIN_PEERS:
        return {
            "center": None, "scale": None,
            "peers": len(medians), "scale_peers": len(mads),
        }

    scale = MAD_SCALE * float(np.median(mads)) if mads else 0.0
    return {
        "center": float(np.median(medians)),
        "scale": scale if scale > 0 else None,
        "peers": len(medians),
        "scale_peers": len(mads),
    }


# The width reported for a run scored against the whole frame: pooled mode
# always, and bucketed mode once every width has been tried and none reached
# MIN_PEERS.
WHOLE_RANGE = None


def bucket_index(timestamps, width_days, origin):
    """Which fixed-width window each timestamp falls in, counted from origin.

    The origin is passed in rather than taken from the timestamps so that the
    same run lands in the same bucket regardless of which subset of the frame
    is being processed -- a bucket boundary that moved as rows were filtered
    out would make the widening loop in score_runs non-deterministic.
    """
    width = width_days * SECONDS_PER_DAY
    return (
        (np.asarray(timestamps, dtype="int64") - origin) // width
    ).astype("int64")


def _median_without(sorted_values, position):
    """Median of an already-sorted array with one element removed.

    Indexes around the hole instead of building a shortened array, which is
    what makes every node's leave-one-out center a constant-time lookup.
    """
    remaining = sorted_values.size - 1
    if remaining <= 0:
        return None

    def at(i):
        return sorted_values[i if i < position else i + 1]

    if remaining % 2:
        return float(at(remaining // 2))
    return float((at(remaining // 2 - 1) + at(remaining // 2)) / 2.0)


def all_cohort_stats(per_node):
    """Every node's cohort_stats, computed in one pass over the window.

    cohort_stats answers this for one node in time proportional to the cohort
    size, so calling it once per node is quadratic. Measured before this
    existed: the 991-node multinode partition took 51 seconds in bucketed mode,
    which is ~50 buckets times 991 nodes times five metrics. Every node's
    cohort is the same set of peers minus one element, so sorting the medians
    and the MADs once per window and indexing around the hole gives each node's
    answer in constant time.

    A test pins this against cohort_stats node by node; the two must not drift.
    """
    names = [entry["node_name"] for entry in per_node]
    medians = np.array(
        [entry["median"] for entry in per_node], dtype="float64"
    )
    order = np.argsort(medians, kind="stable")
    sorted_medians = medians[order]
    rank = np.empty(len(names), dtype="int64")
    rank[order] = np.arange(len(names))

    with_mad = [entry for entry in per_node if entry["mad"] is not None]
    mads = np.array([entry["mad"] for entry in with_mad], dtype="float64")
    mad_order = np.argsort(mads, kind="stable")
    sorted_mads = mads[mad_order]
    mad_rank = {
        with_mad[original]["node_name"]: slot
        for slot, original in enumerate(mad_order)
    }

    found = {}
    for i, name in enumerate(names):
        peers = len(names) - 1
        scale_peers = len(mads) - (1 if name in mad_rank else 0)
        if peers < MIN_PEERS:
            found[name] = {
                "center": None, "scale": None,
                "peers": peers, "scale_peers": scale_peers,
            }
            continue

        if not scale_peers:
            scale = 0.0
        elif name in mad_rank:
            scale = MAD_SCALE * _median_without(sorted_mads, mad_rank[name])
        else:
            scale = MAD_SCALE * float(np.median(sorted_mads))

        found[name] = {
            "center": _median_without(sorted_medians, rank[i]),
            "scale": scale if scale > 0 else None,
            "peers": peers,
            "scale_peers": scale_peers,
        }
    return found


def _apply_cohort(scored, members, per_node, width_days):
    """Writes z and its provenance for one window's rows.

    Returns the row labels whose cohort was too thin, so the caller can try a
    wider window for exactly those and leave the rest alone.

    Written as four whole-column assignments rather than four per node: on the
    multinode partition the per-node form was 991 nodes times 50 buckets times
    five metrics of pandas .loc overhead, which cost seconds on its own.
    """
    if not len(members):
        return []

    cohorts = all_cohort_stats(per_node)
    nodes = scored.loc[members, "node_name"]
    centers = nodes.map(lambda n: cohorts[n]["center"]).astype("float64")
    scales = nodes.map(lambda n: cohorts[n]["scale"]).astype("float64")

    scored.loc[members, "peers"] = nodes.map(
        lambda n: cohorts[n]["peers"]
    ).to_numpy()
    scored.loc[members, "scale_peers"] = nodes.map(
        lambda n: cohorts[n]["scale_peers"]
    ).to_numpy()

    scorable = centers.notna()
    if scorable.any():
        rows = scorable[scorable].index
        scored.loc[rows, "width_days"] = width_days
        # NaN scale propagates to a NaN z, which is exactly the "no spread"
        # state -- no branch needed, and none that could disagree with it.
        scored.loc[rows, "z"] = (
            (scored.loc[rows, "value"] - centers[rows]) / scales[rows]
        )
    return list(scorable[~scorable].index)


def score_runs(run_frame, mode):
    """Every run's z, with the window width it was scored in.

    Adds four columns and changes none: z (NaN wherever the cohort could not
    support the statistic), width_days, peers and scale_peers. The two counts
    are what let the page say WHY a cell is empty -- too few peers is a
    different sentence from a cohort with no spread.

    Widening is driven by peer count alone. A window that reached MIN_PEERS but
    whose peers happen to have no spread is not widened further: "no spread" is
    a real finding about that neighbourhood, and widening until some spread
    appears would report a scale borrowed from a period the run is not in.
    """
    scored = run_frame.copy()
    scored["z"] = np.nan
    # object dtype explicitly: this column holds either an int width or the
    # WHOLE_RANGE sentinel, and letting pandas infer from an all-None start
    # would pick a dtype that rejects the ints assigned later.
    scored["width_days"] = pd.Series(
        [WHOLE_RANGE] * len(scored), index=scored.index, dtype="object"
    )
    scored["peers"] = 0
    scored["scale_peers"] = 0
    if scored.empty:
        return scored

    if mode == POOLED:
        _apply_cohort(scored, scored.index, per_node_stats(scored), WHOLE_RANGE)
        return scored

    origin = int(scored["epoch_timestamp"].min())
    pending = list(scored.index)
    for width in BUCKET_WIDTHS_DAYS:
        if not pending:
            break
        buckets = bucket_index(
            scored.loc[pending, "epoch_timestamp"], width, origin
        )
        still_thin = []
        for bucket in np.unique(buckets):
            members = [
                label for label, b in zip(pending, buckets) if b == bucket
            ]
            window = scored.loc[members]
            still_thin.extend(
                _apply_cohort(scored, members, per_node_stats(window), width)
            )
        pending = still_thin

    if pending:
        # Every width was too thin for these. The whole frame is the last
        # window there is; if it is still short of MIN_PEERS the rows keep
        # their NaN z and the page reports insufficient peers.
        _apply_cohort(scored, pending, per_node_stats(scored), WHOLE_RANGE)
    return scored


def is_flagged(z, metric_column):
    """Whether one run's z counts as bad for that metric.

    NaN never flags. An undefined z is "we could not tell", and counting it as
    bad would make a cohort too thin to score look like a fleet of stragglers.
    """
    if z is None or np.isnan(z):
        return False
    worse = DIRECTION[metric_column]
    if worse == WORSE_LOWER:
        return z <= -FLAG_THRESHOLD
    if worse == WORSE_HIGHER:
        return z >= FLAG_THRESHOLD
    return abs(z) >= FLAG_THRESHOLD


def recent(scored, node):
    """One node's last PERSISTENCE_RUNS runs, oldest first.

    Rows with epoch_timestamp = 0 sort to the front and so are the first to
    fall out of the window. That is the right way round: those rows are real
    data with a broken timestamp, and a window meant to describe "lately"
    should prefer runs whose date is known.
    """
    mine = scored[scored["node_name"] == node].sort_values("epoch_timestamp")
    return mine.tail(PERSISTENCE_RUNS)


def recent_windows(scored):
    """Every node's recent() window, in one pass, keyed by node name.

    Same result as calling recent() per node -- pinned by a test -- but one
    groupby instead of one boolean mask over the whole frame per node. Five
    metrics times the 993 nodes in the multinode partition is five thousand
    masks over a frame of thousands of rows, which is the difference between a
    page that renders and a page the reader gives up on.
    """
    ordered = scored.sort_values(["node_name", "epoch_timestamp"])
    return {
        node: window.tail(PERSISTENCE_RUNS)
        for node, window in ordered.groupby("node_name", sort=True)
    }


def _persistence_from(window, metric_column):
    """The persistence numbers for an already-selected window.

    Split out so node_table can hand in a window from recent_windows while
    persistence() below keeps the single-node signature the tests pin. Both
    paths run this same code, so the fast path cannot drift from the slow one.
    """
    if window.empty:
        return {"bad": 0, "total": 0, "first": None, "last": None, "z": None}

    values = np.asarray(window["z"], dtype="float64")
    defined = values[~np.isnan(values)]
    return {
        "bad": int(sum(is_flagged(z, metric_column) for z in values)),
        "total": int(len(window)),
        "first": int(window["epoch_timestamp"].iloc[0]),
        "last": int(window["epoch_timestamp"].iloc[-1]),
        "z": float(np.median(defined)) if defined.size else None,
    }


def persistence(scored, node, metric_column):
    """How many of a node's recent runs were bad, over what span, and its z.

    One window drives all three numbers, so the z, the count and the span on a
    row always describe the same set of runs. bad counts flags on this metric
    only: five persistence counts per row would be noise, and the reader is
    sorting by one metric, which is the one the count belongs to.

    total is the real number of runs found, never padded to PERSISTENCE_RUNS.
    A node with three runs reads 1/3, not 1/10.
    """
    return _persistence_from(recent(scored, node), metric_column)


def worst_gpu(frame, node, metric_column):
    """The GPU furthest from its own node's median, and by how much.

    Deviation is WITHIN the node, not against the cohort: the question this
    answers is "is one of this node's GPUs dragging the rest", which is a
    comparison against its siblings. A node's cohort z already says how the
    node compares to its peers.

    None when the benchmark reports no GPU ids at all -- CPU benchmarks store
    an empty string rather than NULL, and that emptiness is the signal, not a
    naming convention like "GPU_*" that would be one more thing to keep in
    step as benchmarks are added. Also None with fewer than two reporting
    GPUs, where "furthest from the median" is either undefined or trivially
    zero.
    """
    mine = frame[frame["node_name"] == node].dropna(subset=[metric_column])
    mine = mine[(mine["gpu_id"].notna()) & (mine["gpu_id"] != "")]
    mine = mine[mine[metric_column] != 0]
    if mine.empty:
        return None

    per_gpu = mine.groupby("gpu_id", sort=True)[metric_column].median()
    if per_gpu.size < 2:
        return None

    node_median = float(per_gpu.median())
    deviations = per_gpu - node_median
    gpu_id = deviations.abs().idxmax()
    return {"gpu_id": str(gpu_id), "deviation": float(deviations.loc[gpu_id])}


def worst_gpus(frame, metric_column):
    """Every node's worst_gpu, in one pass, keyed by node name.

    The batched form, for the same reason recent_windows exists: one groupby
    beats one boolean mask per node over the whole frame. Nodes with no
    reporting GPU, or only one, are absent from the mapping rather than mapped
    to None, so a caller's `.get(node)` gives the same falsy answer either way.
    """
    usable = frame.dropna(subset=[metric_column])
    usable = usable[(usable["gpu_id"].notna()) & (usable["gpu_id"] != "")]
    usable = usable[usable[metric_column] != 0]
    if usable.empty:
        return {}

    per_gpu = usable.groupby(
        ["node_name", "gpu_id"], sort=True
    )[metric_column].median()

    found = {}
    for node, gpus in per_gpu.groupby(level="node_name"):
        if gpus.size < 2:
            continue
        deviations = gpus - float(gpus.median())
        label = deviations.abs().idxmax()
        found[node] = {
            "gpu_id": str(label[1]),
            "deviation": float(deviations.loc[label]),
        }
    return found


def _severity(z, metric_column):
    """How bad a z is, as a number that always sorts worst-first descending.

    The table displays the signed z, because the sign is what tells the reader
    which way a node is unusual. Sorting needs a single magnitude, and it has
    to respect direction: sorting signed values would answer "which is
    lowest", which is only the same question for the metrics where lower is
    worse.
    """
    if z is None or np.isnan(z):
        # Sorts last under a descending sort, so a node that could not be
        # scored never occupies the top of a worklist. Confined to the sort
        # key, which is dropped before the table is returned -- an infinity
        # must never reach a displayed column.
        return -np.inf
    worse = DIRECTION[metric_column]
    if worse == WORSE_LOWER:
        return -z
    if worse == WORSE_HIGHER:
        return z
    return abs(z)


def node_table(frame, mode, sort_column):
    """One row per node: a z per metric, a persistence count and a span.

    Returns (table, counts). counts carries the disclosures the page captions:
    how many nodes had too few peers to score, how many sat in a cohort with no
    spread, and how many nodes there were in total. Those two states are
    counted separately because they are different sentences -- "not enough
    neighbours" and "every neighbour identical" -- and collapsing them would
    leave the reader unable to tell a thin partition from a uniform one.

    The persistence count, the span and width_days all come from the SORT
    metric's scoring, because that is the metric the reader is ranking by.
    Changing the sort changes those columns, which the page states in its
    caption rather than leaving as a surprise.
    """
    windows = {}
    for _, column in metrics.METRICS:
        windows[column] = recent_windows(score_runs(runs(frame, column), mode))
    gpus = worst_gpus(frame, sort_column)
    nodes = sorted(frame["node_name"].unique())
    blank = frame.iloc[0:0]

    insufficient = 0
    no_spread = 0
    records = []
    for node in nodes:
        record = {"node_name": node}
        for _, column in metrics.METRICS:
            record[f"z_{column}"] = _persistence_from(
                windows[column].get(node, blank), column
            )["z"]

        sort_window = windows[sort_column].get(node, blank)
        counts = _persistence_from(sort_window, sort_column)
        record.update({
            "bad": counts["bad"],
            "total": counts["total"],
            "first": counts["first"],
            "last": counts["last"],
        })

        if sort_window.empty:
            # The metric read zero on every one of this node's runs, so there
            # is nothing to place against its peers. Counted as insufficient
            # rather than left uncounted: the row shows no number either way,
            # and a caption that skipped it would not add up.
            record["width_days"] = WHOLE_RANGE
            record["peers"] = 0
            insufficient += 1
        else:
            record["width_days"] = sort_window["width_days"].iloc[-1]
            record["peers"] = int(sort_window["peers"].iloc[-1])
            if record["peers"] < MIN_PEERS:
                insufficient += 1
            elif counts["z"] is None:
                no_spread += 1

        gpu = gpus.get(node)
        record["worst_gpu_id"] = gpu["gpu_id"] if gpu else None
        record["worst_gpu_deviation"] = gpu["deviation"] if gpu else None

        records.append(record)

    table = pd.DataFrame.from_records(records)
    table["_severity"] = [
        _severity(z, sort_column) for z in table[f"z_{sort_column}"]
    ]
    table = (
        table.sort_values("_severity", ascending=False)
        .drop(columns="_severity")
        .reset_index(drop=True)
    )
    return table, {
        "insufficient": insufficient,
        "no_spread": no_spread,
        "nodes": len(nodes),
    }
