"""Within-node GPU deviation, run by run.

Pure functions: no Streamlit, no Plotly, no database, in the manner of
stats.py and health.py.

The subject here is the GPU, not the node. health.py scores a node against
its peers on the same partition and benchmark and carries a "Worst GPU"
column as a footnote to that; this module inverts it. Every comparison
happens inside one chassis, between GPUs that ran the same job at the same
moment, and the node is only where the answer is displayed. Nothing in this
module knows what a cohort is.
"""
import pandas as pd


# How far from its run's reference a GPU must sit to be called deviating,
# as a percentage. 5% is the reader's default and the page lets them change
# it; it is not a property of the hardware. Measured on 2026-09-04, at the
# latest run of h100/GPU_DGEMM it selects 3 nodes of 93 on benchmark_score
# and 0 of 93 on power -- a short list, which is what makes it useful.
DEFAULT_THRESHOLD_PCT = 5.0

# How many of a node's most recent runs the trend cell calls "recent".
# Three rather than health.PERSISTENCE_RUNS's ten: the median node has 8-10
# runs here, so ten would swallow the whole history and leave every trend
# cell reading "too few runs" on first open. A control rather than a
# constant on the page, because run counts grow.
DEFAULT_RECENT_RUNS = 3

# How many real GPU readings a run needs before a median across them means
# anything. Over one reading "furthest from the median" is trivially zero,
# which would rank a run with a single working GPU as the calmest in the
# partition. The same call health.worst_gpu makes with `per_gpu.size < 2`.
MIN_GPUS_FOR_MEDIAN = 2


def _named_gpus(frame):
    """frame without the rows that do not say which GPU they came from.

    A CPU benchmark stores an empty string rather than NULL, so emptiness is
    the signal -- see db.GPU_ROWS. Stripped before the comparison because a
    whitespace id names a GPU no more than an empty one does.
    """
    ids = frame["gpu_id"].fillna("").astype(str).str.strip()
    return frame[ids != ""]


def usable(frame, metric_column):
    """The rows this page can compute on: a named GPU, a real reading, a
    real timestamp.

    Three exclusions, one place, because all three feed both the arithmetic
    and the charts and a chart drawn from a wider set than its own statistics
    would contradict the caption beside it.

    A zero is "no reading was reported" throughout this codebase, so it is
    excluded here as stats._usable and health.worst_gpu exclude it -- a GPU
    that read 0 is unmeasured, not 100% below its siblings.

    epoch_timestamp = 0 marks a timestamp-capture bug rather than a run at
    the epoch. Elsewhere those rows stay visible while no date bound is set;
    here they cannot, because this page's x axis is time and its trend split
    needs a run order. They are dropped and missing_timestamps counts them so
    the page can say so.

    Returns a new frame. The caller's is never modified.
    """
    rows = _named_gpus(frame)
    rows = rows[rows[metric_column].notna()]
    rows = rows[rows[metric_column] != 0]
    return rows[rows["epoch_timestamp"] > 0]


def missing_timestamps(frame):
    """(rows, nodes) lost to the timestamp-capture bug, among GPU rows.

    Both numbers, because they answer different questions: how much data left
    and who it left from. A caption naming only the row count would invite
    the reader to assume the loss was spread evenly over the partition, and
    it is not: on 2026-09-04 all 2,208 such GPU rows belonged to 4 nodes.

    Those 2,208 rows are all in the CAPPED slice, and the GPU page reads
    no_cap -- so this returns (0, 0) on every selection the page can currently
    make, and the caption it feeds does not render. Kept anyway, and measured
    rather than assumed: which slice a collector bug lands in is a property of
    when the bug ran, not a rule, and a page that silently dropped rows the
    day it changed would be worse than one carrying an unused caption.

    Counted over named-GPU rows only: a CPU row was never this page's to lose.
    """
    rows = _named_gpus(frame)
    lost = rows[rows["epoch_timestamp"] <= 0]
    return int(len(lost)), int(lost["node_name"].nunique())


def gpu_order(frame):
    """Every GPU id in the frame, sorted, blanks dropped.

    The page's colour map is built from this, so it must cover every GPU the
    charts will plot -- which is why it is taken before usable() rather than
    after. The charts plot zeros; the statistics do not, and a GPU whose every
    reading was zero would otherwise lose its colour and take the colours of
    every GPU after it along with it.
    """
    ids = _named_gpus(frame)["gpu_id"].astype(str).str.strip()
    return sorted(ids.unique())


# One row per run, in the order run_deviations builds them. A tuple rather
# than a literal inside the DataFrame call because an empty result has to
# carry these names too -- the page and the chart index them without first
# checking whether any run survived, and an empty frame with no columns
# would turn "nothing deviated" into a KeyError.
RUN_COLUMNS = (
    "node_name",
    "job_id",
    "epoch_timestamp",
    "reference",
    "worst_gpu_id",
    "worst_value",
    "worst_pct",
)


def _checked_reference(reference):
    """The typed reference, or None, having rejected the ones with no
    percentage. A reference of 0 makes every deviation infinite and a
    negative one inverts the sign of every comparison; neither is a reading
    of any metric in this dataset."""
    if reference is None:
        return None
    reference = float(reference)
    if reference <= 0:
        raise ValueError(
            f"reference must be greater than 0, got {reference!r}"
        )
    return reference


def _per_run_gpu_medians(frame, metric_column):
    """Each run's per-GPU medians, as a groupby over (node, job, gpu).

    A GPU that reported twice inside one job is one GPU: collapsing to its
    median first is what keeps it from voting twice in the run's reference.
    """
    return frame.groupby(
        ["node_name", "job_id", "gpu_id"], sort=True
    )[metric_column].median()


def run_references(frame, metric_column, reference=None):
    """Each usable run's reference value, one row per (node, job).

    The reference is the median across that run's reporting GPUs, or the
    caller's constant when one is given. Per-run rather than per-node-over-
    the-range deliberately: every GPU in the comparison ran the same job at
    the same moment, so cluster-wide drift, a warm afternoon and a benchmark
    version change are all inside the comparison and cancel. A whole-range
    median cannot separate "one GPU is offset from its siblings" from "the
    whole node dipped on one run", and under it a node-wide thermal event
    flags all eight GPUs and reads as eight bad GPUs.

    A run is skipped when it has fewer than MIN_GPUS_FOR_MEDIAN reporting
    GPUs and no constant was given, and when its reference works out to 0.
    Skipped, not scored 0: neither is a calm run, both are runs with nothing
    to say.

    Columns: node_name, job_id, epoch_timestamp, reference. Sorted by node
    then time, which is the order the trend split and the charts both want.
    """
    reference = _checked_reference(reference)
    rows = usable(frame, metric_column)
    if rows.empty:
        return pd.DataFrame(columns=list(RUN_COLUMNS[:4]))

    medians = _per_run_gpu_medians(rows, metric_column)
    times = rows.groupby(["node_name", "job_id"], sort=True)[
        "epoch_timestamp"
    ].max()

    records = []
    for (node, job), per_gpu in medians.groupby(level=["node_name", "job_id"]):
        if reference is None:
            if per_gpu.size < MIN_GPUS_FOR_MEDIAN:
                continue
            value = float(per_gpu.median())
        else:
            value = reference
        if value == 0:
            continue
        records.append({
            "node_name": node,
            "job_id": job,
            "epoch_timestamp": int(times.loc[(node, job)]),
            "reference": value,
        })

    built = pd.DataFrame(records, columns=list(RUN_COLUMNS[:4]))
    if built.empty:
        return built
    return built.sort_values(
        ["node_name", "epoch_timestamp"]
    ).reset_index(drop=True)


def run_deviations(frame, metric_column, reference=None):
    """Each usable run's furthest GPU, and how far off it was.

    worst_pct keeps its sign, because the sign is what tells the reader which
    way the GPU is unusual -- a GPU 20% below its siblings on benchmark_score
    and one 20% above on temperature_c are the same finding, and one 20%
    above on score is a different one. The ranking sorts on the magnitude;
    the page prints the signed number. A ranking that sorted signed values
    would answer "which is lowest", which is only the same question for the
    metrics where lower is worse.

    Columns: RUN_COLUMNS. Sorted by node then time.
    """
    references = run_references(frame, metric_column, reference)
    if references.empty:
        return pd.DataFrame(columns=list(RUN_COLUMNS))

    rows = usable(frame, metric_column)
    medians = _per_run_gpu_medians(rows, metric_column)

    records = []
    for run in references.itertuples(index=False):
        per_gpu = medians.loc[(run.node_name, run.job_id)]
        deviations = (per_gpu - run.reference) / abs(run.reference) * 100
        gpu_id = deviations.abs().idxmax()
        records.append({
            "node_name": run.node_name,
            "job_id": run.job_id,
            "epoch_timestamp": run.epoch_timestamp,
            "reference": run.reference,
            "worst_gpu_id": str(gpu_id),
            "worst_value": float(per_gpu.loc[gpu_id]),
            "worst_pct": float(deviations.loc[gpu_id]),
        })

    return pd.DataFrame(records, columns=list(RUN_COLUMNS))


def _flags(node_runs, threshold_pct):
    """Which of a node's runs had a GPU further out than the threshold.

    Strictly greater than, not at or above: the page says "more than 5%",
    and a cut that included exactly 5% would be saying something else. The
    magnitude, because the threshold is a distance -- a GPU 9% below its
    siblings is as far out as one 9% above, and which of the two it is gets
    decided by reading the sign the page prints beside it.
    """
    return node_runs["worst_pct"].abs() > threshold_pct


def trend(node_runs, threshold_pct, recent_runs):
    """(early flagged, early total, recent flagged, recent total), or None.

    "Recent" is the node's last recent_runs runs by time and "early" is
    everything before them. Run-count rather than a calendar cut because
    cadence varies: a node that only started running in the second half of
    the date range would have an empty early half under a shared clock and
    read as newly bad when it is really just new.

    None when the node has recent_runs or fewer runs, which the page prints
    as "too few runs". Not (0, 0, f, t): an empty early half is an absence of
    evidence, and "0/0 early" reads as evidence of absence -- as a node that
    was clean before, which is exactly the claim the cell cannot support.

    Sorted here rather than trusted, so a caller that sliced or concatenated
    the frame cannot silently swap which end is recent.
    """
    total = int(len(node_runs))
    if total <= recent_runs:
        return None
    ordered = node_runs.sort_values("epoch_timestamp")
    flags = _flags(ordered, threshold_pct)
    early = flags.iloc[: total - recent_runs]
    late = flags.iloc[total - recent_runs:]
    return int(early.sum()), int(early.size), int(late.sum()), int(late.size)


def rank_nodes(runs, threshold_pct, recent_runs, top_x):
    """The top_x nodes whose GPUs disagree most often, and the counts behind
    them.

    Ranked on the FRACTION of a node's runs that were flagged, not the count.
    A node flagged on 2 of its 2 runs is in worse shape than one flagged on
    3 of 40, and a count would put them the other way round -- which matters
    here because run counts per node span an order of magnitude (4 to 42 on
    2026-09-04).

    Ties break on the worst deviation seen, then on the node name. The name
    is not decoration: without it two nodes with identical numbers could swap
    places between reruns, and a reader's scroll position would stop meaning
    anything.

    Only nodes with at least one flagged run are ranked. A node that never
    deviated is not the bottom of this list, it is not on it -- the list is a
    worklist, and padding it to top_x with clean machines would make the
    length of the list stop meaning anything.

    Returns (ranked, counts). counts describes the whole selection, not the
    slice drawn: "3 of 96 nodes" is the sentence the page needs, and top_x is
    a display control that must not be able to change the second number.
    """
    counts = {
        "nodes": int(runs["node_name"].nunique()) if len(runs) else 0,
        "flagged_nodes": 0,
    }
    if not len(runs):
        return [], counts

    ranked = []
    for node, node_runs in runs.groupby("node_name", sort=True):
        flags = _flags(node_runs, threshold_pct)
        flagged = int(flags.sum())
        if not flagged:
            continue
        worst = node_runs.loc[node_runs["worst_pct"].abs().idxmax()]
        ranked.append({
            "name": str(node),
            "flagged": flagged,
            "total": int(len(node_runs)),
            "score": flagged / len(node_runs),
            "worst_pct": float(worst["worst_pct"]),
            "worst_gpu_id": str(worst["worst_gpu_id"]),
            "trend": trend(node_runs, threshold_pct, recent_runs),
        })

    ranked.sort(
        key=lambda entry: (-entry["score"], -abs(entry["worst_pct"]), entry["name"])
    )
    counts["flagged_nodes"] = len(ranked)
    return ranked[:top_x], counts
