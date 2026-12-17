"""Shared fixture-finding for the AppTest suites.

Not a test module. Every helper here answers "what does results.db actually
hold right now", because the dataset grows over time and space and a suite
that hardcoded a partition, a node or a row count would start failing the next
time the cluster is re-benchmarked.

The distinction these helpers exist to keep straight: an empty
db.get_partitions(...) is the cap-predicate regression this project has
already had once -- filtering on `cpu_power_cap IS NULL` alone hid the whole
cpu partition, all of OSU and everything recorded after January 2026 -- and
must fail loudly. "No selection of this particular shape happens to exist" is
a plausible dataset and may be skipped. Conflating the two would delete a
suite's coverage at exactly the moment it is needed.
"""
import pytest

import db

NO_ROWS_MSG = (
    "db.get_partitions({mode!r}{extra}) returned nothing -- most likely this "
    "points at the cap predicate in db.py, not at a genuine gap in the "
    "dataset. This is the exact shape of the regression the README records: a "
    "broken cap predicate silently hides every row."
)


def partitions(cap_mode="no_cap", pairs_only=False, gpu_only=False):
    """Every partition in a slice, or a loud failure. Never a skip."""
    found = db.get_partitions(cap_mode, pairs_only, gpu_only)
    extra = "".join([
        ", pairs_only=True" if pairs_only else "",
        ", gpu_only=True" if gpu_only else "",
    ])
    assert found, NO_ROWS_MSG.format(mode=cap_mode, extra=extra)
    return found


def combination(cap_mode="no_cap", pairs_only=False, gpu_only=False,
                min_nodes=1):
    """A (partition, benchmark) pair that exists right now in that slice.

    min_nodes lets a caller demand a combination wide enough to rank, without
    naming one -- which partitions are wide changes as nodes are added.
    """
    for partition in partitions(cap_mode, pairs_only, gpu_only):
        for benchmark in db.get_benchmarks(
            cap_mode, (partition,), pairs_only, gpu_only
        ):
            nodes = db.get_nodes(cap_mode, (partition,), (benchmark,))
            if len(nodes) >= min_nodes:
                return partition, benchmark
    pytest.skip(
        f"no (partition, benchmark) in the {cap_mode} slice has at least "
        f"{min_nodes} nodes"
    )


def combination_with_an_all_zero_metric(metric_list, cap_mode="no_cap",
                                        pairs_only=False):
    """A (partition, benchmark, label) whose metric reads 0 on every row.

    The exact condition behind the "No data" cells and the zero captions, and
    a common one: whole metrics read zero for whole combinations here.
    """
    for partition in partitions(cap_mode, pairs_only):
        for benchmark in db.get_benchmarks(cap_mode, (partition,), pairs_only):
            frame = db.get_rows(cap_mode, (partition,), (benchmark,))
            if frame.empty:
                continue
            for label, column in metric_list:
                if (frame[column] == 0).all():
                    return partition, benchmark, label
    pytest.skip(
        "no (partition, benchmark) in results.db has a metric reading 0 on "
        "every row"
    )
