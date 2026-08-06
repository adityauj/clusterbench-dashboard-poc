from datetime import datetime, time, timezone

import duckdb
import streamlit as st

from config import RESULTS_DB_PATH

# "Not power-capped" means no cap was applied, however the collector recorded
# it. Rows written before ~2026-01-30 leave both cap columns NULL; rows written
# after set both to 0. The two eras are disjoint in time, cover the same nodes,
# and produce the same medians -- and a run at gpu_power_cap = 0 draws full
# power and scores like an uncapped run, which a genuine 0 W cap could not.
# Filtering on `cpu_power_cap IS NULL` alone silently hid every row from the
# newer era, along with the whole 'cpu' partition and all of OSU.
NO_CAP = (
    "((cpu_power_cap IS NULL AND gpu_power_cap IS NULL) "
    "OR (cpu_power_cap = 0 AND gpu_power_cap = 0))"
)

# Every row where a cap was actually applied, on either column. Written as a
# disjunction over both columns rather than over gpu_power_cap alone so that
# the two modes partition the table exactly. A row capped on the CPU but not
# the GPU has never appeared in the data -- but a predicate that leans on that
# would make such a row invisible on every page if one ever did, which is the
# failure mode the "read it, don't assume it" rule exists to prevent.
CAPPED = "(cpu_power_cap > 0 OR gpu_power_cap > 0)"

CAP_PREDICATES = {"no_cap": NO_CAP, "capped": CAPPED}


def _cap_predicate(cap_mode):
    """The SQL for one cap mode. Defined here and nowhere else: a page that
    wrote its own cap filter would be a second definition to keep in step."""
    try:
        return CAP_PREDICATES[cap_mode]
    except KeyError:
        raise ValueError(
            f"cap_mode must be one of {sorted(CAP_PREDICATES)}, got {cap_mode!r}"
        ) from None


def _in_clause(column, values, where, params):
    where.append(f"{column} IN ({','.join(['?'] * len(values))})")
    params.extend(values)


def _add_date_bounds(where, params, date_from, date_to):
    """Appends the date conditions, in both cap modes.

    epoch_timestamp = 0 marks a timestamp-capture bug, not a run at the epoch.
    Those rows are real data and stay visible while no date bound is set, but
    once the reader picks a window they cannot honestly be placed in it. With
    no lower bound, 0 trivially satisfies `<= date_to`, so the exclusion has to
    be explicit rather than implied by the bounds.

    Date bounds are interpreted as UTC calendar days, not the host's local
    timezone: datetime.combine(date, time.min/max) alone builds a naive
    datetime, and .timestamp() reads a naive datetime as local time. That made
    the row count for a given date depend on the timezone of whatever machine
    is running the dashboard (verified: 2025-09-26 returns 442 rows read as
    Europe/Berlin local time vs. 654 read as UTC). Pinning tzinfo explicitly
    makes the bounds deterministic regardless of host TZ.
    """
    if date_from is None and date_to is None:
        return
    where.append("epoch_timestamp > 0")
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(
            int(datetime.combine(date_from, time.min, tzinfo=timezone.utc).timestamp())
        )
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(
            int(datetime.combine(date_to, time.max, tzinfo=timezone.utc).timestamp())
        )


def is_valid_date_range(date_from, date_to):
    if date_from is not None and date_to is not None:
        return date_from <= date_to
    return True


@st.cache_data(ttl=300)
def get_rows(cap_mode, partitions, benchmarks, nodes=None, power_caps=None,
             date_from=None, date_to=None):
    """Every page's query. The WHERE clause has the same shape on all six
    pages, so six per-page query functions would be six copies of one thing --
    and six places for the cap predicate to drift.

    Returns every column any page reads, including the two cap columns: the
    Powercap page groups by gpu_power_cap and the others use them for nothing,
    which costs one integer per row and saves a second query shape.
    """
    cap_predicate = _cap_predicate(cap_mode)
    if not partitions or not benchmarks:
        raise ValueError("partitions and benchmarks must each be non-empty")

    where = [cap_predicate]
    params = []
    _in_clause("partition", partitions, where, params)
    _in_clause("benchmark_name", benchmarks, where, params)
    if nodes:
        _in_clause("node_name", nodes, where, params)
    if power_caps:
        _in_clause("gpu_power_cap", power_caps, where, params)
    _add_date_bounds(where, params, date_from, date_to)

    sql = f"""
        SELECT
            partition,
            node_name,
            benchmark_name,
            gpu_id,
            epoch_timestamp,
            uptime_seconds,
            benchmark_score,
            avg_freq_mhz,
            total_power_w,
            total_power_mem_w,
            temperature_c,
            cpu_power_cap,
            gpu_power_cap
        FROM results
        WHERE {' AND '.join(where)}
    """
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return con.execute(sql, params).fetchdf()


def _distinct(cap_mode, column, filters, extra=None):
    """Sorted distinct values of one column under a cap mode and some filters.

    `column` and `extra` are interpolated rather than parameterised because
    they are fixed strings chosen by the functions below -- never user input.
    Every value that reaches a filter is bound as a parameter.
    """
    where = [_cap_predicate(cap_mode)]
    params = []
    for name, values in filters.items():
        if values:
            _in_clause(name, values, where, params)
    if extra:
        where.append(extra)

    sql = (
        f"SELECT DISTINCT {column} FROM results "
        f"WHERE {' AND '.join(where)} ORDER BY 1"
    )
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return [r[0] for r in con.execute(sql, params).fetchall()]


# The option lookups cascade: each one narrows by the selections made to its
# left in the filter bar. Most (partition, benchmark) combinations do not
# exist, so an uncascaded list offers dead ends -- and which combinations exist
# changes as the cluster is re-benchmarked, so it is read, never enumerated.


@st.cache_data(ttl=300)
def get_partitions(cap_mode):
    return _distinct(cap_mode, "partition", {})


@st.cache_data(ttl=300)
def get_benchmarks(cap_mode, partitions=()):
    return _distinct(cap_mode, "benchmark_name", {"partition": partitions})


@st.cache_data(ttl=300)
def get_nodes(cap_mode, partitions=(), benchmarks=()):
    return _distinct(
        cap_mode, "node_name",
        {"partition": partitions, "benchmark_name": benchmarks},
    )


@st.cache_data(ttl=300)
def get_power_caps(cap_mode, partitions=(), benchmarks=()):
    return _distinct(
        cap_mode, "gpu_power_cap",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra="gpu_power_cap IS NOT NULL",
    )


@st.cache_data(ttl=300)
def get_gpu_ids(cap_mode, partitions=(), benchmarks=()):
    """Distinct GPU ids that actually reported. Empty for a CPU benchmark,
    which stores an empty string rather than NULL -- that emptiness is how the
    Node page knows there are no per-GPU rows to collapse."""
    return _distinct(
        cap_mode, "gpu_id",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra="gpu_id IS NOT NULL AND gpu_id <> ''",
    )
