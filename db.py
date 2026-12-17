from datetime import datetime, time, timezone

import duckdb
import streamlit as st

# RESULTS_DB_PATH is a local path or an s3:// location; source.local_path turns
# either into a file DuckDB can open. Tests patch db.RESULTS_DB_PATH directly.
from config import RESULTS_DB_PATH
import source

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

# The columns get_rows reads, in results.db's own order. A tuple rather than a
# literal inside the SELECT because the CSV export writes exactly these names
# in exactly this order (see export.py) -- two copies of the list would let an
# exported file drift from the table it claims to mirror. Still a subset of the
# real table: sub_job_id and the two energy columns are read by no page.
ROW_COLUMNS = (
    "partition",
    "node_name",
    "benchmark_name",
    "job_id",
    "gpu_id",
    "epoch_timestamp",
    "uptime_seconds",
    "benchmark_score",
    "avg_freq_mhz",
    "total_power_w",
    "total_power_mem_w",
    "temperature_c",
    "cpu_power_cap",
    "gpu_power_cap",
)

# A row that measured a link between two nodes rather than one node on its own.
# The Interconnect page needs the partitions and benchmarks that report these,
# and asking the data is what keeps the benchmark's name out of the code: today
# only OSU stores a comma-joined node_name, but a second pair-reporting
# benchmark would appear on that page by itself, and a partition that stops
# running OSU would leave it. Verified 2026-08-07: every such row splits into
# exactly two tokens.
PAIR_ROWS = "node_name LIKE '%,%'"

# Its complement: rows naming exactly one machine. The Node picker offers
# these and nothing else, because a comma-joined name is a measurement of a
# link and not somewhere you can go and look at a node. Picking one would also
# be a dead end -- get_rows matches node_name exactly, so a pair name selects
# only the link rows it came from.
SINGLE_NODE_ROWS = "node_name NOT LIKE '%,%'"


# A row that measured one GPU rather than a whole node. Per-GPU benchmarks
# store an id here and CPU benchmarks store an empty string rather than NULL,
# so emptiness is the signal -- not a naming convention like "GPU_*", which
# would be one more thing to keep in step as benchmarks are added. Both halves
# of the test are kept: the column is non-NULL throughout results.db today,
# and a predicate that leaned on that would make a NULL invisible if one ever
# appeared.
GPU_ROWS = "gpu_id IS NOT NULL AND gpu_id <> ''"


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


def _bound_epoch(value, edge):
    """One date bound as the UTC epoch second the query will compare against.

    Takes a `date` or a `datetime`, because the filter bar produces either: a
    date with its time box left blank stays a date, and one with a time typed
    into it arrives here as a datetime. A date is combined with `edge` --
    time.min for a lower bound, time.max for an upper one -- so a date-only
    filter spans its whole day exactly as it did before the time boxes
    existed. A datetime is the instant the reader named, and `edge` has
    nothing to say about it.

    The isinstance test names datetime rather than date because datetime is a
    subclass of date: the other order would treat every datetime as a date
    and throw the time of day away.

    tzinfo is pinned to UTC only when the value is naive, which every value
    the widgets produce is. An already-aware value keeps its own offset --
    overwriting it would silently move the instant a caller asked for.
    """
    moment = value if isinstance(value, datetime) else datetime.combine(value, edge)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp())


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

    A bound carrying a time of day is an instant rather than a day, and
    _bound_epoch is where the two shapes meet. The whole-day fallback lives
    there too, which is why a date-only filter returns exactly the rows it
    always did.
    """
    if date_from is None and date_to is None:
        return
    where.append("epoch_timestamp > 0")
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(_bound_epoch(date_from, time.min))
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(_bound_epoch(date_to, time.max))


def is_valid_date_range(date_from, date_to):
    """True unless the lower bound falls after the upper one.

    Compares through _bound_epoch rather than comparing the values as given:
    with time boxes in the bar one side can be a `date` and the other a
    `datetime`, and Python refuses to order those. Converting both to the
    epoch seconds the query will actually use also means this answers the
    question the query asks rather than a similar one -- a same-day window
    running 18:00 to 09:00 is rejected, which a date-only comparison could
    not see.
    """
    if date_from is not None and date_to is not None:
        return _bound_epoch(date_from, time.min) <= _bound_epoch(date_to, time.max)
    return True


@st.cache_data(ttl=300)
def get_rows(cap_mode, partitions, benchmarks, nodes=None, power_caps=None,
             date_from=None, date_to=None):
    """Every page's query. The WHERE clause has the same shape on every
    page, so a per-page query function would be nine copies of one thing --
    and nine places for the cap predicate to drift.

    Returns every column any page reads, including the two cap columns: the
    Powercap page groups by gpu_power_cap and the others use them for nothing,
    which costs one integer per row and saves a second query shape.

    job_id is here for one reason: it is the only column that identifies which
    run a row belongs to, and the Powercap page needs that to tell a cap level
    that was measured once from one whose rows are a cross product of every
    cap with every measurement (see stats.unfanned). epoch_timestamp cannot
    stand in -- it is 0 on the whole capped slice.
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

    # ROW_COLUMNS is interpolated, not parameterised, for the same reason
    # _distinct interpolates its column name: these are fixed strings owned by
    # this module and never user input. Every value that reaches a filter is
    # still bound as a parameter.
    sql = f"""
        SELECT {', '.join(ROW_COLUMNS)}
        FROM results
        WHERE {' AND '.join(where)}
    """
    with duckdb.connect(source.local_path(RESULTS_DB_PATH), read_only=True) as con:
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
    with duckdb.connect(source.local_path(RESULTS_DB_PATH), read_only=True) as con:
        return [r[0] for r in con.execute(sql, params).fetchall()]


# The option lookups cascade: each one narrows by the selections made to its
# left in the filter bar. Most (partition, benchmark) combinations do not
# exist, so an uncascaded list offers dead ends -- and which combinations exist
# changes as the cluster is re-benchmarked, so it is read, never enumerated.


def _row_kind(pairs_only, gpu_only):
    """The extra predicate for a lookup that wants one kind of row.

    pairs_only and gpu_only narrow to different subjects -- a measurement of
    a link between two machines, and a measurement of one GPU inside one
    machine -- so they are separate flags rather than one mode string. They
    are also mutually exclusive in practice: OSU reports a comma-joined
    node_name and no gpu_id. Combining them is not rejected, because a
    benchmark that did both would be a real thing to look at rather than an
    error; it simply returns nothing today.
    """
    predicates = []
    if pairs_only:
        predicates.append(PAIR_ROWS)
    if gpu_only:
        predicates.append(GPU_ROWS)
    if not predicates:
        return None
    return " AND ".join(predicates)


@st.cache_data(ttl=300)
def get_partitions(cap_mode, pairs_only=False, gpu_only=False):
    return _distinct(
        cap_mode, "partition", {}, extra=_row_kind(pairs_only, gpu_only)
    )


@st.cache_data(ttl=300)
def get_benchmarks(cap_mode, partitions=(), pairs_only=False, gpu_only=False):
    return _distinct(
        cap_mode, "benchmark_name", {"partition": partitions},
        extra=_row_kind(pairs_only, gpu_only),
    )


@st.cache_data(ttl=300)
def get_nodes(cap_mode, partitions=(), benchmarks=(), singles_only=False):
    """Distinct node names. singles_only drops the comma-joined pair names.

    Off by default so this stays a plain lookup over the column; every filter
    bar passes it on, since the Node widget names a machine. A benchmark that
    only ever measured pairs therefore offers no nodes at all, which the
    filter bar captions rather than leaving as an empty box.
    """
    return _distinct(
        cap_mode, "node_name",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra=SINGLE_NODE_ROWS if singles_only else None,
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
    Node page knows there are no per-GPU rows to collapse, and it is the same
    condition GPU_ROWS names for the whole GPU page."""
    return _distinct(
        cap_mode, "gpu_id",
        {"partition": partitions, "benchmark_name": benchmarks},
        extra=GPU_ROWS,
    )
