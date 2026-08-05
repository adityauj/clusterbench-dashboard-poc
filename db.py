from datetime import datetime, time, timezone

import duckdb
import streamlit as st

from config import RESULTS_DB_PATH

CLUSTER_EXPR = "regexp_extract(node_name, '^[a-zA-Z]+')"


@st.cache_data(ttl=300)
def get_cluster_partition_map():
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        rows = con.execute(
            f"SELECT DISTINCT {CLUSTER_EXPR} AS cluster, partition "
            "FROM results WHERE cpu_power_cap IS NULL ORDER BY 1, 2"
        ).fetchall()
    mapping = {}
    for cluster, partition in rows:
        mapping.setdefault(cluster, []).append(partition)
    return mapping


@st.cache_data(ttl=300)
def get_all_benchmarks():
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        rows = con.execute(
            "SELECT DISTINCT benchmark_name FROM results "
            "WHERE cpu_power_cap IS NULL ORDER BY 1"
        ).fetchall()
    return [r[0] for r in rows]


def is_valid_date_range(date_from, date_to):
    if date_from is not None and date_to is not None:
        return date_from <= date_to
    return True


@st.cache_data(ttl=300)
def get_filtered_rows(clusters, partitions, benchmarks, date_from, date_to):
    if not clusters or not partitions or not benchmarks:
        raise ValueError("clusters, partitions, and benchmarks must each be non-empty")

    where = ["cpu_power_cap IS NULL"]
    params = []

    where.append(f"({CLUSTER_EXPR}) IN ({','.join(['?'] * len(clusters))})")
    params.extend(clusters)

    where.append(f"partition IN ({','.join(['?'] * len(partitions))})")
    params.extend(partitions)

    where.append(f"benchmark_name IN ({','.join(['?'] * len(benchmarks))})")
    params.extend(benchmarks)

    if date_from is not None or date_to is not None:
        where.append("epoch_timestamp > 0")
    # Date bounds are interpreted as UTC calendar days, not the host's local
    # timezone: datetime.combine(date, time.min/max) alone builds a naive
    # datetime, and .timestamp() reads a naive datetime as local time. That
    # made the row count for a given date depend on the timezone of whatever
    # machine is running the dashboard (verified: 2025-09-26 returns 442 rows
    # read as Europe/Berlin local time vs. 654 read as UTC). Pinning tzinfo
    # explicitly makes the bounds deterministic regardless of host TZ.
    if date_from is not None:
        where.append("epoch_timestamp >= ?")
        params.append(int(datetime.combine(date_from, time.min, tzinfo=timezone.utc).timestamp()))
    if date_to is not None:
        where.append("epoch_timestamp <= ?")
        params.append(int(datetime.combine(date_to, time.max, tzinfo=timezone.utc).timestamp()))

    sql = f"""
        SELECT
            {CLUSTER_EXPR} AS cluster,
            partition,
            benchmark_name,
            epoch_timestamp,
            benchmark_score,
            avg_freq_mhz,
            total_power_w,
            total_power_mem_w,
            temperature_c
        FROM results
        WHERE {' AND '.join(where)}
    """
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
        return con.execute(sql, params).fetchdf()
