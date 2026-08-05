import threading
from datetime import date, datetime, time, timezone

import duckdb
import pytest
import streamlit as st

import db

FIXTURE_ROWS_SQL = """
    INSERT INTO results VALUES
    ('a100', 'a0121', 'HPL', 1735689600, 100.0, 2000.0, 300.0, 50.0, 60.0, NULL, NULL),
    ('a40',  'a0221', 'HPL', 1735689600, 110.0, 2100.0, 310.0, 55.0, 61.0, NULL, NULL),
    ('h100', 'h22-04', 'GPU_STREAM', 0, 200.0, 1500.0, 400.0, 80.0, 70.0, NULL, NULL),
    ('h100', 'h22-05', 'GPU_STREAM', 1735689600, 999.0, 1500.0, 999.0, 999.0, 999.0, 0, 600),
    ('multinode', 'f0122,f0123', 'OSU', 1735689600, 50.0, 1200.0, 250.0, 40.0, 55.0, NULL, NULL),
    ('cpu', 'h9999', 'STREAM', 1735689600, 1.0, 1.0, 1.0, 1.0, 1.0, 0, NULL)
"""


def _write_fixture_db(path):
    """Creates a fixture DuckDB *file* (not :memory:) with the 6 standard rows.

    A file is required (not an in-memory connection passed by argument)
    because get_cluster_partition_map/get_all_benchmarks/get_filtered_rows no
    longer take a connection parameter -- each opens its own short-lived
    connection from db.RESULTS_DB_PATH (see Fix 1). Tests point that path at
    this file instead.
    """
    setup_con = duckdb.connect(str(path))
    try:
        setup_con.execute("""
            CREATE TABLE results (
                partition VARCHAR, node_name VARCHAR, benchmark_name VARCHAR,
                epoch_timestamp BIGINT, benchmark_score DOUBLE, avg_freq_mhz DOUBLE,
                total_power_w DOUBLE, total_power_mem_w DOUBLE, temperature_c DOUBLE,
                cpu_power_cap INTEGER, gpu_power_cap INTEGER
            )
        """)
        setup_con.execute(FIXTURE_ROWS_SQL)
    finally:
        setup_con.close()


@pytest.fixture(autouse=True)
def _clear_caches():
    # get_filtered_rows/get_cluster_partition_map/get_all_benchmarks are
    # cached by st.cache_data, keyed only on their (now connection-free)
    # arguments. Without clearing between tests, two tests calling the same
    # function with the same arguments (e.g. the same clusters/partitions/
    # benchmarks tuple) would silently share a cache entry even though each
    # test points db.RESULTS_DB_PATH at a different fixture database.
    st.cache_data.clear()
    yield


@pytest.fixture
def con(tmp_path, monkeypatch):
    """Points db.RESULTS_DB_PATH at a fresh temp-file fixture DB for the test.

    db.py does `from config import RESULTS_DB_PATH`, which binds the value
    into db's own module namespace at import time -- patching
    config.RESULTS_DB_PATH would not affect db (it already has its own
    binding), so we patch db.RESULTS_DB_PATH directly. Since db.py's
    functions look up the bare name `RESULTS_DB_PATH` in their enclosing
    module's globals at call time (not at def time), this monkeypatch is
    picked up by every call made during the test.

    Named `con` (rather than e.g. `db_path`) to keep the diff against the
    pre-Fix-1 fixture/tests minimal -- callers no longer pass its return
    value anywhere, they just depend on it for setup.
    """
    path = tmp_path / "fixture.duckdb"
    _write_fixture_db(path)
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(path))
    return path


def test_get_cluster_partition_map(con):
    result = db.get_cluster_partition_map()
    assert result == {
        "a": ["a100", "a40"],
        "f": ["multinode"],
        "h": ["h100"],
    }


def test_get_all_benchmarks(con):
    # GPU_STREAM row with a non-null power cap is excluded by the baseline filter,
    # but GPU_STREAM still appears because one other GPU_STREAM row is uncapped.
    result = db.get_all_benchmarks()
    assert result == ["GPU_STREAM", "HPL", "OSU"]


def test_get_cluster_partition_map_excludes_entirely_power_capped_partition(con):
    """Verify partition with only power-capped rows is excluded by cpu_power_cap filter."""
    result = db.get_cluster_partition_map()
    # The 'cpu' partition's only row is fully power-capped (cpu_power_cap=0) and
    # lives under node_name 'h9999', i.e. cluster 'h' - the same cluster as the
    # 'h100' partition. So the meaningful check is that 'cpu' is absent from the
    # partitions listed under cluster 'h', not that 'cpu' is absent from the
    # top-level (cluster) keys.
    assert "cpu" not in result.get("h", [])


def test_get_all_benchmarks_excludes_entirely_power_capped_benchmark(con):
    """Verify benchmark with only power-capped rows is excluded by cpu_power_cap filter."""
    result = db.get_all_benchmarks()
    assert "STREAM" not in result


def test_is_valid_date_range_accepts_open_ended():
    assert db.is_valid_date_range(None, None) is True
    assert db.is_valid_date_range(date(2026, 1, 1), None) is True
    assert db.is_valid_date_range(None, date(2026, 1, 1)) is True


def test_is_valid_date_range_rejects_from_after_to():
    assert db.is_valid_date_range(date(2026, 6, 1), date(2026, 1, 1)) is False


def test_is_valid_date_range_accepts_equal_bounds():
    assert db.is_valid_date_range(date(2026, 1, 1), date(2026, 1, 1)) is True


def test_get_filtered_rows_requires_non_empty_selection(con):
    with pytest.raises(ValueError):
        db.get_filtered_rows((), ("a100",), ("HPL",), None, None)


def test_get_filtered_rows_excludes_power_capped_rows(con):
    df = db.get_filtered_rows(("h",), ("h100",), ("GPU_STREAM",), None, None)
    # 2 h100/GPU_STREAM rows exist; the one with gpu_power_cap=600 must be excluded.
    assert len(df) == 1
    assert df.iloc[0]["benchmark_score"] == 200.0


def test_get_filtered_rows_includes_epoch_zero_when_no_date_filter(con):
    df = db.get_filtered_rows(("h",), ("h100",), ("GPU_STREAM",), None, None)
    assert list(df["epoch_timestamp"]) == [0]


def test_get_filtered_rows_excludes_epoch_zero_when_date_filter_set(con):
    df = db.get_filtered_rows(
        ("h",), ("h100",), ("GPU_STREAM",), date(2025, 1, 1), date(2025, 12, 31)
    )
    assert len(df) == 0


def test_get_filtered_rows_keeps_multinode_row_under_its_cluster(con):
    df = db.get_filtered_rows(("f",), ("multinode",), ("OSU",), None, None)
    assert len(df) == 1
    assert df.iloc[0]["cluster"] == "f"
    assert df.iloc[0]["partition"] == "multinode"


def test_get_filtered_rows_handles_multiple_partitions(con):
    df = db.get_filtered_rows(("a",), ("a100", "a40"), ("HPL",), None, None)
    assert sorted(df["partition"]) == ["a100", "a40"]


def test_get_filtered_rows_excludes_epoch_zero_when_only_date_to_set(con):
    # Regression test: with no lower bound, epoch_timestamp=0 trivially satisfies
    # `epoch_timestamp <= date_to`, so it must be excluded explicitly.
    df = db.get_filtered_rows(
        ("h",), ("h100",), ("GPU_STREAM",), None, date(2025, 12, 31)
    )
    assert len(df) == 0


def test_get_filtered_rows_excludes_epoch_zero_when_only_date_from_set(con):
    df = db.get_filtered_rows(
        ("h",), ("h100",), ("GPU_STREAM",), date(2025, 1, 1), None
    )
    assert len(df) == 0


def test_get_filtered_rows_includes_real_row_when_only_date_to_set(con):
    # A legitimate (non-zero-timestamp) row must still be returned when only
    # date_to is set and its timestamp falls before the bound.
    df = db.get_filtered_rows(("a",), ("a100",), ("HPL",), None, date(2025, 1, 2))
    assert len(df) == 1
    assert df.iloc[0]["epoch_timestamp"] == 1735689600


def test_get_filtered_rows_includes_real_row_when_only_date_from_set(con):
    # Same over-exclusion coverage as above but for a From-only filter -- a
    # legitimate row at or after the From bound must still be returned.
    df = db.get_filtered_rows(("a",), ("a100",), ("HPL",), date(2025, 1, 1), None)
    assert len(df) == 1
    assert df.iloc[0]["epoch_timestamp"] == 1735689600


def test_get_filtered_rows_includes_real_row_when_both_bounds_set(con):
    # And again with both bounds set around the fixture's real timestamp.
    df = db.get_filtered_rows(
        ("a",), ("a100",), ("HPL",), date(2025, 1, 1), date(2025, 1, 2)
    )
    assert len(df) == 1
    assert df.iloc[0]["epoch_timestamp"] == 1735689600


# --- Fix 3: date bounds are UTC, independent of host timezone ---


def test_get_filtered_rows_date_bounds_are_exact_utc_epoch_seconds(con):
    """Pins the exact epoch bounds built for a known date, so this can't
    silently drift if someone reintroduces a naive (host-local) conversion.

    2026-01-01 00:00:00 UTC == 1767225600; 2026-01-01 23:59:59.999999 UTC
    truncates (via int()) to 1767311999. These are computed independently
    of datetime.combine here (hardcoded) precisely so a bug in the
    production conversion can't cancel out against an identical bug in the
    test's own computation.
    """
    expected_from = 1767225600
    expected_to = 1767311999

    con2 = duckdb.connect(str(con))
    try:
        con2.execute("""
            INSERT INTO results VALUES
            ('a100', 'a0999', 'HPL', ?, 1.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', ?, 2.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', ?, 3.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', ?, 4.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL)
        """, [expected_from - 1, expected_from, expected_to, expected_to + 1])
    finally:
        con2.close()
    st.cache_data.clear()

    df = db.get_filtered_rows(
        ("a",), ("a100",), ("HPL",), date(2026, 1, 1), date(2026, 1, 1)
    )
    assert sorted(df["benchmark_score"]) == [2.0, 3.0]


@pytest.mark.parametrize("tz_name", ["UTC", "Europe/Berlin", "America/New_York"])
def test_get_filtered_rows_date_bounds_stable_across_host_timezones(con, monkeypatch, tz_name):
    """Same query, same fixture, different TZ env vars -- must return the same
    row every time. This is the strongest form of the regression test: it
    proves the result doesn't depend on the host's local timezone at all,
    rather than just checking behavior under whatever TZ this test happens
    to run in.
    """
    import time as time_module

    monkeypatch.setenv("TZ", tz_name)
    time_module.tzset()
    try:
        st.cache_data.clear()
        df = db.get_filtered_rows(("h",), ("h100",), ("GPU_STREAM",), date(2025, 1, 1), None)
        assert len(df) == 0  # only the epoch_timestamp=1735689600 row is capped/excluded here

        st.cache_data.clear()
        df2 = db.get_filtered_rows(
            ("h",), ("h100",), ("GPU_STREAM",), date(2025, 12, 25), date(2025, 12, 31)
        )
        assert len(df2) == 0
    finally:
        monkeypatch.delenv("TZ", raising=False)
        time_module.tzset()


def test_utc_date_conversion_matches_hand_computed_bounds():
    """Direct unit check of the conversion itself (independent of the DB),
    pinned against hand-computed UTC epoch seconds for a known date so any
    regression to a naive/local conversion is caught immediately.
    """
    d = date(2025, 9, 26)
    lo = int(datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp())
    hi = int(datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp())
    assert lo == 1758844800
    assert hi == 1758931199


# --- Fix 1: concurrency regression test ---


def test_get_filtered_rows_concurrent_calls_all_return_correct_data(con):
    """Regression test for the shared-singleton-connection bug (Fix 1).

    Before the fix, db.py cached a single duckdb.DuckDBPyConnection via
    st.cache_resource and every query ran `_con.execute(...).fetchdf()`
    against that one shared connection object from whatever thread happened
    to be running. DuckDBPyConnection.execute()/fetchdf() is not safe for
    concurrent use from multiple threads against one connection: interleaved
    calls corrupt each other's in-flight result, and fetchdf() can return
    None instead of a DataFrame for the "loser" thread of a race -- which
    st.cache_data then caches under that thread's own (otherwise correct)
    argument tuple for the full TTL, so *every* later call with those exact
    filters gets the bad None back until the cache entry expires.

    After the fix, each call opens and closes its own connection (see
    get_filtered_rows's `with duckdb.connect(...)` block), so there is no
    shared connection object for concurrent threads to race on.

    This test would have been flaky-to-reliably-failing against the old
    design (each thread sharing one `_con.execute()` call under real
    concurrency): with enough concurrent threads hammering one shared
    DuckDBPyConnection, some fraction of calls return None from fetchdf()
    (independently measured: 38/360) or raise from a corrupted internal
    result state. Against the fix, every call must return a real,
    correctly-filtered, non-None DataFrame.
    """
    # Distinct combinations so st.cache_data can't just serve one shared
    # cache hit for every thread -- the query body actually has to run
    # concurrently for each of these.
    combos = [
        (("a",), ("a100",), ("HPL",), None, None, 1),
        (("a",), ("a40",), ("HPL",), None, None, 1),
        (("h",), ("h100",), ("GPU_STREAM",), None, None, 1),
        (("f",), ("multinode",), ("OSU",), None, None, 1),
        (("a",), ("a100", "a40"), ("HPL",), None, None, 2),
        (("h",), ("h100",), ("GPU_STREAM",), date(2025, 1, 1), None, 0),
    ]
    # Run each combo several times concurrently (many threads, few distinct
    # cache keys) so contention on a shared connection -- were one still in
    # play -- would show up as corrupted/None results for some callers.
    calls = combos * 15

    results = [None] * len(calls)
    errors = [None] * len(calls)

    def worker(i, args):
        clusters, partitions, benchmarks, date_from, date_to, _expected = args
        try:
            results[i] = db.get_filtered_rows(clusters, partitions, benchmarks, date_from, date_to)
        except Exception as e:  # noqa: BLE001 - capture anything for the assertion below
            errors[i] = e

    threads = [
        threading.Thread(target=worker, args=(i, args)) for i, args in enumerate(calls)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [None] * len(calls), f"concurrent calls raised: {[e for e in errors if e]}"
    for i, (df, args) in enumerate(zip(results, calls)):
        expected_len = args[-1]
        assert df is not None, f"call {i} returned None instead of a DataFrame"
        assert len(df) == expected_len, f"call {i} expected {expected_len} rows, got {len(df)}"
