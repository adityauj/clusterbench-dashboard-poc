import threading
from datetime import date, datetime, time, timedelta, timezone

import duckdb
import pytest
import streamlit as st

import db

# Column order matches the CREATE TABLE below, which in turn follows the real
# results.db ordering for the columns the dashboard reads.
FIXTURE_ROWS_SQL = """
    INSERT INTO results VALUES
    -- NULL era: the collector left both cap columns NULL. Uncapped.
    ('a100', 'a0121', 'HPL', 1001, '', 1735689600, 1000.0, 100.0, 2000.0, 300.0, 50.0, 60.0, NULL, NULL),
    ('a40', 'a0221', 'HPL', 1002, '', 1735689600, 1000.0, 110.0, 2100.0, 310.0, 55.0, 61.0, NULL, NULL),
    -- Uncapped and epoch_timestamp = 0: included only when no date bound is set.
    ('h100', 'h22-04', 'GPU_STREAM', 1003, 'GPU0', 0, 0.0, 200.0, 1500.0, 400.0, 80.0, 70.0, NULL, NULL),
    -- Zero-cap era: the collector writes 0 into both columns. Also uncapped.
    ('cpu', 'h9999', 'STREAM', 1004, '', 1735689600, 2000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0),
    ('multinode', 'f0122,f0123', 'OSU', 1005, '', 1735689600, 3000.0, 50.0, 1200.0, 250.0, 40.0, 55.0, 0, 0),
    -- Genuinely capped. Two GPUs reporting at one timestamp on h22-05.
    ('h100', 'h22-05', 'GPU_STREAM', 1006, 'GPU0', 1735689600, 4000.0, 999.0, 1500.0, 999.0, 999.0, 999.0, 0, 600),
    ('h100', 'h22-05', 'GPU_STREAM', 1006, 'GPU1', 1735689600, 4000.0, 998.0, 1500.0, 998.0, 998.0, 998.0, 0, 600),
    ('h100', 'h22-06', 'GPU_DGEMM', 1007, 'GPU0', 1735689600, 4000.0, 500.0, 1400.0, 450.0, 0.0, 65.0, 0, 300),
    -- A partition that only ever appears capped: it must never reach a
    -- no_cap option list.
    ('preempt', 'p001', 'GPU_DGEMM', 1008, 'GPU0', 1735689600, 4000.0, 300.0, 1300.0, 400.0, 0.0, 64.0, 0, 700),
    -- Capped on the CPU but not the GPU. The only row where the two cap
    -- columns disagree, so it is what pins the cpu_power_cap half of NO_CAP.
    ('spr1tb', 's001', 'STREAM', 1009, '', 1735689600, 4000.0, 700.0, 2200.0, 320.0, 60.0, 62.0, 200, 0)
"""


def _write_fixture_db(path):
    """Creates a fixture DuckDB *file* (not :memory:) with the standard rows.

    A file is required (not an in-memory connection passed by argument)
    because the query functions no longer take a connection parameter -- each
    opens its own short-lived connection from db.RESULTS_DB_PATH. Tests point
    that path at this file instead.

    The schema carries gpu_id, uptime_seconds and job_id, which the real table
    has and the pages read -- job_id because the Powercap page groups by it to
    detect a cap label that means nothing (see stats.unfanned). Still a subset
    of the real table: sub_job_id and the two energy columns are read by no
    page.
    """
    setup_con = duckdb.connect(str(path))
    try:
        setup_con.execute("""
            CREATE TABLE results (
                partition VARCHAR, node_name VARCHAR, benchmark_name VARCHAR,
                job_id BIGINT,
                gpu_id VARCHAR, epoch_timestamp BIGINT, uptime_seconds DOUBLE,
                benchmark_score DOUBLE, avg_freq_mhz DOUBLE,
                total_power_w DOUBLE, total_power_mem_w DOUBLE,
                temperature_c DOUBLE,
                cpu_power_cap INTEGER, gpu_power_cap INTEGER
            )
        """)
        setup_con.execute(FIXTURE_ROWS_SQL)
    finally:
        setup_con.close()


@pytest.fixture(autouse=True)
def _clear_caches():
    # Every query function is cached by st.cache_data, keyed only on its
    # arguments. Without clearing between tests, two tests calling the same
    # function with the same arguments would silently share a cache entry even
    # though each points db.RESULTS_DB_PATH at a different fixture database.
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
    """
    path = tmp_path / "fixture.duckdb"
    _write_fixture_db(path)
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(path))
    return path


# --- the cap predicate ---


def test_no_cap_includes_the_null_era(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",))
    assert len(df) == 1
    assert df.iloc[0]["node_name"] == "a0121"


def test_no_cap_includes_the_zero_cap_era(con):
    """The collector switched from leaving the cap columns NULL to writing 0.
    A run at (0, 0) draws full power and scores like an uncapped run, so it is
    uncapped data; filtering on `cpu_power_cap IS NULL` alone hid it."""
    df = db.get_rows("no_cap", ("cpu",), ("STREAM",))
    assert len(df) == 1
    assert df.iloc[0]["cpu_power_cap"] == 0
    assert df.iloc[0]["gpu_power_cap"] == 0


def test_no_cap_excludes_a_real_power_cap(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",))
    # h22-05's two capped rows are out; only the uncapped h22-04 row is left.
    assert list(df["node_name"]) == ["h22-04"]


def test_capped_selects_only_rows_with_a_positive_gpu_cap(con):
    df = db.get_rows("capped", ("h100",), ("GPU_STREAM",))
    assert len(df) == 2
    assert set(df["gpu_power_cap"]) == {600}


def test_a_cpu_only_cap_lands_in_the_capped_slice_and_not_the_uncapped_one(con):
    """The two modes must partition the table: every row belongs to exactly one.

    This is also the only fixture row where the cap columns disagree, so it is
    what pins the cpu_power_cap half of NO_CAP -- without it, NO_CAP could be
    rewritten to read gpu_power_cap alone and every other test would still pass.
    """
    assert "spr1tb" not in db.get_partitions("no_cap")
    assert "spr1tb" in db.get_partitions("capped")

    assert len(db.get_rows("no_cap", ("spr1tb",), ("STREAM",))) == 0

    capped = db.get_rows("capped", ("spr1tb",), ("STREAM",))
    assert len(capped) == 1
    assert capped.iloc[0]["cpu_power_cap"] == 200
    assert capped.iloc[0]["gpu_power_cap"] == 0


def test_unknown_cap_mode_is_rejected(con):
    with pytest.raises(ValueError):
        db.get_rows("baseline", ("a100",), ("HPL",))


# --- get_rows ---


def test_get_rows_requires_non_empty_selection(con):
    with pytest.raises(ValueError):
        db.get_rows("no_cap", (), ("HPL",))
    with pytest.raises(ValueError):
        db.get_rows("no_cap", ("a100",), ())


def test_get_rows_returns_every_column_the_pages_read(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",))
    assert list(df.columns) == [
        "partition", "node_name", "benchmark_name", "job_id", "gpu_id",
        "epoch_timestamp", "uptime_seconds",
        "benchmark_score", "avg_freq_mhz", "total_power_w",
        "total_power_mem_w", "temperature_c",
        "cpu_power_cap", "gpu_power_cap",
    ]


def test_get_rows_filters_by_node(con):
    df = db.get_rows("no_cap", ("a100", "a40"), ("HPL",), nodes=("a0121",))
    assert list(df["node_name"]) == ["a0121"]


def test_get_rows_filters_by_power_cap(con):
    df = db.get_rows("capped", ("h100",), ("GPU_DGEMM", "GPU_STREAM"),
                     power_caps=(300,))
    assert list(df["node_name"]) == ["h22-06"]


def test_get_rows_handles_multiple_partitions(con):
    df = db.get_rows("no_cap", ("a100", "a40"), ("HPL",))
    assert sorted(df["partition"]) == ["a100", "a40"]


def test_get_rows_returns_no_cluster_column(con):
    # The derived cluster column is gone: partition alone identifies the
    # machine group now, and the single-letter cluster was the confusing part.
    df = db.get_rows("no_cap", ("multinode",), ("OSU",))
    assert len(df) == 1
    assert "cluster" not in df.columns


# --- epoch_timestamp = 0 ---


def test_epoch_zero_included_when_no_date_filter(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",))
    assert list(df["epoch_timestamp"]) == [0]


def test_epoch_zero_excluded_when_both_bounds_set(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_from=date(2025, 1, 1), date_to=date(2025, 12, 31))
    assert len(df) == 0


def test_epoch_zero_excluded_when_only_date_to_set(con):
    # Regression test: with no lower bound, epoch_timestamp=0 trivially
    # satisfies `epoch_timestamp <= date_to`, so it must be excluded explicitly.
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_to=date(2025, 12, 31))
    assert len(df) == 0


def test_epoch_zero_excluded_when_only_date_from_set(con):
    df = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                     date_from=date(2025, 1, 1))
    assert len(df) == 0


def test_epoch_zero_rule_applies_in_capped_mode_too(con):
    """The Powercap page is the only page that will ever see epoch-zero rows,
    so the rule cannot live only on the no_cap path."""
    con2 = duckdb.connect(str(con))
    try:
        con2.execute("""
            INSERT INTO results VALUES
            ('h100', 'h22-07', 'GPU_STREAM', 1010, 'GPU0', 0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 600)
        """)
    finally:
        con2.close()
    st.cache_data.clear()

    unbounded = db.get_rows("capped", ("h100",), ("GPU_STREAM",))
    assert 0 in list(unbounded["epoch_timestamp"])

    bounded = db.get_rows("capped", ("h100",), ("GPU_STREAM",),
                          date_from=date(2025, 1, 1))
    assert 0 not in list(bounded["epoch_timestamp"])


def test_real_row_survives_a_date_to_only_filter(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",), date_to=date(2025, 1, 2))
    assert list(df["epoch_timestamp"]) == [1735689600]


def test_real_row_survives_a_date_from_only_filter(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",), date_from=date(2025, 1, 1))
    assert list(df["epoch_timestamp"]) == [1735689600]


def test_real_row_survives_both_bounds(con):
    df = db.get_rows("no_cap", ("a100",), ("HPL",),
                     date_from=date(2025, 1, 1), date_to=date(2025, 1, 2))
    assert list(df["epoch_timestamp"]) == [1735689600]


# --- date range validation ---


def test_is_valid_date_range_accepts_open_ended():
    assert db.is_valid_date_range(None, None) is True
    assert db.is_valid_date_range(date(2026, 1, 1), None) is True
    assert db.is_valid_date_range(None, date(2026, 1, 1)) is True


def test_is_valid_date_range_rejects_from_after_to():
    assert db.is_valid_date_range(date(2026, 6, 1), date(2026, 1, 1)) is False


def test_is_valid_date_range_accepts_equal_bounds():
    assert db.is_valid_date_range(date(2026, 1, 1), date(2026, 1, 1)) is True


# --- date bounds are UTC, independent of host timezone ---


def test_date_bounds_are_exact_utc_epoch_seconds(con):
    """Pins the exact epoch bounds built for a known date, so this can't
    silently drift if someone reintroduces a naive (host-local) conversion.

    2026-01-01 00:00:00 UTC == 1767225600; 2026-01-01 23:59:59.999999 UTC
    truncates (via int()) to 1767311999. These are hardcoded independently of
    datetime.combine precisely so a bug in the production conversion can't
    cancel out against an identical bug in the test's own computation.
    """
    expected_from = 1767225600
    expected_to = 1767311999

    con2 = duckdb.connect(str(con))
    try:
        con2.execute("""
            INSERT INTO results VALUES
            ('a100', 'a0999', 'HPL', 1011, '', ?, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', 1012, '', ?, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', 1013, '', ?, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL),
            ('a100', 'a0999', 'HPL', 1014, '', ?, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, NULL, NULL)
        """, [expected_from - 1, expected_from, expected_to, expected_to + 1])
    finally:
        con2.close()
    st.cache_data.clear()

    df = db.get_rows("no_cap", ("a100",), ("HPL",),
                     date_from=date(2026, 1, 1), date_to=date(2026, 1, 1))
    assert sorted(df["benchmark_score"]) == [2.0, 3.0]


@pytest.mark.parametrize("tz_name", ["UTC", "Europe/Berlin", "America/New_York"])
def test_date_bounds_stable_across_host_timezones(con, monkeypatch, tz_name):
    """Same query, same fixture, different TZ env vars -- must return the same
    rows every time. This proves the result doesn't depend on the host's local
    timezone at all, rather than just checking behaviour under whatever TZ this
    test happens to run in.
    """
    import time as time_module

    monkeypatch.setenv("TZ", tz_name)
    time_module.tzset()
    try:
        st.cache_data.clear()
        df = db.get_rows("no_cap", ("a100",), ("HPL",),
                         date_from=date(2025, 1, 1), date_to=date(2025, 1, 2))
        assert list(df["epoch_timestamp"]) == [1735689600]

        st.cache_data.clear()
        df2 = db.get_rows("no_cap", ("h100",), ("GPU_STREAM",),
                          date_from=date(2025, 1, 1))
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


def test_a_date_bound_still_spans_the_whole_utc_day():
    """The date-only path is unchanged by the time boxes: a bare date must
    still reach the query as the first and last second of its UTC day."""
    assert db._bound_epoch(date(2025, 9, 26), time.min) == 1758844800
    assert db._bound_epoch(date(2025, 9, 26), time.max) == 1758931199


def test_a_datetime_bound_is_read_as_a_utc_instant():
    """`edge` is ignored once the reader has named a time of day."""
    assert db._bound_epoch(datetime(2025, 1, 1, 0, 0, 1), time.min) == 1735689601
    assert db._bound_epoch(datetime(2025, 1, 1, 0, 0, 1), time.max) == 1735689601


def test_an_aware_bound_keeps_its_own_zone():
    """Pinning UTC onto a datetime that already carries an offset would shift
    the instant the caller asked for. Only naive values are pinned."""
    berlin = timezone(timedelta(hours=1))
    assert db._bound_epoch(
        datetime(2025, 1, 1, 1, 0, 0, tzinfo=berlin), time.min
    ) == 1735689600


def test_a_time_of_day_lower_bound_excludes_earlier_rows_the_same_day(con):
    """The fixture's timestamped rows all sit at 2025-01-01 00:00:00 UTC, so a
    bound one second later must empty the result while the bound at the
    instant itself keeps it."""
    at_the_instant = db.get_rows(
        "no_cap", ("a100",), ("HPL",),
        date_from=datetime(2025, 1, 1, 0, 0, 0),
    )
    assert len(at_the_instant) == 1

    one_second_later = db.get_rows(
        "no_cap", ("a100",), ("HPL",),
        date_from=datetime(2025, 1, 1, 0, 0, 1),
    )
    assert one_second_later.empty


def test_a_time_of_day_upper_bound_excludes_later_rows_the_same_day(con):
    before_the_instant = db.get_rows(
        "no_cap", ("a100",), ("HPL",),
        date_to=datetime(2024, 12, 31, 23, 59, 59),
    )
    assert before_the_instant.empty


def test_is_valid_date_range_compares_a_date_against_a_datetime():
    """Python refuses to order a date against a datetime. With time boxes in
    the bar one side can be either, so this must not raise."""
    assert db.is_valid_date_range(
        date(2026, 1, 1), datetime(2026, 1, 1, 9, 0)
    ) is True
    assert db.is_valid_date_range(
        datetime(2026, 1, 1, 18, 0), date(2026, 1, 1)
    ) is True


def test_is_valid_date_range_rejects_a_reversed_same_day_window():
    """The dates are equal and only the times run backwards -- the case the
    old date-only check could not see."""
    assert db.is_valid_date_range(
        datetime(2026, 1, 1, 18, 0), datetime(2026, 1, 1, 9, 0)
    ) is False


# --- cascading option lookups ---


def test_get_partitions_lists_only_uncapped_partitions(con):
    assert db.get_partitions("no_cap") == [
        "a100", "a40", "cpu", "h100", "multinode"
    ]


def test_get_partitions_excludes_an_entirely_capped_partition(con):
    """'preempt' has only capped rows in the fixture, so it must not appear as
    an option on any page that reads the uncapped slice."""
    assert "preempt" not in db.get_partitions("no_cap")
    assert "preempt" in db.get_partitions("capped")


def test_get_benchmarks_lists_only_uncapped_benchmarks(con):
    assert db.get_benchmarks("no_cap") == [
        "GPU_STREAM", "HPL", "OSU", "STREAM"
    ]


def test_get_benchmarks_excludes_an_entirely_capped_benchmark(con):
    assert "GPU_DGEMM" not in db.get_benchmarks("no_cap")


def test_get_benchmarks_cascades_from_the_partitions(con):
    # 'cpu' only ran STREAM, so offering it anything else would produce a
    # "No data for this selection." dead end.
    assert db.get_benchmarks("no_cap", ("cpu",)) == ["STREAM"]


def test_get_nodes_cascades_from_partitions_and_benchmarks(con):
    assert db.get_nodes("no_cap", ("h100",), ("GPU_STREAM",)) == ["h22-04"]
    assert db.get_nodes("capped", ("h100",), ("GPU_STREAM",)) == ["h22-05"]


def test_get_nodes_returns_osu_pairs_verbatim(con):
    # An OSU run is between two nodes and node_name holds both, comma
    # separated. The pair is the unit of selection; it is not split here.
    assert db.get_nodes("no_cap", ("multinode",), ("OSU",)) == ["f0122,f0123"]


def test_get_power_caps_lists_the_caps_actually_present(con):
    assert db.get_power_caps("capped", ("h100",)) == [300, 600]
    assert db.get_power_caps("capped", ("h100",), ("GPU_STREAM",)) == [600]


def test_get_power_caps_skips_nulls(con):
    # In no_cap mode the column is NULL or 0; a None in an option list would
    # render as an empty choice.
    assert None not in db.get_power_caps("no_cap")


def test_get_gpu_ids_lists_the_gpus_that_reported(con):
    assert db.get_gpu_ids("capped", ("h100",), ("GPU_STREAM",)) == [
        "GPU0", "GPU1"
    ]


def test_get_gpu_ids_is_empty_for_a_cpu_benchmark(con):
    # CPU benchmarks store an empty string, not NULL. An empty result is what
    # tells the Node page there is nothing to collapse a median across.
    assert db.get_gpu_ids("no_cap", ("cpu",), ("STREAM",)) == []


# --- concurrency ---


def test_concurrent_calls_all_return_correct_data(con):
    """Regression test for the shared-singleton-connection bug.

    db.py once cached a single duckdb.DuckDBPyConnection via st.cache_resource
    and every query ran against that one shared object from whatever thread
    happened to be running. DuckDBPyConnection.execute()/fetchdf() is not safe
    for concurrent use from multiple threads against one connection:
    interleaved calls corrupt each other's in-flight result, and fetchdf() can
    return None instead of a DataFrame for the "loser" thread of a race --
    which st.cache_data then caches under that thread's own (otherwise
    correct) argument tuple for the full TTL.

    Each call now opens and closes its own connection, so there is no shared
    connection object for concurrent threads to race on.
    """
    # Distinct combinations so st.cache_data can't serve one shared cache hit
    # for every thread -- the query body actually has to run concurrently.
    combos = [
        ("no_cap", ("a100",), ("HPL",), None, 1),
        ("no_cap", ("a40",), ("HPL",), None, 1),
        ("no_cap", ("h100",), ("GPU_STREAM",), None, 1),
        ("no_cap", ("multinode",), ("OSU",), None, 1),
        ("no_cap", ("a100", "a40"), ("HPL",), None, 2),
        ("capped", ("h100",), ("GPU_STREAM",), None, 2),
        ("no_cap", ("h100",), ("GPU_STREAM",), date(2025, 1, 1), 0),
    ]
    calls = combos * 15

    results = [None] * len(calls)
    errors = [None] * len(calls)

    def worker(i, args):
        cap_mode, partitions, benchmarks, date_from, _expected = args
        try:
            results[i] = db.get_rows(
                cap_mode, partitions, benchmarks, date_from=date_from
            )
        except Exception as e:  # noqa: BLE001 - capture anything for the assertion
            errors[i] = e

    threads = [
        threading.Thread(target=worker, args=(i, args))
        for i, args in enumerate(calls)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [None] * len(calls), \
        f"concurrent calls raised: {[e for e in errors if e]}"
    for i, (df, args) in enumerate(zip(results, calls)):
        expected_len = args[-1]
        assert df is not None, f"call {i} returned None instead of a DataFrame"
        assert len(df) == expected_len, \
            f"call {i} expected {expected_len} rows, got {len(df)}"


# --- pair rows (the Interconnect page's subject matter) ---


def test_pairs_only_offers_just_the_partitions_that_measured_a_link(con):
    """How the Interconnect page finds its subject matter without naming a
    benchmark. Only the OSU fixture row joins two nodes with a comma."""
    assert db.get_partitions("no_cap", pairs_only=True) == ["multinode"]


def test_pairs_only_offers_just_the_benchmarks_that_measured_a_link(con):
    assert db.get_benchmarks(
        "no_cap", ("multinode",), pairs_only=True
    ) == ["OSU"]


def test_pairs_only_narrows_the_unrestricted_lists(con):
    """Asserted as a strict subset rather than against a literal list: what
    else the fixture holds is not this test's subject, and the point is that
    the flag removes something."""
    every = db.get_partitions("no_cap")
    linked = db.get_partitions("no_cap", pairs_only=True)
    assert set(linked) < set(every)


def test_pairs_only_defaults_to_off(con):
    """Every other page calls these lookups without the flag and must keep
    seeing single-node rows."""
    assert db.get_partitions("no_cap") == db.get_partitions("no_cap", False)
    assert "multinode" in db.get_partitions("no_cap")
    assert "cpu" in db.get_partitions("no_cap")


def test_pairs_only_still_honours_the_cap_mode(con):
    """The two filters compose. No capped fixture row measures a link, so the
    capped slice offers no pair partitions at all."""
    assert db.get_partitions("capped", pairs_only=True) == []


def test_pairs_only_cascades_from_the_chosen_partition(con):
    assert db.get_benchmarks("no_cap", ("cpu",), pairs_only=True) == []


def test_singles_only_drops_the_comma_joined_node_names(con):
    """The Node picker names a machine; a comma-joined name is a link."""
    every = db.get_nodes("no_cap", ("multinode",))
    singles = db.get_nodes("no_cap", ("multinode",), singles_only=True)
    assert every == ["f0122,f0123"]
    assert singles == []


def test_singles_only_keeps_ordinary_node_names(con):
    assert db.get_nodes("no_cap", ("a100",), singles_only=True) == ["a0121"]


def test_singles_only_defaults_to_off(con):
    """get_nodes stays a plain lookup over the column; the filter bar is what
    opts in."""
    assert db.get_nodes("no_cap", ("multinode",)) == db.get_nodes(
        "no_cap", ("multinode",), singles_only=False
    )


def test_the_two_node_predicates_partition_the_rows(con):
    """SINGLE_NODE_ROWS is the complement of PAIR_ROWS, so no node name falls
    outside both or inside both -- the same discipline the cap predicates
    follow."""
    for partition in db.get_partitions("no_cap"):
        every = set(db.get_nodes("no_cap", (partition,)))
        singles = set(db.get_nodes("no_cap", (partition,), singles_only=True))
        pairs = {name for name in every if "," in name}
        assert singles | pairs == every
        assert singles & pairs == set()


def test_gpu_rows_predicate_matches_get_gpu_ids_extra():
    """The constant and the query that used to inline it stay in step.

    get_gpu_ids built its own copy of this string. Two copies is two places
    for "an empty gpu_id is a CPU row" to drift, and the drift would be
    silent: the page would simply offer a CPU benchmark it cannot draw.
    """
    assert db.GPU_ROWS == "gpu_id IS NOT NULL AND gpu_id <> ''"


def test_gpu_only_partitions_are_a_subset_of_all_partitions():
    every = db.get_partitions("no_cap")
    gpu = db.get_partitions("no_cap", gpu_only=True)
    assert gpu, (
        "no partition reports per-GPU rows -- this points at GPU_ROWS or at "
        "the cap predicate, not at a genuine gap in the dataset"
    )
    assert set(gpu) <= set(every)


def test_every_gpu_only_partition_actually_has_gpu_ids():
    """The filter's promise, checked against the data rather than restated.

    A partition offered here whose benchmarks report no GPU ids would give
    the page a selection it can only render as empty.
    """
    for partition in db.get_partitions("no_cap", gpu_only=True):
        benchmarks = db.get_benchmarks(
            "no_cap", (partition,), gpu_only=True
        )
        assert benchmarks, f"{partition} offered with no GPU benchmark"
        for benchmark in benchmarks:
            assert db.get_gpu_ids("no_cap", (partition,), (benchmark,)), (
                f"{partition}/{benchmark} offered with no GPU ids"
            )


def test_gpu_only_and_pairs_only_are_independent_flags():
    """Both narrow, neither is the other.

    A link measurement and a per-GPU measurement are different subjects, and
    a page asking for one must not receive the other's option list.
    """
    gpu = set(db.get_partitions("no_cap", gpu_only=True))
    pairs = set(db.get_partitions("no_cap", pairs_only=True))
    assert gpu != pairs


def test_queries_open_the_file_the_source_resolves(con, monkeypatch):
    import source

    monkeypatch.setattr(db, "RESULTS_DB_PATH", "s3://bench/results.db")
    monkeypatch.setattr(
        source, "local_path",
        lambda location: str(con) if location == "s3://bench/results.db" else location,
    )
    assert "a100" in db.get_partitions("no_cap")
