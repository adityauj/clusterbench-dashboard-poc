"""Write a small results.db for CI and for tests that must not read the real one.

The real results.db is FAU benchmark data and is never committed, so anything
that runs without it -- GitHub CI, the login and Users page tests -- gets this
instead. The file is generated at run time into a temp directory and is never
committed either; only this script is.

The schema matches the columns db.py reads (db.ROW_COLUMNS), so every page
boots against it. The values are invented.

Usage: python scripts/make_fixture_db.py OUTPUT_PATH
"""
import sys
from pathlib import Path

import duckdb

SCHEMA = """
CREATE TABLE results (
    partition VARCHAR, node_name VARCHAR, benchmark_name VARCHAR,
    job_id BIGINT,
    gpu_id VARCHAR, epoch_timestamp BIGINT, uptime_seconds DOUBLE,
    benchmark_score DOUBLE, avg_freq_mhz DOUBLE,
    total_power_w DOUBLE, total_power_mem_w DOUBLE,
    temperature_c DOUBLE,
    cpu_power_cap INTEGER, gpu_power_cap INTEGER
)
"""

ROWS = [
    ("a100", "a0101", "HPL", 1001, "0", 1767261600, 3600.0, 3811.0, 1410.0, 400.0, 0.0, 61.0, 0, 0),
    ("a100", "a0102", "HPL", 1002, "0", 1767265200, 7200.0, 3790.0, 1405.0, 398.0, 0.0, 60.0, 0, 0),
    ("cpu", "c0001", "STREAM", 2001, None, 1767268800, 900.0, 305.0, 2400.0, 250.0, 40.0, 55.0, None, None),
    ("cpu", "c0002", "STREAM", 2002, None, 1767272400, 950.0, 301.0, 2395.0, 251.0, 41.0, 56.0, None, None),
]


def write_fixture(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    try:
        con.execute(SCHEMA)
        con.executemany(
            "INSERT INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", ROWS
        )
    finally:
        con.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: make_fixture_db.py OUTPUT_PATH")
    write_fixture(sys.argv[1])
