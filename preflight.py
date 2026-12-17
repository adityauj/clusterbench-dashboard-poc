"""Container start-up check, run by docker/entrypoint.sh before Streamlit.

Fails the container at start with one line on stderr, instead of serving a
page that errors: the account store is writable and seeded, the results
database exists (or downloads from S3), and DuckDB can open it read-only and
find the `results` table. `make serve` does not run this; app.py's banners
cover local use.

Usage: python preflight.py   # exit 0 if ready, 1 otherwise
"""
import os
import sqlite3
import sys

import duckdb

import auth
import config
import source


def _fail(message):
    print(f"preflight: {message}", file=sys.stderr)
    return 1


def main():
    try:
        auth.ensure_admin()
    except (sqlite3.Error, OSError, auth.AuthError) as exc:
        return _fail(f"account store {config.USERS_DB_PATH} unusable: {exc}")

    location = config.RESULTS_DB_PATH
    try:
        path = source.local_path(location)
    except source.SourceError as exc:
        return _fail(f"results database {location}: {exc}")
    if not os.path.exists(path):
        return _fail(f"results database not found at {path}; mount its directory at /data")
    try:
        with duckdb.connect(path, read_only=True) as con:
            con.execute("SELECT 1 FROM results LIMIT 1").fetchall()
    except duckdb.Error as exc:
        return _fail(f"results database {path} unreadable: {exc}")

    print(f"preflight: ok ({location})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
