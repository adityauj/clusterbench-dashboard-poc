#!/usr/bin/env bash
# Boot IMAGE the way Apptainer runs it -- read-only root filesystem, an
# arbitrary uid, data mounted read-only -- and check that it serves a
# browser-style request and seeded the account store.
# Usage: scripts/ci/smoke.sh IMAGE      (needs docker; python with duckdb)
set -euo pipefail
IMAGE=${1:?usage: smoke.sh IMAGE}
WORK=$(mktemp -d "${RUNNER_TEMP:-/tmp}/cbdash-smoke.XXXXXX")
mkdir -p "$WORK/data" "$WORK/state"
chmod 0777 "$WORK/state"
python scripts/make_fixture_db.py "$WORK/data/results.db"

trap 'docker rm -f cbdash-smoke >/dev/null 2>&1 || true' EXIT
docker run -d --name cbdash-smoke --read-only --tmpfs /tmp --user 12345 \
    -p 8501:8501 -v "$WORK/data:/data:ro" -v "$WORK/state:/state" "$IMAGE"

if ! STREAMLIT_SERVER_PORT=8501 python docker/healthcheck.py --wait 90; then
    docker logs cbdash-smoke
    exit 1
fi

python - "$WORK/state/users.db" <<'PY'
import sqlite3
import sys

rows = sqlite3.connect(sys.argv[1]).execute(
    "SELECT username, role, must_change FROM users"
).fetchall()
assert rows == [("admin", "admin", 1)], rows
print("smoke OK: healthy over gzip, account store seeded")
PY
