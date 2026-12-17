#!/usr/bin/env bash
# Build a .sif from the Docker image and run it the way an HPC user would:
# bind mounts, --env, a non-default port, loopback only.
# Usage: scripts/ci/apptainer.sh IMAGE   (needs apptainer and docker)
set -euo pipefail
IMAGE=${1:?usage: apptainer.sh IMAGE}
WORK=$(mktemp -d "${RUNNER_TEMP:-/tmp}/cbdash-apptainer.XXXXXX")
mkdir -p "$WORK/data" "$WORK/state"
python scripts/make_fixture_db.py "$WORK/data/results.db"

apptainer build "$WORK/cbdash.sif" "docker-daemon://$IMAGE"
apptainer run --bind "$WORK/data:/data:ro" --bind "$WORK/state:/state" \
    --env STREAMLIT_SERVER_PORT=8601 --env STREAMLIT_SERVER_ADDRESS=127.0.0.1 \
    "$WORK/cbdash.sif" >"$WORK/apptainer.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT

if ! STREAMLIT_SERVER_PORT=8601 python docker/healthcheck.py --wait 120; then
    cat "$WORK/apptainer.log"
    exit 1
fi
test -f "$WORK/state/users.db"
echo "apptainer OK"
