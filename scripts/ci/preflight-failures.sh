#!/usr/bin/env bash
# A container that cannot work must refuse to start, naming why.
# Usage: scripts/ci/preflight-failures.sh IMAGE
set -euo pipefail
IMAGE=${1:?usage: preflight-failures.sh IMAGE}
WORK=$(mktemp -d "${RUNNER_TEMP:-/tmp}/cbdash-preflight.XXXXXX")
mkdir -p "$WORK/data" "$WORK/state"
chmod 0777 "$WORK/state"
python scripts/make_fixture_db.py "$WORK/data/results.db"

expect_refusal() {  # expect_refusal NAME TEXT [docker run args...]
    local name=$1 text=$2
    shift 2
    local out code=0
    out=$(timeout 60 docker run --name "$name" --read-only --tmpfs /tmp "$@" "$IMAGE" 2>&1) || code=$?
    docker rm -f "$name" >/dev/null 2>&1 || true
    if [ "$code" -ne 1 ]; then
        echo "$name: expected exit 1, got $code"; echo "$out"; exit 1
    fi
    if ! grep -qF "$text" <<<"$out"; then
        echo "$name: expected '$text' in the output"; echo "$out"; exit 1
    fi
    echo "$name OK"
}

expect_refusal cbdash-no-data "results database not found" -v "$WORK/state:/state"
expect_refusal cbdash-no-state "account store" -v "$WORK/data:/data:ro"
