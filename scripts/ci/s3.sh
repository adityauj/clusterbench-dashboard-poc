#!/usr/bin/env bash
# Serve from an S3 object: a moto server stands in for the store, the fixture
# database is uploaded to it, and the container reads it via AWS_ENDPOINT_URL.
# Then a missing key must refuse to start, naming the object.
# Usage: scripts/ci/s3.sh IMAGE      (needs docker; python with boto3, duckdb)
set -euo pipefail
IMAGE=${1:?usage: s3.sh IMAGE}
WORK=$(mktemp -d "${RUNNER_TEMP:-/tmp}/cbdash-s3.XXXXXX")
mkdir -p "$WORK/state"
chmod 0777 "$WORK/state"
python scripts/make_fixture_db.py "$WORK/results.db"

cleanup() {
    docker rm -f cbdash-moto cbdash-s3-app >/dev/null 2>&1 || true
    docker network rm cbdash-s3 >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker network create cbdash-s3 >/dev/null
docker run -d --name cbdash-moto --network cbdash-s3 -p 5000:5000 motoserver/moto:5.2.7
for _ in $(seq 1 30); do
    curl -sf http://127.0.0.1:5000/moto-api/ >/dev/null && break
    sleep 1
done

export AWS_ACCESS_KEY_ID=ci AWS_SECRET_ACCESS_KEY=ci AWS_DEFAULT_REGION=us-east-1
AWS_ENDPOINT_URL=http://127.0.0.1:5000 python - "$WORK/results.db" <<'PY'
import sys

import boto3

s3 = boto3.client("s3")
s3.create_bucket(Bucket="bench")
s3.upload_file(sys.argv[1], "bench", "exports/results.db")
PY

S3_ENV=(-e AWS_ACCESS_KEY_ID=ci -e AWS_SECRET_ACCESS_KEY=ci
        -e AWS_DEFAULT_REGION=us-east-1 -e AWS_ENDPOINT_URL=http://cbdash-moto:5000)

docker run -d --name cbdash-s3-app --network cbdash-s3 --read-only --tmpfs /tmp \
    -p 8502:8501 -v "$WORK/state:/state" \
    -e RESULTS_DB_PATH=s3://bench/exports/results.db "${S3_ENV[@]}" "$IMAGE"
if ! STREAMLIT_SERVER_PORT=8502 python docker/healthcheck.py --wait 90; then
    docker logs cbdash-s3-app
    exit 1
fi
echo "s3 OK: served from s3://bench/exports/results.db"

code=0
out=$(timeout 60 docker run --rm --network cbdash-s3 --read-only --tmpfs /tmp \
    -v "$WORK/state:/state" -e RESULTS_DB_PATH=s3://bench/missing.db \
    "${S3_ENV[@]}" "$IMAGE" 2>&1) || code=$?
if [ "$code" -ne 1 ] || ! grep -qF "s3://bench/missing.db" <<<"$out"; then
    echo "missing key: expected exit 1 naming the object, got $code"; echo "$out"; exit 1
fi
echo "s3 missing-key OK"
