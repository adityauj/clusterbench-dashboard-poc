"""Where results.db comes from: a local path, or an S3 object cached locally.

DuckDB always opens a local file. A local RESULTS_DB_PATH passes through
unchanged -- st.cache_data's TTL then picks up a rewritten file exactly as
before. An s3://bucket/key location is downloaded into RESULTS_CACHE_DIR the
first time this process needs it, and checked again only when refresh() is
called (the Refresh button): there is no polling.

A check is a HEAD request. When its ETag matches the one stored beside the
cached copy, nothing is downloaded. Otherwise the object is streamed to a temp
file in the cache dir and os.replace()d over the copy -- atomic, so DuckDB
never opens half a file, and a connection already open keeps its old inode.
The ETag sidecar is what lets the Streamlit process reuse the copy the
container's preflight already fetched.

boto3 reads credentials from its standard chain (AWS_* variables, ~/.aws,
an instance role) and AWS_ENDPOINT_URL selects MinIO, Ceph RGW or any other
S3-compatible store. With no credentials at all, requests go unsigned, which
is what a public bucket needs.
"""
import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

import config

S3_PREFIX = "s3://"


class SourceError(Exception):
    """The location cannot produce a local database file. The message is the
    reason alone; callers prefix the location."""


@dataclass(frozen=True)
class RefreshResult:
    outcome: str  # "unchanged" | "updated" | "failed"
    message: str = ""


@dataclass(frozen=True)
class SourceStatus:
    fetched_at: str | None  # when the cached copy was downloaded, UTC
    last_error: str | None  # the last failed check, cleared by a success


# Per-process state. Streamlit sessions are threads of one process, so a lock
# per location stops two Refresh clicks from downloading twice.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_checked: set[str] = set()
_last_error: dict[str, str] = {}


def is_s3(location):
    return location.startswith(S3_PREFIX)


def parse_s3(location):
    bucket, _, key = location[len(S3_PREFIX):].partition("/")
    if not bucket or not key:
        raise SourceError(
            f"malformed location {location!r}, expected s3://<bucket>/<key>"
        )
    return bucket, key


def cache_paths(location):
    """The cached copy and its ETag sidecar, named from the location."""
    digest = hashlib.sha256(location.encode()).hexdigest()[:16]
    base = os.path.join(config.RESULTS_CACHE_DIR, f"results-{digest}")
    return base + ".db", base + ".json"


def _client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    session = boto3.session.Session()
    if session.get_credentials() is None:
        return session.client("s3", config=Config(signature_version=UNSIGNED))
    return session.client("s3")


def _read_meta(meta_path):
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_meta(meta_path, etag):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    part = meta_path + ".part"
    with open(part, "w") as f:
        json.dump({"etag": etag, "fetched_at": stamp}, f)
    os.replace(part, meta_path)


def _has_copy(location):
    db_path, meta_path = cache_paths(location)
    return os.path.exists(db_path) and _read_meta(meta_path) is not None


def _fetch(location):
    """Bring the cached copy up to date: "unchanged" or "updated".

    Raises SourceError on any failure, leaving the cached copy untouched.
    """
    bucket, key = parse_s3(location)
    db_path, meta_path = cache_paths(location)
    try:
        client = _client()
        head = client.head_object(Bucket=bucket, Key=key)
        meta = _read_meta(meta_path)
        if meta and os.path.exists(db_path) and meta.get("etag") == head["ETag"]:
            return "unchanged"
        os.makedirs(config.RESULTS_CACHE_DIR, exist_ok=True)
        response = client.get_object(Bucket=bucket, Key=key)
        fd, part = tempfile.mkstemp(
            dir=config.RESULTS_CACHE_DIR, prefix=".results-", suffix=".part"
        )
        try:
            with os.fdopen(fd, "wb") as out:
                for chunk in response["Body"].iter_chunks(1 << 20):
                    out.write(chunk)
            os.replace(part, db_path)
        except BaseException:
            if os.path.exists(part):
                os.unlink(part)
            raise
        _write_meta(meta_path, response["ETag"])
        return "updated"
    except SourceError:
        raise
    except Exception as exc:  # botocore's errors, and OSError from the cache dir
        raise SourceError(str(exc)) from exc


def _lock(location):
    with _locks_guard:
        return _locks.setdefault(location, threading.Lock())


def _refresh_locked(location):
    try:
        outcome = _fetch(location)
    except SourceError as exc:
        _last_error[location] = str(exc)
        return RefreshResult("failed", str(exc))
    _last_error.pop(location, None)
    _checked.add(location)
    return RefreshResult(outcome)


def local_path(location):
    """A local file DuckDB can open for this location.

    For S3, the first call in a process checks the object (and downloads it if
    it changed); later calls return the cached copy without a request.
    Raises SourceError only when there is no usable copy at all.
    """
    if not is_s3(location):
        return location
    db_path, _ = cache_paths(location)
    if location in _checked and os.path.exists(db_path):
        return db_path
    with _lock(location):
        if location not in _checked or not os.path.exists(db_path):
            result = _refresh_locked(location)
            if result.outcome == "failed":
                if not _has_copy(location):
                    raise SourceError(result.message)
                _checked.add(location)
    return db_path


def refresh(location):
    """Re-check an S3 object now. A local path reports "unchanged"."""
    if not is_s3(location):
        return RefreshResult("unchanged")
    with _lock(location):
        return _refresh_locked(location)


def status(location):
    if not is_s3(location):
        return SourceStatus(None, None)
    _, meta_path = cache_paths(location)
    meta = _read_meta(meta_path)
    return SourceStatus(
        fetched_at=meta["fetched_at"] if meta else None,
        last_error=_last_error.get(location),
    )
