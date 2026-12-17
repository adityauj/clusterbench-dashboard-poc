# Container image, S3 data source and login — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the dashboard as one OCI image on `ghcr.io` that runs under Docker and Apptainer, reads `results.db` from a local path or an S3 object, and requires a login with admin and viewer roles.

**Architecture:** `source.py` turns `RESULTS_DB_PATH` (path or `s3://bucket/key`) into a local file, caching S3 objects by ETag. `auth.py` keeps accounts and sessions in SQLite with no Streamlit import; `gate.py` is the Streamlit side — login form, forced password change, session cookie, account menu, data-source banners — and `app.py` runs the gate before `st.navigation`. A Dockerfile plus `docker/entrypoint.sh` and `preflight.py` package it; two GitHub Actions workflows test the image (read-only rootfs, S3, Apptainer) and publish it on a `v*` tag.

**Tech Stack:** Python 3.12, Streamlit 1.61 (`st.components.v2`, `st.context.cookies`, `AppTest`), DuckDB, SQLite (`sqlite3`), `hashlib.scrypt`, boto3, moto, Docker/buildx, Apptainer, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-17-container-s3-login-design.md`

## Global Constraints

- Python is `~/.venv/bin/python` (the Makefile's `$(PY)`); never system python.
- **Never commit a database file** — not `results.db`, not `users.db`, not a fixture. Stage files by explicit path only: never `git add -A`, `git add .`, or `git add -f`. Fixtures are written into a temp directory at test or CI time.
- Never commit anything under `docs/superpowers/` (the spec and this plan stay untracked).
- Never `git push`. The user pushes.
- Every commit message ends with the trailer line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (pass it as a second `-m`).
- Nothing in code or tests may depend on a row count, node count or a set of observed values in the real `results.db` — it grows.
- Exact pins: `boto3==1.45.2` (runtime), `moto[s3]==5.2.7` (dev only). Existing pins in `requirements.txt` stay as they are, comments included.
- Environment variables and defaults (local / container): `RESULTS_DB_PATH` (`results.db` / `/data/results.db`), `RESULTS_CACHE_DIR` (system temp dir), `USERS_DB_PATH` (`users.db` / `/state/users.db`), `ADMIN_INITIAL_PASSWORD` (`Admin123`), `SESSION_TTL_HOURS` (`8`), plus boto3's `AWS_*` and Streamlit's `STREAMLIT_SERVER_*`. The container defaults are set by `docker/entrypoint.sh` only when unset — never as an image `ENV`.
- Seeded account: username `admin`, password `ADMIN_INITIAL_PASSWORD` (default `Admin123`), `must_change = 1`.
- Cookie name `cbdash_session`; `SameSite=Strict`; `Secure` only when the page is served over `https:`.
- Minimum password length 8. Lockout: 5 failures → 5 minutes.
- Running the full local suite: an editor may hold a lock on `results.db`, so run it against a snapshot:
  `SNAP=$(mktemp -d)/results.db && cp results.db "$SNAP" && RESULTS_DB_PATH="$SNAP" make test`
- A page test file cannot always run alone (README "Known gaps": `views/health.py` shadows `health.py`). When a single test file fails with `partially initialized module 'filters'`, run it together with `tests/test_app.py` first.

## Preconditions (before Task 1)

- [ ] **Check the working tree.** Run `git status --short`. If tracked files other than `docs/superpowers/**` show as modified (on 2026-12-17: `app.py`, `charts.py`, `metrics.py`, `pairs.py`, `stats.py`, several `tests/*.py`), **stop and ask the user to commit or stash their in-progress work.** Do not stage or commit it for them.
- [ ] **Branch.** `git switch main && git switch -c feat/container-s3-login`
- [ ] **Baseline.** Run the full suite against a snapshot (command in Global Constraints) and record the pass/fail counts, so later failures can be told apart from pre-existing ones.

## File map

| File | Status | Responsibility |
|---|---|---|
| `source.py` | create | Location → local file; S3 download, ETag cache, refresh, status |
| `auth.py` | create | Accounts, password hashing, lockout, sessions, admin guards. No Streamlit |
| `gate.py` | create | Streamlit gate: account store check, login, forced change, cookie, account menu, data-source banners, admin check |
| `views/users.py` | create | Admin-only Users page |
| `preflight.py` | create | Container start-up check: store, data source, DuckDB readability |
| `config.py` | modify | New env-var settings |
| `db.py` | modify | Open `source.local_path(RESULTS_DB_PATH)` |
| `filters.py` | modify | Refresh also calls `source.refresh` |
| `app.py` | modify | Gate before navigation; Users page for admins |
| `requirements.txt` / `requirements-dev.txt` | modify / create | Runtime vs development dependencies |
| `Makefile` | modify | `install` uses dev requirements; `SOURCES`; `test-nodb`; `image` |
| `scripts/make_fixture_db.py` | create | Writes a small `results.db` for tests and CI |
| `Dockerfile`, `.dockerignore`, `compose.yaml` | create | Image and an example deployment |
| `docker/entrypoint.sh`, `docker/healthcheck.py` | create | Start-up and health probe |
| `scripts/ci/smoke.sh`, `preflight-failures.sh`, `s3.sh`, `apptainer.sh` | create | Container checks shared by CI and release |
| `.github/workflows/ci.yml`, `release.yml` | create | CI and publishing |
| `tests/authfixture.py` | create | Test helper: temp account store, signed-in AppTest, fixture results DB |
| `tests/test_source.py`, `test_auth.py`, `test_login_app.py`, `test_datasource_app.py`, `test_users_app.py`, `test_preflight.py`, `test_healthcheck.py` | create | New suites, none needing the real `results.db` |
| `tests/test_app.py`, `tests/test_config.py`, `tests/test_db.py` | modify | Sign-in fixture; new settings; source routing |
| `README.md` | modify | Requirements, Running, Data, Accounts, Deployment, Architecture, Tests, Known gaps |

The build order differs slightly from the spec's part order: `source.py` comes first, then login, and only then is `source.py` wired into `app.py` — so the data-source banner tests can be written against the signed-in app from the start.

---

### Task 1: Spike — can an inline v2 component set the session cookie?

Decides the cookie mechanism before Task 4 builds on it. Nothing from this task is committed.

**Files:**
- Create (outside the repo): `~/cbdash-spikes/cookie_spike.py`, `~/cbdash-spikes/test_cookie_spike.py`

**Interfaces:**
- Produces: a recorded decision — **A** (inline component works in a browser and in AppTest: Task 4 as written) or **B** (it does not: stop and ask the user to approve a third-party cookie component before Task 4).

- [ ] **Step 1: Write the spike app**

```python
# ~/cbdash-spikes/cookie_spike.py
import streamlit as st

JS = """
export default function(component) {
  const { data } = component;
  const parts = [
    `${data.name}=${data.value}`,
    `Path=${data.path}`,
    `Max-Age=${data.max_age}`,
    "SameSite=Strict",
  ];
  if (window.location.protocol === "https:") {
    parts.push("Secure");
  }
  document.cookie = parts.join("; ");
}
"""


def writer():
    # Registered per call, as gate.py will do: a module-level registration
    # would belong to the first AppTest's component manager only.
    return st.components.v2.component("cbdash_cookie_spike", js=JS)


st.write("Cookies seen at session start:", dict(st.context.cookies))
if st.button("Set cookie", key="set"):
    st.session_state.pending = "set"
    st.rerun()
if st.button("Clear cookie", key="clear"):
    st.session_state.pending = "clear"
    st.rerun()
action = st.session_state.pop("pending", None)
if action:
    writer()(
        data={
            "name": "cbdash_spike",
            "value": "hello123" if action == "set" else "",
            "path": "/",
            "max_age": 3600 if action == "set" else 0,
        },
        key=f"spike-{action}",
    )
    st.write(f"mounted {action}")
```

- [ ] **Step 2: Write the AppTest half of the spike**

```python
# ~/cbdash-spikes/test_cookie_spike.py
from streamlit.testing.v1 import AppTest


def test_mounting_works_in_two_separate_apptests():
    for _ in range(2):
        at = AppTest.from_file("cookie_spike.py")
        at.run(timeout=30)
        at.button(key="set").click().run(timeout=30)
        assert not at.exception
        assert "mounted set" in [m.value for m in at.markdown]
```

- [ ] **Step 3: Run the AppTest half**

Run: `cd ~/cbdash-spikes && ~/.venv/bin/python -m pytest -v test_cookie_spike.py`
Expected: PASS. A FAIL means decision **B**.

- [ ] **Step 4: HUMAN CHECKPOINT — browser half**

Ask the user to run `~/.venv/bin/python -m streamlit run ~/cbdash-spikes/cookie_spike.py --server.port 8610`, open `http://localhost:8610`, and report:
1. Click **Set cookie**, then reload (F5): "Cookies seen at session start" shows `cbdash_spike: hello123`.
2. Open the URL in a new tab: same.
3. Click **Clear cookie**, reload: `cbdash_spike` is gone.

All three → decision **A**. Any failure → decision **B**: stop, report which step failed, and wait for the user.

- [ ] **Step 5: Record the decision** as a one-line note at the top of this plan's Task 4 ("Spike result: A, confirmed <date>"). Delete `~/cbdash-spikes/` afterwards.

---

### Task 2: `source.py` — local path or S3 object, cached by ETag

**Files:**
- Create: `source.py`, `requirements-dev.txt`, `tests/test_source.py`
- Modify: `config.py`, `requirements.txt`, `Makefile` (install target, `SOURCES`), `tests/test_config.py`

**Interfaces:**
- Produces:
  - `source.SourceError(Exception)` — message is the reason only, safe to show.
  - `source.RefreshResult(outcome: str, message: str = "")` — `outcome` ∈ `"unchanged" | "updated" | "failed"`.
  - `source.SourceStatus(fetched_at: str | None, last_error: str | None)` — `fetched_at` formatted `"%Y-%m-%d %H:%M:%S UTC"`.
  - `source.is_s3(location: str) -> bool`
  - `source.local_path(location: str) -> str` — raises `SourceError` only for S3 with no usable copy.
  - `source.refresh(location: str) -> RefreshResult`
  - `source.status(location: str) -> SourceStatus`
  - `config.RESULTS_CACHE_DIR: str`

- [ ] **Step 1: Split the requirements**

Replace the `pytest==9.1.1` line in `requirements.txt` with `boto3==1.45.2`, so the top block reads:

```
streamlit==1.61.0
duckdb==1.5.5
plotly==6.9.0
pandas==3.0.5
boto3==1.45.2
```

(the `starlette==1.3.1` block and its comment stay below, unchanged). Create `requirements-dev.txt`:

```
# Development and test tools on top of the runtime pins. The container image
# installs requirements.txt only.
-r requirements.txt
pytest==9.1.1
moto[s3]==5.2.7
```

In `Makefile`, change the install target to:

```make
install: ## Install pinned runtime and test dependencies into $(VENV)
	$(PY) -m pip install -r requirements-dev.txt
```

Run: `make install`
Expected: ends with `Successfully installed ... boto3-1.45.2 ... moto-5.2.7 ...` (or "Requirement already satisfied" lines).

- [ ] **Step 2: Add the cache-dir setting, test first**

Append to `tests/test_config.py`, and make its autouse fixture pop every variable this plan adds:

```python
@pytest.fixture(autouse=True)
def _reset_config_module():
    yield
    for name in ("RESULTS_DB_PATH", "RESULTS_CACHE_DIR", "USERS_DB_PATH",
                 "ADMIN_INITIAL_PASSWORD", "SESSION_TTL_HOURS"):
        os.environ.pop(name, None)
    importlib.reload(config)


def test_cache_dir_defaults_to_the_system_temp_dir(monkeypatch):
    monkeypatch.delenv("RESULTS_CACHE_DIR", raising=False)
    importlib.reload(config)
    assert config.RESULTS_CACHE_DIR == tempfile.gettempdir()


def test_cache_dir_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RESULTS_CACHE_DIR", "/scratch/cache")
    importlib.reload(config)
    assert config.RESULTS_CACHE_DIR == "/scratch/cache"
```

(replace the existing `_reset_config_module` fixture with the one above; add `import tempfile` to the imports).

Run: `~/.venv/bin/python -m pytest -v tests/test_config.py`
Expected: FAIL — `AttributeError: module 'config' has no attribute 'RESULTS_CACHE_DIR'`.

Then set `config.py` to:

```python
import os
import tempfile

RESULTS_DB_PATH = os.environ.get("RESULTS_DB_PATH", "results.db")

# Where an s3:// RESULTS_DB_PATH is downloaded to. DuckDB always reads a local
# file; see source.py.
RESULTS_CACHE_DIR = os.environ.get("RESULTS_CACHE_DIR", tempfile.gettempdir())
```

Run: `~/.venv/bin/python -m pytest -v tests/test_config.py`
Expected: PASS (4 tests).

- [ ] **Step 3: Write the failing source tests**

Create `tests/test_source.py`:

```python
"""source.py against an in-process fake S3 (moto).

No network and no real bucket: moto patches botocore, so these exercise the
real boto3 calls -- head_object, get_object, the ETag on each -- against a
bucket that lives for one test.
"""
import os

import boto3
import pytest
from botocore import UNSIGNED
from moto import mock_aws

import config
import source

BUCKET = "bench"
KEY = "exports/results.db"
URI = f"s3://{BUCKET}/{KEY}"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """A fresh cache dir and fresh module state, as in a new process, and no
    credentials or endpoint leaking in from the developer's own machine."""
    monkeypatch.setattr(config, "RESULTS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(source, "_checked", set())
    monkeypatch.setattr(source, "_last_error", {})
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                 "AWS_PROFILE", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def _put(client, body):
    client.put_object(Bucket=BUCKET, Key=KEY, Body=body)


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _new_process(monkeypatch):
    monkeypatch.setattr(source, "_checked", set())
    monkeypatch.setattr(source, "_last_error", {})


def test_a_local_path_passes_through_untouched():
    assert source.local_path("/srv/data/results.db") == "/srv/data/results.db"
    assert source.refresh("/srv/data/results.db") == source.RefreshResult("unchanged")
    assert source.status("/srv/data/results.db") == source.SourceStatus(None, None)


def test_the_first_call_downloads_into_the_cache_dir(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    assert os.path.dirname(path) == config.RESULTS_CACHE_DIR
    assert _read(path) == b"v1"
    assert source.status(URI).fetched_at.endswith(" UTC")


def test_later_calls_do_not_recheck_until_refresh(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    _put(s3, b"v2")
    assert _read(source.local_path(URI)) == b"v1"
    assert source.refresh(URI) == source.RefreshResult("updated")
    assert _read(path) == b"v2"


def test_an_unchanged_object_is_not_downloaded_again(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    inode = os.stat(path).st_ino
    assert source.refresh(URI) == source.RefreshResult("unchanged")
    # os.replace would have given the cache file a new inode.
    assert os.stat(path).st_ino == inode


def test_a_failed_refresh_keeps_the_copy_and_reports_it(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    s3.delete_object(Bucket=BUCKET, Key=KEY)
    result = source.refresh(URI)
    assert result.outcome == "failed"
    assert result.message
    assert _read(path) == b"v1"
    assert source.status(URI).last_error == result.message
    _put(s3, b"v3")
    assert source.refresh(URI).outcome == "updated"
    assert source.status(URI).last_error is None


def test_no_copy_and_no_object_raises(s3):
    with pytest.raises(source.SourceError):
        source.local_path(URI)


def test_a_malformed_location_is_named():
    with pytest.raises(source.SourceError, match=r"s3://<bucket>/<key>"):
        source.local_path("s3://bucket-only")


def test_a_new_process_reuses_an_unchanged_cached_copy(s3, monkeypatch):
    _put(s3, b"v1")
    path = source.local_path(URI)
    inode = os.stat(path).st_ino
    _new_process(monkeypatch)
    assert source.local_path(URI) == path
    assert os.stat(path).st_ino == inode


def test_a_new_process_falls_back_to_the_cached_copy_when_s3_fails(s3, monkeypatch):
    _put(s3, b"v1")
    path = source.local_path(URI)
    _new_process(monkeypatch)
    s3.delete_object(Bucket=BUCKET, Key=KEY)
    assert source.local_path(URI) == path
    assert _read(path) == b"v1"
    assert source.status(URI).last_error


def test_no_credentials_means_unsigned_requests():
    client = source._client()
    assert client.meta.config.signature_version is UNSIGNED


def test_aws_endpoint_url_selects_an_s3_compatible_store(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio.example:9000")
    assert source._client().meta.endpoint_url == "http://minio.example:9000"
```

- [ ] **Step 4: Run them to see them fail**

Run: `~/.venv/bin/python -m pytest -v tests/test_source.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'source'`.

- [ ] **Step 5: Write `source.py`**

```python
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
```

- [ ] **Step 6: Run the tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_source.py tests/test_config.py`
Expected: PASS (11 + 4).

- [ ] **Step 7: Add to `make check` and run it**

In `Makefile`, add `source.py` to `SOURCES` (keep alphabetical order within the first two lines: `... panels.py source.py stats.py`).

Run: `make check`
Expected: exits 0, no output beyond the command echo.

- [ ] **Step 8: Commit**

```bash
git add source.py config.py requirements.txt requirements-dev.txt Makefile tests/test_source.py tests/test_config.py
git commit -m "feat: resolve RESULTS_DB_PATH from a local path or an S3 object" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: `auth.py` — accounts, passwords, lockout, sessions

**Files:**
- Create: `auth.py`, `tests/test_auth.py`
- Modify: `config.py`, `tests/test_config.py`, `Makefile` (`SOURCES`)

**Interfaces:**
- Consumes: `config.USERS_DB_PATH`, `config.ADMIN_INITIAL_PASSWORD`, `config.SESSION_TTL_HOURS` (added here).
- Produces (all read `config` at call time, so tests monkeypatch `config`):
  - `auth.AuthError(Exception)`; `auth.User` (frozen dataclass: `id: int, username: str, role: str, must_change: bool, created_at: str, created_by: str | None, last_login_at: str | None, locked_until: str | None`)
  - constants `ROLES = ("admin", "viewer")`, `SEED_USERNAME = "admin"`, `LOGIN_FAILED`, `MIN_PASSWORD_LENGTH = 8`
  - `hash_password(password) -> str`, `verify_password(password, stored) -> bool`
  - `init_store() -> None`, `ensure_admin() -> bool`
  - `authenticate(username, password) -> User` (raises `AuthError(LOGIN_FAILED)`)
  - `create_session(user_id) -> str` (raw token), `user_for_token(token) -> User | None`, `logout(token) -> None`
  - `get_user(user_id) -> User | None`, `list_users() -> list[User]`
  - `create_user(username, password, role, created_by, must_change=True) -> User`
  - `change_password(user_id, current, new) -> None`
  - `reset_password(actor_id, user_id, new_password) -> None`, `set_role(actor_id, user_id, role) -> None`, `delete_user(actor_id, user_id) -> None`

- [ ] **Step 1: Config settings, test first**

Append to `tests/test_config.py`:

```python
def test_account_settings_have_their_documented_defaults(monkeypatch):
    for name in ("USERS_DB_PATH", "ADMIN_INITIAL_PASSWORD", "SESSION_TTL_HOURS"):
        monkeypatch.delenv(name, raising=False)
    importlib.reload(config)
    assert config.USERS_DB_PATH == "users.db"
    assert config.ADMIN_INITIAL_PASSWORD == "Admin123"
    assert config.SESSION_TTL_HOURS == 8.0


def test_account_settings_read_the_environment(monkeypatch):
    monkeypatch.setenv("USERS_DB_PATH", "/state/users.db")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "Something-long")
    monkeypatch.setenv("SESSION_TTL_HOURS", "0.5")
    importlib.reload(config)
    assert config.USERS_DB_PATH == "/state/users.db"
    assert config.ADMIN_INITIAL_PASSWORD == "Something-long"
    assert config.SESSION_TTL_HOURS == 0.5
```

Run: `~/.venv/bin/python -m pytest -v tests/test_config.py` → FAIL (`no attribute 'USERS_DB_PATH'`). Append to `config.py`:

```python

# The SQLite account store (auth.py). Must be writable and persist across
# restarts; the container points it at the /state volume.
USERS_DB_PATH = os.environ.get("USERS_DB_PATH", "users.db")

# Given to the `admin` account seeded when the store has no admin at all, and
# read at no other time. It is public -- it is in this repository -- so the
# seeded account must change it at first sign-in.
ADMIN_INITIAL_PASSWORD = os.environ.get("ADMIN_INITIAL_PASSWORD", "Admin123")

# Lifetime of a sign-in, cookie and server-side session alike.
SESSION_TTL_HOURS = float(os.environ.get("SESSION_TTL_HOURS", "8"))
```

Run again → PASS (6 tests).

- [ ] **Step 2: Write the failing auth tests**

Create `tests/test_auth.py`:

```python
"""auth.py: the account rules, with no Streamlit involved.

Every test gets its own temp SQLite store. A fake clock (`clock`) drives the
lockout and session expiry, so nothing here sleeps.
"""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

import auth
import config


@pytest.fixture(autouse=True)
def store(monkeypatch, tmp_path):
    path = tmp_path / "users.db"
    monkeypatch.setattr(config, "USERS_DB_PATH", str(path))
    monkeypatch.setattr(config, "ADMIN_INITIAL_PASSWORD", "Admin123")
    monkeypatch.setattr(config, "SESSION_TTL_HOURS", 8.0)
    return path


@pytest.fixture
def clock(monkeypatch):
    now = [datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)]
    monkeypatch.setattr(auth, "_now", lambda: now[0])

    def advance(**delta):
        now[0] += timedelta(**delta)

    return advance


def _admin():
    auth.ensure_admin()
    return auth.authenticate("admin", "Admin123")


def _viewer(admin, name="alice", password="viewer-pass-1"):
    return auth.create_user(name, password, "viewer", created_by=admin.username,
                            must_change=False)


def _fail(username, password):
    with pytest.raises(auth.AuthError) as raised:
        auth.authenticate(username, password)
    return str(raised.value)


# --- passwords ---

def test_hash_round_trip_and_stored_format():
    stored = auth.hash_password("s3cret-pw")
    assert stored.startswith("scrypt$16384$8$1$")
    assert auth.verify_password("s3cret-pw", stored)
    assert not auth.verify_password("wrong-pw", stored)
    assert auth.hash_password("s3cret-pw") != stored  # a fresh salt each time


def test_a_malformed_stored_hash_never_verifies():
    assert not auth.verify_password("anything", "garbage")
    assert not auth.verify_password("anything", "bcrypt$1$2$3$4$5")


# --- the seeded admin ---

def test_the_seed_creates_one_admin_who_must_change_the_password():
    assert auth.ensure_admin() is True
    assert [(u.username, u.role, u.must_change) for u in auth.list_users()] == [
        ("admin", "admin", True)
    ]
    assert auth.ensure_admin() is False
    assert len(auth.list_users()) == 1


def test_a_restart_never_resets_a_changed_password():
    admin = _admin()
    auth.change_password(admin.id, "Admin123", "brand-new-pw")
    assert auth.ensure_admin() is False
    assert auth.authenticate("admin", "brand-new-pw").username == "admin"
    assert _fail("admin", "Admin123") == auth.LOGIN_FAILED


def test_the_seed_uses_admin_initial_password(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_INITIAL_PASSWORD", "Other-pass-9")
    auth.ensure_admin()
    assert auth.authenticate("admin", "Other-pass-9").username == "admin"


def test_a_short_initial_password_is_refused(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_INITIAL_PASSWORD", "short")
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.ensure_admin()


def test_the_store_uses_the_rollback_journal(store):
    auth.ensure_admin()
    mode = sqlite3.connect(store).execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "delete"


# --- signing in ---

def test_every_failure_reads_the_same():
    auth.ensure_admin()
    assert _fail("nobody", "whatever-pw") == auth.LOGIN_FAILED
    assert _fail("admin", "wrong-pass") == auth.LOGIN_FAILED
    assert _fail("x", "too-short-name") == auth.LOGIN_FAILED


def test_usernames_are_case_insensitive():
    auth.ensure_admin()
    assert auth.authenticate("  ADMIN ", "Admin123").username == "admin"


def test_five_failures_lock_the_account_for_five_minutes(clock):
    auth.ensure_admin()
    for _ in range(5):
        _fail("admin", "wrong-pass")
    assert _fail("admin", "Admin123") == auth.LOGIN_FAILED  # right password, locked
    clock(minutes=5, seconds=1)
    assert auth.authenticate("admin", "Admin123").username == "admin"


def test_a_success_resets_the_failure_count(clock):
    auth.ensure_admin()
    for _ in range(4):
        _fail("admin", "wrong-pass")
    auth.authenticate("admin", "Admin123")
    for _ in range(4):
        _fail("admin", "wrong-pass")
    assert auth.authenticate("admin", "Admin123").username == "admin"


def test_a_success_records_the_login_time(clock):
    admin = _admin()
    assert auth.get_user(admin.id).last_login_at == "2026-12-17T10:00:00+00:00"


# --- sessions ---

def test_a_session_resolves_until_it_expires(clock):
    admin = _admin()
    token = auth.create_session(admin.id)
    assert auth.user_for_token(token).id == admin.id
    clock(hours=8, seconds=1)
    assert auth.user_for_token(token) is None


def test_missing_or_unknown_tokens_resolve_to_nobody():
    auth.ensure_admin()
    assert auth.user_for_token(None) is None
    assert auth.user_for_token("") is None
    assert auth.user_for_token("not-a-token") is None


def test_logout_ends_every_session_of_that_user():
    admin = _admin()
    first, second = auth.create_session(admin.id), auth.create_session(admin.id)
    auth.logout(first)
    assert auth.user_for_token(first) is None
    assert auth.user_for_token(second) is None


def test_changing_your_password_revokes_sessions_and_clears_must_change():
    admin = _admin()
    token = auth.create_session(admin.id)
    auth.change_password(admin.id, "Admin123", "brand-new-pw")
    assert auth.user_for_token(token) is None
    assert auth.get_user(admin.id).must_change is False


def test_change_password_rules():
    admin = _admin()
    with pytest.raises(auth.AuthError, match="Current password is incorrect"):
        auth.change_password(admin.id, "wrong-pass", "brand-new-pw")
    with pytest.raises(auth.AuthError, match="must differ"):
        auth.change_password(admin.id, "Admin123", "Admin123")
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.change_password(admin.id, "Admin123", "short")


# --- managing accounts ---

def test_create_user_normalises_and_records_the_creator():
    admin = _admin()
    alice = auth.create_user("Alice", "viewer-pass-1", "viewer", created_by="admin")
    assert (alice.username, alice.role, alice.created_by, alice.must_change) == (
        "alice", "viewer", "admin", True
    )


def test_create_user_validates_everything():
    admin = _admin()
    _viewer(admin)
    with pytest.raises(auth.AuthError, match="already exists"):
        auth.create_user("ALICE", "viewer-pass-1", "viewer", created_by="admin")
    with pytest.raises(auth.AuthError, match="Username"):
        auth.create_user("a", "viewer-pass-1", "viewer", created_by="admin")
    with pytest.raises(auth.AuthError, match="Role"):
        auth.create_user("bob", "viewer-pass-1", "root", created_by="admin")
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.create_user("bob", "short", "viewer", created_by="admin")


def test_reset_password_forces_a_change_revokes_and_unlocks(clock):
    admin = _admin()
    alice = _viewer(admin)
    token = auth.create_session(alice.id)
    for _ in range(5):
        _fail("alice", "wrong-pass")
    auth.reset_password(admin.id, alice.id, "fresh-pass-1")
    assert auth.user_for_token(token) is None
    assert auth.authenticate("alice", "fresh-pass-1").must_change is True


def test_set_role_changes_the_role_and_revokes_sessions():
    admin = _admin()
    alice = _viewer(admin)
    token = auth.create_session(alice.id)
    auth.set_role(admin.id, alice.id, "admin")
    assert auth.get_user(alice.id).role == "admin"
    assert auth.user_for_token(token) is None


def test_an_admin_cannot_change_their_own_role_or_delete_themselves():
    admin = _admin()
    with pytest.raises(auth.AuthError, match="your own role"):
        auth.set_role(admin.id, admin.id, "viewer")
    with pytest.raises(auth.AuthError, match="your own account"):
        auth.delete_user(admin.id, admin.id)


def test_there_is_always_an_admin():
    """The last-admin guard: two admins may demote each other only until one
    is left, and that one cannot demote or delete themselves."""
    admin = _admin()
    bob = auth.create_user("bob", "bob-pass-12", "admin", created_by="admin",
                           must_change=False)
    auth.set_role(bob.id, admin.id, "viewer")
    with pytest.raises(auth.AuthError):
        auth.set_role(bob.id, bob.id, "viewer")
    with pytest.raises(auth.AuthError):
        auth.delete_user(bob.id, bob.id)
    assert [u.username for u in auth.list_users() if u.role == "admin"] == ["bob"]


def test_a_viewer_cannot_manage_accounts():
    admin = _admin()
    alice = _viewer(admin)
    for attempt in (
        lambda: auth.reset_password(alice.id, admin.id, "fresh-pass-1"),
        lambda: auth.set_role(alice.id, admin.id, "viewer"),
        lambda: auth.delete_user(alice.id, admin.id),
    ):
        with pytest.raises(auth.AuthError, match="Only an admin"):
            attempt()


def test_deleting_a_user_removes_their_sessions(store):
    admin = _admin()
    alice = _viewer(admin)
    token = auth.create_session(alice.id)
    auth.delete_user(admin.id, alice.id)
    assert auth.get_user(alice.id) is None
    assert auth.user_for_token(token) is None
    count = sqlite3.connect(store).execute(
        "SELECT COUNT(*) FROM sessions WHERE user_id = ?", (alice.id,)
    ).fetchone()[0]
    assert count == 0
```

- [ ] **Step 3: Run them to see them fail**

Run: `~/.venv/bin/python -m pytest -v tests/test_auth.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'auth'`.

- [ ] **Step 4: Write `auth.py`**

```python
"""Accounts and sessions for the dashboard login. No Streamlit import.

The store is SQLite at config.USERS_DB_PATH, read at call time. It keeps the
default rollback journal rather than WAL, because an Apptainer user may bind
the store's directory to an NFS home, where WAL does not work.

Passwords are hashed with the standard library's scrypt and a random salt;
the parameters are stored with each hash so they can be raised later. A
session is a random token: the browser holds it in a cookie, the store holds
only its SHA-256, so nothing in the store can be replayed as a cookie.

Writes run under BEGIN IMMEDIATE, which serialises them across Streamlit's
session threads and across processes -- the seed, for one, must not insert
`admin` twice when two sessions start at once.
"""
import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import config

ROLES = ("admin", "viewer")
SEED_USERNAME = "admin"
MIN_PASSWORD_LENGTH = 8
MAX_FAILURES = 5
LOCKOUT = timedelta(minutes=5)
USERNAME_RE = re.compile(r"[a-z0-9._-]{3,32}")

# One message for every refused sign-in -- wrong password, unknown user,
# locked account -- so the form never tells a visitor which accounts exist.
LOGIN_FAILED = "Invalid username or password, or the account is temporarily locked."

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _KEY_LENGTH = 2 ** 14, 8, 1, 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id             INTEGER PRIMARY KEY,
  username       TEXT NOT NULL UNIQUE,
  role           TEXT NOT NULL CHECK (role IN ('admin', 'viewer')),
  password_hash  TEXT NOT NULL,
  must_change    INTEGER NOT NULL DEFAULT 1,
  created_at     TEXT NOT NULL,
  created_by     TEXT,
  last_login_at  TEXT,
  failed_count   INTEGER NOT NULL DEFAULT 0,
  locked_until   TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash  TEXT PRIMARY KEY,
  user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at  TEXT NOT NULL,
  expires_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions(user_id);
"""


class AuthError(Exception):
    """A refused account operation. The message is safe to show."""


@dataclass(frozen=True)
class User:
    id: int
    username: str
    role: str
    must_change: bool
    created_at: str
    created_by: str | None
    last_login_at: str | None
    locked_until: str | None


def _now():
    return datetime.now(timezone.utc)


def _iso(moment):
    # Aware UTC, second precision: these strings sort in time order, which the
    # expiry comparisons in SQL rely on.
    return moment.isoformat(timespec="seconds")


# --- passwords ---

def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def hash_password(password):
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R,
                         p=_SCRYPT_P, dklen=_KEY_LENGTH)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(key)}"


def verify_password(password, stored):
    try:
        scheme, n, r, p, salt, key = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, key = base64.b64decode(salt), base64.b64decode(key)
        candidate = hashlib.scrypt(password.encode(), salt=salt, n=int(n),
                                   r=int(r), p=int(p), dklen=len(key))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, key)


# Verified against when the username is unknown, so a miss costs one scrypt
# like a hit does and timing does not reveal which usernames exist.
_DUMMY_HASH = hash_password("timing-equaliser-not-a-password")


def check_password(password):
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")


def normalise_username(username):
    name = username.strip().lower()
    if not USERNAME_RE.fullmatch(name):
        raise AuthError(
            "Username must be 3 to 32 characters: lowercase letters, digits, "
            "'.', '_' or '-'."
        )
    return name


def _check_role(role):
    if role not in ROLES:
        raise AuthError(f"Role must be one of {', '.join(ROLES)}.")


# --- the store ---

def _open():
    con = sqlite3.connect(config.USERS_DB_PATH, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


@contextmanager
def _read():
    con = _open()
    try:
        yield con
    finally:
        con.close()


@contextmanager
def _write():
    con = _open()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            yield con
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
    finally:
        con.close()


def init_store():
    con = _open()
    try:
        con.executescript(SCHEMA)
    finally:
        con.close()


def _user(row):
    return User(
        id=row["id"], username=row["username"], role=row["role"],
        must_change=bool(row["must_change"]), created_at=row["created_at"],
        created_by=row["created_by"], last_login_at=row["last_login_at"],
        locked_until=row["locked_until"],
    )


def _get(con, user_id):
    row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user(row) if row else None


def ensure_admin():
    """Seed `admin` when the store has no admin at all. True if it seeded."""
    init_store()
    with _write() as con:
        if con.execute("SELECT 1 FROM users WHERE role = 'admin'").fetchone():
            return False
        check_password(config.ADMIN_INITIAL_PASSWORD)
        try:
            con.execute(
                "INSERT INTO users (username, role, password_hash, must_change, created_at) "
                "VALUES (?, 'admin', ?, 1, ?)",
                (SEED_USERNAME, hash_password(config.ADMIN_INITIAL_PASSWORD), _iso(_now())),
            )
        except sqlite3.IntegrityError:
            raise AuthError(
                f"No admin account exists and the username {SEED_USERNAME!r} is "
                "already taken."
            ) from None
    return True


# --- signing in ---

def authenticate(username, password):
    """The signed-in user, or AuthError(LOGIN_FAILED).

    Counts failures, locks the account at the fifth, and records the login.
    The counters are committed before the error is raised -- raising inside
    the transaction would roll them back.
    """
    try:
        name = normalise_username(username)
    except AuthError:
        name = None
    now = _now()
    user = None
    with _write() as con:
        row = None
        if name:
            row = con.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
        if row is None:
            verify_password(password, _DUMMY_HASH)
        else:
            correct = verify_password(password, row["password_hash"])
            locked = (row["locked_until"] is not None
                      and datetime.fromisoformat(row["locked_until"]) > now)
            if locked:
                pass
            elif correct:
                con.execute(
                    "UPDATE users SET failed_count = 0, locked_until = NULL, "
                    "last_login_at = ? WHERE id = ?",
                    (_iso(now), row["id"]),
                )
                user = _get(con, row["id"])
            elif row["failed_count"] + 1 >= MAX_FAILURES:
                con.execute(
                    "UPDATE users SET failed_count = 0, locked_until = ? WHERE id = ?",
                    (_iso(now + LOCKOUT), row["id"]),
                )
            else:
                con.execute(
                    "UPDATE users SET failed_count = failed_count + 1 WHERE id = ?",
                    (row["id"],),
                )
    if user is None:
        raise AuthError(LOGIN_FAILED)
    return user


# --- sessions ---

def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id):
    """A new session token. Expired sessions are purged here."""
    token = secrets.token_urlsafe(32)
    now = _now()
    expires = now + timedelta(hours=config.SESSION_TTL_HOURS)
    with _write() as con:
        con.execute("DELETE FROM sessions WHERE expires_at <= ?", (_iso(now),))
        con.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, _iso(now), _iso(expires)),
        )
    return token


def user_for_token(token):
    if not token:
        return None
    with _read() as con:
        row = con.execute(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id "
            "WHERE sessions.token_hash = ? AND sessions.expires_at > ?",
            (_token_hash(token), _iso(_now())),
        ).fetchone()
    return _user(row) if row else None


def logout(token):
    """End every session of the token's user, not only this one."""
    if not token:
        return
    with _write() as con:
        row = con.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ?", (_token_hash(token),)
        ).fetchone()
        if row:
            con.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))


# --- accounts ---

def get_user(user_id):
    with _read() as con:
        return _get(con, user_id)


def list_users():
    with _read() as con:
        return [_user(r) for r in con.execute("SELECT * FROM users ORDER BY username")]


def create_user(username, password, role, created_by, must_change=True):
    name = normalise_username(username)
    _check_role(role)
    check_password(password)
    with _write() as con:
        try:
            cursor = con.execute(
                "INSERT INTO users (username, role, password_hash, must_change, "
                "created_at, created_by) VALUES (?, ?, ?, ?, ?, ?)",
                (name, role, hash_password(password), int(must_change),
                 _iso(_now()), created_by),
            )
        except sqlite3.IntegrityError:
            raise AuthError(f"User {name!r} already exists.") from None
        return _get(con, cursor.lastrowid)


def change_password(user_id, current, new):
    """A user changing their own password. Ends all their sessions."""
    with _write() as con:
        row = con.execute(
            "SELECT password_hash FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if row is None or not verify_password(current, row["password_hash"]):
            raise AuthError("Current password is incorrect.")
        if new == current:
            raise AuthError("The new password must differ from the current one.")
        check_password(new)
        con.execute(
            "UPDATE users SET password_hash = ?, must_change = 0 WHERE id = ?",
            (hash_password(new), user_id),
        )
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def _require_admin(con, actor_id):
    actor = _get(con, actor_id)
    if actor is None or actor.role != "admin":
        raise AuthError("Only an admin can do that.")
    return actor


def _target(con, user_id):
    target = _get(con, user_id)
    if target is None:
        raise AuthError("That user no longer exists.")
    return target


def _admin_count(con):
    return con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]


def reset_password(actor_id, user_id, new_password):
    """An admin setting someone's password: forces a change at their next
    sign-in, clears any lockout, ends their sessions."""
    check_password(new_password)
    with _write() as con:
        _require_admin(con, actor_id)
        _target(con, user_id)
        con.execute(
            "UPDATE users SET password_hash = ?, must_change = 1, failed_count = 0, "
            "locked_until = NULL WHERE id = ?",
            (hash_password(new_password), user_id),
        )
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def set_role(actor_id, user_id, role):
    _check_role(role)
    with _write() as con:
        _require_admin(con, actor_id)
        target = _target(con, user_id)
        if target.id == actor_id:
            raise AuthError("You cannot change your own role.")
        # Implied by the two rules above -- an admin acting on someone else
        # means two admins exist -- and kept so the invariant does not depend
        # on that reasoning staying true.
        if target.role == "admin" and role != "admin" and _admin_count(con) <= 1:
            raise AuthError("The last admin cannot be demoted.")
        con.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def delete_user(actor_id, user_id):
    with _write() as con:
        _require_admin(con, actor_id)
        target = _target(con, user_id)
        if target.id == actor_id:
            raise AuthError("You cannot delete your own account.")
        if target.role == "admin" and _admin_count(con) <= 1:
            raise AuthError("The last admin cannot be deleted.")
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))
```

- [ ] **Step 5: Run the tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_auth.py tests/test_config.py`
Expected: PASS (all).

- [ ] **Step 6: `make check`**

Add `auth.py` to `SOURCES` (`app.py auth.py config.py ...`). Run: `make check` → exit 0.

- [ ] **Step 7: Commit**

```bash
git add auth.py config.py Makefile tests/test_auth.py tests/test_config.py
git commit -m "feat: add the SQLite account store with roles, lockout and sessions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: The login gate in `app.py`

> Spike result: _(fill in from Task 1, Step 5)_. If it is **B**, do not start this task.

**Files:**
- Create: `gate.py`, `scripts/make_fixture_db.py`, `tests/authfixture.py`, `tests/test_login_app.py`
- Modify: `app.py`, `tests/test_app.py`, `Makefile` (`SOURCES`)

**Interfaces:**
- Consumes: everything `auth` produces (Task 3); `config.USERS_DB_PATH`, `config.SESSION_TTL_HOURS`.
- Produces:
  - `gate.TOKEN_KEY = "auth_token"`, `gate.COOKIE_CHECKED_KEY = "auth_cookie_checked"`, `gate.PENDING_KEY = "auth_cookie_pending"`, `gate.COOKIE_NAME = "cbdash_session"`
  - `gate.require_users_store() -> None`, `gate.require_login() -> auth.User`, `gate.current_user() -> auth.User | None`, `gate.account_menu(user) -> None`, `gate.logout() -> None`
  - Widget keys tests rely on: `login_username`, `login_password`, `login_submit`; change-password forms with prefix `forced_change` / `account_change` → `<prefix>_current`, `<prefix>_new`, `<prefix>_again`, `<prefix>_submit`; `account_logout`.
  - `scripts/make_fixture_db.py`: `write_fixture(path) -> None`; CLI `python scripts/make_fixture_db.py OUTPUT`.
  - `tests/authfixture.py`: `ADMIN_PASSWORD`, `VIEWER_PASSWORD`, `use_temp_store(monkeypatch, tmp_path)`, `use_fixture_results(monkeypatch, tmp_path) -> pathlib.Path`, `ready_admin() -> User`, `ready_viewer(username="viewer1") -> User`, `sign_in(at, user) -> AppTest`, `write_fixture`.

- [ ] **Step 1: The fixture-database script**

Create `scripts/make_fixture_db.py`:

```python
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
```

Run: `~/.venv/bin/python scripts/make_fixture_db.py /tmp/cbdash-fixture/results.db && ~/.venv/bin/python -c "import duckdb; print(duckdb.connect('/tmp/cbdash-fixture/results.db', read_only=True).execute('SELECT COUNT(*) FROM results').fetchone())"`
Expected: `(4,)`. Then `rm -rf /tmp/cbdash-fixture`.

- [ ] **Step 2: The test helper**

Create `tests/authfixture.py`:

```python
"""Shared set-up for AppTests that need a signed-in user, or a results
database that is not the real one. Not a test module.

app.py signs a visitor in before any page runs. A test about a page signs in
by planting a session token in st.session_state before the first run -- the
same state the login form leaves behind -- against a throwaway account store,
never the developer's own users.db.
"""
import runpy
from pathlib import Path

import streamlit as st

import auth
import config
import db
import gate

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_fixture_db.py"
write_fixture = runpy.run_path(str(_SCRIPT))["write_fixture"]

ADMIN_PASSWORD = "fixture-admin-pw"
VIEWER_PASSWORD = "fixture-viewer-pw"


def use_temp_store(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "USERS_DB_PATH", str(tmp_path / "users.db"))
    monkeypatch.setattr(gate, "_ready_stores", set())


def use_fixture_results(monkeypatch, tmp_path):
    """Point the pages at a generated results.db; returns its path."""
    path = tmp_path / "results.db"
    write_fixture(path)
    monkeypatch.setattr(db, "RESULTS_DB_PATH", str(path))
    st.cache_data.clear()
    return path


def ready_admin():
    """The seeded admin, with its first-sign-in password change already made."""
    auth.ensure_admin()
    admin = next(u for u in auth.list_users() if u.username == auth.SEED_USERNAME)
    if admin.must_change:
        auth.change_password(admin.id, config.ADMIN_INITIAL_PASSWORD, ADMIN_PASSWORD)
    return auth.get_user(admin.id)


def ready_viewer(username="viewer1"):
    admin = ready_admin()
    return auth.create_user(username, VIEWER_PASSWORD, "viewer",
                            created_by=admin.username, must_change=False)


def sign_in(at, user):
    at.session_state[gate.TOKEN_KEY] = auth.create_session(user.id)
    at.session_state[gate.COOKIE_CHECKED_KEY] = True
    return at
```

- [ ] **Step 3: Write the failing login tests**

Create `tests/test_login_app.py`:

```python
"""AppTest coverage for the login gate in app.py.

Runs against a temp account store and a generated results.db, so it needs
neither the developer's users.db nor the real data. The cookie itself cannot
be checked here -- AppTest does not run component JavaScript -- so the cookie
is reached through gate._session_cookie, and the browser half is a manual
check (README, Tests).
"""
import pytest
from streamlit.testing.v1 import AppTest

import auth
import config
import gate
from authfixture import (ADMIN_PASSWORD, ready_admin, sign_in,
                         use_fixture_results, use_temp_store)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    use_temp_store(monkeypatch, tmp_path)
    use_fixture_results(monkeypatch, tmp_path)


def _titles(at):
    return [t.value for t in at.title]


def _run(at):
    at.run(timeout=30)
    assert not at.exception
    return at


def _submit(at, key):
    at.button(key=key).click().run(timeout=30)
    assert not at.exception
    return at


def _anonymous():
    return _run(AppTest.from_file("../app.py"))


def _signed_in():
    return _run(sign_in(AppTest.from_file("../app.py"), ready_admin()))


def _login(at, username, password):
    at.text_input(key="login_username").input(username)
    at.text_input(key="login_password").input(password)
    return _submit(at, "login_submit")


def _change(at, prefix, current, new, again=None):
    at.text_input(key=f"{prefix}_current").input(current)
    at.text_input(key=f"{prefix}_new").input(new)
    at.text_input(key=f"{prefix}_again").input(new if again is None else again)
    return _submit(at, f"{prefix}_submit")


def test_an_anonymous_visitor_sees_only_the_login_form():
    assert _titles(_anonymous()) == ["Sign in"]


def test_a_wrong_password_stays_on_the_form():
    at = _login(_anonymous(), "admin", "not-the-password")
    assert _titles(at) == ["Sign in"]
    assert [e.value for e in at.error] == [auth.LOGIN_FAILED]


def test_the_seeded_admin_must_change_the_password_before_anything_else():
    at = _login(_anonymous(), "admin", config.ADMIN_INITIAL_PASSWORD)
    assert _titles(at) == ["Change your password"]
    at = at.switch_page("views/node.py")
    assert _titles(_run(at)) == ["Change your password"]


def test_after_the_change_the_pages_render():
    at = _login(_anonymous(), "admin", config.ADMIN_INITIAL_PASSWORD)
    at = _change(at, "forced_change", config.ADMIN_INITIAL_PASSWORD, "a-new-admin-pw")
    assert _titles(at) == ["Histograms"]
    assert auth.authenticate("admin", "a-new-admin-pw").must_change is False


def test_mismatched_new_passwords_are_refused():
    at = _login(_anonymous(), "admin", config.ADMIN_INITIAL_PASSWORD)
    at = _change(at, "forced_change", config.ADMIN_INITIAL_PASSWORD,
                 "a-new-admin-pw", again="something-else")
    assert _titles(at) == ["Change your password"]
    assert [e.value for e in at.error] == ["The new passwords do not match."]


def test_log_out_returns_to_the_form_and_ends_the_session():
    at = _signed_in()
    token = at.session_state[gate.TOKEN_KEY]
    at = _submit(at, "account_logout")
    assert _titles(at) == ["Sign in"]
    assert auth.user_for_token(token) is None


def test_a_revoked_session_is_signed_out_on_the_next_run():
    at = _signed_in()
    auth.logout(at.session_state[gate.TOKEN_KEY])
    assert _titles(_run(at)) == ["Sign in"]


def test_changing_your_own_password_keeps_you_signed_in():
    at = _change(_signed_in(), "account_change", ADMIN_PASSWORD, "another-admin-pw")
    assert _titles(at) == ["Histograms"]
    assert auth.authenticate("admin", "another-admin-pw").username == "admin"


def test_a_valid_cookie_signs_a_new_session_in(monkeypatch):
    token = auth.create_session(ready_admin().id)
    monkeypatch.setattr(gate, "_session_cookie", lambda: token)
    assert _titles(_anonymous()) == ["Histograms"]


def test_an_expired_or_unknown_cookie_is_ignored(monkeypatch):
    ready_admin()
    monkeypatch.setattr(gate, "_session_cookie", lambda: "not-a-token")
    assert _titles(_anonymous()) == ["Sign in"]


def test_an_unusable_account_store_is_named(monkeypatch, tmp_path):
    path = str(tmp_path / "no-such-dir" / "users.db")
    monkeypatch.setattr(config, "USERS_DB_PATH", path)
    at = _anonymous()
    assert len(at.error) == 1
    assert at.error[0].value.startswith(f"The account store at {path} cannot be used:")
```

- [ ] **Step 4: Run them to see them fail**

Run: `~/.venv/bin/python -m pytest -v tests/test_login_app.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'gate'` (raised from `tests/authfixture.py`).

- [ ] **Step 5: Write `gate.py`**

```python
"""Everything that must hold before a page runs: a usable account store and a
signed-in user who has set their own password. The account rules live in
auth.py; this is the Streamlit side of them.

The session cookie. Streamlit 1.61 can read cookies (st.context.cookies, from
the request that opened the session) but cannot set them, so a few lines of
inline JS mounted with st.components.v2 do it. That JS runs in the page, so
the cookie cannot be HttpOnly -- accepted: the token is opaque, expires, and
is revoked server-side on logout, password change, role change and deletion.

A cookie write is queued in st.session_state (PENDING_KEY) and mounted on the
*next* run: the run that signs someone in ends with st.rerun(), and anything
mounted in a run that reruns may never reach the browser.
"""
import sqlite3

import streamlit as st

import auth
import config

TOKEN_KEY = "auth_token"
COOKIE_CHECKED_KEY = "auth_cookie_checked"
PENDING_KEY = "auth_cookie_pending"
COOKIE_NAME = "cbdash_session"

_COOKIE_JS = """
export default function(component) {
  const { data } = component;
  const parts = [
    `${data.name}=${data.value}`,
    `Path=${data.path}`,
    `Max-Age=${data.max_age}`,
    "SameSite=Strict",
  ];
  if (window.location.protocol === "https:") {
    parts.push("Secure");
  }
  document.cookie = parts.join("; ");
}
"""

# Stores already checked and seeded by this process, keyed by path so a test
# pointing USERS_DB_PATH somewhere new gets seeded again.
_ready_stores = set()


def require_users_store():
    path = config.USERS_DB_PATH
    if path in _ready_stores:
        return
    try:
        auth.ensure_admin()
    except (sqlite3.Error, OSError, auth.AuthError) as exc:
        st.error(f"The account store at {path} cannot be used: {exc}")
        st.stop()
    _ready_stores.add(path)


def current_user():
    return auth.user_for_token(st.session_state.get(TOKEN_KEY))


def require_login():
    """The signed-in user. Otherwise renders the login form or the forced
    password change, and stops the run."""
    _adopt_cookie()
    token = st.session_state.get(TOKEN_KEY)
    user = auth.user_for_token(token)
    if token and user is None:
        # Expired, or revoked elsewhere: an admin reset this password, changed
        # this role, deleted this account -- or this user logged out in
        # another browser.
        del st.session_state[TOKEN_KEY]
        st.session_state[PENDING_KEY] = "clear"
    _flush_cookie()
    if user is None:
        _login_form()
        st.stop()
    if user.must_change:
        st.title("Change your password")
        st.info("Set a new password before continuing.")
        _change_password_form(user, "forced_change")
        st.stop()
    return user


def account_menu(user):
    with st.container(horizontal=True, horizontal_alignment="right"):
        with st.popover(f"{user.username} ({user.role})"):
            _change_password_form(user, "account_change")
            if st.button("Log out", key="account_logout"):
                logout()


def logout():
    token = st.session_state.pop(TOKEN_KEY, None)
    auth.logout(token)
    st.session_state[PENDING_KEY] = "clear"
    st.rerun()


def _session_cookie():
    return st.context.cookies.get(COOKIE_NAME)


def _adopt_cookie():
    """Once per session: sign in from the cookie a previous session left."""
    if st.session_state.get(COOKIE_CHECKED_KEY):
        return
    st.session_state[COOKIE_CHECKED_KEY] = True
    token = _session_cookie()
    if not token or st.session_state.get(TOKEN_KEY):
        return
    if auth.user_for_token(token):
        st.session_state[TOKEN_KEY] = token
    else:
        st.session_state[PENDING_KEY] = "clear"


def _cookie_path():
    base = (st.get_option("server.baseUrlPath") or "").strip("/")
    return f"/{base}" if base else "/"


def _flush_cookie():
    action = st.session_state.pop(PENDING_KEY, None)
    token = st.session_state.get(TOKEN_KEY)
    if action == "set" and token:
        value, max_age = token, int(config.SESSION_TTL_HOURS * 3600)
    elif action == "clear":
        value, max_age = "", 0
    else:
        return
    # Registered at mount time rather than at import: a registration belongs
    # to one runtime's component manager, and a test process starts several.
    writer = st.components.v2.component("cbdash_cookie", js=_COOKIE_JS)
    writer(
        data={"name": COOKIE_NAME, "value": value, "path": _cookie_path(),
              "max_age": max_age},
        key=f"cbdash-cookie-{action}",
    )


def _start_session(user):
    st.session_state[TOKEN_KEY] = auth.create_session(user.id)
    st.session_state[PENDING_KEY] = "set"
    st.rerun()


def _login_form():
    st.title("Sign in")
    with st.form("login_form"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Sign in", key="login_submit")
    if not submitted:
        return
    try:
        user = auth.authenticate(username, password)
    except auth.AuthError as exc:
        st.error(str(exc))
        return
    _start_session(user)


def _change_password_form(user, prefix):
    with st.form(f"{prefix}_form"):
        current = st.text_input("Current password", type="password", key=f"{prefix}_current")
        new = st.text_input("New password", type="password", key=f"{prefix}_new")
        again = st.text_input("Repeat new password", type="password", key=f"{prefix}_again")
        submitted = st.form_submit_button("Change password", key=f"{prefix}_submit")
    if not submitted:
        return
    if new != again:
        st.error("The new passwords do not match.")
        return
    try:
        auth.change_password(user.id, current, new)
    except auth.AuthError as exc:
        st.error(str(exc))
        return
    # change_password ended every session of this user, this one included.
    _start_session(user)
```

- [ ] **Step 6: Put the gate in `app.py`**

Replace the top of `app.py` — everything above the `# All ten pages` comment — with:

```python
import streamlit as st

import gate

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

# Nothing below runs for a visitor who is not signed in, or who has not yet
# replaced a password an admin set for them. The user is re-read from the
# account store on every run, so a revoked session or a deleted account takes
# effect on that user's next click.
gate.require_users_store()
user = gate.require_login()
gate.account_menu(user)
```

and change `pg = st.navigation(` … `)` so the page list is a variable (the list contents and the comment above it stay as they are):

```python
pages = [
    st.Page("views/histograms.py", title="Histograms", default=True),
    st.Page("views/cluster.py", title="Cluster"),
    st.Page("views/node.py", title="Node"),
    st.Page("views/correlation.py", title="Correlation"),
    st.Page("views/timeline.py", title="Timeline"),
    st.Page("views/powercap.py", title="Powercap"),
    st.Page("views/interconnect.py", title="Interconnect"),
    st.Page("views/heatmap.py", title="Heatmap"),
    st.Page("views/health.py", title="Health"),
    st.Page("views/gpu.py", title="GPU"),
]
pg = st.navigation(pages, position="top")
pg.run()
```

- [ ] **Step 7: Run the login tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_login_app.py`
Expected: PASS (11 tests).

- [ ] **Step 8: Sign `tests/test_app.py` in**

First rewrite every construction (8 call sites on 2026-12-17) — before the helper below exists, so the helper's own call is not rewritten:

```bash
sed -i 's|AppTest.from_file("../app.py")|_signed_in_app()|' tests/test_app.py
grep -c '_signed_in_app()' tests/test_app.py
```

Expected: a count equal to the number of `AppTest.from_file("../app.py")` calls there were. Then replace the import line `from streamlit.testing.v1 import AppTest` with:

```python
import pytest
from streamlit.testing.v1 import AppTest

from authfixture import ready_admin, sign_in, use_temp_store


@pytest.fixture(autouse=True)
def _signed_in_store(monkeypatch, tmp_path):
    # app.py signs a visitor in before any page runs. These tests are about
    # the router and the pages, so each one starts signed in as an admin
    # against a throwaway account store. They still read the real results.db.
    use_temp_store(monkeypatch, tmp_path)


def _signed_in_app():
    return sign_in(AppTest.from_file("../app.py"), ready_admin())
```

Run: `SNAP=$(mktemp -d)/results.db && cp results.db "$SNAP" && RESULTS_DB_PATH="$SNAP" ~/.venv/bin/python -m pytest -v tests/test_app.py tests/test_login_app.py`
Expected: PASS — the same `test_app.py` tests that passed at the baseline.

- [ ] **Step 9: `make check`, full suite**

Add `gate.py` and `scripts/make_fixture_db.py` to `SOURCES`. Run `make check` (exit 0), then the full suite against a snapshot (Global Constraints). Expected: the baseline's passes plus the new suites; no new failures.

- [ ] **Step 10: Commit**

```bash
git add gate.py app.py scripts/make_fixture_db.py tests/authfixture.py tests/test_login_app.py tests/test_app.py Makefile
git commit -m "feat: require a login, with a forced first password change and a session cookie" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Wire the data source into the pages

**Files:**
- Create: `tests/test_datasource_app.py`
- Modify: `db.py` (import, the two `duckdb.connect` calls), `filters.py` (import, Refresh handler), `gate.py` (`require_data_source`), `app.py`, `tests/test_db.py`

**Interfaces:**
- Consumes: `source.is_s3`, `source.local_path`, `source.refresh`, `source.status`, `source.SourceError`, `source.SourceStatus`, `source.RefreshResult` (Task 2); `authfixture` (Task 4).
- Produces: `gate.require_data_source() -> None`. Banner strings (exact):
  - `f"Results database not found at {location}. In a container, mount its directory at /data."`
  - `f"Could not load the results database from {location}: {exc}"`
  - `f"Refresh failed: {status.last_error}. Showing data fetched {status.fetched_at}."`

- [ ] **Step 1: Failing test for the query routing**

Append to `tests/test_db.py` (it already has the `con` fixture writing a fixture DB and setting `db.RESULTS_DB_PATH`):

```python
def test_queries_open_the_file_the_source_resolves(con, monkeypatch):
    import source

    monkeypatch.setattr(db, "RESULTS_DB_PATH", "s3://bench/results.db")
    monkeypatch.setattr(
        source, "local_path",
        lambda location: str(con) if location == "s3://bench/results.db" else location,
    )
    assert "a100" in db.get_partitions("no_cap")
```

Run: `~/.venv/bin/python -m pytest -v tests/test_db.py::test_queries_open_the_file_the_source_resolves`
Expected: FAIL — DuckDB cannot open `s3://bench/results.db` as a file (`duckdb.IOException` or similar).

- [ ] **Step 2: Route `db.py` through `source`**

In `db.py`, add `import source` after `from config import RESULTS_DB_PATH`, and change both

```python
    with duckdb.connect(RESULTS_DB_PATH, read_only=True) as con:
```

to

```python
    with duckdb.connect(source.local_path(RESULTS_DB_PATH), read_only=True) as con:
```

Add one comment line above `from config import RESULTS_DB_PATH`:

```python
# RESULTS_DB_PATH is a local path or an s3:// location; source.local_path turns
# either into a file DuckDB can open. Tests patch db.RESULTS_DB_PATH directly.
```

Run: `~/.venv/bin/python -m pytest -v tests/test_db.py`
Expected: PASS (all, including the new one).

- [ ] **Step 3: Failing tests for the banners and Refresh**

Create `tests/test_datasource_app.py`:

```python
"""AppTest coverage for the data-source checks in app.py and the Refresh
button's re-fetch. Signed in, against a generated results.db; S3 is replaced
by stubs on source.py, whose own behaviour test_source.py covers."""
import pytest
from streamlit.testing.v1 import AppTest

import db
import source
from authfixture import ready_admin, sign_in, use_fixture_results, use_temp_store

S3 = "s3://bench/results.db"


@pytest.fixture(autouse=True)
def results(monkeypatch, tmp_path):
    use_temp_store(monkeypatch, tmp_path)
    return use_fixture_results(monkeypatch, tmp_path)


def _app():
    at = sign_in(AppTest.from_file("../app.py"), ready_admin())
    at.run(timeout=30)
    assert not at.exception
    return at


def test_a_missing_local_database_is_named(monkeypatch, tmp_path):
    missing = str(tmp_path / "nowhere" / "results.db")
    monkeypatch.setattr(db, "RESULTS_DB_PATH", missing)
    at = _app()
    assert [e.value for e in at.error] == [
        f"Results database not found at {missing}. "
        "In a container, mount its directory at /data."
    ]
    assert [t.value for t in at.title] == []


def test_an_unreachable_s3_object_is_named(monkeypatch):
    monkeypatch.setattr(db, "RESULTS_DB_PATH", S3)

    def unreachable(location):
        raise source.SourceError("NoSuchKey")

    monkeypatch.setattr(source, "local_path", unreachable)
    at = _app()
    assert [e.value for e in at.error] == [
        f"Could not load the results database from {S3}: NoSuchKey"
    ]
    assert [t.value for t in at.title] == []


def test_a_failed_refresh_warns_and_keeps_the_pages(monkeypatch, results):
    monkeypatch.setattr(db, "RESULTS_DB_PATH", S3)
    monkeypatch.setattr(source, "local_path", lambda location: str(results))
    monkeypatch.setattr(
        source, "status",
        lambda location: source.SourceStatus("2026-12-17 10:00:00 UTC", "timeout"),
    )
    at = _app()
    assert ("Refresh failed: timeout. Showing data fetched 2026-12-17 10:00:00 UTC."
            in [w.value for w in at.warning])
    assert [t.value for t in at.title] == ["Histograms"]


def test_refresh_refetches_the_configured_location(monkeypatch):
    calls = []

    def record(location):
        calls.append(location)
        return source.RefreshResult("unchanged")

    monkeypatch.setattr(source, "refresh", record)
    at = AppTest.from_file("../views/histograms.py")
    at.run(timeout=30)
    at.button(key="filter_refresh").click().run(timeout=30)
    assert not at.exception
    assert calls == [db.RESULTS_DB_PATH]
```

Run: `~/.venv/bin/python -m pytest -v tests/test_login_app.py tests/test_datasource_app.py`
Expected: the four new tests FAIL (no banner rendered; `calls == []`).

- [ ] **Step 4: Implement**

Append to `gate.py` (and add `import os`, `import db`, `import source` to its imports):

```python
def require_data_source():
    """Stop with a named error when the results database cannot be had, and
    warn when an S3 refresh failed and the pages show an older copy.

    The warning state is per process, so every viewer sees it -- which is
    accurate: every viewer is looking at the same stale copy.
    """
    location = db.RESULTS_DB_PATH
    if source.is_s3(location):
        try:
            source.local_path(location)
        except source.SourceError as exc:
            st.error(f"Could not load the results database from {location}: {exc}")
            st.stop()
        status = source.status(location)
        if status.last_error:
            st.warning(
                f"Refresh failed: {status.last_error}. "
                f"Showing data fetched {status.fetched_at}."
            )
    elif not os.path.exists(location):
        st.error(
            f"Results database not found at {location}. "
            "In a container, mount its directory at /data."
        )
        st.stop()
```

In `app.py`, after `gate.account_menu(user)`:

```python
# After the menu, so a user facing a broken data source can still log out.
gate.require_data_source()
```

In `filters.py`, add `import source` to the imports and change the Refresh handler to:

```python
    elif name == "refresh":
        if st.button("Refresh", key="filter_refresh"):
            # Re-fetch an S3 location (a local path is a no-op), then drop the
            # cached query results and rerun, so app.py's data-source check
            # shows the outcome -- including a failed refresh -- at the top.
            source.refresh(db.RESULTS_DB_PATH)
            st.cache_data.clear()
            st.rerun()
```

- [ ] **Step 5: Run the tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_login_app.py tests/test_datasource_app.py tests/test_db.py`
Expected: PASS.

- [ ] **Step 6: `make check`, full suite**

`make check` → exit 0. Full suite against a snapshot → no new failures against the baseline.

- [ ] **Step 7: Manual check against a real S3-compatible store (optional, if the user has one)**

Ask the user whether they have a bucket to try. If so: `RESULTS_DB_PATH=s3://<bucket>/<key> AWS_ENDPOINT_URL=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... make serve`, sign in, pick a partition and benchmark, click Refresh. Otherwise skip: CI's `s3.sh` (Task 9) covers the path end to end.

- [ ] **Step 8: Commit**

```bash
git add db.py filters.py gate.py app.py tests/test_db.py tests/test_datasource_app.py
git commit -m "feat: read results.db through source.py and re-fetch it on Refresh" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: The Users page

**Files:**
- Create: `views/users.py`, `tests/test_users_app.py`
- Modify: `gate.py` (`require_admin`), `app.py` (Users page for admins), `Makefile` (`SOURCES`)

**Interfaces:**
- Consumes: `auth.list_users`, `create_user`, `set_role`, `reset_password`, `delete_user`, `ROLES`, `AuthError`; `gate.current_user`.
- Produces: `gate.require_admin() -> auth.User` (error text `"Only an admin can manage users."`). Widget keys: `new_username`, `new_role`, `new_password`, `new_must_change`, `create_user_submit`, `manage_user`, `manage_role_<id>`, `manage_save_role_<id>`, `manage_password_<id>`, `manage_reset_<id>`, `manage_confirm_<id>`, `manage_delete_<id>`.

- [ ] **Step 1: Failing tests**

Create `tests/test_users_app.py`:

```python
"""AppTest coverage for the admin-only Users page."""
import pytest
from streamlit.testing.v1 import AppTest

import auth
from authfixture import (ready_admin, ready_viewer, sign_in, use_fixture_results,
                         use_temp_store)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    use_temp_store(monkeypatch, tmp_path)
    use_fixture_results(monkeypatch, tmp_path)


def _run(at):
    at.run(timeout=30)
    assert not at.exception
    return at


def _users_page(user):
    at = _run(sign_in(AppTest.from_file("../app.py"), user))
    return _run(at.switch_page("views/users.py"))


def _click(at, key):
    at.button(key=key).click().run(timeout=30)
    assert not at.exception
    return at


def _other(username="bob", role="viewer"):
    return auth.create_user(username, "bob-pass-12", role, created_by="admin",
                            must_change=False)


def test_an_admin_sees_the_users_page():
    at = _users_page(ready_admin())
    assert [t.value for t in at.title] == ["Users"]
    assert list(at.dataframe[0].value["Username"]) == ["admin"]


def test_a_viewer_has_no_users_page_in_the_navigation():
    # switch_page to a page app.py did not register falls back to the default.
    at = _users_page(ready_viewer())
    assert [t.value for t in at.title] == ["Histograms"]


def test_a_viewer_reaching_the_page_directly_is_refused():
    at = _run(sign_in(AppTest.from_file("../views/users.py"), ready_viewer()))
    assert [e.value for e in at.error] == ["Only an admin can manage users."]
    assert [t.value for t in at.title] == []


def test_an_admin_creates_a_user():
    at = _users_page(ready_admin())
    at.text_input(key="new_username").input("Alice")
    at.text_input(key="new_password").input("alice-pass-1")
    at = _click(at, "create_user_submit")
    assert "Created alice (viewer)." in [s.value for s in at.success]
    alice = next(u for u in auth.list_users() if u.username == "alice")
    assert (alice.role, alice.created_by, alice.must_change) == ("viewer", "admin", True)


def test_a_refused_creation_says_why():
    at = _users_page(ready_admin())
    at.text_input(key="new_username").input("x")
    at.text_input(key="new_password").input("alice-pass-1")
    at = _click(at, "create_user_submit")
    assert len(at.error) == 1
    assert at.error[0].value.startswith("Username must be")


def test_your_own_account_is_not_offered_for_management():
    admin = ready_admin()
    _other()
    at = _users_page(admin)
    assert at.selectbox(key="manage_user").options == ["bob"]


def test_an_admin_changes_a_role():
    admin = ready_admin()
    bob = _other()
    at = _users_page(admin)
    at.selectbox(key="manage_user").select("bob").run(timeout=30)
    assert at.selectbox(key="manage_user").value == "bob"
    at.radio(key=f"manage_role_{bob.id}").set_value("admin")
    _click(at, f"manage_save_role_{bob.id}")
    assert auth.get_user(bob.id).role == "admin"


def test_an_admin_resets_a_password():
    admin = ready_admin()
    bob = _other()
    at = _users_page(admin)
    at.selectbox(key="manage_user").select("bob").run(timeout=30)
    at.text_input(key=f"manage_password_{bob.id}").input("bob-fresh-pass")
    _click(at, f"manage_reset_{bob.id}")
    assert auth.authenticate("bob", "bob-fresh-pass").must_change is True


def test_deleting_needs_a_confirmation():
    admin = ready_admin()
    bob = _other()
    at = _users_page(admin)
    at.selectbox(key="manage_user").select("bob").run(timeout=30)
    assert at.button(key=f"manage_delete_{bob.id}").disabled
    at.checkbox(key=f"manage_confirm_{bob.id}").check().run(timeout=30)
    _click(at, f"manage_delete_{bob.id}")
    assert auth.get_user(bob.id) is None
```

Run: `~/.venv/bin/python -m pytest -v tests/test_users_app.py`
Expected: FAIL — `test_an_admin_sees_the_users_page` gets title `Histograms` (no Users page registered); the direct-access test fails on the missing file.

- [ ] **Step 2: `gate.require_admin`**

Append to `gate.py`:

```python
def require_admin():
    """The signed-in admin, or an error and a stopped run. The Users page
    calls this itself, so reaching it by URL as a viewer gets nothing."""
    user = current_user()
    if user is None or user.role != "admin":
        st.error("Only an admin can manage users.")
        st.stop()
    return user
```

- [ ] **Step 3: Write `views/users.py`**

```python
"""Admin-only account management. app.py registers this page for admins only,
and require_admin re-checks, so a viewer reaching it by URL is refused.

Every rule -- who may do what, the last-admin and own-account guards -- is
enforced in auth.py; the page only reports what auth refuses. Your own account
is not offered here: change your own password from the account menu.
"""
import pandas as pd
import streamlit as st

import auth
import gate

FLASH_KEY = "users_flash"

admin = gate.require_admin()

st.title("Users")

flash = st.session_state.pop(FLASH_KEY, None)
if flash:
    st.success(flash)


def _done(message):
    st.session_state[FLASH_KEY] = message
    st.rerun()


users = auth.list_users()
st.dataframe(
    pd.DataFrame(
        [
            {
                "Username": u.username,
                "Role": u.role,
                "Created": u.created_at,
                "Created by": u.created_by or "",
                "Last login": u.last_login_at or "",
                "Locked until": u.locked_until or "",
            }
            for u in users
        ],
        columns=["Username", "Role", "Created", "Created by", "Last login", "Locked until"],
    ),
    hide_index=True,
)

st.subheader("Create user")
with st.form("create_user_form", clear_on_submit=True):
    username = st.text_input("Username", key="new_username")
    role = st.selectbox("Role", auth.ROLES, index=auth.ROLES.index("viewer"), key="new_role")
    password = st.text_input("Initial password", type="password", key="new_password")
    must_change = st.checkbox("Must change password at first sign-in", value=True,
                              key="new_must_change")
    submitted = st.form_submit_button("Create user", key="create_user_submit")
if submitted:
    try:
        created = auth.create_user(username, password, role, created_by=admin.username,
                                   must_change=must_change)
    except auth.AuthError as exc:
        st.error(str(exc))
    else:
        _done(f"Created {created.username} ({created.role}).")

st.subheader("Manage a user")
others = {u.username: u for u in users if u.id != admin.id}
if not others:
    st.info("No other accounts yet.")
else:
    name = st.selectbox("User", list(others), index=None, placeholder="Choose a user",
                        key="manage_user")
    if name:
        target = others[name]

        new_role = st.radio("Role", auth.ROLES, index=auth.ROLES.index(target.role),
                            horizontal=True, key=f"manage_role_{target.id}")
        if st.button("Save role", key=f"manage_save_role_{target.id}"):
            try:
                auth.set_role(admin.id, target.id, new_role)
            except auth.AuthError as exc:
                st.error(str(exc))
            else:
                _done(f"{target.username} is now {new_role}.")

        new_password = st.text_input(
            "New password", type="password", key=f"manage_password_{target.id}",
            help="They must change it at their next sign-in.",
        )
        if st.button("Reset password", key=f"manage_reset_{target.id}"):
            try:
                auth.reset_password(admin.id, target.id, new_password)
            except auth.AuthError as exc:
                st.error(str(exc))
            else:
                _done(f"Password reset for {target.username}.")

        confirm = st.checkbox(f"Yes, delete {target.username}",
                              key=f"manage_confirm_{target.id}")
        if st.button("Delete user", disabled=not confirm, key=f"manage_delete_{target.id}"):
            try:
                auth.delete_user(admin.id, target.id)
            except auth.AuthError as exc:
                st.error(str(exc))
            else:
                # The deleted name must not stay selected on the next run.
                del st.session_state["manage_user"]
                _done(f"Deleted {target.username}.")
```

- [ ] **Step 4: Register it for admins in `app.py`**

After the `pages = [...]` list and before `pg = st.navigation(...)`:

```python
# Only admins get the account page. views/users.py re-checks the role itself,
# so reaching it by URL as a viewer shows an error rather than the page.
if user.role == "admin":
    pages.append(st.Page("views/users.py", title="Users"))
```

- [ ] **Step 5: Run the tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_login_app.py tests/test_users_app.py`
Expected: PASS.

If `test_deleting_needs_a_confirmation` fails with a `StreamlitAPIException` from `del st.session_state["manage_user"]` (a widget key deleted after its widget was drawn), defer the reset to the next run instead:
1. Replace `del st.session_state["manage_user"]` with `st.session_state["users_reset_selection"] = True`.
2. Directly above `st.subheader("Manage a user")`, add:
   ```python
   if st.session_state.pop("users_reset_selection", False):
       st.session_state.pop("manage_user", None)
   ```
Re-run until PASS.

- [ ] **Step 6: `make check`, full suite**

Add `views/users.py` to `SOURCES`. `make check` → exit 0; full suite against a snapshot → no new failures.

- [ ] **Step 7: Commit**

```bash
git add views/users.py gate.py app.py Makefile tests/test_users_app.py
git commit -m "feat: add an admin-only Users page to create and manage accounts" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: `preflight.py`

**Files:**
- Create: `preflight.py`, `tests/test_preflight.py`
- Modify: `Makefile` (`SOURCES`)

**Interfaces:**
- Consumes: `auth.ensure_admin`, `source.local_path`, `source.SourceError`, `config.USERS_DB_PATH`, `config.RESULTS_DB_PATH`.
- Produces: `preflight.main() -> int` (0 or 1). Stderr lines (exact prefixes): `preflight: account store {path} unusable: `, `preflight: results database {location}: `, `preflight: results database not found at {path}; mount its directory at /data`, `preflight: results database {path} unreadable: `. Success prints `preflight: ok ({location})` to stdout.

- [ ] **Step 1: Failing tests**

Create `tests/test_preflight.py`:

```python
"""preflight.main(): the container's start-up check."""
import duckdb
import pytest

import auth
import config
import preflight
import source
from authfixture import write_fixture


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    results = tmp_path / "data" / "results.db"
    write_fixture(results)
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(results))
    monkeypatch.setattr(config, "USERS_DB_PATH", str(tmp_path / "state" / "users.db"))
    (tmp_path / "state").mkdir()
    return tmp_path


def test_a_ready_container_passes_and_is_seeded(capsys):
    assert preflight.main() == 0
    assert "preflight: ok" in capsys.readouterr().out
    assert [u.username for u in auth.list_users()] == ["admin"]


def test_a_missing_results_database_fails(monkeypatch, env, capsys):
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(env / "nowhere" / "results.db"))
    assert preflight.main() == 1
    assert "results database not found at" in capsys.readouterr().err


def test_an_unwritable_account_store_fails(monkeypatch, env, capsys):
    monkeypatch.setattr(config, "USERS_DB_PATH", str(env / "no-such-dir" / "users.db"))
    assert preflight.main() == 1
    assert "account store" in capsys.readouterr().err


def test_a_file_without_a_results_table_fails(monkeypatch, env, capsys):
    other = env / "other.db"
    duckdb.connect(str(other)).execute("CREATE TABLE something (x INTEGER)").close()
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(other))
    assert preflight.main() == 1
    assert "unreadable" in capsys.readouterr().err


def test_an_unreachable_s3_object_fails_naming_it(monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DB_PATH", "s3://bench/results.db")

    def unreachable(location):
        raise source.SourceError("NoSuchKey")

    monkeypatch.setattr(source, "local_path", unreachable)
    assert preflight.main() == 1
    assert "s3://bench/results.db: NoSuchKey" in capsys.readouterr().err
```

Run: `~/.venv/bin/python -m pytest -v tests/test_preflight.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'preflight'`.

- [ ] **Step 2: Write `preflight.py`**

```python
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
```

- [ ] **Step 3: Run the tests**

Run: `~/.venv/bin/python -m pytest -v tests/test_preflight.py`
Expected: PASS (5 tests).

- [ ] **Step 4: `make check`**

Add `preflight.py` to `SOURCES`; `make check` → exit 0.

- [ ] **Step 5: Commit**

```bash
git add preflight.py Makefile tests/test_preflight.py
git commit -m "feat: add a start-up preflight for the account store and results database" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: The container image

No Docker or Apptainer on the development machine: this task verifies what can be verified locally (syntax, the health probe, the `.dockerignore`), and Task 9's CI builds and runs the image.

**Files:**
- Create: `Dockerfile`, `.dockerignore`, `compose.yaml`, `docker/entrypoint.sh`, `docker/healthcheck.py`, `tests/test_healthcheck.py`
- Modify: `Makefile` (`SOURCES`, `image` target)

**Interfaces:**
- Produces: `docker/healthcheck.py` — `health_url() -> str`, `probe(url) -> bool`, `main(argv) -> int`; CLI `python docker/healthcheck.py [--wait SECONDS]`. The image `ENTRYPOINT` is `/app/docker/entrypoint.sh`; ports `8501`; volumes `/data` (read-only) and `/state` (writable).

- [ ] **Step 1: Failing health-probe tests**

Create `tests/test_healthcheck.py`:

```python
"""docker/healthcheck.py against a throwaway local HTTP server.

The server answers 200 only when the request carries Accept-Encoding: gzip --
the header that makes the probe catch the starlette gzip regression (see
requirements.txt) -- so a probe that dropped it would fail here.
"""
import http.server
import runpy
import threading
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "docker" / "healthcheck.py"
healthcheck = runpy.run_path(str(_SCRIPT))


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        gzip = "gzip" in self.headers.get("Accept-Encoding", "")
        expected = {"/_stcore/health", "/dash/_stcore/health"}
        self.send_response(200 if gzip and self.path in expected else 500)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", str(httpd.server_port))
    monkeypatch.delenv("STREAMLIT_SERVER_BASE_URL_PATH", raising=False)
    yield httpd
    httpd.shutdown()


def test_the_url_follows_port_and_base_path(monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "8601")
    monkeypatch.setenv("STREAMLIT_SERVER_BASE_URL_PATH", "/dash/")
    assert healthcheck["health_url"]() == "http://127.0.0.1:8601/dash/_stcore/health"


def test_a_healthy_server_passes(server):
    assert healthcheck["main"]([]) == 0


def test_a_base_path_is_probed_under_it(server, monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_BASE_URL_PATH", "dash")
    assert healthcheck["main"]([]) == 0


def test_nothing_listening_fails(monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "1")
    assert healthcheck["main"]([]) == 1
    assert healthcheck["main"](["--wait", "1"]) == 1
```

Run: `~/.venv/bin/python -m pytest -v tests/test_healthcheck.py`
Expected: FAIL — `FileNotFoundError` for `docker/healthcheck.py`.

- [ ] **Step 2: Write `docker/healthcheck.py`**

```python
"""Container health probe, and a wait-until-healthy helper for CI.

The same request as `make smoke`: GET /_stcore/health with Accept-Encoding:
gzip. The header matters -- Streamlit's gzip middleware only runs on requests
that send it, and a starlette incompatibility there (see requirements.txt)
returns HTTP 500 to every browser while a header-less probe still sees 200.

Usage: python healthcheck.py              # one probe; exit 0 when healthy
       python healthcheck.py --wait 90    # probe every second for up to 90 s
"""
import os
import sys
import time
import urllib.error
import urllib.request


def health_url():
    port = os.environ.get("STREAMLIT_SERVER_PORT", "8501")
    base = os.environ.get("STREAMLIT_SERVER_BASE_URL_PATH", "").strip("/")
    prefix = f"/{base}" if base else ""
    return f"http://127.0.0.1:{port}{prefix}/_stcore/health"


def probe(url):
    request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(request, timeout=4) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def main(argv):
    url = health_url()
    if len(argv) == 2 and argv[0] == "--wait":
        deadline = time.monotonic() + float(argv[1])
        while time.monotonic() < deadline:
            if probe(url):
                return 0
            time.sleep(1)
        print(f"healthcheck: no HTTP 200 from {url} within {argv[1]} s", file=sys.stderr)
        return 1
    return 0 if probe(url) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

Run: `~/.venv/bin/python -m pytest -v tests/test_healthcheck.py`
Expected: PASS (4 tests).

- [ ] **Step 3: Write `docker/entrypoint.sh`**

```sh
#!/bin/sh
# Entrypoint for Docker and Apptainer alike.
#
# Defaults are applied here, only when unset, rather than as image ENV:
# Apptainer lets an image's ENV override the caller's environment, which would
# silently ignore a RESULTS_DB_PATH the user exported.
#
# The cd matters under Apptainer, which starts in the caller's $PWD rather than
# the image's WORKDIR; without it neither app.py nor .streamlit/config.toml is
# found.
set -eu

: "${RESULTS_DB_PATH:=/data/results.db}"
: "${USERS_DB_PATH:=/state/users.db}"
export RESULTS_DB_PATH USERS_DB_PATH

# An arbitrary --user under Docker has no home, and a read-only root
# filesystem has no writable one; Streamlit wants somewhere to write.
if [ ! -w "${HOME:-/}" ]; then
    export HOME=/tmp
fi

cd /app
python preflight.py
exec python -m streamlit run app.py "$@"
```

Run: `chmod 0755 docker/entrypoint.sh && sh -n docker/entrypoint.sh && echo syntax-ok`
Expected: `syntax-ok`.

- [ ] **Step 4: Write `.dockerignore`**

```
# Nothing but the app reaches the image. Databases in particular never do --
# not results.db, not users.db, not a fixture.
*.db
*.db-wal
*.db-shm
*.duckdb
.git
.github
.superpowers
.pytest_cache
.venv
venv
__pycache__
docs
scripts
tests
conftest.py
compose.yaml
```

- [ ] **Step 5: Write the `Dockerfile`**

```dockerfile
# syntax=docker/dockerfile:1
# One image for Docker and Apptainer. It holds the app only: results.db is
# mounted at /data or fetched from S3, and the account store lives on the
# writable /state volume. See README, Deployment.
FROM python:3.12-slim-bookworm

# Nothing is written into the image at runtime (Apptainer mounts it
# read-only), and no inotify watches are taken on shared HPC nodes.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
COPY views/ views/
COPY .streamlit/ .streamlit/
COPY docker/ docker/

# Apptainer ignores USER and runs as the calling user, which is fine:
# everything under /app is world-readable.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app \
 && mkdir -p /data /state \
 && chown 10001:10001 /state \
 && chmod 0755 /app/docker/entrypoint.sh

USER 10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "/app/docker/healthcheck.py"]

LABEL org.opencontainers.image.source="https://github.com/adityauj/clusterbench-dashboard-poc" \
      org.opencontainers.image.title="clusterbench-dashboard" \
      org.opencontainers.image.description="HPC benchmark regression dashboard" \
      org.opencontainers.image.licenses="MIT"

ENTRYPOINT ["/app/docker/entrypoint.sh"]
```

- [ ] **Step 6: Write `compose.yaml`**

```yaml
# Example deployment. Mount the directory holding results.db, not the file:
# a single-file bind mount pins the inode, and a collector that replaces the
# file by rename would leave the container reading the old one forever.
services:
  dashboard:
    image: ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0
    ports:
      - "8501:8501"
    volumes:
      - /srv/clusterbench:/data:ro
      - state:/state
    environment:
      # Read only when the account store has no admin yet.
      ADMIN_INITIAL_PASSWORD: ${ADMIN_INITIAL_PASSWORD:-Admin123}
    restart: unless-stopped

volumes:
  # Holds users.db. Without it, accounts reset on every restart.
  state:
```

- [ ] **Step 7: Makefile**

Add `docker/healthcheck.py` to `SOURCES`. Add `image` to `.PHONY` and this target after `smoke`:

```make
image: ## Build the container image locally (needs docker)
	docker build -t clusterbench-dashboard:dev .
```

Run: `make check` → exit 0.

- [ ] **Step 8: Check what the image would copy**

Run: `git ls-files '*.py' | grep -v '/' | sort` and confirm the list is the root modules plus `conftest.py` (excluded by `.dockerignore`), and that no `*.db` file is tracked: `git ls-files | grep -E '\.(db|duckdb)$' || echo none` → `none`.

- [ ] **Step 9: Commit**

```bash
git add Dockerfile .dockerignore compose.yaml docker/entrypoint.sh docker/healthcheck.py Makefile tests/test_healthcheck.py
git commit -m "feat: add the container image, entrypoint and health probe" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: CI — DB-free tests and container checks

**Files:**
- Create: `.github/workflows/ci.yml`, `scripts/ci/smoke.sh`, `scripts/ci/preflight-failures.sh`, `scripts/ci/s3.sh`, `scripts/ci/apptainer.sh`
- Modify: `Makefile` (`test-nodb`)

**Interfaces:**
- Consumes: `scripts/make_fixture_db.py`, `docker/healthcheck.py --wait`, preflight's stderr lines (Task 7).
- Produces: `make test-nodb`; each `scripts/ci/*.sh IMAGE` exits 0 on success. `smoke.sh` is reused by Task 10.

- [ ] **Step 1: `make test-nodb`**

Add to `Makefile` (and to `.PHONY`):

```make
# The suites that need no results.db: what CI runs, since the real database is
# never committed. test_login_app.py goes first so that app.py, not a page
# script, is the first to import filters -- see README "Known gaps" on
# views/health.py shadowing health.py.
NODB_TESTS := tests/test_login_app.py tests/test_datasource_app.py tests/test_users_app.py \
              tests/test_auth.py tests/test_source.py tests/test_preflight.py \
              tests/test_healthcheck.py tests/test_config.py tests/test_db.py \
              tests/test_stats.py tests/test_charts.py tests/test_timeline_chart.py \
              tests/test_pairs.py tests/test_metrics.py tests/test_filters.py \
              tests/test_health.py tests/test_export.py

test-nodb: ## Run the suites that need no results.db (what CI runs)
	$(PY) -m pytest -v $(NODB_TESTS)
```

- [ ] **Step 2: Prove they need no database**

Run the list from a clean export of the committed tree — `git archive` carries no ignored file, so there is no `results.db` for a stray read to find:

```bash
WORK=$(mktemp -d) && git archive HEAD | tar -x -C "$WORK" \
  && (cd "$WORK" && make test-nodb PY="$HOME/.venv/bin/python")
```

(Commit the Makefile change first, or the export lacks `test-nodb`: run `git add Makefile && git commit -m "build: add make test-nodb" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"` before this step, and drop `Makefile` from the Step 8 `git add`.)
Expected: all PASS. Any suite that fails because it reads `results.db` is removed from `NODB_TESTS` and named in the commit message.

- [ ] **Step 3: `scripts/ci/smoke.sh`**

```bash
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

python - "$WORK/state/users.db" <<'EOF'
import sqlite3
import sys

rows = sqlite3.connect(sys.argv[1]).execute(
    "SELECT username, role, must_change FROM users"
).fetchall()
assert rows == [("admin", "admin", 1)], rows
print("smoke OK: healthy over gzip, account store seeded")
EOF
```

- [ ] **Step 4: `scripts/ci/preflight-failures.sh`**

```bash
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
```

- [ ] **Step 5: `scripts/ci/s3.sh`**

```bash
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
AWS_ENDPOINT_URL=http://127.0.0.1:5000 python - "$WORK/results.db" <<'EOF'
import sys

import boto3

s3 = boto3.client("s3")
s3.create_bucket(Bucket="bench")
s3.upload_file(sys.argv[1], "bench", "exports/results.db")
EOF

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
```

If the `motoserver/moto:5.2.7` tag does not exist on Docker Hub, use the newest `5.x` tag listed at `https://hub.docker.com/r/motoserver/moto/tags` and say so in the commit message.

- [ ] **Step 6: `scripts/ci/apptainer.sh`**

```bash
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
```

Run: `chmod 0755 scripts/ci/*.sh && for f in scripts/ci/*.sh; do bash -n "$f" && echo "$f ok"; done`
Expected: four `ok` lines.

- [ ] **Step 7: `.github/workflows/ci.yml`**

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  tests:
    name: DB-free tests
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install -r requirements-dev.txt
      # results.db is never committed, so CI runs only the suites that need
      # no real data. `make test` against the real database stays local.
      - run: make check test-nodb PY=python

  container:
    name: Image, smoke, S3 and Apptainer
    runs-on: ubuntu-24.04
    needs: tests
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install -r requirements.txt
      - run: docker build -t cbdash:ci .
      - run: scripts/ci/smoke.sh cbdash:ci
      - run: scripts/ci/preflight-failures.sh cbdash:ci
      - run: scripts/ci/s3.sh cbdash:ci
      - uses: eWaterCycle/setup-apptainer@v2
      - run: scripts/ci/apptainer.sh cbdash:ci
```

Validate the YAML parses: `~/.venv/bin/python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml')); print('yaml ok')"` (PyYAML ships with Streamlit's dependencies; if `import yaml` fails, skip this check and say so).

- [ ] **Step 8: Commit, then hand the push to the user**

```bash
git add Makefile .github/workflows/ci.yml scripts/ci/smoke.sh scripts/ci/preflight-failures.sh scripts/ci/s3.sh scripts/ci/apptainer.sh
git commit -m "ci: run the DB-free suites and test the image under Docker, S3 and Apptainer" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

HUMAN CHECKPOINT: ask the user to run `git push -u origin feat/container-s3-login` and open the Actions tab (or `gh run watch`). Read the run with `gh run view --log-failed` and fix failures on the branch, one commit per fix, until both jobs are green. Do not continue to Task 10 before that.

---

### Task 10: Release workflow

**Files:**
- Create: `.github/workflows/release.yml`

**Interfaces:**
- Consumes: `scripts/ci/smoke.sh` (Task 9).
- Produces: on a `v*` tag, `ghcr.io/adityauj/clusterbench-dashboard-poc:{X.Y.Z, X.Y, latest}` for `linux/amd64` and `linux/arm64`.

- [ ] **Step 1: Write `.github/workflows/release.yml`**

```yaml
name: release

on:
  push:
    tags: ["v*"]

permissions:
  contents: read
  packages: write

jobs:
  publish:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install -r requirements.txt
      - uses: docker/setup-qemu-action@v3
      - uses: docker/setup-buildx-action@v3
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - id: meta
        uses: docker/metadata-action@v5
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=semver,pattern={{version}}
            type=semver,pattern={{major}}.{{minor}}
            type=raw,value=latest
      # Smoke-test the amd64 build before anything is pushed.
      - uses: docker/build-push-action@v6
        with:
          context: .
          platforms: linux/amd64
          load: true
          tags: cbdash:release-smoke
      - run: scripts/ci/smoke.sh cbdash:release-smoke
      - uses: docker/build-push-action@v6
        with:
          context: .
          platforms: linux/amd64,linux/arm64
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
```

Validate: `~/.venv/bin/python -c "import yaml; yaml.safe_load(open('.github/workflows/release.yml')); print('yaml ok')"`

- [ ] **Step 2: Commit**

```bash
git add .github/workflows/release.yml
git commit -m "ci: publish the image to ghcr.io on a version tag" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

The first release (`git tag v0.1.0 && git push origin v0.1.0`) is the user's step, after the branch is merged. Tell them that afterwards the package's visibility must be set to public once, under the repository's Packages → Package settings.

---

### Task 11: README

**Files:**
- Modify: `README.md`

Every replacement below names the exact current text. Keep the README's voice: full sentences, the reason given with each rule.

- [ ] **Step 1: Requirements**

Replace

````
```bash
make install    # installs the pinned dependencies into $(VENV)
```
````

with

````
```bash
make install    # installs requirements-dev.txt into $(VENV)
```

`requirements.txt` holds what the app needs at runtime, and is all the container image installs. `requirements-dev.txt` adds the test tools on top — `pytest`, and `moto` for a fake S3.
````

- [ ] **Step 2: Running — signing in**

After the line `Light is the default theme regardless of your OS preference; Streamlit's own Settings dialog can still override it per user.` add:

```

**Every page sits behind a login.** The first start creates one account, `admin` with the password `Admin123` (or `ADMIN_INITIAL_PASSWORD`, if set), and that account's first sign-in must set a new password before any page opens. Accounts live in `users.db` in the repo root — `USERS_DB_PATH` moves it — which the `*.db` rule in `.gitignore` already excludes: like every database here, it is never committed. See [Accounts](#accounts).
```

- [ ] **Step 3: Data — S3**

After the block

````
```bash
RESULTS_DB_PATH=/path/to/other.db make serve
```
````

add

```

`RESULTS_DB_PATH` may also name an S3 object, `s3://bucket/key`, on AWS or any S3-compatible store (MinIO, Ceph RGW). The app downloads it into `RESULTS_CACHE_DIR` and reads the local copy; see [Deployment](#deployment) for credentials and for when a new version is picked up.
```

- [ ] **Step 4: New sections before `## Reading the charts`**

Insert immediately before the line `## Reading the charts`:

````markdown
## Accounts

Two roles. A **viewer** sees every dashboard page. An **admin** sees them too, plus a **Users** page, the only place accounts are made: list them, create one, change a role, reset a password, delete one. There is no self-registration.

- **The first admin is seeded**, once: when the account store holds no admin at all, the app creates `admin` with `ADMIN_INITIAL_PASSWORD` (default `Admin123`) and marks it must-change. That password is public — it is in this README — so the forced change is the protection, and setting `ADMIN_INITIAL_PASSWORD` before the first start removes even the window before it. A restart never re-seeds, so a changed password is never reset.
- **A password an admin sets is temporary.** Creating a user (by default) and resetting a password both force a change at that user's next sign-in. Passwords are at least 8 characters, hashed with `scrypt`.
- **Five wrong passwords lock an account for five minutes.** Every refused sign-in shows the same message, so the form never reveals which usernames exist.
- **There is always an admin.** An admin cannot change their own role or delete their own account, and the last admin can be neither demoted nor deleted. Your own password is changed from the account menu at the top right, not from the Users page.
- **A sign-in lasts `SESSION_TTL_HOURS` (default 8)**, across reloads and new tabs, through a `cbdash_session` cookie. The cookie holds a random token; the store holds only its hash. Logging out, changing or resetting a password, changing a role and deleting an account all end that user's sessions everywhere, and the change takes effect on their next click.

## Deployment

One image serves Docker hosts and HPC nodes (through Apptainer):

```
ghcr.io/adityauj/clusterbench-dashboard-poc:<version>
```

It holds the app only. The results database is mounted or fetched from S3, and the account store lives on a writable volume.

### Configuration

| Variable | Default (local) | Default (container) | Meaning |
|---|---|---|---|
| `RESULTS_DB_PATH` | `results.db` | `/data/results.db` | A local path, or `s3://bucket/key` |
| `RESULTS_CACHE_DIR` | system temp dir | `/tmp` | Where an S3 object is cached |
| `USERS_DB_PATH` | `users.db` | `/state/users.db` | The account store; must be writable and persistent |
| `ADMIN_INITIAL_PASSWORD` | `Admin123` | `Admin123` | The seeded admin's password; read only when no admin exists |
| `SESSION_TTL_HOURS` | `8` | `8` | How long a sign-in lasts |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_ENDPOINT_URL` | — | — | boto3's own; `AWS_ENDPOINT_URL` selects a non-AWS store. With no credentials, requests go unsigned (public buckets) |
| `STREAMLIT_SERVER_PORT`, `STREAMLIT_SERVER_ADDRESS`, `STREAMLIT_SERVER_BASE_URL_PATH` | Streamlit's | Streamlit's | Port, bind address, URL prefix behind a proxy |

The container defaults are filled in by the entrypoint only when a variable is unset, never baked into the image — Apptainer lets an image's environment override the caller's, which would silently ignore one you exported.

### Docker

```bash
docker run -d -p 8501:8501 \
    -v /srv/clusterbench:/data:ro \
    -v cbdash-state:/state \
    ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0
```

[compose.yaml](compose.yaml) is the same as a compose service.

### Apptainer

```bash
apptainer pull docker://ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0
mkdir -p ~/cbdash-state
apptainer run \
    --bind /srv/clusterbench:/data:ro \
    --bind ~/cbdash-state:/state \
    --env STREAMLIT_SERVER_ADDRESS=127.0.0.1 \
    --env STREAMLIT_SERVER_PORT=8601 \
    clusterbench-dashboard-poc_0.1.0.sif
```

Then reach it through an SSH tunnel: `ssh -L 8601:127.0.0.1:8601 <node>`.

### From S3

Drop the `/data` mount and name the object instead:

```bash
docker run -d -p 8501:8501 -v cbdash-state:/state \
    -e RESULTS_DB_PATH=s3://bench-exports/results.db \
    -e AWS_ACCESS_KEY_ID=... -e AWS_SECRET_ACCESS_KEY=... \
    -e AWS_ENDPOINT_URL=https://s3.example.org \
    ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0
```

**When new data shows up differs by source.** A local file is re-read when the five-minute query cache expires, as it always was. An S3 object is checked at start-up and when someone clicks **Refresh** — never on a timer. A check is one `HEAD` request: an unchanged object (same ETag) is not downloaded again, a changed one replaces the cached copy atomically. If a refresh fails, the pages keep showing the last copy under a warning naming the error and the time that copy was fetched.

### Volumes

- **Mount the directory, not the file.** A single-file bind mount pins the file's inode, and a collector that replaces `results.db` by rename would leave the container reading the old file forever.
- **Without a `/state` volume, accounts reset on every restart.** Under Apptainer the image is read-only, so `/state` must be bound or the container refuses to start. Prefer local disk for it: SQLite's locking is unreliable on some NFS mounts.
- **An arbitrary `--user` under Docker** needs a `/state` it can write; a named volume is owned by uid 10001, the image's own user.

### Start-up check

Before Streamlit starts, `preflight.py` checks that the account store is writable and seeded, that the results database exists or downloads, and that it opens read-only with a `results` table. If any of that fails, the container exits with one line naming the problem — `preflight: results database not found at /data/results.db; mount its directory at /data` — rather than serving a page that errors.

### Security

- **Change the seeded password first**, or set `ADMIN_INITIAL_PASSWORD` before the first start. The default is public.
- **Streamlit listens on every interface by default.** Inside a Docker container that is what port mapping needs; on a shared HPC node it exposes the login page to the whole cluster network. Bind `127.0.0.1` there and use an SSH tunnel.
- **On a Docker host, put it behind a TLS-terminating reverse proxy.** The session cookie is only marked `Secure` when the page is served over HTTPS.

### Releasing

Pushing a tag `vX.Y.Z` runs [.github/workflows/release.yml](.github/workflows/release.yml): it smoke-tests the amd64 build, then builds `linux/amd64` and `linux/arm64` and pushes `X.Y.Z`, `X.Y` and `latest` to `ghcr.io`. A new package starts private on GitHub; set it to public once, in the package's settings.

````

- [ ] **Step 5: Architecture**

Replace

```
app.py                  entry point; st.navigation(position="top") router
config.py               RESULTS_DB_PATH, env-var overridable
```

with

```
app.py                  entry point; the gate, then the st.navigation(position="top") router
config.py               every setting, each overridable by an environment variable
source.py               RESULTS_DB_PATH as a local file: passes a path through, downloads
                        and ETag-caches an s3:// object, re-checks it on Refresh
auth.py                 accounts, roles, scrypt hashes, lockout, sessions, the
                        admin guards; SQLite; no Streamlit
gate.py                 the Streamlit side of auth.py: login form, forced password
                        change, session cookie, account menu, data-source banners
preflight.py            the container's start-up check
```

and replace

```
  heatmap.py            the same pair rows as a matrix, one cell per link
```

with

```
  heatmap.py            the same pair rows as a matrix, one cell per link
  users.py              admin-only account management
docker/                 the image's entrypoint and health probe
scripts/                make_fixture_db.py, and the container checks CI runs (ci/)
```

- [ ] **Step 6: Tests**

Replace

```
make test        # 671 tests
make check       # byte-compile every source file
make all         # check, then test
make smoke       # boot the server and verify a browser-style (gzip) request
```

with

```
make test        # the full suite; the page tests read the real results.db
make test-nodb   # only the suites that need no results.db -- what CI runs
make check       # byte-compile every source file
make all         # check, then test
make smoke       # boot the server and verify a browser-style (gzip) request
make image       # build the container image locally (needs docker)
```

Then, immediately before the paragraph starting `One trap worth knowing before writing another page test:`, insert:

```
**What CI can run.** `results.db` is FAU data and is never committed, so GitHub CI runs `make test-nodb`: the pure unit tests, the query tests (which build their own fixture), and the suites written for the container work — `tests/test_source.py` (S3 through `moto`), `tests/test_auth.py`, `tests/test_login_app.py`, `tests/test_datasource_app.py`, `tests/test_users_app.py`, `tests/test_preflight.py`, `tests/test_healthcheck.py`. Those AppTests read a database generated by `scripts/make_fixture_db.py` into a temp directory and sign in through `tests/authfixture.py`, against a throwaway account store. Then CI builds the image and runs `scripts/ci/`: a smoke test with a read-only root filesystem and an arbitrary uid, two start-ups that must refuse, the same image reading from a fake S3 server, and the image converted to Apptainer and run with bind mounts. The full suite stays a local `make test`.

**What no test covers: the session cookie.** `AppTest` does not run component JavaScript. After changing `gate.py`, check by hand: sign in, reload, open a new tab — still signed in; log out, reload — signed out.

```

- [ ] **Step 7: Known gaps**

Immediately before the line `## License`, add (as the last bullet of the list):

```
- **The session cookie is not `HttpOnly`.** Streamlit can read cookies but not set them, so the cookie is written by a few lines of JavaScript, and a cookie written from JavaScript cannot be `HttpOnly`. The token is opaque, expires, and is revoked server-side on every account change; the only raw HTML the app renders is its own CSS.

```

- [ ] **Step 8: Check the anchors**

Run: `grep -n "^## Accounts\|^## Deployment\|(#accounts)\|(#deployment)" README.md`
Expected: both headings present and every link pointing at one of them.

- [ ] **Step 9: Commit**

```bash
git add README.md
git commit -m "docs: describe accounts, deployment, S3 and the CI checks" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Final verification

- [ ] **Step 1: Full local suite** against a snapshot (Global Constraints). Expected: baseline passes + all new tests; no new failures.
- [ ] **Step 2: `make check` and `make smoke`.** Expected: `smoke OK: HTTP 200 for a gzip-accepting request`. (`make smoke` runs `streamlit run app.py` — the health endpoint does not run the script, so the login gate does not affect it.)
- [ ] **Step 3: No database tracked:** `git ls-files | grep -E '\.(db|duckdb)(-wal|-shm)?$' || echo none` → `none`.
- [ ] **Step 4: HUMAN CHECKPOINT — browser.** Ask the user to run `make serve` with a fresh store (`USERS_DB_PATH=$(mktemp -d)/users.db make serve`) and check: sign in as `admin` / `Admin123` → forced change → pages; reload and new tab stay signed in; the Users page creates a viewer; that viewer, signed in from a private window, has no Users page; Log out → reload stays signed out.
- [ ] **Step 5: Hand over.** Report: commits on `feat/container-s3-login`, CI status, the user's remaining steps (push, merge, tag `v0.1.0`, make the ghcr package public).
