# Container image, S3 data source and login — design

Date: 2026-12-17
Status: approved in brainstorming, awaiting spec review

## Goal

Let anyone deploy the dashboard by pulling one published image, on a Docker
host or on an HPC node through Apptainer, while `make serve` keeps working
unchanged for local development. Three pieces, built in this order:

1. **Data source** — `RESULTS_DB_PATH` accepts an `s3://bucket/key` URI as
   well as a local path.
2. **Login** — local accounts with two roles, `admin` and `viewer`, kept in a
   SQLite database. Only an admin creates accounts, from the GUI.
3. **Container and release** — one OCI image on `ghcr.io`, built and
   smoke-tested in GitHub Actions, published on a version tag.

The container comes last so the first published image already requires a
login. Publishing an image that serves FAU benchmark data to anyone who can
reach the port was the outcome to avoid.

## Decisions already made

| Question | Decision |
|---|---|
| Where it runs | Docker hosts and Apptainer on HPC nodes, from the same OCI image |
| How data reaches it | User supplies it: a mounted file or an S3 object. No data in the image, no demo DB |
| S3 client | boto3, downloading to a local cache file. DuckDB always reads a local file |
| S3 freshness | Fetched at startup and on the Refresh button. No periodic polling |
| Login | In-app, two roles, SQLite user store, admin-only account creation |
| Login persistence | A session cookie that survives a browser reload |
| Registry | GitHub Container Registry, `ghcr.io/adityauj/clusterbench-dashboard-poc` |
| Spec layout | One spec, three parts, one phased plan |
| Database files in git | Never committed: not `results.db`, not `users.db`, not a test or CI fixture. Fixtures are generated at test or CI time, into a temp directory |

## Configuration reference

| Variable | Default (local) | Default (container) | Meaning |
|---|---|---|---|
| `RESULTS_DB_PATH` | `results.db` | `/data/results.db` | Local path, or `s3://bucket/key` |
| `RESULTS_CACHE_DIR` | system temp dir | system temp dir (`/tmp`) | Where an S3 object is cached |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_ENDPOINT_URL` | unset | unset | boto3's standard chain. `AWS_ENDPOINT_URL` selects MinIO, Ceph RGW or any S3-compatible store |
| `USERS_DB_PATH` | `users.db` | `/state/users.db` | SQLite account store. Must be writable and persistent |
| `ADMIN_INITIAL_PASSWORD` | `Admin123` | `Admin123` | Password given to the seeded `admin` account. Read only when no admin exists |
| `SESSION_TTL_HOURS` | `8` | `8` | Lifetime of a login cookie |
| `STREAMLIT_SERVER_PORT`, `STREAMLIT_SERVER_ADDRESS`, `STREAMLIT_SERVER_BASE_URL_PATH` | Streamlit's | Streamlit's | Streamlit's own settings, passed through untouched |

The container defaults are applied by the entrypoint, only when the variable
is unset — never as an image `ENV`. Apptainer lets an image's `ENV` override
the caller's environment, so a baked-in `RESULTS_DB_PATH` would silently
ignore the one the user exported.

`results.db` and `users.db` in the repo root are both already ignored by the
`*.db` rule in `.gitignore`.

---

## Part 1 — Data source (`source.py`)

### Interface

```python
source.local_path(location: str) -> str
source.refresh(location: str) -> RefreshResult
source.status(location: str) -> SourceStatus   # fetched_at, last_error
class SourceError(Exception)
```

`location` is passed in rather than read from `config` so that `db.py` keeps
its own module-level `RESULTS_DB_PATH`. The test suites that monkeypatch
`db.RESULTS_DB_PATH` keep working unchanged.

`db.py`'s two `duckdb.connect(RESULTS_DB_PATH, read_only=True)` calls become
`duckdb.connect(source.local_path(RESULTS_DB_PATH), read_only=True)`.

### Local path

`local_path` returns it unchanged, with no existence check — `db.py`'s
callers already handle a DuckDB open failure, and several suites assert that
fallback (they point it at a `does-not-exist.db`). `refresh` does nothing and reports `unchanged`. Behaviour, including
the 5-minute `st.cache_data` TTL picking up a rewritten file, is exactly as
today.

### S3 object

- The URI must be `s3://<bucket>/<key>` with a non-empty key, or
  `SourceError` names the malformed value.
- Cache file: `<RESULTS_CACHE_DIR>/results-<first 16 hex of sha256(uri)>.db`,
  with a sidecar `….json` holding `{etag, fetched_at}`. The sidecar lets the
  Streamlit process reuse the copy the entrypoint's preflight already
  downloaded, and lets a restart reuse an unchanged copy.
- Client: `boto3.client("s3")`. When the session finds no credentials, the
  client is built with `Config(signature_version=UNSIGNED)` so public buckets
  work.
- **First `local_path` call** with no usable cached copy: fetch, then return
  the path. Failure raises `SourceError` with the bucket, key and boto3's
  reason.
- **Fetch:** `head_object` for the current ETag. If it equals the sidecar's,
  stop. Otherwise `get_object`, stream the body to a temp file in the cache
  directory, `os.replace` it over the cache file, write the sidecar with the
  ETag returned by the GET. The rename is atomic, so DuckDB never opens a
  partial file, and a connection already open keeps reading the old inode.
- **`refresh`** runs a fetch. Results: `unchanged`, `updated`, or `failed`
  with a message. A failure with a cached copy keeps the copy and records
  `last_error`; the next success clears it.
- A module-level `threading.Lock` per location serialises fetches. Streamlit
  sessions are threads in one process, so two simultaneous Refresh clicks
  download once.

### UI wiring

- `filters.py` Refresh handler: `source.refresh(db.RESULTS_DB_PATH)`, then
  `st.cache_data.clear()` as today.
- `app.py`, after the login gate (Part 2), before navigation:
  - S3 location, `local_path` raises → `st.error("Could not load the results
    database from <uri>: <reason>")` and `st.stop()`.
  - Local location, file missing → `st.error("Results database not found at
    <path>. In a container, mount its directory at /data.")` and `st.stop()`.
  - `status().last_error` set and a cached copy exists →
    `st.warning("Refresh failed: <reason>. Showing data fetched <UTC time>.")`.
    The state is process-wide, so every viewer sees the warning, which is
    accurate: every viewer is looking at the stale copy.

The `app.py` check does not affect the existing suites that start from
`views/*.py`; only the AppTests that start from `app.py` see it, and they run
against a present database.

---

## Part 2 — Login (`auth.py`, `views/users.py`, `app.py`)

### Store

SQLite at `USERS_DB_PATH`, created on first use. Default rollback journal, not
WAL: an Apptainer user may bind `/state` to an NFS home directory, where WAL
does not work. The docs still recommend local disk.

```sql
CREATE TABLE users (
  id             INTEGER PRIMARY KEY,
  username       TEXT NOT NULL UNIQUE,          -- stored lowercased
  role           TEXT NOT NULL CHECK (role IN ('admin', 'viewer')),
  password_hash  TEXT NOT NULL,
  must_change    INTEGER NOT NULL DEFAULT 1,
  created_at     TEXT NOT NULL,                 -- ISO 8601 UTC
  created_by     TEXT,                          -- username, NULL for the seed
  last_login_at  TEXT,
  failed_count   INTEGER NOT NULL DEFAULT 0,
  locked_until   TEXT
);
CREATE TABLE sessions (
  token_hash  TEXT PRIMARY KEY,                 -- sha256 hex of the cookie token
  user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at  TEXT NOT NULL,
  expires_at  TEXT NOT NULL
);
```

`PRAGMA foreign_keys = ON` on every connection, or the cascade does nothing.

### `auth.py` (no Streamlit import)

- **Usernames**: lowercased, must match `^[a-z0-9._-]{3,32}$`.
- **Passwords**: at least 8 characters. Hashed with `hashlib.scrypt`
  (n=2¹⁴, r=8, p=1, 16-byte random salt, 64-byte key), stored as
  `scrypt$n$r$p$<salt b64>$<hash b64>` so parameters can be raised later.
  Verified with `hmac.compare_digest`. A login for an unknown username still
  runs one scrypt against a fixed dummy hash, so timing does not reveal which
  usernames exist.
- **Lockout**: each failure increments `failed_count`; the fifth sets
  `locked_until = now + 5 min` and resets the count. A locked account refuses
  even the right password until then. A success resets the count. Every
  failure — wrong password, unknown user, locked — shows the same message:
  "Invalid username or password, or the account is temporarily locked."
- **Seed**: `ensure_admin()` runs at startup. If no row has `role = 'admin'`,
  it inserts `admin` with `ADMIN_INITIAL_PASSWORD` (default `Admin123`) and
  `must_change = 1`. With an admin present it does nothing, so a restart never
  resets a changed password. An `ADMIN_INITIAL_PASSWORD` shorter than 8
  characters is refused like any other password: seeding fails with that
  reason, so preflight exits 1 and `app.py` shows the store error.
- **Sessions**: login creates a token with `secrets.token_urlsafe(32)` and
  stores only its SHA-256, expiring `SESSION_TTL_HOURS` after login. Expired
  rows are purged at each login. All of a user's sessions are deleted on
  logout, on a password change (own or admin reset), on a role change, and on
  deletion of the user (cascade).
- **Guards**, enforced here rather than only in the UI: an admin cannot
  delete or change the role of their own account; the last admin can never be
  deleted or demoted.

### Cookie

- Name `cbdash_session`, value = the raw token, `Path` = `/` plus
  `server.baseUrlPath` when set, `Max-Age` = `SESSION_TTL_HOURS × 3600`,
  `SameSite=Strict`, and `Secure` when `location.protocol` is `https:`.
- **Set and cleared by a few lines of inline JS** mounted with
  `st.components.v2.component(html=…, js=…)`, which runs in the page rather
  than an iframe. Streamlit 1.61 has no server-side way to set a cookie.
- **Read** at session start from `st.context.cookies`. A valid, unexpired
  token logs the session in; an unknown or expired one is ignored and the JS
  clears it.
- Trade-off, accepted: a cookie set from JS cannot be `HttpOnly`. The token is
  opaque and server-side, expires, and is revoked on every event above. The
  only raw HTML the app renders is its own CSS (`views/cluster.py`).
- **Fallback** if the spike (see Implementation order) shows the v2 component
  cannot set the cookie: a maintained third-party cookie component. Choosing
  one is a plan-time decision, recorded in the plan.

### Gate in `app.py`

Runs on every rerun, before navigation:

1. `auth.ensure_admin()`. If `USERS_DB_PATH` cannot be opened or written →
   `st.error` naming the path and `st.stop()`.
2. No logged-in user in `st.session_state` and no valid cookie → render the
   login form, `st.stop()`.
3. Re-read the user from the database by id. Missing (deleted) → log out,
   back to the login form. This is what makes a role change or deletion take
   effect on the user's next click.
4. `must_change` set → render the change-password form (current password,
   new password twice, new must differ from current), `st.stop()`. Nothing
   else is reachable.
5. Data-source checks from Part 1.
6. A popover at the top right, labelled `<username> (<role>)`, holding
   "Change password" and "Log out".
7. `st.navigation` with the existing ten pages, plus **Users** for admins
   only.

### Users page (`views/users.py`)

Rendered only for admins, and the page itself re-checks the role at its top,
so reaching it by URL as a viewer shows an error instead.

- Table: username, role, created at, created by, last login, locked until.
- **Create user**: username, role, initial password, "must change password on
  first login" (default on). Records `created_by`.
- Per user: **change role**, **reset password** (sets `must_change`, revokes
  sessions), **delete** (behind a confirmation). Actions on the admin's own
  row and on the last admin are disabled, and `auth.py` refuses them anyway.

---

## Part 3 — Container image

### Dependencies

- `requirements.txt` — runtime only: today's pins (including the `starlette`
  pin and its comment) plus an exact `boto3` pin. `pytest` moves out.
- `requirements-dev.txt` — `-r requirements.txt`, `pytest`, `moto[s3]`.
- `make install` installs `requirements-dev.txt`.

### Files

```
Dockerfile
.dockerignore
compose.yaml          # example: port, /data read-only, /state named volume
docker/entrypoint.sh
docker/healthcheck.py
preflight.py
```

### Dockerfile

- `FROM python:3.12-slim-bookworm`.
- `ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
  STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`. Nothing is written into the
  image filesystem at runtime, and no inotify watches are used on HPC nodes.
- `WORKDIR /app`; install `requirements.txt` with `--no-cache-dir` first, for
  layer caching; then `COPY` the app explicitly: `*.py`, `views/`,
  `.streamlit/`, `docker/`.
- `.dockerignore` excludes `*.db*`, `tests/`, `docs/`, `.git`, `.superpowers/`,
  `__pycache__/`, `conftest.py`, `.pytest_cache/`. A database can never reach
  the image.
- A user with uid 10001 owns `/state`; `USER 10001`. Apptainer ignores `USER`
  and runs as the calling user, which is fine: everything in `/app` is
  world-readable.
- `EXPOSE 8501`.
- `HEALTHCHECK CMD python /app/docker/healthcheck.py`.
- Label `org.opencontainers.image.source=https://github.com/adityauj/clusterbench-dashboard-poc`,
  which links the ghcr package to the repository. Licence label `MIT`.
- `ENTRYPOINT ["/app/docker/entrypoint.sh"]`.

### `docker/entrypoint.sh`

1. Default `RESULTS_DB_PATH=/data/results.db` and
   `USERS_DB_PATH=/state/users.db` when unset, and export them.
2. `cd /app`. Apptainer starts in the caller's `$PWD`, not the image's
   `WORKDIR`; without this, neither `app.py` nor `.streamlit/config.toml` is
   found.
3. `python preflight.py || exit 1`.
4. `exec python -m streamlit run app.py "$@"`.

### `preflight.py`

Fails the container at start, with one line on stderr, instead of serving a
page that errors:

1. `auth.ensure_admin()` — the account store is writable and seeded.
2. `source.local_path(RESULTS_DB_PATH)` — the local file exists, or the S3
   object downloads into the cache (the Streamlit process then reuses it
   through the sidecar).
3. Open that file with `duckdb.connect(..., read_only=True)` and run
   `SELECT 1 FROM results LIMIT 1` — the file is a DuckDB database with a
   `results` table, readable from a read-only mount.

Exit 0 on success, 1 on any failure. `make serve` does not run it; the
`app.py` banners cover local use.

### `docker/healthcheck.py`

`urllib` GET of `http://127.0.0.1:${STREAMLIT_SERVER_PORT:-8501}${base path}/_stcore/health`
with `Accept-Encoding: gzip`, exit 0 only on 200 — the same probe as
`make smoke`, for the same reason (the starlette gzip regression only shows
on gzip-accepting requests). No curl needed in the image.

### Running it (documented in the README)

- **Docker**: `docker run -p 8501:8501 -v /srv/clusterbench:/data:ro
  -v cbdash-state:/state ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0`
- **S3**: drop the `/data` mount; add `-e RESULTS_DB_PATH=s3://bucket/key`
  and the `AWS_*` variables.
- **Apptainer**: `apptainer pull docker://ghcr.io/adityauj/clusterbench-dashboard-poc:0.1.0`,
  then `apptainer run --bind /srv/clusterbench:/data:ro --bind
  $HOME/cbdash-state:/state --env STREAMLIT_SERVER_ADDRESS=127.0.0.1
  --env STREAMLIT_SERVER_PORT=8601 clusterbench-dashboard-poc_0.1.0.sif`,
  reached through an SSH tunnel.
- **Mount the directory, not the file.** A single-file bind mount pins the
  inode; a collector that replaces `results.db` by rename would leave the
  container reading the old file forever.
- **Without a `/state` volume, accounts reset on every restart.** Under
  Apptainer the image is read-only, so `/state` must be bound or preflight
  fails.

### Security notes (documented in the README)

- The seeded admin password is public — it is in this repository. It must be
  changed at first login, which the gate enforces; `ADMIN_INITIAL_PASSWORD`
  avoids even the window before that.
- Streamlit listens on every interface by default. That is required inside a
  Docker container, but on a shared HPC node it exposes the login page to the
  whole cluster network: bind `127.0.0.1` there and use an SSH tunnel.
- On a Docker host, serve it behind a TLS-terminating reverse proxy; the
  cookie is only `Secure` over HTTPS.

---

## Part 4 — CI and release

### `.github/workflows/ci.yml` — every push and pull request

1. Python 3.12, `pip install -r requirements-dev.txt`, `make check`.
2. The DB-free tests: `tests/test_source.py`, `tests/test_auth.py`,
   `tests/test_users_app.py`, `tests/test_login_app.py`. The rest of the
   suite needs the real `results.db`, which is FAU data in a public repository
   and is not available to CI; it stays a local `make test`.
3. `docker build -t cbdash:ci .`
4. A fixture database, written by `scripts/make_fixture_db.py` at CI time
   into the runner's temp directory: a `results` table with every column
   `db.py` reads and a handful of rows. The script is committed; the file it
   writes never is.
5. **Container smoke**, under Apptainer-like constraints: `--read-only
   --tmpfs /tmp --user 12345`, fixture directory at `/data:ro`, a temp
   directory at `/state`. Passes when the health probe returns 200 and
   `/state/users.db` holds exactly one `admin` row with `must_change = 1`.
6. **Preflight failures**: no `/data` mount → container exits 1 with the
   "not found" line; `/state` not writable → exits 1.
7. **S3 end to end**: start MinIO with `docker run`, upload the fixture,
   run the container with `RESULTS_DB_PATH=s3://…` and `AWS_ENDPOINT_URL`,
   health probe 200. Then a missing key → exits 1 naming bucket and key.
8. **Apptainer end to end**: install Apptainer on the runner, `apptainer
   build` a `.sif` from `docker-daemon://cbdash:ci`, run it with `--bind` and
   `--env` on a non-default port, health probe 200. Nothing on the
   development machine can run this — it has neither Docker nor Apptainer.

### `.github/workflows/release.yml` — on a `v*` tag

- QEMU and buildx; platforms `linux/amd64,linux/arm64`.
- `docker/metadata-action` tags: `{{version}}`, `{{major}}.{{minor}}`,
  `latest`.
- Login to `ghcr.io` with `GITHUB_TOKEN`; permissions `contents: read`,
  `packages: write`.
- Runs the same smoke step against the amd64 image before pushing.
- First release `v0.1.0`. Pushing the tag is the user's step.
- One manual step after the first release: set the ghcr package's visibility
  to public in the GitHub settings (new packages start private).

---

## Part 5 — README

- **Requirements**: `requirements-dev.txt` for development, `requirements.txt`
  for runtime; `make install` uses the former.
- **Running**: the default login, the forced change, where `users.db` lives.
- **New "Deployment" section**: Docker, compose, Apptainer and S3 examples;
  the configuration reference table; `/data` and `/state`, and why to mount a
  directory; how Refresh behaves for a local path vs an S3 object; the
  security notes; releasing a version.
- **New "Accounts" section**: the two roles, the Users page, the guards,
  lockout, session lifetime.
- **Tests**: which suites CI runs and why the rest cannot.
- **Architecture**: `source.py`, `auth.py`, `preflight.py`, `views/users.py`.

---

## Testing

| Suite | Covers |
|---|---|
| `tests/test_source.py` (moto, in-process) | first fetch; unchanged ETag downloads nothing; changed ETag replaces the file and updates the sidecar; refresh failure with a copy keeps it and sets `last_error`, cleared by the next success; failure with no copy raises `SourceError`; malformed URI; unsigned client when no credentials; `AWS_ENDPOINT_URL` honoured; a local path passes through unchanged; sidecar reuse across a fresh module state |
| `tests/test_auth.py` | hash round trip and stored format; seed creates `admin` once with `must_change`, respects `ADMIN_INITIAL_PASSWORD`, does nothing when an admin exists; lockout at five failures and expiry of the lock; identical message for every failure; session expiry; revocation on logout, password change, admin reset, role change, delete; self and last-admin guards; usernames case-insensitive and validated |
| `tests/test_login_app.py` (AppTest on `app.py`, temp `users.db`) | anonymous run shows only the login form; wrong password stays on it; forced change blocks every page; after change the pages render; logout returns to the form |
| `tests/test_users_app.py` | viewer gets no Users page and is refused at it; admin creates, re-roles, resets and deletes a user; own row and last admin are disabled |
| Existing AppTests on `app.py` | gain a fixture that logs an admin in through `st.session_state` and points `USERS_DB_PATH` at a temp file |
| CI container jobs | Part 4, steps 5–8 |
| Manual | the cookie surviving a reload and a new tab, and being cleared by logout, in a real browser — AppTest does not execute component JS |

Local runs follow the existing practice of pointing `RESULTS_DB_PATH` at a
snapshot of `results.db` when an editor holds its lock.

## Implementation order

0. **Spike**: an inline v2 component sets `cbdash_session`; a reload shows it
   in `st.context.cookies`. Decides the cookie mechanism before Part 2 is
   built on it.
1. **Data source** — `source.py`, `db.py` and Refresh wiring, `app.py`
   banners, `requirements` split. Checkpoint: full local suite green, manual
   run against MinIO or a real bucket.
2. **Login** — `auth.py`, the gate, the cookie, the Users page, the fixture
   for existing AppTests. Checkpoint: full local suite green, manual browser
   check of the cookie.
3. **Container and CI** — Dockerfile, entrypoint, preflight, healthcheck,
   compose example, both workflows, fixture-DB script. Checkpoint: CI green on
   a pushed branch.
4. **README**.

## Out of scope

Docker Hub mirror; Helm or Kubernetes manifests; OIDC or SSO; an audit-log
table (`created_by` covers who created whom); self-registration; a switch to
turn login off; a demo database; periodic S3 polling; per-IP rate limiting.

## Risks

- **Cookie mechanism** — the inline v2 component setting `document.cookie`
  is unproven here; the spike settles it, with a third-party component as the
  fallback.
- **SQLite on NFS** — locking is unreliable on some NFS mounts. Rollback
  journal mode and a docs note reduce, not remove, the risk.
- **Arbitrary uid under Docker** — `--user 12345` with a named volume owned
  by 10001 is not writable; preflight fails loudly, and the docs say to match
  the volume's ownership.
