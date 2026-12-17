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
