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
