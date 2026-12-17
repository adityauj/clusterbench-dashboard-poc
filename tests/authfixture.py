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
