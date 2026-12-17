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
import os
import sqlite3

import streamlit as st

import auth
import config
import db
import source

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
    value = st.context.cookies.get(COOKIE_NAME)
    # Only a string is a cookie. Under AppTest the session has no browser and
    # the cookie mapping is a mock that answers every key with a MagicMock.
    return value if isinstance(value, str) else None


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


def require_admin():
    """The signed-in admin, or an error and a stopped run. The Users page
    calls this itself, so reaching it by URL as a viewer gets nothing."""
    user = current_user()
    if user is None or user.role != "admin":
        st.error("Only an admin can manage users.")
        st.stop()
    return user
