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
