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
