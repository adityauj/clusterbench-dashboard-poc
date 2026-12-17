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
