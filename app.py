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
# After the menu, so a user facing a broken data source can still log out.
gate.require_data_source()

# All ten pages, in the order the reader works through them: what the whole
# partition looks like as a distribution, then node by node, then one node,
# then how its metrics relate, then which nodes drift, then what capping costs,
# then the links between them -- ranked, then as a matrix -- then the worklist
# to drill down from, and last the same triage one level in, between the GPUs
# inside a single node.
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
# Only admins get the account page. views/users.py re-checks the role itself,
# so reaching it by URL as a viewer shows an error rather than the page.
if user.role == "admin":
    pages.append(st.Page("views/users.py", title="Users"))
pg = st.navigation(pages, position="top")
pg.run()
