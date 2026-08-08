import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

# All six pages, in the order the reader works through them: what the whole
# partition looks like, then one node, then how its metrics relate, then which
# nodes drift, then what capping costs, then the links between them.
pg = st.navigation(
    [
        st.Page("views/histograms.py", title="Histograms", default=True),
        st.Page("views/node.py", title="Node"),
        st.Page("views/correlation.py", title="Correlation"),
        st.Page("views/timeline.py", title="Timeline"),
        st.Page("views/powercap.py", title="Powercap"),
        st.Page("views/interconnect.py", title="Interconnect"),
        st.Page("views/health.py", title="Health"),
    ],
    position="top",
)
pg.run()
