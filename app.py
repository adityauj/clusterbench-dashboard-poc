import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

# All ten pages, in the order the reader works through them: what the whole
# partition looks like as a distribution, then node by node, then one node,
# then how its metrics relate, then which nodes drift, then what capping costs,
# then the links between them -- ranked, then as a matrix -- then the worklist
# to drill down from, and last the same triage one level in, between the GPUs
# inside a single node.
pg = st.navigation(
    [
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
    ],
    position="top",
)
pg.run()
