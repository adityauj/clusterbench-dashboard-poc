import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

# Pages are added as their specs land. A tab that renders "not built yet" is
# worse than no tab. Final order: Histograms, Node, Correlation, Timeline,
# Powercap, Interconnect.
pg = st.navigation(
    [
        st.Page("views/histograms.py", title="Histograms", default=True),
    ],
    position="top",
)
pg.run()
