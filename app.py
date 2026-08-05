import streamlit as st

st.set_page_config(page_title="HPC Regression Dashboard", layout="wide")

pg = st.navigation(
    [st.Page("views/distributions.py", title="Distributions", default=True)],
    position="top",
)
pg.run()
