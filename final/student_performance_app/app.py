"""
Student Performance Prediction - Streamlit app.   Run with:  streamlit run app.py

This file only sets up the page (title, CSS, menu) and runs the page the user selected.
The pages themselves are in the pages/ folder.
"""
import streamlit as st

st.set_page_config(page_title="Student Performance Prediction", page_icon=":material/school:",
                   layout="wide", initial_sidebar_state="expanded")

# Friendly message instead of a long error if a package is missing (e.g. ModuleNotFoundError: plotly).
try:
    import pandas, plotly, sklearn  # noqa: F401
except ImportError as error:
    st.error(f"A required package is missing: {error}")
    st.markdown("Close the app, then run this in the project folder:")
    st.code("python -m pip install -r requirements.txt", language="bash")
    st.stop()

from utils.ui import PAGES, inject_css, sidebar_nav, sidebar_note  # noqa: E402

inject_css()
pages = [st.Page(path, title=title, icon=icon, default=(i == 0)) for i, (path, title, icon) in enumerate(PAGES)]
try:
    navigation = st.navigation(pages, position="hidden")   # we draw our own menu (Streamlit 1.46+)
    sidebar_nav()
except TypeError:
    navigation = st.navigation(pages)                       # older Streamlit: use the built-in menu
sidebar_note()
navigation.run()
