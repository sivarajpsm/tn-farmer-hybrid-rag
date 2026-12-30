"""
STEP 8 and 9: The start of the frontend, made with Streamlit.

This file only sets up the app and lets the user choose a page:
    ask_page.py          ask a question and see how it was answered
    evaluation_page.py   which method is really the best?

The other files:
    api.py          talks to the FastAPI backend
    methods.py      names and colors of the methods
    lessons.py      the sentences in "What to notice"
    graph_view.py   the picture of the knowledge graph
    merge_view.py   the picture of the merge

Start the API first (Step 7). Then, in a second window:
    python -m streamlit run frontend/app.py
"""

import streamlit as st

from ask_page import show_ask_page
from evaluation_page import show_evaluation_page

st.set_page_config(page_title="Farmer Schemes RAG Lab", layout="wide")

# Less empty space at the top, and smaller numbers for the winner.
st.html(
    "<style>"
    ".stMainBlockContainer {padding-top: 5rem; max-width: 1200px;}"
    "[data-testid=stMetricValue] {font-size: 1.5rem; font-weight: 600;}"
    "</style>"
)

page = st.navigation(
    [
        st.Page(show_ask_page, title="Ask", default=True),
        st.Page(show_evaluation_page, title="Evaluation",
                url_path="evaluation"),
    ],
    position="top",
)
page.run()
