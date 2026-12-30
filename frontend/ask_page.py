"""
STEP 8: The page "Ask": one question, and how it was answered.

The page follows the way of a question, from top to bottom:
    STEP 1: Settings in the sidebar
    STEP 2: Choose a method and ask (or click an example question)
    STEP 3: Send the question to the API and keep the report
    STEP 4: Which method was best?
    STEP 5: The answer, what to notice, and the sources
    STEP 6: What each retriever found (Vector DB and graph toggles)
    STEP 7: How Hybrid merged the lists
    STEP 8: Compare all methods

Important: Streamlit runs this whole file again after EVERY click.
So we keep the last report in st.session_state. Without it, each click
on a toggle would ask OpenAI again and cost time and money.

You do not run this file directly. app.py uses it.
"""

import re

import streamlit as st

from api import call_api
from graph_view import GRAPH_HEIGHT, NODE_COLORS, draw_graph
from lessons import find_lessons
from merge_view import MAX_SCHEMES, draw_merge
from methods import (
    METHODS,
    MODES,
    colored_bar,
    colored_title,
    get_mode_info,
)

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
# Each example teaches one idea about retrieval.
EXAMPLES = [
    {"idea": "Exact word",
     "question": "tractor"},
    {"idea": "Everyday words",
     "question": "money help when rain destroys my crop"},
    {"idea": "Connections",
     "question": "Chief Engineer schemes"},
    {"idea": "Missing fact",
     "question": "NADP officer"},
]

GLOSSARY = """
**Chunk**: one piece of text that we search. Here, mostly one scheme.

**Score**: the points a chunk gets. Each method has its own scale.

**Rank**: the position after sorting by score. 1st is best.

**Similarity**: how close two meanings are for FAISS. Compare the bars
with each other. A correct match can still have a low number.

**RRF**: merges lists by using ranks, not scores.

**Reranker**: checks the merged list again with extra signals.

**Citation**: the id of the chunk that supports a fact.
"""


# ---------------------------------------------------------------
# STEP 1: The sidebar
# ---------------------------------------------------------------
def show_sidebar():
    """Draw the settings and return the chosen values."""
    with st.sidebar:
        st.header("Search settings")
        settings = {
            "level": st.selectbox(
                "Level", ["all", "state", "central"],
                help="Search only state or only central schemes.",
            ),
            "top_k": st.slider(
                "Top-K", 1, 10, 3,
                help="How many chunks the LLM gets to read.",
            ),
            "include_bm25_in_hybrid": st.toggle(
                "Include BM25 in Hybrid RAG",
                help="Adds a third list to the merge.",
            ),
            "hybrid_weights": st.radio(
                "Hybrid weights", ["tuned", "prd"],
                format_func={"tuned": "Tuned", "prd": "PRD"}.get,
                horizontal=True,
                help="Tuned: FAISS counts twice, and only ranks matter. "
                     "PRD: all methods are equal, and the reranker also "
                     "uses your words and the graph links.",
            ),
        }
        st.caption("Press Ask to use new settings.")

        with st.expander("What do these words mean?"):
            st.markdown(GLOSSARY)

    return settings


# ---------------------------------------------------------------
# STEP 2: Choose a method and ask
# ---------------------------------------------------------------
def choose_mode(mode):
    """Remember the mode. Streamlit calls this after a click."""
    st.session_state.mode = mode


def choose_example(question):
    """Put the example into the question box and ask it."""
    st.session_state.question = question
    st.session_state.ask_now = True


def show_mode_buttons():
    """Draw the four mode buttons and explain the chosen one."""
    chosen_mode = st.session_state.mode

    for column, info in zip(st.columns(len(MODES)), MODES):
        is_chosen = info["mode"] == chosen_mode
        column.button(
            info["button"],
            type="primary" if is_chosen else "secondary",
            width="stretch",
            on_click=choose_mode,
            args=[info["mode"]],
        )

    method = get_mode_info(chosen_mode)["method"]
    st.caption(METHODS[method]["idea"] + ".")


def show_question_box():
    """Draw the question box. Returns True if we should ask now."""
    # A form sends its content only when the button is clicked (or with
    # Enter), and not after every letter.
    with st.form("question_form", border=False):
        box, button = st.columns([6, 1], vertical_alignment="bottom")
        box.text_input(
            "Ask about a farmer scheme",
            key="question",
            placeholder="What subsidy is there for tractors?",
        )
        asked = button.form_submit_button(
            "Ask", type="primary", width="stretch"
        )

    # Quiet buttons without a frame, so they do not compete with "Ask".
    with st.container(horizontal=True, gap="medium"):
        for example in EXAMPLES:
            st.button(
                f"{example['idea']}: *{example['question']}*",
                type="tertiary",
                on_click=choose_example,
                args=[example["question"]],
            )

    # pop() reads the value and removes it, so an example runs only once.
    example_clicked = st.session_state.pop("ask_now", False)
    return asked or example_clicked


# ---------------------------------------------------------------
# STEP 3: Ask the API
# ---------------------------------------------------------------
def ask_api(settings):
    """
    Send the question to POST /query and return the report.

    Returns None if something went wrong, after showing the reason.
    """
    request_data = {
        "question": st.session_state.question,
        "mode": st.session_state.mode,
        **settings,
    }

    return call_api("POST", "/query", request_data)


# ---------------------------------------------------------------
# STEP 4: Which method was best?
# ---------------------------------------------------------------
def show_winner(report):
    """Show the winner, the runner-up and the reason."""
    if report["winner"] is None:
        # criteria is empty if the comparison was skipped.
        st.info(report["criteria"] or "There is no comparison this time.")
        return

    winner = METHODS[report["winner"]]
    runner_up = METHODS[report["runner_up"]]

    columns = st.columns(3)
    columns[0].metric("Winner", winner["name"])
    columns[1].metric("Runner-up", runner_up["name"])
    columns[2].metric("Winning component", report["winning_component"])
    st.caption(report["criteria"])


# ---------------------------------------------------------------
# STEP 5: The answer, what to notice, and the sources
# ---------------------------------------------------------------
def highlight_citations(answer):
    """Turn [state_5] into a green badge, so it is easy to see."""
    return re.sub(
        r"\[((?:state|central)[_\d]+)\]", r":green-badge[\1]", answer
    )


def show_answer(report):
    """Show the answer on the left and the lessons on the right."""
    answer_side, lesson_side = st.columns([3, 2], gap="large")

    with answer_side:
        st.subheader("Answer")
        st.markdown(highlight_citations(report["answer"]))

        for warning in report["warnings"]:
            st.warning(warning)

        button_name = get_mode_info(report["mode"])["button"]
        st.caption(f"{button_name}, searched with {report['retrieved_with']}, "
                   f"written by {report['written_by']}.")
        if report["mode"] != st.session_state.mode:
            st.caption("You chose another method. Press Ask to use it.")

    with lesson_side:
        st.subheader("What to notice")
        lessons = find_lessons(report)
        if len(lessons) == 0:
            st.markdown("Nothing unusual. Try another method or example.")
        for lesson in lessons:
            st.markdown("- " + lesson)


def show_citations(report):
    """Show the sources of the answer."""
    if len(report["citations"]) == 0:
        return

    st.subheader("Sources of the answer")
    st.dataframe(
        report["citations"],
        hide_index=True,
        column_order=["chunk_id", "title", "level", "source_url", "excerpt"],
        column_config={
            "chunk_id": "Chunk",
            "title": st.column_config.TextColumn("Scheme", width="medium"),
            "level": "Level",
            "source_url": st.column_config.LinkColumn(
                "Source", display_text="Open page"
            ),
            "excerpt": st.column_config.TextColumn(
                "Start of the text", width="large"
            ),
        },
    )


# ---------------------------------------------------------------
# STEP 6: What each retriever found
# ---------------------------------------------------------------
def show_vector_results(results):
    """Show the FAISS chunks with their similarity."""
    st.html(colored_title("faiss", "Vector DB: similar meaning"))
    if len(results) == 0:
        st.info("FAISS has no result for this question.")

    for rank, result in enumerate(results, start=1):
        st.markdown(f"**{rank}. {result['title']}** `{result['chunk_id']}`")
        st.caption(f"Similarity {result['score']:.2f}")
        st.html(colored_bar("faiss", result["score"]))
        with st.expander("Read the chunk"):
            st.text(result["text"])


def show_graph_results(results):
    """Show the graph as a picture, with the reasons below it."""
    st.html(colored_title("graph", "Knowledge graph: connected facts"))
    if len(results) == 0:
        st.info("The graph has no scheme connected to these words.")
        return

    legend = ""
    for node_type, color in NODE_COLORS.items():
        legend += f"<span style='color:{color}'>&#9679;</span> {node_type} "
    st.html(f"<div style='font-size:0.9rem'>{legend}</div>")

    st.iframe(draw_graph(results), height=GRAPH_HEIGHT)
    st.caption("Point at a circle to read it. Drag to move, scroll to zoom.")

    with st.expander("Why these schemes?"):
        for rank, result in enumerate(results, start=1):
            reasons = ", ".join(result["reasons"])
            st.markdown(
                f"{rank}. **{result['title']}** `{result['chunk_id']}`  \n"
                f"{result['score']} points: {reasons}"
            )


def show_retrievals(report):
    """Show one or both retrievals, depending on the toggles."""
    st.subheader("What each retriever found")
    st.caption("The same question, searched in two different ways.")

    # A horizontal container puts the toggles next to each other.
    with st.container(horizontal=True):
        show_vector = st.toggle("Vector DB", value=True)
        show_graph = st.toggle("Knowledge Graph", value=True)

    vector_results = report["retrievals"].get("faiss", [])
    graph_results = report["retrievals"].get("graph", [])

    if show_vector and show_graph:
        left, right = st.columns(2, gap="large")
        with left:
            show_vector_results(vector_results)
        with right:
            show_graph_results(graph_results)
    elif show_vector:
        show_vector_results(vector_results)
    elif show_graph:
        show_graph_results(graph_results)
    else:
        st.info("Switch on Vector DB or Knowledge Graph to see a result.")


# ---------------------------------------------------------------
# STEP 7: How Hybrid merged the lists
# ---------------------------------------------------------------
def show_merge(report):
    """Show the picture of the merge."""
    hybrid_results = report["retrievals"].get("hybrid", [])
    if len(hybrid_results) == 0:
        return

    st.subheader("How the lists become one")
    weights = report["hybrid_weights"]
    text = (
        "Left: the rank from each method. Right: the final Hybrid order. "
        "A scheme with two lines was found by two methods."
    )
    if weights["retrievers"]["faiss"] > 1:
        text += " FAISS has thicker lines, because its ranks count more."
    st.caption(text)

    picture, height = draw_merge(hybrid_results, weights["retrievers"])
    st.iframe(picture, height=height)
    if len(hybrid_results) > MAX_SCHEMES:
        st.caption(f"The picture shows the first {MAX_SCHEMES} schemes.")


# ---------------------------------------------------------------
# STEP 8: Compare all methods
# ---------------------------------------------------------------
def show_scoreboard(report):
    """Show the table that compares the methods."""
    if len(report["scoreboard"]) == 0:
        return

    rows = []
    for row in report["scoreboard"]:
        rows.append({
            "Method": METHODS[row["strategy"]]["name"],
            "Score": row["score"],
            "Word match": row["word_match"],
            "Agreement": row["agreement"],
            "Time": row["latency_ms"],
            "Feasibility": row["feasibility"],
            "Provenance": row["provenance"],
        })

    def make_bar(help_text):
        """A table column that shows numbers from 0 to 1 as bars."""
        return st.column_config.ProgressColumn(
            min_value=0, max_value=1, format="%.2f", help=help_text
        )

    st.subheader("Compare the methods")
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Score": make_bar("Half word match, half agreement."),
            "Word match": make_bar(
                "How many of your words are in the best result?"
            ),
            "Agreement": make_bar(
                "How many of the first 3 results did a second method find?"
            ),
            "Time": st.column_config.NumberColumn(format="%d ms"),
        },
    )
    st.caption("This score is an estimate for one question. It does not "
               "know the correct answer.")


# ---------------------------------------------------------------
# Put the page together
# ---------------------------------------------------------------
def show_introduction():
    """Explain the idea before the first question."""
    st.subheader("One question, several ways to search")
    columns = st.columns(len(METHODS), gap="medium")
    for column, (method, info) in zip(columns, METHODS.items()):
        with column:
            st.html(colored_title(method, info["name"]))
            st.markdown(info["idea"] + ".")
    st.markdown("Ask a question to see how their results differ.")


def show_ask_page():
    """Draw the whole page. app.py calls this function."""
    # setdefault() writes the value only if there is none yet.
    st.session_state.setdefault("mode", "hybrid_rag")

    st.title("Tamil Nadu farmer schemes: Hybrid RAG lab")
    st.caption(
        "The records come from the TNAU Paddy Expert System and are old "
        "(prices from 2010-11). Ask your agriculture office for current rates."
    )

    settings = show_sidebar()
    show_mode_buttons()

    if show_question_box():
        with st.spinner("Searching and writing the answer..."):
            st.session_state.report = ask_api(settings)

    st.divider()

    # On the first visit there is no report yet.
    report = st.session_state.get("report")
    if report is None:
        show_introduction()
        return

    if report["blocked"]:
        st.error(report["answer"])
        return

    show_winner(report)
    show_answer(report)
    show_citations(report)
    show_retrievals(report)
    show_merge(report)
    show_scoreboard(report)

