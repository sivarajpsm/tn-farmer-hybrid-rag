"""
STEP 9: The page "Evaluation": which method is really the best?

Steps on this page:
    STEP 1: Get the saved results from the API
    STEP 2: The main result: all methods in one table
    STEP 3: Which kind of question is hard for which method?
    STEP 4: Before and after tuning
    STEP 5: Every single question, and the answers

The page only shows saved results. The scripts in the folder "evals"
create them. You do not run this file directly. app.py uses it.
"""

import pandas as pd
import streamlit as st

from api import call_api

# The colors of the cells in STEP 5.
CELL_STYLES = {
    "1st": "background-color: #BFE0D0; color: #1B2B26",
    "Top 3": "background-color: #E6F2EC; color: #1B2B26",
    "Missed": "background-color: #F6D9D0; color: #7A2413",
}


def make_percent_bar(help_text=None):
    """A table column that shows 0 to 100 as a bar, without decimals."""
    # %d = a whole number, %% = the sign %.
    return st.column_config.ProgressColumn(
        min_value=0, max_value=100, format="%d%%", help=help_text
    )


def to_percent(value):
    """0.9375 becomes 94. None (not measured) stays None."""
    if value is None:
        return None
    return round(value * 100)


# ---------------------------------------------------------------
# STEP 2: The main result
# ---------------------------------------------------------------
def find_best_setup(summary):
    """Return the setup with the best hit@3. If equal, hit@1 decides."""
    return max(summary, key=lambda line: (line["hit_3"], line["hit_1"]))


def show_main_result(result):
    """Show the best method in words, and all methods in a table."""
    best = find_best_setup(result["summary"])
    st.markdown(
        f"**{best['setup']}** gave the LLM the right chunk in "
        f"**{best['hit_3']:.0%}** of the questions. "
        f"It was in first place in {best['hit_1']:.0%}."
    )

    rows = []
    for line in result["summary"]:
        rows.append({
            "Method": line["setup"],
            "Hit@1": to_percent(line["hit_1"]),
            "Hit@3": to_percent(line["hit_3"]),
            "Facts in answer": to_percent(line["term_recall"]),
            "Grounded": to_percent(line["grounded"]),
            "Time": line["total_ms"],
        })
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Hit@1": make_percent_bar("The right chunk was in first place."),
            "Hit@3": make_percent_bar(
                "The right chunk was in the first three. The LLM reads "
                "three chunks, so this is the most important number."
            ),
            "Facts in answer": make_percent_bar(
                "The expected facts, such as 25%, were in the answer."
            ),
            "Grounded": make_percent_bar(
                "The answer passed the citation and number checks."
            ),
            "Time": st.column_config.NumberColumn(format="%d ms"),
        },
    )

    if result["winner_right"] is not None:
        st.caption(
            "The live winner on the Ask page only estimates. It was right "
            f"in {result['winner_right']:.0%} of these questions."
        )


# ---------------------------------------------------------------
# STEP 3: The kinds of questions
# ---------------------------------------------------------------
def show_question_types(result):
    """Show hit@3 for each kind of question."""
    st.subheader("Which questions are hard?")
    st.caption(
        "Hit@3 for each kind of question. Exact: names and codes. "
        "Relation: who or what belongs together. "
        "Paraphrase: everyday words that are not in the source."
    )

    rows = []
    for line in result["summary"]:
        rows.append({
            "Method": line["setup"],
            "Exact": to_percent(line["exact"]),
            "Relation": to_percent(line["relation"]),
            "Paraphrase": to_percent(line["paraphrase"]),
        })
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Exact": make_percent_bar(),
            "Relation": make_percent_bar(),
            "Paraphrase": make_percent_bar(),
        },
    )


# ---------------------------------------------------------------
# STEP 4: Before and after tuning
# ---------------------------------------------------------------
def show_tuning(tuning):
    """Show the result of tune_hybrid.py on the holdout questions."""
    st.subheader("Did tuning help?")
    st.caption(
        "Measured with 12 new questions that were not used to choose the "
        "weights. One question changes a result by about 8 points."
    )

    columns = st.columns(len(tuning), gap="large")
    for column, (setup, result) in zip(columns, tuning.items()):
        rows = []
        for name, measured in result["holdout"].items():
            rows.append({
                "Weights": name,
                "Hit@1": to_percent(measured["hit_1"]),
                "Hit@3": to_percent(measured["hit_3"]),
            })
        with column:
            st.markdown(f"**{setup}**")
            st.dataframe(
                rows,
                hide_index=True,
                column_config={
                    "Hit@1": make_percent_bar(),
                    "Hit@3": make_percent_bar(),
                },
            )


# ---------------------------------------------------------------
# STEP 5: Every single question
# ---------------------------------------------------------------
def describe_hit(row):
    """Turn the two hits into one word."""
    if row["hit_1"] is None:
        return "No right chunk"
    if row["hit_1"]:
        return "1st"
    if row["hit_3"]:
        return "Top 3"
    return "Missed"


def show_all_questions(rows):
    """Show one line for each question and one column for each method."""
    st.subheader("Every question")
    st.caption("Where was the right chunk?")

    lines = {}
    for row in rows:
        line = lines.setdefault(row["id"], {"Question": row["question"],
                                            "Type": row["type"]})
        line[row["setup"]] = describe_hit(row)

    # A pandas table can color its cells.
    table = pd.DataFrame(lines.values())
    colored_table = table.style.map(
        lambda value: CELL_STYLES.get(value, "")
    )
    st.dataframe(colored_table, hide_index=True, height="content")


def show_answers(rows):
    """Let the user choose a question and compare the answers."""
    if "answer" not in rows[0]:
        st.info("There are no answers yet. Run: python -m evals.run_eval")
        return

    questions = list(dict.fromkeys(row["question"] for row in rows))
    chosen = st.selectbox("Compare the answers to one question", questions)

    for row in rows:
        if row["question"] != chosen:
            continue
        with st.expander(f"{row['setup']}: {describe_hit(row)}"):
            st.markdown(row["answer"])
            st.caption(
                f"The LLM read: {', '.join(row['retrieved']) or 'nothing'}. "
                f"Right chunk: {', '.join(row['expected']) or 'none'}."
            )


# ---------------------------------------------------------------
# Put the page together
# ---------------------------------------------------------------
def show_evaluation_page():
    """Draw the whole page. app.py calls this function."""
    st.title("Which method is really the best?")
    st.caption(
        "18 questions with known answers, asked to every method. This is a "
        "small test: one question changes a result by about 6 points."
    )

    # STEP 1
    evaluation = call_api("GET", "/evaluation")
    if evaluation is None:
        return

    # Show only the runs that exist.
    versions = {}
    if evaluation["after"] is not None:
        versions["Tuned weights"] = evaluation["after"]
    if evaluation["before"] is not None:
        versions["PRD weights"] = evaluation["before"]

    if len(versions) == 0:
        st.info("There are no results yet. Run: python -m evals.run_eval")
        return

    chosen = st.segmented_control(
        "Hybrid weights", list(versions), default=list(versions)[0],
        required=True,
        help="Only the two Hybrid lines change.",
    )
    result = versions[chosen]

    show_main_result(result)
    show_question_types(result)
    if evaluation["tuning"] is not None:
        show_tuning(evaluation["tuning"])
    show_all_questions(result["rows"])
    show_answers(result["rows"])
