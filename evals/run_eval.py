"""
STEP 9, PART 1: Measure which search method is really the best.

Implementation steps in this file:
    STEP 1: Read the golden queries (questions with known answers)
    STEP 2: Search every question with five setups
    STEP 3: Check the search: is the right chunk in the results?
    STEP 4: Check the answer: are the expected facts in it?
    STEP 5: Calculate the averages for each setup
    STEP 6: Save and print the report

The difference to the scoreboard in the app: the scoreboard only
estimates. Here we KNOW the right answer, so we can measure.

Run it from the project folder:
    python -m evals.run_eval --retrieval-only     (fast, no LLM)
    python -m evals.run_eval                      (full, with LLM)
"""

import json
import sys
import time
from pathlib import Path

from backend.services.fusion import DEFAULT_PROFILE
from backend.services.guardrail import check_output
from backend.services.llm import (
    build_context,
    find_cited_ids,
    generate_answer,
)
from backend.services.scoreboard import compare_strategies

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
GOLDEN_FILE = Path("evals/golden_queries.json")
RESULTS_FILE = Path("evals/results.json")
REPORT_FILE = Path("evals/report.md")

# How many chunks the LLM gets. The app uses the same number.
TOP_K = 3

SETUPS = ["FAISS", "Graph", "BM25", "Hybrid", "Hybrid + BM25"]

# If the fact is not in our data, the right answer is to say so.
# "REFUSAL" in the golden file means: one of these must be in the answer.
REFUSAL_PHRASES = [
    "not state", "not mention", "not specif", "not provide", "not name",
    "not list", "not include", "not contain", "not identif", "not give",
    "not answer", "not have", "not found", "not available", "not say",
    "not cover", "could not find", "cannot find", "no information",
]


# ---------------------------------------------------------------
# STEP 1: Read the golden queries
# ---------------------------------------------------------------
def load_golden_queries():
    """
    Read the questions with their known answers.

    expected_chunks: the chunks that contain the answer
    expected_terms:  facts that must be in the answer. Each fact is a
                     list, because "25%" and "25 percent" are both fine.
    """
    return json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------
# STEP 2: Search with five setups
# ---------------------------------------------------------------
def search_all_setups(question):
    """
    Return the search result of each setup, and the live winner.

    We compare twice, without and with BM25, because Hybrid gives
    different results in these two cases.
    """
    without_bm25 = compare_strategies(question, include_bm25=False)
    with_bm25 = compare_strategies(question, include_bm25=True)

    runs = {
        "FAISS": without_bm25["runs"]["faiss"],
        "Graph": without_bm25["runs"]["graph"],
        "BM25": with_bm25["runs"]["bm25"],
        "Hybrid": without_bm25["runs"]["hybrid"],
        "Hybrid + BM25": with_bm25["runs"]["hybrid"],
    }
    return runs, with_bm25


# ---------------------------------------------------------------
# STEP 3: Check the search
# ---------------------------------------------------------------
def is_hit(results, expected_chunks, number):
    """
    Is a right chunk in the first results?

    number=1 is called "hit at 1", number=3 is called "hit at 3".
    Returns None if no chunk in our data has the answer.
    """
    if len(expected_chunks) == 0:
        return None

    first_ids = [result["chunk_id"] for result in results[:number]]
    for chunk_id in expected_chunks:
        if chunk_id in first_ids:
            return True
    return False


# ---------------------------------------------------------------
# STEP 4: Check the answer
# ---------------------------------------------------------------
def simplify(text):
    """Make texts comparable: "Rs. 70,000" and "rs. 70000" are equal."""
    text = text.lower().replace(",", "").replace(" %", "%")
    # LLMs often write don't and doesn't, with two kinds of apostrophe.
    return text.replace("n't", " not").replace("n\u2019t", " not")


def get_term_recall(answer, expected_terms):
    """
    Which part of the expected facts is in the answer?

    1 of 2 facts found = 0.5
    """
    answer = simplify(answer)
    found = 0
    for accepted_versions in expected_terms:
        if accepted_versions == ["REFUSAL"]:
            accepted_versions = REFUSAL_PHRASES
        if any(simplify(version) in answer for version in accepted_versions):
            found += 1
    return found / len(expected_terms)


def check_answer(golden, results):
    """Write an answer with the LLM and check it."""
    start = time.perf_counter()
    generated = generate_answer(golden["question"], results)
    generation_ms = round((time.perf_counter() - start) * 1000)

    answer = generated["answer"]
    checked = check_output(
        answer=answer,
        cited_ids=find_cited_ids(answer),
        retrieved_ids=[result["chunk_id"] for result in results],
        evidence=build_context(results),
        question=golden["question"],
    )

    # For a missing fact, the best answer often has no citation. The
    # grounding check would call that a mistake, so we skip it there.
    # We also skip it if there was no evidence to compare with.
    grounded = None
    if golden["type"] != "missing" and len(results) > 0:
        grounded = len(checked["warnings"]) == 0

    return {
        "answer": answer,
        "written_by": generated["written_by"],
        "term_recall": get_term_recall(answer, golden["expected_terms"]),
        "grounded": grounded,
        "warnings": checked["warnings"],
        "generation_ms": generation_ms,
    }


# ---------------------------------------------------------------
# Run STEP 2, 3 and 4 for every question
# ---------------------------------------------------------------
def evaluate(golden_queries, with_answers):
    """Return one row for each question and setup."""
    rows = []
    winners = []

    for number, golden in enumerate(golden_queries, start=1):
        print(f"  {number}/{len(golden_queries)}: {golden['question']}")
        runs, comparison = search_all_setups(golden["question"])
        expected_chunks = golden["expected_chunks"]

        # Was the live winner of the app really right?
        winner = comparison["winner"]
        winner_right = None
        if winner is not None:
            winner_results = comparison["runs"][winner]["results"]
            winner_right = is_hit(winner_results, expected_chunks, 1)
        winners.append({
            "id": golden["id"], "winner": winner, "right": winner_right,
        })

        for setup in SETUPS:
            run = runs[setup]
            results = run["results"][:TOP_K]
            row = {
                "id": golden["id"],
                "type": golden["type"],
                "question": golden["question"],
                "setup": setup,
                "retrieved": [result["chunk_id"] for result in results],
                "expected": expected_chunks,
                "hit_1": is_hit(results, expected_chunks, 1),
                "hit_3": is_hit(results, expected_chunks, 3),
                "total_ms": run["latency_ms"],
            }
            if with_answers:
                row.update(check_answer(golden, results))
                row["total_ms"] += row["generation_ms"]
            rows.append(row)

    return rows, winners


# ---------------------------------------------------------------
# STEP 5: Averages
# ---------------------------------------------------------------
def get_average(rows, field):
    """
    Return the average of one field, or None if there is no value.

    True counts as 1 and False as 0, so the average of hits is the
    hit rate. None means "not measured", so we leave it out.
    """
    values = [row[field] for row in rows if row.get(field) is not None]
    if len(values) == 0:
        return None
    return sum(values) / len(values)


def show_percent(value):
    """0.5 becomes "50%". None becomes "-"."""
    if value is None:
        return "-"
    return f"{value:.0%}"


# ---------------------------------------------------------------
# STEP 6: The report
# ---------------------------------------------------------------
def build_main_table(rows):
    """Return the main table: one line for each setup."""
    lines = [
        "| Setup | Hit@1 | Hit@3 | Term recall | Grounded | Average time |",
        "|---|---|---|---|---|---|",
    ]
    for setup in SETUPS:
        setup_rows = [row for row in rows if row["setup"] == setup]
        lines.append(
            f"| {setup} "
            f"| {show_percent(get_average(setup_rows, 'hit_1'))} "
            f"| {show_percent(get_average(setup_rows, 'hit_3'))} "
            f"| {show_percent(get_average(setup_rows, 'term_recall'))} "
            f"| {show_percent(get_average(setup_rows, 'grounded'))} "
            f"| {get_average(setup_rows, 'total_ms'):.0f} ms |"
        )
    return lines


def build_type_table(rows):
    """Return the hit@3 rate for each type of question."""
    types = ["exact", "relation", "paraphrase"]
    lines = [
        "| Setup | " + " | ".join(types) + " |",
        "|---|---|---|---|",
    ]
    for setup in SETUPS:
        cells = []
        for question_type in types:
            type_rows = [
                row for row in rows
                if row["setup"] == setup and row["type"] == question_type
            ]
            cells.append(show_percent(get_average(type_rows, "hit_3")))
        lines.append(f"| {setup} | " + " | ".join(cells) + " |")
    return lines


def build_miss_list(rows):
    """List every search that missed the right chunk completely."""
    lines = []
    for row in rows:
        if row["hit_3"] is False:
            lines.append(
                f"- {row['id']} {row['setup']}: \"{row['question']}\" "
                f"needs {row['expected']}, got {row['retrieved']}"
            )
    return lines or ["- None"]


def build_report(rows, winners, question_count):
    """Return the whole report as Markdown text."""
    lines = ["# Evaluation report", "",
             f"{question_count} questions, {len(SETUPS)} setups", ""]
    lines += ["## Results", ""] + build_main_table(rows)
    lines += ["", "## Hit@3 for each type of question", ""]
    lines += build_type_table(rows)

    lines += ["", "## Can we trust the live winner?", ""]
    winner_accuracy = show_percent(get_average(winners, "right"))
    lines.append(f"The winner had the right chunk in first place in "
                 f"{winner_accuracy} of the questions.")

    # An answer from the fallback would make the numbers wrong.
    fallback_count = len([
        row for row in rows if row.get("written_by") == "extractive fallback"
    ])
    if fallback_count > 0:
        lines += ["", f"WARNING: the LLM failed {fallback_count} times. "
                  "Term recall and grounding are not reliable."]

    lines += ["", "## Searches that missed the right chunk", ""]
    lines += build_miss_list(rows)
    return "\n".join(lines) + "\n"


def main():
    with_answers = "--retrieval-only" not in sys.argv

    print("STEP 1: Reading the golden queries")
    golden_queries = load_golden_queries()

    print("STEP 2-4: Searching and checking")
    rows, winners = evaluate(golden_queries, with_answers)

    print("STEP 5-6: Writing the report")
    report = build_report(rows, winners, len(golden_queries))
    REPORT_FILE.write_text(report, encoding="utf-8")

    details = {
        "hybrid_weights": DEFAULT_PROFILE, "rows": rows, "winners": winners,
    }
    details_text = json.dumps(details, indent=2, ensure_ascii=False)
    RESULTS_FILE.write_text(details_text, encoding="utf-8")

    print()
    print(report)
    print("Saved:", REPORT_FILE, "and", RESULTS_FILE)


if __name__ == "__main__":
    main()
