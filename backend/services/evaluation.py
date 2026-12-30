"""
STEP 9: Read the evaluation results and prepare them for the UI.

The files are written by the scripts in the folder "evals":
    results_before.json   run_eval.py with the PRD weights
    results.json          run_eval.py with the tuned weights
    tuning_results.json   tune_hybrid.py

You do not run this file directly. main.py uses it for GET /evaluation.
"""

import json
from pathlib import Path

FILES = {
    "before": Path("evals/results_before.json"),
    "after": Path("evals/results.json"),
    "tuning": Path("evals/tuning_results.json"),
}

MEASURES = ["hit_1", "hit_3", "term_recall", "grounded", "total_ms"]
QUESTION_TYPES = ["exact", "relation", "paraphrase"]


def get_average(rows, field):
    """Return the average of one field, or None if it was not measured."""
    values = [row[field] for row in rows if row.get(field) is not None]
    if len(values) == 0:
        return None
    return sum(values) / len(values)


def summarize(results):
    """
    Turn the single rows into averages for each setup.

    Also returns the rows, because the UI shows every question.
    """
    rows = results["rows"]

    # Keep the order of the file, without repeating a setup.
    setups = list(dict.fromkeys(row["setup"] for row in rows))

    summary = []
    for setup in setups:
        setup_rows = [row for row in rows if row["setup"] == setup]
        line = {"setup": setup}
        for measure in MEASURES:
            line[measure] = get_average(setup_rows, measure)
        for question_type in QUESTION_TYPES:
            type_rows = [
                row for row in setup_rows if row["type"] == question_type
            ]
            line[question_type] = get_average(type_rows, "hit_3")
        summary.append(line)

    return {
        "summary": summary,
        "winner_right": get_average(results["winners"], "right"),
        "rows": rows,
    }


def load_evaluation():
    """Return all results that exist. A missing file becomes None."""
    evaluation = {}
    for name, file_path in FILES.items():
        if not file_path.exists():
            evaluation[name] = None
            continue

        content = json.loads(file_path.read_text(encoding="utf-8"))
        if name == "tuning":
            evaluation[name] = content
        else:
            evaluation[name] = summarize(content)

    return evaluation
