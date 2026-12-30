"""
STEP 9, PART 2: Find better weights for Hybrid, in a fair way.

Implementation steps in this file:
    STEP 1: Search all questions ONCE with FAISS, graph and BM25
    STEP 2: Merge these results again and again with other weights
    STEP 3: Choose the best weights with the TUNING questions
    STEP 4: Test the choice with the HOLDOUT questions

Why two groups of questions? If we choose the weights with some
questions and also test with them, the result looks too good. That is
like practising with the real exam paper. The holdout questions are
the real exam: we use them only at the end and never to choose.

Only the search is measured, so no LLM is needed.

Run it from the project folder:
    python -m evals.tune_hybrid
"""

import json
from pathlib import Path

from backend.services.fusion import RRF_K, merge_with_rrf, rerank
from backend.services.scoreboard import run_retrievers
from evals.run_eval import is_hit, show_percent

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
TUNING_FILE = Path("evals/golden_queries.json")
HOLDOUT_FILE = Path("evals/holdout_queries.json")
RESULTS_FILE = Path("evals/tuning_results.json")

# How the three signals of the reranker are mixed.
PRD_SCORE = {"rrf": 0.55, "word_overlap": 0.30, "graph": 0.15}
NO_GRAPH_LINKS = {"rrf": 0.70, "word_overlap": 0.30, "graph": 0.0}
ONLY_RRF = {"rrf": 1.0, "word_overlap": 0.0, "graph": 0.0}

# Our candidates. "faiss" is the weight of FAISS in RRF. The graph and
# BM25 always have the weight 1. We test only a few ideas, each with a
# reason: hundreds of combinations would find a lucky one.
#
# The order is important: if two are equally good, the FIRST one wins,
# because it is closer to the PRD.
CANDIDATES = [
    {"name": "PRD weights", "faiss": 1.0, "score": PRD_SCORE},
    {"name": "FAISS x2", "faiss": 2.0, "score": PRD_SCORE},
    {"name": "FAISS x3", "faiss": 3.0, "score": PRD_SCORE},
    {"name": "No graph links", "faiss": 1.0, "score": NO_GRAPH_LINKS},
    {"name": "FAISS x2, no graph links", "faiss": 2.0,
     "score": NO_GRAPH_LINKS},
    {"name": "FAISS x3, no graph links", "faiss": 3.0,
     "score": NO_GRAPH_LINKS},
    {"name": "FAISS x2, only RRF", "faiss": 2.0, "score": ONLY_RRF},
    {"name": "FAISS x3, only RRF", "faiss": 3.0, "score": ONLY_RRF},
]


# ---------------------------------------------------------------
# STEP 1: Search every question once
# ---------------------------------------------------------------
def load_questions(file_path):
    """Read the questions. Skip those that have no right chunk."""
    questions = json.loads(file_path.read_text(encoding="utf-8"))
    return [item for item in questions if len(item["expected_chunks"]) > 0]


def search_questions(questions):
    """Return each question together with the results of 3 retrievers."""
    searched = []
    for item in questions:
        print("  Searching:", item["question"])
        runs = run_retrievers(item["question"], "all", include_bm25=True)
        lists = {name: run["results"] for name, run in runs.items()}
        searched.append({"question": item, "lists": lists})
    return searched


# ---------------------------------------------------------------
# STEP 2: Merge with the weights of one candidate
# ---------------------------------------------------------------
def merge(searched_item, candidate, with_bm25):
    """Return the Hybrid results for one question."""
    lists = dict(searched_item["lists"])
    if not with_bm25:
        del lists["bm25"]

    retriever_weights = {
        "faiss": candidate["faiss"], "graph": 1.0, "bm25": 1.0,
    }
    merged = merge_with_rrf(lists, RRF_K, retriever_weights)
    question_text = searched_item["question"]["question"]
    return rerank(question_text, merged, lists["graph"], candidate["score"])


def measure(searched, get_results):
    """
    Return hit@1 and hit@3 over all questions.

    get_results is a function: it gets one searched question and
    returns the ranked results that we want to measure.
    """
    hits_1 = 0
    hits_3 = 0
    for item in searched:
        results = get_results(item)
        expected = item["question"]["expected_chunks"]
        hits_1 += is_hit(results, expected, 1)
        hits_3 += is_hit(results, expected, 3)

    total = len(searched)
    return {"hit_1": hits_1 / total, "hit_3": hits_3 / total}


def measure_candidate(searched, candidate, with_bm25):
    """Measure one candidate."""
    return measure(
        searched, lambda item: merge(item, candidate, with_bm25)
    )


def measure_faiss(searched):
    """Measure FAISS alone. It is the result that Hybrid must beat."""
    return measure(searched, lambda item: item["lists"]["faiss"])


def print_line(name, result):
    """Print one line of a table."""
    print(
        "  " + name.ljust(28),
        show_percent(result["hit_1"]).rjust(6),
        show_percent(result["hit_3"]).rjust(6),
    )


# ---------------------------------------------------------------
# STEP 3: Choose with the tuning questions
# ---------------------------------------------------------------
def choose_best(searched, with_bm25):
    """
    Return the best candidate.

    Hit@3 is most important, because the LLM reads three chunks.
    If two are equal, hit@1 decides.
    """
    best_candidate = None
    best_key = None

    for candidate in CANDIDATES:
        result = measure_candidate(searched, candidate, with_bm25)
        print_line(candidate["name"], result)

        # ">" and not ">=": if equal, we keep the earlier candidate.
        key = (result["hit_3"], result["hit_1"])
        if best_key is None or key > best_key:
            best_candidate = candidate
            best_key = key

    return best_candidate


# ---------------------------------------------------------------
# Run all the steps in order
# ---------------------------------------------------------------
def tune(tuning, holdout, with_bm25):
    """Run STEP 3 and 4 for Hybrid without or with BM25."""
    title = "Hybrid + BM25" if with_bm25 else "Hybrid"

    print()
    print(f"STEP 3: {title}, {len(tuning)} tuning questions")
    print("  " + "Weights".ljust(28), " Hit@1  Hit@3")
    print_line("(FAISS alone)", measure_faiss(tuning))
    best = choose_best(tuning, with_bm25)
    print("  Best:", best["name"])

    print(f"STEP 4: {title}, {len(holdout)} holdout questions")
    comparison = {
        "FAISS alone": measure_faiss(holdout),
        "Before (PRD weights)": measure_candidate(
            holdout, CANDIDATES[0], with_bm25
        ),
        "After: " + best["name"]: measure_candidate(
            holdout, best, with_bm25
        ),
    }
    for name, result in comparison.items():
        print_line(name, result)

    return {"best": best, "holdout": comparison}


def main():
    print("STEP 1: Searching the tuning questions")
    tuning = search_questions(load_questions(TUNING_FILE))
    print("STEP 1: Searching the holdout questions")
    holdout = search_questions(load_questions(HOLDOUT_FILE))

    report = {
        "Hybrid": tune(tuning, holdout, with_bm25=False),
        "Hybrid + BM25": tune(tuning, holdout, with_bm25=True),
    }

    RESULTS_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print()
    print("Saved:", RESULTS_FILE)


if __name__ == "__main__":
    main()
