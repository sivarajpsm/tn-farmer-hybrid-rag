"""
STEP 5, PART 2: Compare the strategies and choose a winner.

Implementation steps in this file:
    STEP 1: Run all retrievers at the same time and measure them
    STEP 2: Build the hybrid result from the same answers
    STEP 3: Judge every strategy with the SAME two checks
    STEP 4: Sort them and name the winner and the runner-up
    STEP 5: Explain in words why the winner won

Important: these checks are a quick estimate for one question. They do
not know the correct answer. Step 9 will test against correct answers.

Try it from the project folder:
    python -m backend.services.scoreboard "tractor subsidy"
    python -m backend.services.scoreboard "tractor subsidy" --bm25
"""

import sys
import time

from backend.services.bm25 import load_chunks, search_bm25, tokenize
from backend.services.faiss_service import search_faiss
from backend.services.fusion import (
    CANDIDATES,
    DEFAULT_PROFILE,
    RRF_K,
    WEIGHT_PROFILES,
    get_word_overlap,
    merge_with_rrf,
    rerank,
)
from backend.services.kg import search_graph
from backend.services.tracing import TracedThreadPool, trace

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
# The two checks are equally important.
WEIGHT_WORD_MATCH = 0.5
WEIGHT_AGREEMENT = 0.5

# We judge the first 3 results, because people mostly read those.
JUDGED_RESULTS = 3

# The names that the PRD wants to see for each strategy.
COMPONENT_NAMES = {
    "faiss": "FAISS Vector",
    "graph": "Neo4j K-Graph",
    "bm25": "BM25",
    "hybrid": "Reranker (Hybrid)",
}

FEASIBILITY = {
    "faiss": "Small cost: one OpenAI call per question",
    "graph": "No AI cost, but needs a Neo4j server",
    "bm25": "Free and local, no server needed",
    "hybrid": "Highest effort: needs OpenAI and Neo4j",
}


# ---------------------------------------------------------------
# STEP 1: Run the retrievers and measure the time
# ---------------------------------------------------------------
def run_with_timer(search_function, question, level):
    """Run one retriever. Return its answer and the time it took."""
    start = time.perf_counter()
    answer = search_function(question, level, CANDIDATES)
    seconds = time.perf_counter() - start

    # 1 second = 1000 milliseconds.
    return {
        "results": answer["results"],
        "provenance": answer["source"],
        "latency_ms": round(seconds * 1000),
    }


def run_retrievers(question, level, include_bm25):
    """
    Run all active retrievers at the same time.

    Each retriever gets its own thread. A thread is like one more
    worker: while FAISS waits for OpenAI, the graph can already search.
    """
    search_functions = {"faiss": search_faiss, "graph": search_graph}
    if include_bm25:
        search_functions["bm25"] = search_bm25

    with TracedThreadPool() as workers:
        # submit() starts the work and returns immediately.
        jobs = {}
        for name, search_function in search_functions.items():
            jobs[name] = workers.submit(
                run_with_timer, search_function, question, level
            )

        # result() waits until that job is finished.
        return {name: job.result() for name, job in jobs.items()}


# ---------------------------------------------------------------
# STEP 2: Build the hybrid result
# ---------------------------------------------------------------
def build_hybrid_run(question, runs, rrf_k, weights):
    """
    Merge the answers we already have.

    We do not search again: that would pay OpenAI twice.
    """
    start = time.perf_counter()
    all_results = {name: run["results"] for name, run in runs.items()}
    merged = merge_with_rrf(all_results, rrf_k, weights["retrievers"])
    reranked = rerank(
        question, merged, all_results["graph"], weights["score"]
    )
    merge_ms = round((time.perf_counter() - start) * 1000)

    # The retrievers run at the same time, so Hybrid only has to wait
    # for the slowest one.
    retrievers_ms = max(run["latency_ms"] for run in runs.values())

    return {
        "results": reranked,
        "provenance": " + ".join(run["provenance"] for run in runs.values()),
        "latency_ms": retrievers_ms + merge_ms,
    }


# ---------------------------------------------------------------
# STEP 3: Judge every strategy with the same checks
# ---------------------------------------------------------------
def get_top_ids(results):
    """Return the chunk ids of the first results."""
    return [result["chunk_id"] for result in results[:JUDGED_RESULTS]]


def check_word_match(question, results, texts_by_id):
    """
    Check 1: which part of the question's words is in the BEST result?

    1.0 = all the words, 0.0 = none of them
    """
    if len(results) == 0:
        return 0.0

    best_id = results[0]["chunk_id"]
    return get_word_overlap(tokenize(question), texts_by_id[best_id])


def check_agreement(results, retriever_runs):
    """
    Check 2: which part of the first results was found by at least TWO
    different retrievers?

    Two independent retrievers rarely make the same mistake, so
    agreement is a good sign. Hybrid is not counted as a retriever,
    because it only repeats what the others found.
    """
    top_ids = get_top_ids(results)
    if len(top_ids) == 0:
        return 0.0

    confirmed = 0
    for chunk_id in top_ids:
        found_by = 0
        for run in retriever_runs.values():
            if chunk_id in get_top_ids(run["results"]):
                found_by += 1
        if found_by >= 2:
            confirmed += 1

    return confirmed / len(top_ids)


def judge(name, run, question, retriever_runs, texts_by_id):
    """Create one row of the scoreboard."""
    word_match = check_word_match(question, run["results"], texts_by_id)
    agreement = check_agreement(run["results"], retriever_runs)
    score = WEIGHT_WORD_MATCH * word_match + WEIGHT_AGREEMENT * agreement

    return {
        "strategy": name,
        "score": round(score, 2),
        "word_match": round(word_match, 2),
        "agreement": round(agreement, 2),
        "latency_ms": run["latency_ms"],
        "provenance": run["provenance"],
        "feasibility": FEASIBILITY[name],
        "top_results": get_top_ids(run["results"]),
    }


# ---------------------------------------------------------------
# STEP 5: Explain the winner (used inside STEP 4)
# ---------------------------------------------------------------
def explain_winner(winner, runner_up):
    """Return a sentence that says why the winner won."""
    name = COMPONENT_NAMES[winner["strategy"]]
    text = (
        f"{name} won with {winner['score']}: its best result has "
        f"{winner['word_match']:.0%} of the question's words, and "
        f"{winner['agreement']:.0%} of its top results were confirmed "
        f"by a second retriever."
    )

    if winner["score"] == runner_up["score"]:
        other_name = COMPONENT_NAMES[runner_up["strategy"]]
        text += f" {other_name} has the same score, so the faster one won."

    return text


# ---------------------------------------------------------------
# STEP 4: The function other files will call
# ---------------------------------------------------------------
@trace("Compare strategies")
def compare_strategies(question, level="all", include_bm25=False,
                       rrf_k=RRF_K, profile=DEFAULT_PROFILE):
    """Run all active strategies and return the full scoreboard."""
    texts_by_id = {}
    for chunk in load_chunks():
        texts_by_id[chunk["chunk_id"]] = chunk["text"]

    retriever_runs = run_retrievers(question, level, include_bm25)
    hybrid_run = build_hybrid_run(
        question, retriever_runs, rrf_k, WEIGHT_PROFILES[profile]
    )
    all_runs = {**retriever_runs, "hybrid": hybrid_run}

    rows = []
    for name, run in all_runs.items():
        row = judge(name, run, question, retriever_runs, texts_by_id)
        rows.append(row)

    # Highest score first. If scores are equal, the faster one is first:
    # there is no reason to pay more for the same quality.
    rows.sort(key=lambda row: (-row["score"], row["latency_ms"]))
    winner = rows[0]
    runner_up = rows[1]

    # If even the best score is 0, nobody deserves to win.
    if winner["score"] == 0:
        return {
            "winner": None,
            "runner_up": None,
            "winning_component": None,
            "criteria": "No strategy found evidence for this question.",
            "scoreboard": rows,
            "runs": all_runs,
        }

    return {
        "winner": winner["strategy"],
        "runner_up": runner_up["strategy"],
        "winning_component": COMPONENT_NAMES[winner["strategy"]],
        "criteria": explain_winner(winner, runner_up),
        "scoreboard": rows,
        "runs": all_runs,
    }


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.scoreboard "question" [--bm25]')
        return

    question = sys.argv[1]
    report = compare_strategies(question, include_bm25="--bm25" in sys.argv)

    print("Question: ", question)
    print("Winner:   ", report["winner"])
    print("Runner-up:", report["runner_up"])
    print("Why:      ", report["criteria"])
    print()
    print("strategy  score  words  agree  time(ms)  top results")
    for row in report["scoreboard"]:
        print(
            row["strategy"].ljust(8),
            str(row["score"]).rjust(6),
            str(row["word_match"]).rjust(6),
            str(row["agreement"]).rjust(6),
            str(row["latency_ms"]).rjust(9),
            "",
            ", ".join(row["top_results"]),
        )


if __name__ == "__main__":
    main()
