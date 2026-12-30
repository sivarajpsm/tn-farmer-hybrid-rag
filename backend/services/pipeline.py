"""
STEP 6 and 7: The complete RAG pipeline in one place.

Implementation steps in this file:
    STEP 1: Check the question            (input guardrail)
    STEP 2: Run and compare all search strategies
    STEP 3: Generate the answer from the results of the chosen mode
    STEP 4: Check the answer              (output guardrail)

The four modes (the names come from the PRD):
    traditional_rag   FAISS only
    k_graph           Neo4j only
    hybrid_rag        FAISS + Neo4j (+ BM25 if we want)
    bm25_only         BM25 only

Try it from the project folder:
    python -m backend.services.pipeline "What subsidy is there for tractors?"
    python -m backend.services.pipeline "What subsidy is there for tractors?" k_graph
"""

import sys

from openai import OpenAIError

from backend.services.bm25 import search_bm25
from backend.services.fusion import DEFAULT_PROFILE, WEIGHT_PROFILES
from backend.services.guardrail import check_input, check_output
from backend.services.kg import search_graph
from backend.services.llm import (
    build_context,
    find_cited_ids,
    generate_answer,
)
from backend.services.scoreboard import compare_strategies
from backend.services.tracing import trace

# Which strategy of the scoreboard belongs to each mode.
STRATEGY_OF_MODE = {
    "traditional_rag": "faiss",
    "k_graph": "graph",
    "hybrid_rag": "hybrid",
    "bm25_only": "bm25",
}


# ---------------------------------------------------------------
# The report: every answer has the same fields
# ---------------------------------------------------------------
def build_report(question, mode):
    """Return an empty report. The pipeline fills it step by step."""
    return {
        "question": question,
        "mode": mode,
        "blocked": False,
        "warnings": [],
        "retrieved_with": None,
        "retrieved_ids": [],
        "answer": "",
        "written_by": None,
        "citations": [],
        # The next fields are for the comparison in the UI.
        "winner": None,
        "runner_up": None,
        "winning_component": None,
        "criteria": None,
        "scoreboard": [],
        "retrievals": {},
        "hybrid_weights": None,
    }


# ---------------------------------------------------------------
# STEP 2: Run and compare the strategies
# ---------------------------------------------------------------
def add_comparison(report, question, level, top_k, include_bm25, rrf_k,
                   profile):
    """
    Run all strategies and write the comparison into the report.

    Returns the results that belong to the chosen mode.
    """
    # The mode "bm25_only" needs BM25, even if the switch is off.
    if report["mode"] == "bm25_only":
        include_bm25 = True

    comparison = compare_strategies(
        question, level, include_bm25, rrf_k, profile
    )
    report["hybrid_weights"] = {"profile": profile, **WEIGHT_PROFILES[profile]}

    for field in ["winner", "runner_up", "winning_component",
                  "criteria", "scoreboard"]:
        report[field] = comparison[field]

    # Keep the first results of every strategy, so that the UI can show
    # them next to each other.
    for name, run in comparison["runs"].items():
        report["retrievals"][name] = run["results"][:top_k]

    strategy = STRATEGY_OF_MODE[report["mode"]]
    report["retrieved_with"] = comparison["runs"][strategy]["provenance"]
    return report["retrievals"][strategy]


def retrieve_without_openai(report, question, level, top_k):
    """
    Retrieve when OpenAI is not available.

    FAISS needs OpenAI to embed the question, so there is no FAISS, no
    Hybrid and no comparison. The graph and BM25 still work.
    """
    if report["mode"] == "k_graph":
        found = search_graph(question, level, top_k)
        report["retrievals"]["graph"] = found["results"]
        report["retrieved_with"] = found["source"]
    else:
        found = search_bm25(question, level, top_k)
        report["retrievals"]["bm25"] = found["results"]
        report["retrieved_with"] = "bm25 (fallback)"

    report["warnings"].append("OpenAI is not available, so the comparison "
                              "was skipped.")
    return found["results"]


# ---------------------------------------------------------------
# The function that the API calls
# ---------------------------------------------------------------
def answer_question(question, mode="hybrid_rag", level="all", top_k=3,
                    include_bm25=False, rrf_k=60, profile=DEFAULT_PROFILE):
    """Run the full pipeline: check, retrieve, generate, check."""
    # STEP 1: Check the question. From here on we use only the safe
    # question, so personal data never reaches OpenAI.
    checked = check_input(question)
    question = checked["question"]

    report = build_report(question, mode)
    report["warnings"].extend(checked["warnings"])

    if checked["block_reason"] is not None:
        report["blocked"] = True
        report["answer"] = "Blocked: " + checked["block_reason"]
        return report

    return run_safe_question(
        report, question, level, top_k, include_bm25, rrf_k, profile
    )


@trace("Answer question")
def run_safe_question(report, question, level, top_k, include_bm25, rrf_k,
                      profile):
    """
    Run STEP 2 to 4. LangSmith records from here.

    Why not earlier? The first function gets the original question, and
    it could contain an Aadhaar number. LangSmith is an outside service,
    so it may only see the safe question.
    """
    # STEP 2: Retrieve and compare
    try:
        results = add_comparison(
            report, question, level, top_k, include_bm25, rrf_k, profile
        )
    except OpenAIError as error:
        print("OpenAI is not available:", error)
        results = retrieve_without_openai(report, question, level, top_k)

    report["retrieved_ids"] = [result["chunk_id"] for result in results]

    # STEP 3: Generate
    generated = generate_answer(question, results)
    report["written_by"] = generated["written_by"]
    report["citations"] = generated["citations"]

    # STEP 4: Check the answer
    checked = check_output(
        answer=generated["answer"],
        cited_ids=find_cited_ids(generated["answer"]),
        retrieved_ids=report["retrieved_ids"],
        evidence=build_context(results),
        question=question,
    )
    report["answer"] = checked["answer"]
    report["warnings"].extend(checked["warnings"])
    return report


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.pipeline "question" [mode]')
        print("Modes:", ", ".join(STRATEGY_OF_MODE))
        return

    question = sys.argv[1]
    mode = "hybrid_rag"
    if len(sys.argv) > 2:
        mode = sys.argv[2]

    report = answer_question(question, mode)

    print("Question: ", report["question"])
    print("Mode:     ", report["mode"], "- retrieved with", report["retrieved_with"])
    print("Given to the LLM:", report["retrieved_ids"])
    print("Written by:", report["written_by"])
    print("Winner:   ", report["winner"], "- runner-up:", report["runner_up"])
    print("Warnings: ", len(report["warnings"]))
    for warning in report["warnings"]:
        print("  !", warning)
    print()
    print(report["answer"])
    print()
    print("Citations:")
    for citation in report["citations"]:
        print(f"  [{citation['chunk_id']}] {citation['title']}")
        print("     ", citation["source_url"])


if __name__ == "__main__":
    main()
