"""
STEP 8: Turn one report into short lessons ("What to notice").

Each function looks at ONE thing in the report and returns a sentence,
or None if there is nothing to say. No AI is used here: these are
simple rules, so the lessons are always based on the real result.
"""


def lesson_no_evidence(report):
    """FAISS always returns something, even for "hello"."""
    if report["scoreboard"] and report["winner"] is None:
        number = len(report["retrievals"].get("faiss", []))
        return (
            f"FAISS still returned {number} schemes, but no method found "
            "real evidence. **The nearest text is not always a relevant "
            "text.**"
        )
    return None


def lesson_empty_graph(report):
    """The graph knows only the facts that we extracted."""
    has_vector = len(report["retrievals"].get("faiss", [])) > 0
    has_graph = len(report["retrievals"].get("graph", [])) > 0
    if has_vector and not has_graph:
        return (
            "The graph found nothing. **It only knows titles, officers and "
            "benefits**, not the full text of a scheme."
        )
    return None


def lesson_first_place(report):
    """Do FAISS and the graph agree about the best scheme?"""
    vector_results = report["retrievals"].get("faiss", [])
    graph_results = report["retrievals"].get("graph", [])
    if len(vector_results) == 0 or len(graph_results) == 0:
        return None

    vector_first = vector_results[0]["chunk_id"]
    graph_first = graph_results[0]["chunk_id"]
    if vector_first == graph_first:
        return (
            f"FAISS and the graph both put `{vector_first}` first. "
            "**When two different methods agree, trust grows.**"
        )
    return (
        f"FAISS chose `{vector_first}` but the graph chose `{graph_first}`. "
        "**They search in different ways**, so read both and judge."
    )


def lesson_reranker(report):
    """Did the reranker change the first place?"""
    hybrid_results = report["retrievals"].get("hybrid", [])
    if len(hybrid_results) < 2:
        return None

    winner = hybrid_results[0]
    best_by_rank = max(hybrid_results, key=lambda item: item["rrf_score"])
    if winner["rrf_score"] < best_by_rank["rrf_score"]:
        return (
            f"By rank alone, `{best_by_rank['chunk_id']}` would be first. "
            f"**The reranker moved `{winner['chunk_id']}` above it.** "
            "Check if that was a good idea."
        )
    return None


def lesson_unused_chunks(report):
    """The LLM often needs fewer chunks than it gets."""
    given = len(report["retrieved_ids"])
    cited = len(report["citations"])
    if 0 < cited < given:
        return (
            f"The LLM received {given} chunks and cited {cited}. "
            "**Retrieving a chunk does not mean using it.**"
        )
    return None


def find_lessons(report):
    """Return all lessons that fit this report."""
    checks = [
        lesson_no_evidence,
        lesson_empty_graph,
        lesson_first_place,
        lesson_reranker,
        lesson_unused_chunks,
    ]

    # Without evidence, the other lessons would only confuse.
    first_lesson = lesson_no_evidence(report)
    if first_lesson is not None:
        return [first_lesson]

    lessons = []
    for check in checks:
        lesson = check(report)
        if lesson is not None:
            lessons.append(lesson)
    return lessons
