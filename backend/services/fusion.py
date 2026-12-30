"""
STEP 5 and 9: Hybrid retriever (fusion and reranking).

It asks several retrievers the same question and merges their answers.

Implementation steps in this file:
    STEP 1: Ask every retriever for its best candidates
    STEP 2: Merge the rankings with RRF (Reciprocal Rank Fusion)
    STEP 3: Rerank the merged list with two extra signals
    STEP 4: Return the best chunks with a full explanation

Where it fits in the RAG pipeline:
    question -> FAISS + Neo4j (+ BM25) -> [FUSE] -> answer

Try it from the project folder:
    python -m backend.services.fusion "tractor subsidy"
    python -m backend.services.fusion "tractor subsidy" --bm25
"""

import sys

from backend.services.bm25 import load_chunks, search_bm25, tokenize
from backend.services.faiss_service import search_faiss
from backend.services.kg import search_graph
from backend.services.tracing import trace

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
# How many candidates we take from each retriever before merging.
CANDIDATES = 10

# The "k" of the RRF formula. A bigger k makes the difference between
# rank 1 and rank 2 smaller.
RRF_K = 60

# Two sets of weights. You can choose one in the app.
#   retrievers: how much we trust each retriever. With faiss = 2.0, a
#               rank from FAISS gives twice the points.
#   score:      how much each signal counts in the final score.
#               Together they are 1.
WEIGHT_PROFILES = {
    # The values from the PRD.
    "prd": {
        "retrievers": {"faiss": 1.0, "graph": 1.0, "bm25": 1.0},
        "score": {"rrf": 0.55, "word_overlap": 0.30, "graph": 0.15},
    },
    # The best values from evals/tune_hybrid.py: trust FAISS more, and
    # use only the ranks.
    "tuned": {
        "retrievers": {"faiss": 2.0, "graph": 1.0, "bm25": 1.0},
        "score": {"rrf": 1.0, "word_overlap": 0.0, "graph": 0.0},
    },
}
DEFAULT_PROFILE = "tuned"


# ---------------------------------------------------------------
# STEP 1: Ask every retriever
# ---------------------------------------------------------------
def collect_results(question, level, include_bm25):
    """Return the results of each retriever, best result first."""
    all_results = {
        "faiss": search_faiss(question, level, CANDIDATES)["results"],
        "graph": search_graph(question, level, CANDIDATES)["results"],
    }

    if include_bm25:
        all_results["bm25"] = search_bm25(question, level, CANDIDATES)["results"]

    return all_results


# ---------------------------------------------------------------
# STEP 2: Merge with RRF
# ---------------------------------------------------------------
@trace("Merge with RRF")
def merge_with_rrf(all_results, rrf_k, retriever_weights):
    """
    Give each chunk points for its RANK in every list.

        points = weight of the retriever / (rrf_k + rank)

    We use ranks and not scores, because the scores of FAISS, BM25 and
    the graph are on different scales and cannot be added together.
    """
    merged = {}

    for retriever, results in all_results.items():
        weight = retriever_weights[retriever]

        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            # The first time we see a chunk, start it with zero points.
            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "rrf_score": 0.0,
                    "ranks": {},
                }

            merged[chunk_id]["rrf_score"] += weight / (rrf_k + rank)
            merged[chunk_id]["ranks"][retriever] = rank

    return merged


# ---------------------------------------------------------------
# STEP 3: Rerank
# ---------------------------------------------------------------
def get_word_overlap(question_words, text):
    """
    Return which part of the question's words is in the text.

    2 of 4 words found = 0.5
    """
    if len(question_words) == 0:
        return 0.0

    text_words = tokenize(text)
    found_words = [word for word in question_words if word in text_words]
    return len(found_words) / len(question_words)


@trace("Rerank")
def rerank(question, merged, graph_results, score_weights):
    """
    Calculate a final score between 0 and 1 for every chunk.

    Signal 1: the RRF score         (did the retrievers agree?)
    Signal 2: the word overlap      (are the question's words there?)
    Signal 3: the graph connections (how much does the graph know?)
    """
    if len(merged) == 0:
        return []

    question_words = tokenize(question)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in load_chunks()}

    # Number of connections for the chunks that the graph found.
    connections = {}
    for result in graph_results:
        connections[result["chunk_id"]] = result["neighbor_count"]

    # We divide by the highest value, so every signal is from 0 to 1.
    # default=1 prevents a division by zero if the graph found nothing.
    highest_rrf = max(item["rrf_score"] for item in merged.values())
    highest_connections = max(connections.values(), default=1)

    reranked = []
    for chunk_id, item in merged.items():
        chunk = chunks_by_id[chunk_id]

        rrf_signal = item["rrf_score"] / highest_rrf
        overlap_signal = get_word_overlap(question_words, chunk["text"])
        graph_signal = connections.get(chunk_id, 0) / highest_connections

        # The points of each signal. The UI draws them as a bar.
        points = {
            "rrf": score_weights["rrf"] * rrf_signal,
            "word_overlap": score_weights["word_overlap"] * overlap_signal,
            "graph": score_weights["graph"] * graph_signal,
        }
        final_score = sum(points.values())

        reranked.append({
            "chunk_id": chunk_id,
            "title": chunk["scheme_title"],
            "score": round(final_score, 3),
            "rrf_score": round(item["rrf_score"], 4),
            "ranks": item["ranks"],
            "signals": {
                "rrf": round(rrf_signal, 2),
                "word_overlap": round(overlap_signal, 2),
                "graph": round(graph_signal, 2),
            },
            "points": points,
            "text": chunk["text"],
        })

    # Highest score first. Equal scores are ordered by chunk_id.
    reranked.sort(key=lambda result: (-result["score"], result["chunk_id"]))
    return reranked


# ---------------------------------------------------------------
# STEP 4: The function other files will call
# ---------------------------------------------------------------
def search_hybrid(question, level="all", top_k=5,
                  include_bm25=False, rrf_k=RRF_K,
                  profile=DEFAULT_PROFILE):
    """
    Return the best chunks from all retrievers together.

    include_bm25:  False = FAISS + graph, True = FAISS + graph + BM25
    profile:       "prd" or "tuned", see WEIGHT_PROFILES
    """
    weights = WEIGHT_PROFILES[profile]
    all_results = collect_results(question, level, include_bm25)
    merged = merge_with_rrf(all_results, rrf_k, weights["retrievers"])
    reranked = rerank(
        question, merged, all_results["graph"], weights["score"]
    )

    return {
        "source": "hybrid",
        "retrievers": list(all_results.keys()),
        "results": reranked[:top_k],
    }


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.fusion "question" [--bm25]')
        return

    question = sys.argv[1]
    include_bm25 = "--bm25" in sys.argv
    answer = search_hybrid(question, top_k=3, include_bm25=include_bm25)

    print("Question:  ", question)
    print("Retrievers:", " + ".join(answer["retrievers"]))

    for rank, result in enumerate(answer["results"], start=1):
        print()
        print(f"{rank}. [{result['chunk_id']}] {result['title']}")
        print("   Final score:", result["score"])
        print("   Ranks:      ", result["ranks"])
        print("   RRF score:  ", result["rrf_score"])
        print("   Signals:    ", result["signals"])


if __name__ == "__main__":
    main()
