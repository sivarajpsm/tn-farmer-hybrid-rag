"""
STEP 4, PART 1: BM25 keyword retriever.

It finds the chunks that contain the words of the question.

Implementation steps in this file:
    STEP 1: Read chunks.json
    STEP 2: Build the search text of each chunk (field boosting)
    STEP 3: Split text into words (tokenize)
    STEP 4: Build the BM25 index
    STEP 5: Score every chunk for the question
    STEP 6: Explain how much each word added to the score

Where it fits in the RAG pipeline:
    question -> [BM25 RETRIEVE] -> fuse -> answer

Try it from the project folder:
    python -m backend.services.bm25 "tractor subsidy"
"""

import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.services.tracing import trace

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
CHUNKS_FILE = Path("data/chunks/chunks.json")

# Normal English words that say nothing about the topic.
# We do NOT list "scheme" or "subsidy" here: BM25 already gives a low
# weight to words that are in many chunks.
STOP_WORDS = [
    "a", "about", "an", "and", "any", "are", "be", "can", "do", "does",
    "for", "from", "get", "give", "how", "i", "in", "is", "it", "me",
    "much", "my", "of", "on", "or", "should", "tell", "that", "the",
    "there", "this", "to", "what", "when", "which", "who", "will", "with",
]


# ---------------------------------------------------------------
# STEP 1: Read the chunks
# ---------------------------------------------------------------
def load_chunks():
    """Read chunks.json and return a list of dictionaries."""
    return json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------
# STEP 2: Build the search text
# ---------------------------------------------------------------
def build_search_text(chunk):
    """
    Join the title, the aliases and the text of one chunk.

    The title and the aliases are already inside the text. Adding them
    again makes BM25 count them twice, so a match in the name is worth
    more. This is called field boosting.
    """
    aliases = " ".join(chunk["aliases"])
    return chunk["scheme_title"] + " " + aliases + " " + chunk["text"]


# ---------------------------------------------------------------
# STEP 3: Split text into words
# ---------------------------------------------------------------
def tokenize(text):
    """
    Turn text into a list of simple words.

    "Which loans?" becomes ["loan"]

    Questions and chunks MUST use the same function. If only one of
    them changed "loans" to "loan", they would never match.
    """
    words = []

    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue

        # Remove a plural "s": "loans" becomes "loan".
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]

        words.append(word)

    return words


# ---------------------------------------------------------------
# STEP 4: Build the index
# ---------------------------------------------------------------
def build_index(chunks):
    """Return a BM25 index. It stays in memory, so no file is needed."""
    all_words = []
    for chunk in chunks:
        search_text = build_search_text(chunk)
        all_words.append(tokenize(search_text))

    return BM25Okapi(all_words)


# ---------------------------------------------------------------
# STEP 6: Explain the score (used inside STEP 5)
# ---------------------------------------------------------------
def explain_score(index, words, position):
    """
    Return how many points each word gave to one chunk.

    A BM25 score is a sum: one part for every word of the question.
    So we can ask BM25 for each word alone.
    """
    reasons = []
    for word in words:
        word_score = index.get_scores([word])[position]
        if word_score > 0:
            reasons.append(f"'{word}' (+{word_score:.2f})")
    return reasons


# ---------------------------------------------------------------
# STEP 5: Search. This is the function other files will call.
# ---------------------------------------------------------------
@trace("BM25 search", "retriever")
def search_bm25(question, level="all", top_k=5):
    """
    Return the best chunks for a question.

    level:  "all", "state" or "central"
    top_k:  how many chunks to return
    """
    chunks = load_chunks()
    index = build_index(chunks)

    words = tokenize(question)
    scores = index.get_scores(words)

    results = []
    for position, chunk in enumerate(chunks):
        score = float(scores[position])

        # Skip chunks of the wrong level.
        if level != "all" and chunk["level"] != level:
            continue

        # A score of 0 means that no word of the question was found.
        if score <= 0:
            continue

        results.append({
            "chunk_id": chunk["chunk_id"],
            "title": chunk["scheme_title"],
            "score": round(score, 2),
            "reasons": explain_score(index, words, position),
            "text": chunk["text"],
        })

    # Highest score first. Equal scores are ordered by chunk_id.
    results.sort(key=lambda result: (-result["score"], result["chunk_id"]))

    return {
        "source": "bm25",
        "words": words,
        "results": results[:top_k],
    }


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.bm25 "your question"')
        return

    question = sys.argv[1]
    answer = search_bm25(question, top_k=3)

    print("Question:", question)
    print("Words:   ", answer["words"])

    if len(answer["results"]) == 0:
        print("No chunk contains these words.")

    for rank, result in enumerate(answer["results"], start=1):
        print()
        print(f"{rank}. [{result['chunk_id']}] {result['title']}")
        print("   Score:", result["score"], "=", " ".join(result["reasons"]))


if __name__ == "__main__":
    main()
