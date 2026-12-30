"""
STEP 4, PART 2: FAISS vector retriever (Traditional RAG).

It finds the chunks whose MEANING is closest to the question.

Implementation steps in this file:
    STEP 1: Turn text into vectors with OpenAI (embedding)
    STEP 2: Normalize the vectors, so we can compare their direction
    STEP 3: Load the saved FAISS index and its metadata
    STEP 4: Search for the chunks closest to the question

Where it fits in the RAG pipeline:
    question -> [FAISS RETRIEVE] -> fuse -> answer

Before you run this file, build the index once:
    python -m scripts.build_faiss

Then try it from the project folder:
    python -m backend.services.faiss_service "rain destroyed my crop"
"""

import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from backend.services.tracing import trace

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
load_dotenv()

INDEX_FILE = Path("data/faiss/schemes.index")
META_FILE = Path("data/faiss/meta.json")

# The chunks and the questions MUST use the same model. Two different
# models give vectors that cannot be compared with each other.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------------
# STEP 1 and 2: Text -> normalized vectors
# ---------------------------------------------------------------
@trace("Create embedding")
def embed_texts(texts):
    """
    Turn a list of texts into a table of numbers.

    One row is one text. With text-embedding-3-small, each row has
    1536 numbers. Texts with a similar meaning get similar numbers.
    """
    # STEP 1: Ask OpenAI for the vectors. OpenAI() reads the key
    # OPENAI_API_KEY from the environment.
    client = OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)

    rows = []
    for item in response.data:
        rows.append(item.embedding)

    # FAISS accepts only this number type (32-bit decimals).
    vectors = np.array(rows, dtype="float32")

    # STEP 2: Give every vector the length 1. After this, multiplying
    # two vectors (inner product) gives their cosine similarity.
    faiss.normalize_L2(vectors)
    return vectors


# ---------------------------------------------------------------
# STEP 3: Load the index and the metadata
# ---------------------------------------------------------------
def load_index():
    """
    Return the FAISS index and the list of chunks.

    FAISS stores only vectors and their positions: 0, 1, 2 and so on.
    meta.json tells us which chunk belongs to each position.
    """
    if not INDEX_FILE.exists() or not META_FILE.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run: python -m scripts.build_faiss"
        )

    index = faiss.read_index(str(INDEX_FILE))
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))

    # Stop if the index was built with a different model.
    if meta["model"] != EMBEDDING_MODEL:
        raise ValueError(
            f"The index uses {meta['model']}, but the settings say "
            f"{EMBEDDING_MODEL}. Build the index again."
        )

    return index, meta["chunks"]


# ---------------------------------------------------------------
# STEP 4: Search. This is the function other files will call.
# ---------------------------------------------------------------
@trace("FAISS search", "retriever")
def search_faiss(question, level="all", top_k=5):
    """
    Return the chunks closest in meaning to the question.

    level:  "all", "state" or "central"
    top_k:  how many chunks to return
    """
    # OpenAI does not accept an empty text.
    if question.strip() == "":
        return {"source": "faiss", "results": []}

    index, chunks = load_index()
    question_vector = embed_texts([question])

    # We ask for ALL chunks, best first, and filter by level afterwards.
    # If we asked for only 5, the filter could leave us with none.
    # This is fine for 21 chunks, but not for millions.
    scores, positions = index.search(question_vector, index.ntotal)

    results = []

    # [0] = the results of our first question. We only sent one.
    for score, position in zip(scores[0], positions[0]):
        chunk = chunks[position]

        if level != "all" and chunk["level"] != level:
            continue

        results.append({
            "chunk_id": chunk["chunk_id"],
            "title": chunk["scheme_title"],
            "score": round(float(score), 3),
            "reasons": [f"meaning similarity {score:.3f}"],
            "text": chunk["text"],
        })

    return {"source": "faiss", "results": results[:top_k]}


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.faiss_service "your question"')
        return

    question = sys.argv[1]
    answer = search_faiss(question, top_k=3)

    print("Question:", question)
    for rank, result in enumerate(answer["results"], start=1):
        print()
        print(f"{rank}. [{result['chunk_id']}] {result['title']}")
        print("   Similarity:", result["score"])


if __name__ == "__main__":
    main()
