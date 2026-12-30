"""
STEP 4, PART 2: Build the FAISS index. Run this once.

Implementation steps in this file:
    STEP 1: Read chunks.json
    STEP 2: Turn every chunk into a vector (embedding)
    STEP 3: Put the vectors into a FAISS index
    STEP 4: Save the index and its metadata
    STEP 5: Check the result

Run it again only when chunks.json or the embedding model changes.

Run it from the project folder:
    python -m scripts.build_faiss
"""

import json
from pathlib import Path

import faiss

from backend.services.faiss_service import (
    EMBEDDING_MODEL,
    INDEX_FILE,
    META_FILE,
    embed_texts,
)

CHUNKS_FILE = Path("data/chunks/chunks.json")


def main():
    print("STEP 1: Reading chunks.json")
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print("  Chunks:", len(chunks))

    print("STEP 2: Creating the vectors with", EMBEDDING_MODEL)
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)
    number_of_vectors, vector_size = vectors.shape
    print("  Vectors:", number_of_vectors, "- numbers in each:", vector_size)

    # Show a small part of one vector, to see what an embedding is.
    print("  First 5 numbers of", chunks[0]["chunk_id"], ":", vectors[0][:5])

    print("STEP 3: Building the index")
    # Flat = compare the question with every vector (exact search).
    # IP   = inner product, which is cosine similarity for our vectors.
    index = faiss.IndexFlatIP(vector_size)
    index.add(vectors)

    print("STEP 4: Saving the index and the metadata")
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    # The order of the chunks here is the same as in the index.
    # That order is the only link between a vector and its chunk.
    meta = {"model": EMBEDDING_MODEL, "chunks": chunks}
    meta_text = json.dumps(meta, indent=2, ensure_ascii=False)
    META_FILE.write_text(meta_text, encoding="utf-8")
    print("  Saved:", INDEX_FILE)
    print("  Saved:", META_FILE)

    print("STEP 5: Checking the result")
    saved_index = faiss.read_index(str(INDEX_FILE))
    if saved_index.ntotal != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} vectors, found {saved_index.ntotal}"
        )
    print("  OK:", saved_index.ntotal, "vectors saved")
    print("DONE")


if __name__ == "__main__":
    main()
