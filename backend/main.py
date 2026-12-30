"""
STEP 7 and 9: The web service (API) of our RAG system, with FastAPI.

Implementation steps in this file:
    STEP 1: Describe what a valid request looks like
    STEP 2: GET  /health  -> is the service ready?
    STEP 3: POST /query   -> run the RAG pipeline
    STEP 4: GET  /evaluation -> the results of the evaluation
    STEP 5: Give a clear error if the FAISS index is missing

Where it fits:
    Streamlit (screen) -> HTTP -> [THIS API] -> pipeline.py

Start it from the project folder:
    python -m uvicorn backend.main:app --reload --port 8000

Then open the test page:
    http://127.0.0.1:8000/docs
"""

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.services.evaluation import load_evaluation
from backend.services.faiss_service import load_index
from backend.services.fusion import DEFAULT_PROFILE
from backend.services.pipeline import answer_question
from backend.services.tracing import is_tracing_on

app = FastAPI(title="Tamil Nadu Farmer Schemes - Hybrid RAG Lab")


# ---------------------------------------------------------------
# STEP 1: What a valid request looks like
# ---------------------------------------------------------------
class QueryRequest(BaseModel):
    """
    The data that the user sends to /query.

    FastAPI checks every field before our code runs. A wrong value,
    like top_k = 50, gets the error 422 automatically.

    Literal  = only these exact values are allowed
    ge, le   = greater or equal, less or equal
    """

    question: str
    mode: Literal[
        "traditional_rag", "k_graph", "hybrid_rag", "bm25_only"
    ] = "hybrid_rag"
    level: Literal["all", "state", "central"] = "all"
    top_k: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1)
    include_bm25_in_hybrid: bool = False
    hybrid_weights: Literal["prd", "tuned"] = DEFAULT_PROFILE


# ---------------------------------------------------------------
# STEP 2: GET /health
# ---------------------------------------------------------------
@app.get("/health")
def health():
    """Tell if the service is ready to answer questions."""
    try:
        index, chunks = load_index()
        faiss_ready = index.ntotal == len(chunks)
        indexed_chunks = index.ntotal
    except (FileNotFoundError, ValueError) as error:
        print("FAISS is not ready:", error)
        faiss_ready = False
        indexed_chunks = 0

    return {
        "status": "ok" if faiss_ready else "not ready",
        "faiss_ready": faiss_ready,
        "indexed_chunks": indexed_chunks,
        "langsmith_tracing": is_tracing_on(),
    }


# ---------------------------------------------------------------
# STEP 3: POST /query
# ---------------------------------------------------------------
@app.post("/query")
def query(request: QueryRequest):
    """Answer one question. All the work happens in pipeline.py."""
    return answer_question(
        question=request.question,
        mode=request.mode,
        level=request.level,
        top_k=request.top_k,
        include_bm25=request.include_bm25_in_hybrid,
        rrf_k=request.rrf_k,
        profile=request.hybrid_weights,
    )


# ---------------------------------------------------------------
# STEP 4: GET /evaluation
# ---------------------------------------------------------------
@app.get("/evaluation")
def evaluation():
    """Return the saved evaluation results. Nothing is measured here."""
    return load_evaluation()


# ---------------------------------------------------------------
# STEP 5: A clear error message
# ---------------------------------------------------------------
@app.exception_handler(FileNotFoundError)
def handle_missing_file(request, error):
    """
    Return the code 503 (service not ready) with the reason.

    Without this, the user would only see "Internal Server Error".
    """
    return JSONResponse(status_code=503, content={"detail": str(error)})
