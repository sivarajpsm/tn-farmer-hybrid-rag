"""
STEP 9, PART 4: LangSmith tracing. See inside every request.

A trace is a recording of one request: every step, its input, its
output and its time. LangSmith shows it as a tree.

Implementation steps in this file:
    STEP 1: Check if tracing is switched on in .env
    STEP 2: @trace(...) records a function, or does nothing
    STEP 3: Record the tokens of the OpenAI calls too
    STEP 4: Threads that keep the tree together

The app works the same without LangSmith. Then @trace does nothing.

Switch it on in the .env file, and start the API again:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=your-key
    LANGSMITH_PROJECT=tn-farmer-rag
"""

import os

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.utils import ContextThreadPoolExecutor
from langsmith.wrappers import wrap_openai

load_dotenv()


# ---------------------------------------------------------------
# STEP 1: Is tracing on?
# ---------------------------------------------------------------
def is_tracing_on():
    """Return True if LangSmith is switched on and has a key."""
    switched_on = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    has_key = os.getenv("LANGSMITH_API_KEY", "") != ""
    return switched_on and has_key


# ---------------------------------------------------------------
# STEP 2: The decorator
# ---------------------------------------------------------------
def trace(name, run_type="chain"):
    """
    Record a function in LangSmith.

    We write it above a function, like this:

        @trace("FAISS search", "retriever")
        def search_faiss(...):

    This is a decorator: it puts something around a function without
    changing the function itself.

    run_type only changes the icon in LangSmith:
        "chain"      a normal step
        "retriever"  a search
    """
    if is_tracing_on():
        return traceable(name=name, run_type=run_type)

    # Tracing is off: give the function back without any change.
    def do_nothing(function):
        return function

    return do_nothing


# ---------------------------------------------------------------
# STEP 3: The OpenAI client
# ---------------------------------------------------------------
def prepare_client(client):
    """Let LangSmith also record the model and tokens of each call."""
    if is_tracing_on():
        return wrap_openai(client)
    return client


# ---------------------------------------------------------------
# STEP 4: Threads
# ---------------------------------------------------------------
# A normal thread does not know which request it belongs to, so FAISS
# and the graph would show up as separate trees. This version tells
# every thread its request. Without tracing it is a normal thread pool.
TracedThreadPool = ContextThreadPoolExecutor
