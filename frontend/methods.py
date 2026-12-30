"""
STEP 8: The names, colors and explanations of the search methods.

Every method keeps the SAME color on the whole page. So when you see
blue, it is always FAISS. All other frontend files use this file.
"""

METHODS = {
    "faiss": {
        "name": "FAISS",
        "color": "#2B6CB0",
        "idea": "Finds text with a similar meaning",
    },
    "graph": {
        "name": "Knowledge graph",
        "color": "#8A3F8F",
        "idea": "Finds schemes connected to your words",
    },
    "bm25": {
        "name": "BM25",
        "color": "#A86A00",
        "idea": "Finds text with exactly your words",
    },
    "hybrid": {
        "name": "Hybrid",
        "color": "#1F6F50",
        "idea": "Merges the other lists into one",
    },
}

# mode     = the name that the API understands
# method   = which method above does the search
# button   = the text on the button (from the PRD)
MODES = [
    {"mode": "traditional_rag", "method": "faiss",
     "button": "Traditional RAG (FAISS)"},
    {"mode": "k_graph", "method": "graph",
     "button": "K-Graph (Neo4j)"},
    {"mode": "hybrid_rag", "method": "hybrid",
     "button": "Hybrid RAG (FAISS+KG)"},
    {"mode": "bm25_only", "method": "bm25",
     "button": "BM25 Lexical Lab"},
]


def get_mode_info(mode):
    """Return the entry of MODES that belongs to a mode name."""
    for info in MODES:
        if info["mode"] == mode:
            return info
    raise ValueError(f"Unknown mode: {mode}")


def colored_bar(method, value):
    """Return an HTML bar in the color of the method. value: 0 to 1."""
    # A similarity can be slightly below 0, but a width cannot.
    percent = max(0, value) * 100
    color = METHODS[method]["color"]
    return (
        "<div style='background:#EDF3F0;height:10px'>"
        f"<div style='background:{color};height:10px;width:{percent:.0f}%'>"
        "</div></div>"
    )


def colored_title(method, text):
    """Return a small HTML title with the color dot of the method."""
    color = METHODS[method]["color"]
    return (
        "<div style='font-size:1.15rem;font-weight:600'>"
        f"<span style='color:{color}'>&#9679;</span> {text}</div>"
    )
