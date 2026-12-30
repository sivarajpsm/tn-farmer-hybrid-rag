"""
STEP 8: Draw the Knowledge Graph results as an interactive picture.

Implementation steps in this file:
    STEP 1: Create an empty network
    STEP 2: Add one node for each scheme
    STEP 3: Add its officers and benefits
    STEP 4: Return the picture as HTML, so Streamlit can show it

You do not run this file directly. app.py uses it.
"""

from textwrap import wrap

from pyvis.network import Network

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
GRAPH_HEIGHT = 440
LABEL_LINE_LENGTH = 16
MAX_LABEL_LINES = 2
LABEL_SIZE = 27

# We draw only these three kinds of nodes. Level, state and crop are
# almost the same for every scheme, so they would only hide the
# interesting connections.
NODE_COLORS = {
    "Scheme": "#8A3F8F",
    "Officer": "#0E7C86",
    "Benefit": "#C2571A",
}


def make_safe(text):
    """
    Remove < and > from the text.

    The text comes from a website and we put it into HTML. Without
    these two signs it can never act as HTML code.
    """
    return text.replace("<", " ").replace(">", " ")


def make_label(text):
    """Break a long text into two short lines, so it fits the node."""
    lines = wrap(text, LABEL_LINE_LENGTH)
    if len(lines) > MAX_LABEL_LINES:
        lines = lines[:MAX_LABEL_LINES]
        lines[-1] += "..."
    return "\n".join(lines)


def add_node(network, node_id, node_type, text):
    """Add one node. The full text appears when the mouse is over it."""
    text = make_safe(text)
    network.add_node(
        node_id,
        label=make_label(text),
        title=node_type + ": " + text,
        color=NODE_COLORS[node_type],
        shape="dot",
        size=40 if node_type == "Scheme" else 24,
        font={"size": LABEL_SIZE, "color": "#1B2B26"},
    )


def draw_graph(graph_results):
    """Return the HTML of the picture for the given graph results."""
    # STEP 1: "in_line" puts all the code into the HTML, so the picture
    # also works without internet.
    network = Network(
        height=f"{GRAPH_HEIGHT - 40}px",
        width="100%",
        directed=True,
        cdn_resources="in_line",
    )

    # The nodes push each other away until everything is in balance.
    #   gravity:          how strongly they push (negative = push away)
    #   central_gravity:  how strongly the middle pulls them back
    #   overlap=1:        nodes may not cover each other
    network.barnes_hut(
        gravity=-12000, central_gravity=0.5, spring_length=190, overlap=1
    )

    # Straight lines are easier to follow than curved ones.
    network.set_edge_smooth("continuous")

    for scheme in graph_results:
        # STEP 2: The scheme itself
        scheme_id = scheme["chunk_id"]
        add_node(network, scheme_id, "Scheme", scheme["title"])

        # STEP 3: Everything that is connected to it
        for fact in scheme["facts"]:
            if fact["node_type"] not in NODE_COLORS:
                continue

            # Two schemes with the same officer get the same id here.
            # So they share ONE node, just like MERGE in Neo4j.
            node_id = fact["node_type"] + ":" + fact["node_name"]
            add_node(network, node_id, fact["node_type"], fact["node_name"])
            network.add_edge(
                scheme_id,
                node_id,
                title=fact["relationship"],
                color="#94a3b8",
            )

    # STEP 4: The page has its own layout, so remove the second frame
    # that pyvis draws around the picture.
    picture = network.generate_html()
    picture = picture.replace("border: 1px solid lightgray;", "border: 0;")

    # Start from the same position each time. Without a seed, the same
    # question would give a different picture after every click.
    return picture.replace(
        "var options = {", 'var options = {"layout": {"randomSeed": 7}, '
    )
