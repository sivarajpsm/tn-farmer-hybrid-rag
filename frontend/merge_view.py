"""
STEP 8: Draw how several ranked lists become ONE Hybrid list.

Implementation steps in this file:
    STEP 1: Collect the ranks of the final schemes for each method
    STEP 2: Draw one list for each method on the left
    STEP 3: Draw the final list on the right
    STEP 4: Connect them with lines, like channels that feed a field

The picture is an SVG. SVG describes shapes with text:
    <text x="10" y="20">  writes a word at a position
    <path d="...">        draws a line
x goes to the right, and y goes DOWN.

You do not run this file directly. app.py uses it.
"""

from html import escape

from methods import METHODS

# ---------------------------------------------------------------
# Settings (all positions are in SVG units)
# ---------------------------------------------------------------
MAX_SCHEMES = 5

PICTURE_WIDTH = 960
LEFT_TEXT_END = 165      # the left lists end here
LINE_START = 178
LINE_END = 425
RIGHT_START = 440        # the final list starts here
BAR_WIDTH = 360          # length of a bar for the score 1.0

LEFT_ROW_HEIGHT = 27
GROUP_TITLE_HEIGHT = 30
GROUP_GAP = 20
RIGHT_ROW_HEIGHT = 72

TEXT_COLOR = "#1B2B26"
QUIET_COLOR = "#5B6B65"

# The three parts of the final score: name in the data, label, color.
SCORE_PARTS = [
    ("rrf", "Points from ranks", "#1F6F50"),
    ("word_overlap", "Your words", "#6FAE8F"),
    ("graph", "Graph links", "#C3DDCF"),
]
LINE_WIDTH = 3


def make_text(x, y, text, size=16, color=TEXT_COLOR, weight=400,
              anchor="start"):
    """Return one SVG text. escape() makes special signs harmless."""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">'
        f"{escape(text)}</text>"
    )


def add_ending(number):
    """1 -> 1st, 2 -> 2nd, 3 -> 3rd, 4 -> 4th."""
    endings = {1: "st", 2: "nd", 3: "rd"}
    return f"{number}{endings.get(number, 'th')}"


def shorten(text, length=52):
    """Cut a long title."""
    if len(text) <= length:
        return text
    return text[:length].rstrip() + "..."


# ---------------------------------------------------------------
# STEP 1: Collect the ranks
# ---------------------------------------------------------------
def collect_lists(schemes):
    """
    Return one sorted list for each method.

    Example: {"faiss": [(1, "state_5"), (2, "state_6")]}
    """
    lists = {}
    for method in ["faiss", "graph", "bm25"]:
        entries = []
        for scheme in schemes:
            if method in scheme["ranks"]:
                entries.append((scheme["ranks"][method], scheme["chunk_id"]))
        if len(entries) > 0:
            lists[method] = sorted(entries)
    return lists


# ---------------------------------------------------------------
# STEP 2: The lists on the left
# ---------------------------------------------------------------
def draw_left_lists(lists, retriever_weights):
    """
    Draw the lists.

    Returns the shapes, the start of every line, and the used height.
    """
    shapes = []
    line_starts = []
    y = 20

    for method, entries in lists.items():
        color = METHODS[method]["color"]
        name = METHODS[method]["name"]
        shapes.append(
            make_text(LEFT_TEXT_END, y, name, 17, color, 600, "end")
        )
        y += GROUP_TITLE_HEIGHT

        for rank, chunk_id in entries:
            label = f"{chunk_id}   {add_ending(rank)}"
            shapes.append(
                make_text(LEFT_TEXT_END, y, label, anchor="end")
            )
            # Text sits on its baseline, so its middle is 5 units higher.
            width = LINE_WIDTH * retriever_weights[method]
            line_starts.append((chunk_id, y - 5, color, width))
            y += LEFT_ROW_HEIGHT

        y += GROUP_GAP

    return shapes, line_starts, y


# ---------------------------------------------------------------
# STEP 3: The final list on the right
# ---------------------------------------------------------------
def draw_right_list(schemes, y):
    """Draw the final list. Returns the shapes and the line ends."""
    shapes = []
    line_ends = {}

    for position, scheme in enumerate(schemes, start=1):
        weight = 700 if position == 1 else 500
        title = f"{position}. {shorten(scheme['title'])}"
        shapes.append(make_text(RIGHT_START, y, title, 17, weight=weight))

        # The bar: one part for each signal. The API has calculated the
        # points already, so the picture always fits the real score.
        bar_x = RIGHT_START
        for signal, _, color in SCORE_PARTS:
            width = scheme["points"][signal] * BAR_WIDTH
            shapes.append(
                f'<rect x="{bar_x:.1f}" y="{y + 10}" width="{width:.1f}" '
                f'height="14" fill="{color}"/>'
            )
            bar_x += width

        shapes.append(
            make_text(round(bar_x + 10), y + 22,
                      f"{scheme['score']:.2f}", 16, weight=600)
        )
        line_ends[scheme["chunk_id"]] = y + 4
        y += RIGHT_ROW_HEIGHT

    return shapes, line_ends


# ---------------------------------------------------------------
# STEP 4: The lines
# ---------------------------------------------------------------
def draw_lines(line_starts, line_ends):
    """Connect every left entry with the same scheme on the right."""
    shapes = []
    middle = (LINE_START + LINE_END) / 2

    for chunk_id, start_y, color, width in line_starts:
        end_y = line_ends[chunk_id]
        # C draws a curve: it leaves and arrives in a flat direction.
        shapes.append(
            f'<path d="M {LINE_START} {start_y} C {middle} {start_y}, '
            f'{middle} {end_y}, {LINE_END} {end_y}" fill="none" '
            f'stroke="{color}" stroke-width="{width}" stroke-opacity="0.75"/>'
        )
    return shapes


def draw_legend(schemes, y):
    """Explain the colors of the score bar, if there is more than one."""
    used_parts = []
    for part in SCORE_PARTS:
        if any(scheme["points"][part[0]] > 0 for scheme in schemes):
            used_parts.append(part)
    shapes = []
    x = RIGHT_START
    for _, label, color in used_parts:
        shapes.append(
            f'<rect x="{x}" y="{y - 11}" width="12" height="12" '
            f'fill="{color}"/>'
        )
        shapes.append(make_text(x + 18, y, label, 14, QUIET_COLOR))
        x += 168
    return shapes


def draw_merge(hybrid_results, retriever_weights):
    """Return the HTML of the whole picture and its height."""
    schemes = hybrid_results[:MAX_SCHEMES]
    lists = collect_lists(schemes)

    left_shapes, line_starts, left_height = draw_left_lists(
        lists, retriever_weights
    )
    right_height = len(schemes) * RIGHT_ROW_HEIGHT

    # Put the shorter side in the middle of the longer side.
    right_top = 20 + max(0, (left_height - right_height) / 2)
    right_shapes, line_ends = draw_right_list(schemes, right_top)

    height = max(left_height, right_top + right_height) + 24
    shapes = (
        draw_lines(line_starts, line_ends)
        + left_shapes
        + right_shapes
        + draw_legend(schemes, height - 8)
    )

    # The picture is a small page of its own, so it must load the font
    # again. A narrow screen can scroll sideways.
    page = (
        "<style>"
        "@font-face {font-family: 'Anek Tamil'; font-weight: 100 800; "
        "src: url('/app/static/AnekTamil.woff2');}"
        "body {margin: 0; overflow-x: auto;}"
        "svg {font-family: 'Anek Tamil', sans-serif;}"
        "</style>"
        f'<svg width="{PICTURE_WIDTH}" height="{height:.0f}" role="img" '
        'aria-label="Ranked lists merging into the Hybrid list">'
        + "".join(shapes)
        + "</svg>"
    )
    return page, round(height) + 20
