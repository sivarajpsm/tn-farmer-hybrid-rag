"""
STEP 2, PART 2: Turn the raw HTML into one clean Markdown file per scheme.

Implementation steps in this file:
    STEP 1: Load the saved HTML into BeautifulSoup
    STEP 2: Remove the noise (scripts, images, "Top" links)
    STEP 3: Find the State section and the Central section
    STEP 4: Keep only the rows we want (drop Kerala and Karnataka)
    STEP 5: Turn each row into simple lines of text
    STEP 6: Split the lines into schemes
    STEP 7: Save one Markdown file per scheme
    STEP 8: Check the result

Where it fits in the RAG pipeline:
    capture -> [CLEAN] -> chunk -> index -> retrieve -> answer

Run it from the project folder:
    python scripts/html_to_markdown.py
"""

import html
import re
from pathlib import Path

from bs4 import BeautifulSoup

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
RAW_FILE = Path("data/raw/Schemes.html")
MARKDOWN_FOLDER = Path("data/markdown")
PAGE_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

# We found these by reading the page. If TNAU changes the page,
# STEP 8 will tell us that these settings need an update.
WANTED_REGION = "Tamil Nadu"
UNWANTED_REGIONS = ["Kerala", "Karnataka"]
REGION_HEADING_COLOR = "#663300"
EXPECTED_COUNTS = {"state": 12, "central": 5}

# Two schemes on the page have no number, so we list how they begin.
UNNUMBERED_TITLES = ["Promoting SRI in", "Distribution of Conoweeder"]

# Typing mistakes in the source. Joined words would hide the text from
# BM25, because BM25 matches whole words.
TEXT_FIXES = {
    "Certifiedseeds": "Certified seeds",
    "CropLoan": "Crop Loan",
    "Agricult-ural": "Agricultural",
    "bythem": "by them",
    "otherFarm": "other Farm",
    "or50%": "or 50%",
    "agricultural1": "agricultural",
    "&above": "& above",
    "Land Development Scheme Area of operation": "Land Development Scheme",
}

# A marker that means "a new line starts here". We need our own marker
# because the HTML file has line breaks that carry no meaning.
NEW_LINE = "[[NEW_LINE]]"


# ---------------------------------------------------------------
# Small helper functions for text
# ---------------------------------------------------------------
def clean_text(text):
    """Fix symbols, extra spaces and known typing mistakes."""
    # "&amp;" becomes "&".
    text = html.unescape(text)

    # split() cuts at any white space; join() puts back single spaces.
    text = " ".join(text.split())

    # "(IAMWARM )" becomes "(IAMWARM)".
    text = text.replace("( ", "(").replace(" )", ")")

    for wrong, correct in TEXT_FIXES.items():
        text = text.replace(wrong, correct)

    return text


def split_into_lines(text):
    """Split text at our NEW_LINE marker and drop the empty lines."""
    lines = []
    for part in text.split(NEW_LINE):
        line = clean_text(part)
        if line != "" and line != "-":
            lines.append(line)
    return lines


def add_line_markers(element):
    """Put NEW_LINE markers where the browser would start a new line."""
    for br in element.find_all("br"):
        br.replace_with(NEW_LINE)

    for paragraph in element.find_all("p"):
        paragraph.insert(0, NEW_LINE)
        paragraph.append(NEW_LINE)

    for item in element.find_all("li"):
        item.insert(0, NEW_LINE + "- ")
        item.append(NEW_LINE)


# ---------------------------------------------------------------
# STEP 1: Load the HTML
# ---------------------------------------------------------------
def load_html():
    """Read the saved page and return a BeautifulSoup object."""
    html_text = RAW_FILE.read_text(encoding="utf-8")
    return BeautifulSoup(html_text, "html.parser")


# ---------------------------------------------------------------
# STEP 2: Remove the noise
# ---------------------------------------------------------------
def remove_noise(soup):
    """Delete the parts that carry no scheme information."""
    for tag in soup.find_all(["script", "style", "img", "hr"]):
        tag.decompose()

    # The page repeats a "Top" link after every scheme.
    for link in soup.find_all("a"):
        if link.get_text(strip=True) == "Top":
            link.decompose()


# ---------------------------------------------------------------
# STEP 3: Find a section
# ---------------------------------------------------------------
def find_section_rows(soup, anchor_id):
    """
    Return the main rows of one section.

    "sls" marks the State section and "cs" marks the Central section.
    These are the same names that we saw after "#" in the URLs.
    """
    anchor = soup.find(id=anchor_id)
    section_table = anchor.find_parent("table")

    # recursive=False means "direct children only". Without it we would
    # also get the rows of the smaller tables inside each scheme.
    table_body = section_table.find("tbody", recursive=False)
    return table_body.find_all("tr", recursive=False)


# ---------------------------------------------------------------
# STEP 4: Keep only Tamil Nadu
# ---------------------------------------------------------------
def keep_wanted_region(rows):
    """
    Keep only the rows under the "Tamil Nadu" heading.

    A region heading covers every row below it until the next region
    heading. So we remember the current region while we move down.
    """
    kept_rows = []
    current_region = None

    for row in rows:
        heading = row.find("font", color=REGION_HEADING_COLOR)
        if heading is not None:
            current_region = clean_text(heading.get_text())
            print("  Found region:", current_region)

            # The heading is not part of a scheme, so remove it.
            heading.decompose()

        if current_region == WANTED_REGION:
            kept_rows.append(row)

    return kept_rows


# ---------------------------------------------------------------
# STEP 5: Turn rows into lines
# ---------------------------------------------------------------
def add_without_repeating(target_list, new_lines):
    """Add lines to a list, but skip lines that are already there."""
    for line in new_lines:
        if line not in target_list:
            target_list.append(line)


def read_component_table(table):
    """
    Read the big table that holds schemes 1 to 5 of Tamil Nadu.

    It has three columns: Benefits | Eligibility | Officers.
    The columns are three separate lists, so we read DOWN each column.
    Reading across would wrongly connect one officer to one benefit.
    """
    lines = []
    benefits = []
    eligibility = []
    officers = []

    def save_current_scheme():
        """Write the three collected lists as Markdown sections."""
        sections = [
            ("## Benefits", benefits),
            ("## Eligibility", eligibility),
            ("## Officers", officers),
        ]
        for heading, items in sections:
            if len(items) > 0:
                lines.append(heading)
                lines.extend(items)
            items.clear()

    for row in table.find_all("tr"):
        cells = row.find_all("td")

        # Skip the column headings.
        if "Officer to be" in clean_text(row.get_text(" ")):
            continue

        # A yellow row with one cell is the title of a new scheme.
        is_title_row = len(cells) == 1 and row.get("bgcolor") == "#FFFFCC"
        if is_title_row:
            save_current_scheme()
            lines.append(clean_text(cells[0].get_text()))
            continue

        # A plain row with one cell is a sub-heading inside the scheme.
        if len(cells) == 1:
            benefits.append(clean_text(cells[0].get_text()))
            continue

        # A normal row has three cells: one for each list.
        add_without_repeating(benefits, read_table_cell(cells[0]))
        add_without_repeating(eligibility, read_table_cell(cells[1]))
        add_without_repeating(officers, read_table_cell(cells[2]))

    save_current_scheme()
    return lines


def read_table_cell(cell):
    """Return the text of one cell. A list becomes one line per item."""
    items = cell.find_all("li")
    if len(items) > 0:
        return ["- " + clean_text(item.get_text()) for item in items]

    # Here <br> only wraps a long sentence, so replace it with a space.
    text = clean_text(cell.get_text().replace(NEW_LINE, " "))
    if text == "":
        return []
    return ["- " + text]


def read_simple_table(table):
    """
    Read every other table, one line per row.

    "Name | : | Value" rows become    "Name: Value"
    All other rows become             "cell 1 | cell 2 | cell 3"
    """
    lines = []

    for row in table.find_all("tr"):
        cells = row.find_all("td")
        texts = [clean_text(cell.get_text(" ")) for cell in cells]

        if len(cells) == 3 and texts[1] == ":":
            # In these tables <br> separates different items.
            value_cell = cells[2]
            add_line_markers(value_cell)
            parts = split_into_lines(value_cell.get_text())
            parts = [part.rstrip(" .,") for part in parts]
            line = texts[0] + ": " + "; ".join(parts)

            # Skip a row whose value is empty.
            if len(parts) > 0:
                lines.append(line)
        else:
            filled_texts = []
            for cell, text in zip(cells, texts):
                # colspan="2" means one cell covers two columns, so its
                # value applies to both. We repeat it to keep that fact.
                columns_covered = int(cell.get("colspan", 1))
                if text != "":
                    filled_texts.extend([text] * columns_covered)

            if len(filled_texts) > 0:
                lines.append(" | ".join(filled_texts))

    return lines


def row_to_lines(row):
    """Turn one main row of the page into a list of clean lines."""
    # Step 5a: Replace each inner table with its lines of text.
    for table in row.find_all("table"):
        table_text = clean_text(table.get_text(" "))

        if "Welfare Scheme Components" in table_text:
            table_lines = read_component_table(table)
        else:
            table_lines = read_simple_table(table)

        joined_lines = NEW_LINE.join(table_lines)
        table.replace_with(NEW_LINE + joined_lines + NEW_LINE)

    # Step 5b: Mark the line breaks in the text that is left.
    add_line_markers(row)

    # Step 5c: Take the text and split it at the markers.
    return split_into_lines(row.get_text())


# ---------------------------------------------------------------
# STEP 6: Split the lines into schemes
# ---------------------------------------------------------------
def is_scheme_title(line):
    """Return True for lines like "4. Seed Village Scheme"."""
    # ^\d+ = starts with a number, \. = a dot, [A-Z] = a capital letter.
    if re.match(r"^\d+\.\s*[A-Z]", line):
        return True

    for beginning in UNNUMBERED_TITLES:
        if line.startswith(beginning):
            return True

    return False


def is_category_heading(line):
    """Return True for lines like "II. Farm mechanization schemes"."""
    return re.match(r"^I+\. ", line) is not None


def split_into_schemes(lines):
    """Start a new scheme at every title line."""
    schemes = []

    for line in lines:
        if is_category_heading(line):
            continue

        if is_scheme_title(line):
            # Remove the number in front and the ":" or "." at the end.
            title = re.sub(r"^\d+\.\s*", "", line).rstrip(":. ")
            schemes.append({"title": title, "lines": []})
        elif len(schemes) > 0:
            # A normal line belongs to the latest scheme.
            schemes[-1]["lines"].append(line)

    return schemes


# ---------------------------------------------------------------
# STEP 7: Save the Markdown files
# ---------------------------------------------------------------
def build_markdown(scheme, level, region, anchor_id):
    """Return the full Markdown text of one scheme."""
    parts = [
        "# " + scheme["title"],
        "",
        "- Level: " + level,
        "- State: " + region,
        "- Crop: Paddy",
        "- Source: " + PAGE_URL + "#" + anchor_id,
    ]

    # Schemes without their own sections get one "Details" section.
    has_sections = "## Benefits" in scheme["lines"]
    if not has_sections:
        parts.append("")
        parts.append("## Details")

    for line in scheme["lines"]:
        parts.append("")
        parts.append(line)

    return "\n".join(parts) + "\n"


def save_schemes(schemes, level, region, anchor_id):
    """Save each scheme as state_0.md, state_1.md and so on."""
    MARKDOWN_FOLDER.mkdir(parents=True, exist_ok=True)

    # Remove files from an earlier run, so no old scheme stays behind.
    for old_file in MARKDOWN_FOLDER.glob(level + "_*.md"):
        old_file.unlink()

    for number, scheme in enumerate(schemes):
        file_path = MARKDOWN_FOLDER / f"{level}_{number}.md"
        markdown = build_markdown(scheme, level, region, anchor_id)
        file_path.write_text(markdown, encoding="utf-8")
        print("  Saved:", file_path.name, "-", scheme["title"])


# ---------------------------------------------------------------
# STEP 8: Check the result
# ---------------------------------------------------------------
def check_result():
    """Stop with an error if the output breaks one of our rules."""
    # Rule 1: We have the expected number of schemes.
    for level, expected in EXPECTED_COUNTS.items():
        found = len(list(MARKDOWN_FOLDER.glob(level + "_*.md")))
        if found != expected:
            raise ValueError(f"Expected {expected} {level} schemes, found {found}")
        print("  OK:", found, level, "schemes")

    # Rule 2: No other region is left in the text.
    for file_path in MARKDOWN_FOLDER.glob("*.md"):
        text = file_path.read_text(encoding="utf-8")
        for region in UNWANTED_REGIONS:
            if region in text:
                raise ValueError(f"{region} found in {file_path.name}")
    print("  OK: no Kerala or Karnataka text")


# ---------------------------------------------------------------
# Run all the steps in order
# ---------------------------------------------------------------
def process_section(rows, level, region, anchor_id):
    """Run STEP 5, 6 and 7 for one section."""
    lines = []
    for row in rows:
        lines.extend(row_to_lines(row))

    schemes = split_into_schemes(lines)
    save_schemes(schemes, level, region, anchor_id)


def main():
    print("STEP 1: Loading the HTML")
    soup = load_html()

    print("STEP 2: Removing the noise")
    remove_noise(soup)

    print("STEP 3: Finding the State and Central sections")
    state_rows = find_section_rows(soup, "sls")
    central_rows = find_section_rows(soup, "cs")

    print("STEP 4: Keeping only", WANTED_REGION)
    state_rows = keep_wanted_region(state_rows)

    print("STEP 5-7: Creating the State files")
    process_section(state_rows, "state", WANTED_REGION, "sls")

    print("STEP 5-7: Creating the Central files")
    process_section(central_rows, "central", "All India", "cs")

    print("STEP 8: Checking the result")
    check_result()
    print("DONE")


if __name__ == "__main__":
    main()