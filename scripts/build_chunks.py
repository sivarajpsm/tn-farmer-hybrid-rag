"""
STEP 2, PART 3: Turn the Markdown files into chunks with metadata.

Implementation steps in this file:
    STEP 1: Read each Markdown file
    STEP 2: Decide the chunks (one per scheme, or one per loan)
    STEP 3: Add metadata (officers, subsidies, aliases)
    STEP 4: Check every chunk
    STEP 5: Save all chunks in data/chunks/chunks.json

Where it fits in the RAG pipeline:
    capture -> clean -> [CHUNK] -> index -> retrieve -> answer

Why this file matters:
    FAISS, BM25 and Neo4j will all be built from chunks.json.
    After this step the Markdown files are only for people to read.

Run it from the project folder:
    python scripts/build_chunks.py
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MARKDOWN_FOLDER = Path("data/markdown")
CHUNKS_FILE = Path("data/chunks/chunks.json")
EXPECTED_CHUNKS = 21

# This file describes four different loans, so we split it.
FILES_TO_SPLIT = ["central_0.md"]

# If the full name is in a chunk, we also add the short name.
# BM25 only matches words that are really there.
ACRONYMS = {
    "National Food Security Mission": "NFSM",
    "System of Rice Intensification": "SRI",
    "Integrated Pest Management": "IPM",
    "Minimum Support Price": "MSP",
    "Kisan Credit Card": "KCC",
}

# Officer titles that appear on the page.
# LONGEST FIRST: "Executive Engineer" is also a part of
# "Assistant Executive Engineer", so we look for the longer title first.
OFFICER_TITLES = [
    "Assistant Director of Agriculture",
    "Assistant Executive Engineer",
    "Assistant Agricultural Officer",
    "Joint Director of Agriculture",
    "District Agriculture Officer",
    "Deputy Agricultural Officer",
    "Superintending Engineer",
    "Assistant Seed Officer",
    "Agricultural Officer",
    "Executive Engineer",
    "Chief Engineer",
]

# A subsidy line must have one of these words AND an amount.
SUBSIDY_WORDS = ["subsidy", "grant", "incentive", "premium", "cost",
                 "supply", "inputs", "provision"]

REQUIRED_FIELDS = ["chunk_id", "scheme_title", "level", "state", "crop",
                   "source_file", "source_url", "text"]


# ---------------------------------------------------------------
# STEP 1: Read a Markdown file
# ---------------------------------------------------------------
def read_markdown(file_path):
    """
    Split one Markdown file into its title, metadata and body lines.

    The file looks like this:
        # Title
        - Level: state          <- metadata: before the first "## "
        ## Benefits             <- body: from the first "## " onwards
    """
    title = ""
    metadata = {}
    body_lines = []
    body_started = False

    for line in file_path.read_text(encoding="utf-8").splitlines():
        if line == "":
            continue

        if line.startswith("## "):
            body_started = True

        if body_started:
            body_lines.append(line)
        elif line.startswith("# "):
            title = line[2:]
        elif line.startswith("- "):
            # "- Level: state" becomes metadata["level"] = "state".
            # The 1 means: split only at the first ": ".
            name, value = line[2:].split(": ", 1)
            metadata[name.lower()] = value

    return title, metadata, body_lines


# ---------------------------------------------------------------
# STEP 2: Decide the chunks
# ---------------------------------------------------------------
def split_loans(title, body_lines):
    """
    Split the credit file into one overview and one part per loan.

    A loan row looks like:  "Crop Loan | Eligibility | Facilities"
    """
    overview_lines = []
    loans = []

    for line in body_lines:
        cells = line.split(" | ")

        if len(cells) != 3:
            overview_lines.append(line)
        elif cells[0] != "Name of Scheme":
            # We write the column names into the text. Without them the
            # chunk would lose the meaning that the table header gave.
            loan_lines = [
                "Part of: " + title,
                "Eligibility: " + cells[1],
                "Objective and facilities: " + cells[2],
            ]
            loans.append({"title": cells[0], "lines": loan_lines})

    # The overview should still answer "which loans are available?"
    loan_names = [loan["title"] for loan in loans]
    overview_lines.append("Loans available: " + ", ".join(loan_names))

    overview = {"title": title, "lines": overview_lines}
    return [overview] + loans


def decide_parts(file_path, title, body_lines):
    """Return the list of parts that will become chunks."""
    if file_path.name in FILES_TO_SPLIT:
        return split_loans(title, body_lines)

    # Normal case: the whole scheme is one chunk.
    return [{"title": title, "lines": body_lines}]


# ---------------------------------------------------------------
# STEP 3: Add metadata
# ---------------------------------------------------------------
def find_aliases(text):
    """Return short names for the full names found in the text."""
    aliases = []
    for full_name, short_name in ACRONYMS.items():
        if full_name.lower() in text.lower():
            aliases.append(short_name)
    return aliases


def find_officers(text):
    """Return the officer titles found in the text."""
    officers = []
    remaining_text = text.lower()

    for officer_title in OFFICER_TITLES:
        if officer_title.lower() in remaining_text:
            officers.append(officer_title)

            # Remove it, so a shorter title cannot match inside it.
            remaining_text = remaining_text.replace(officer_title.lower(), " ")

    return officers


def is_subsidy_line(line):
    """Return True if the line has a subsidy word and an amount."""
    # Matches "Rs.3000", "Rs 3000", "50%", "50 %" and "50 percent".
    has_amount = re.search(r"Rs\.?\s?\d|\d\s?%|\d percent", line) is not None

    has_word = False
    for word in SUBSIDY_WORDS:
        if word in line.lower():
            has_word = True

    return has_amount and has_word


def add_column_names(header_line, row_line):
    """
    Put the column names into a table row.

    Header: "Description | For SC/ST Farmers | For Other Farmers"
    Row:    "Pump sets below 5 HP | Rs.3500 | Rs.2500"
    Result: "Pump sets below 5 HP; For SC/ST Farmers: Rs.3500; ..."
    """
    column_names = header_line.split(" | ")
    cells = row_line.split(" | ")

    result = cells[0]
    for column_name, cell in zip(column_names[1:], cells[1:]):
        result += "; " + column_name + ": " + cell
    return result


def find_subsidies(body_lines):
    """Return the lines that state a subsidy, except in Eligibility."""
    subsidies = []
    current_section = ""
    table_header = ""

    for line in body_lines:
        if line.startswith("## "):
            current_section = line
            continue

        # "33% of the allocation to women farmers" is a quota,
        # not a subsidy, so we skip the Eligibility section.
        if current_section == "## Eligibility":
            continue

        is_table_row = " | " in line

        if is_subsidy_line(line):
            if is_table_row:
                line = add_column_names(table_header, line)
            subsidies.append(line.removeprefix("- "))
        elif is_table_row:
            # A table row without an amount is the header of the table.
            table_header = line

    return subsidies


def build_chunk(chunk_id, file_name, part, metadata):
    """Put the text and the metadata of one chunk together."""
    body_text = "\n".join(part["lines"])
    aliases = find_aliases(part["title"] + "\n" + body_text)

    # The title goes into the text, so every chunk makes sense alone.
    text = "Scheme: " + part["title"] + "\n"
    if len(aliases) > 0:
        text += "Related short names: " + ", ".join(aliases) + "\n"
    text += body_text

    return {
        "chunk_id": chunk_id,
        "scheme_title": part["title"],
        "aliases": aliases,
        "level": metadata["level"],
        "state": metadata["state"],
        "crop": metadata["crop"],
        "source_file": file_name,
        "source_url": metadata["source"],
        "officers": find_officers(body_text),
        "subsidies": find_subsidies(part["lines"]),
        "text": text,
    }


def build_all_chunks():
    """Run STEP 1, 2 and 3 for every Markdown file."""
    chunks = []

    for file_path in sorted(MARKDOWN_FOLDER.glob("*.md")):
        title, metadata, body_lines = read_markdown(file_path)
        parts = decide_parts(file_path, title, body_lines)

        for number, part in enumerate(parts):
            # First part: "central_0". Next parts: "central_0_1", ...
            chunk_id = file_path.stem
            if number > 0:
                chunk_id = f"{file_path.stem}_{number}"

            chunk = build_chunk(chunk_id, file_path.name, part, metadata)
            chunks.append(chunk)

    return chunks


# ---------------------------------------------------------------
# STEP 4: Check every chunk (our data contract)
# ---------------------------------------------------------------
def check_chunks(chunks):
    """Stop with an error if a chunk breaks one of our rules."""
    if len(chunks) != EXPECTED_CHUNKS:
        raise ValueError(f"Expected {EXPECTED_CHUNKS} chunks, found {len(chunks)}")

    seen_ids = []
    for chunk in chunks:
        for field in REQUIRED_FIELDS:
            if chunk[field] == "":
                raise ValueError(f"{chunk['chunk_id']} has an empty {field}")

        if chunk["chunk_id"] in seen_ids:
            raise ValueError(f"Duplicate chunk_id: {chunk['chunk_id']}")
        seen_ids.append(chunk["chunk_id"])

    print("  OK:", len(chunks), "chunks, unique ids, no empty fields")


# ---------------------------------------------------------------
# STEP 5: Save and show a summary
# ---------------------------------------------------------------
def save_chunks(chunks):
    """Write all chunks into one JSON file."""
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

    # indent=2 makes the file easy for people to read.
    json_text = json.dumps(chunks, indent=2, ensure_ascii=False)
    CHUNKS_FILE.write_text(json_text, encoding="utf-8")
    print("  Saved:", CHUNKS_FILE)


def print_summary(chunks):
    """Print one line per chunk, so we can review the result."""
    print()
    print("chunk_id      chars  officers  subsidies  title")
    for chunk in chunks:
        print(
            chunk["chunk_id"].ljust(13),
            str(len(chunk["text"])).rjust(5),
            str(len(chunk["officers"])).rjust(9),
            str(len(chunk["subsidies"])).rjust(10),
            "",
            chunk["scheme_title"][:45],
        )


# ---------------------------------------------------------------
# Run all the steps in order
# ---------------------------------------------------------------
def main():
    print("STEP 1-3: Reading files, deciding chunks, adding metadata")
    chunks = build_all_chunks()

    print("STEP 4: Checking the chunks")
    check_chunks(chunks)

    print("STEP 5: Saving the chunks")
    save_chunks(chunks)

    print_summary(chunks)
    print()
    print("DONE")


if __name__ == "__main__":
    main()