"""
STEP 3, PART 2: Knowledge Graph retriever.

It turns a user's question into graph queries and returns the best schemes.

Implementation steps in this file:
    STEP 1: Pick the important words from the question
    STEP 2: Ask Neo4j which schemes are connected to those words
    STEP 3: Give each scheme a score and sort them
    STEP 4: Get the facts (connections) of the best schemes
    STEP 5: If Neo4j is offline, find the same things in chunks.json

Where it fits in the RAG pipeline:
    question -> [KG RETRIEVE] -> fuse -> answer

Try it from the project folder:
    python -m backend.services.kg "Who do I contact for pumpset subsidy?"
"""

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from backend.services.tracing import trace

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
CHUNKS_FILE = Path("data/chunks/chunks.json")

# If Neo4j does not answer in this time, we use the fallback.
TIMEOUT_SECONDS = 3

# Points for each word that matches. A word in the scheme's name tells
# us more than the same word inside a long benefit text.
POINTS = {
    "title": 3,
    "officer": 2,
    "benefit": 1,
}

# Words that do not help us choose a scheme. Some are normal English.
# Others, like "scheme" or "paddy", fit almost every scheme we have.
IGNORED_WORDS = [
    "a", "about", "all", "an", "and", "any", "are", "available", "be",
    "benefit", "can", "contact", "do", "does", "eligible", "farmer",
    "for", "from", "get", "give", "help", "how", "i", "in", "is", "it", "me",
    "much", "my", "nadu", "of", "offer", "officer", "on", "or", "paddy",
    "scheme", "should", "subsidy", "tamil", "tell", "the", "there", "to",
    "under", "what", "when", "which", "who", "with",
]

# ---------------------------------------------------------------
# Cypher queries
#
# UNWIND turns a list into rows, so each word is checked in turn.
# CONTAINS checks if one text is inside another text.
# ---------------------------------------------------------------
FIND_BY_TITLE = """
UNWIND $words AS word
MATCH (s:Scheme)-[:HAS_LEVEL]->(l:Level)
WHERE ($level = 'all' OR l.name = $level)
  AND (toLower(s.title) CONTAINS word
       OR any(alias IN s.aliases WHERE toLower(alias) = word))
RETURN DISTINCT s.chunk_id AS chunk_id, word
"""

FIND_BY_OFFICER = """
UNWIND $words AS word
MATCH (l:Level)<-[:HAS_LEVEL]-(s:Scheme)-[:CONTACT_OFFICER]->(o:Officer)
WHERE ($level = 'all' OR l.name = $level)
  AND toLower(o.title) CONTAINS word
RETURN DISTINCT s.chunk_id AS chunk_id, word
"""

FIND_BY_BENEFIT = """
UNWIND $words AS word
MATCH (l:Level)<-[:HAS_LEVEL]-(s:Scheme)-[:OFFERS_BENEFIT]->(b:Benefit)
WHERE ($level = 'all' OR l.name = $level)
  AND toLower(b.text) CONTAINS word
RETURN DISTINCT s.chunk_id AS chunk_id, word
"""

# coalesce() returns the first value that exists. We need it because
# a Level has a "name", an Officer has a "title", a Benefit has a "text".
GET_FACTS = """
MATCH (s:Scheme)-[r]->(n)
WHERE s.chunk_id IN $chunk_ids
RETURN s.chunk_id AS chunk_id,
       s.title AS title,
       type(r) AS relationship,
       labels(n)[0] AS node_type,
       coalesce(n.name, n.title, n.text) AS node_name
ORDER BY chunk_id, relationship, node_name
"""


# ---------------------------------------------------------------
# STEP 1: Pick the important words
# ---------------------------------------------------------------
def make_singular(word):
    """Turn "loans" into "loan", so it also matches "Crop Loan"."""
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def find_important_words(question):
    """
    Return the useful words of the question.

    "Who do I contact for pumpsets?" becomes ["pumpset"]
    """
    important_words = []

    # [a-z0-9]+ means: a group of letters or numbers.
    for word in re.findall(r"[a-z0-9]+", question.lower()):
        word = make_singular(word)

        is_too_short = len(word) < 3
        is_ignored = word in IGNORED_WORDS
        is_repeated = word in important_words

        if not is_too_short and not is_ignored and not is_repeated:
            important_words.append(word)

    return important_words


# ---------------------------------------------------------------
# STEP 2: Ask Neo4j
# ---------------------------------------------------------------
def connect():
    """Return a connected Neo4j driver, or raise an error."""
    load_dotenv()
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        connection_timeout=TIMEOUT_SECONDS,
        max_transaction_retry_time=TIMEOUT_SECONDS,
    )
    driver.verify_connectivity()
    return driver


def run_query(driver, query, values):
    """Run one Cypher query and return the rows as dictionaries."""
    result = driver.execute_query(query, values)
    return [dict(record) for record in result.records]


def find_matches_in_neo4j(driver, words, level):
    """Return the matching schemes for each kind of match."""
    values = {"words": words, "level": level}
    return {
        "title": run_query(driver, FIND_BY_TITLE, values),
        "officer": run_query(driver, FIND_BY_OFFICER, values),
        "benefit": run_query(driver, FIND_BY_BENEFIT, values),
    }


# ---------------------------------------------------------------
# STEP 3: Score and sort
# ---------------------------------------------------------------
def score_schemes(matches):
    """
    Add up the points of each scheme and sort by score.

    We also save the reasons, so the UI can explain every result.
    """
    schemes = {}

    for match_type, rows in matches.items():
        for row in rows:
            chunk_id = row["chunk_id"]

            # The first time we see a scheme, start it with zero points.
            if chunk_id not in schemes:
                schemes[chunk_id] = {
                    "chunk_id": chunk_id,
                    "score": 0,
                    "reasons": [],
                }

            points = POINTS[match_type]
            reason = f"'{row['word']}' in {match_type} (+{points})"
            schemes[chunk_id]["score"] += points
            schemes[chunk_id]["reasons"].append(reason)

    # Highest score first. The minus sign turns the order around.
    # When scores are equal, chunk_id keeps the order the same every time.
    return sorted(
        schemes.values(),
        key=lambda scheme: (-scheme["score"], scheme["chunk_id"]),
    )


# ---------------------------------------------------------------
# STEP 4: Add the facts
# ---------------------------------------------------------------
def add_facts(schemes, fact_rows):
    """Give each scheme its title and its list of connections."""
    for scheme in schemes:
        scheme["facts"] = []

        for row in fact_rows:
            if row["chunk_id"] == scheme["chunk_id"]:
                scheme["title"] = row["title"]
                scheme["facts"].append({
                    "relationship": row["relationship"],
                    "node_type": row["node_type"],
                    "node_name": row["node_name"],
                })

        # The reranker in Step 5 will use this number.
        scheme["neighbor_count"] = len(scheme["facts"])

    return schemes


# ---------------------------------------------------------------
# STEP 5: Fallback when Neo4j is offline
# ---------------------------------------------------------------
def load_chunks():
    """Read chunks.json, which holds the same facts as the graph."""
    return json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))


def find_matches_in_chunks(chunks, words, level):
    """Do the same matching as STEP 2, but with Python loops."""
    matches = {"title": [], "officer": [], "benefit": []}

    for chunk in chunks:
        if level != "all" and chunk["level"] != level:
            continue

        title = chunk["scheme_title"].lower()
        aliases = [alias.lower() for alias in chunk["aliases"]]
        officers = " | ".join(chunk["officers"]).lower()
        benefits = " | ".join(chunk["subsidies"]).lower()

        for word in words:
            row = {"chunk_id": chunk["chunk_id"], "word": word}
            if word in title or word in aliases:
                matches["title"].append(row)
            if word in officers:
                matches["officer"].append(row)
            if word in benefits:
                matches["benefit"].append(row)

    return matches


def get_facts_from_chunks(chunks, chunk_ids):
    """Build the same rows as the GET_FACTS query."""
    rows = []

    for chunk in chunks:
        if chunk["chunk_id"] not in chunk_ids:
            continue

        connections = [
            ("HAS_LEVEL", "Level", chunk["level"]),
            ("APPLIES_TO", "State", chunk["state"]),
            ("TARGETS_CROP", "Crop", chunk["crop"]),
        ]
        for officer in chunk["officers"]:
            connections.append(("CONTACT_OFFICER", "Officer", officer))
        for benefit in chunk["subsidies"]:
            connections.append(("OFFERS_BENEFIT", "Benefit", benefit))

        for relationship, node_type, node_name in connections:
            rows.append({
                "chunk_id": chunk["chunk_id"],
                "title": chunk["scheme_title"],
                "relationship": relationship,
                "node_type": node_type,
                "node_name": node_name,
            })

    return rows


# ---------------------------------------------------------------
# The main function: other files will call this one
# ---------------------------------------------------------------
@trace("Graph search", "retriever")
def search_graph(question, level="all", top_k=5):
    """
    Return the best schemes for a question.

    level:  "all", "state" or "central"
    top_k:  how many schemes to return
    """
    words = find_important_words(question)

    try:
        with connect() as driver:
            matches = find_matches_in_neo4j(driver, words, level)
            schemes = score_schemes(matches)[:top_k]
            chunk_ids = [scheme["chunk_id"] for scheme in schemes]
            fact_rows = run_query(driver, GET_FACTS, {"chunk_ids": chunk_ids})
        source = "neo4j"

    except (DriverError, Neo4jError) as error:
        # Neo4j is offline or refused us, so we use the local file.
        # We print the reason: a hidden problem is hard to fix.
        print("Neo4j is not available:", error)
        chunks = load_chunks()
        matches = find_matches_in_chunks(chunks, words, level)
        schemes = score_schemes(matches)[:top_k]
        chunk_ids = [scheme["chunk_id"] for scheme in schemes]
        fact_rows = get_facts_from_chunks(chunks, chunk_ids)
        source = "local fallback"

    return {
        "source": source,
        "words": words,
        "results": add_facts(schemes, fact_rows),
    }


# ---------------------------------------------------------------
# Try it from the command line
# ---------------------------------------------------------------
def print_answer(question, answer):
    """Show the search result in a readable way."""
    print("Question:", question)
    print("Source:  ", answer["source"])
    print("Words:   ", answer["words"])

    if len(answer["results"]) == 0:
        print("No scheme in the graph matches this question.")

    for rank, scheme in enumerate(answer["results"], start=1):
        print()
        print(f"{rank}. [{scheme['chunk_id']}] {scheme['title']}")
        print("   Score:", scheme["score"], "because", ", ".join(scheme["reasons"]))
        for fact in scheme["facts"]:
            print("   -", fact["relationship"], "->", fact["node_name"][:70])


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m backend.services.kg "your question"')
        return

    question = sys.argv[1]
    answer = search_graph(question, top_k=3)
    print_answer(question, answer)


if __name__ == "__main__":
    main()
