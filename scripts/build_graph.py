"""
STEP 3, PART 1: Load the chunks into Neo4j as a Knowledge Graph.

Implementation steps in this file:
    STEP 1: Read chunks.json
    STEP 2: Connect to Neo4j
    STEP 3: Create the uniqueness rules (constraints)
    STEP 4: Remove the old graph, so we can run this file again
    STEP 5: Create the nodes and relationships
    STEP 6: Check the counts

The graph we build:
    (Scheme)-[:HAS_LEVEL]------->(Level)     state or central
    (Scheme)-[:APPLIES_TO]------>(State)     Tamil Nadu or All India
    (Scheme)-[:TARGETS_CROP]---->(Crop)      Paddy
    (Scheme)-[:CONTACT_OFFICER]->(Officer)   who to contact
    (Scheme)-[:OFFERS_BENEFIT]-->(Benefit)   one subsidy line

Run it from the project folder:
    python scripts/build_graph.py
"""

import json
import os
import sys
import certifi
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

# Fix SSL certificate verification on Windows for Neo4j TLS connections
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
CHUNKS_FILE = Path("data/chunks/chunks.json")

# Each label, with the property that identifies one node of that label.
NODE_KEYS = {
    "Scheme": "chunk_id",
    "Level": "name",
    "State": "name",
    "Crop": "name",
    "Officer": "title",
    "Benefit": "benefit_id",
}

# ---------------------------------------------------------------
# Cypher queries
#
# How to read Cypher:
#     (s:Scheme)          a node with the label Scheme
#     -[:HAS_LEVEL]->     a relationship with a direction
#     MATCH               find something that already exists
#     MERGE               find it, or create it if it is missing
#     $name               a value that Python sends separately
# ---------------------------------------------------------------
CREATE_SCHEME = """
MERGE (s:Scheme {chunk_id: $chunk_id})
SET s.title = $title,
    s.aliases = $aliases,
    s.source_url = $source_url
"""

LINK_LEVEL = """
MATCH (s:Scheme {chunk_id: $chunk_id})
MERGE (l:Level {name: $level})
MERGE (s)-[:HAS_LEVEL]->(l)
"""

LINK_STATE = """
MATCH (s:Scheme {chunk_id: $chunk_id})
MERGE (st:State {name: $state})
MERGE (s)-[:APPLIES_TO]->(st)
"""

LINK_CROP = """
MATCH (s:Scheme {chunk_id: $chunk_id})
MERGE (c:Crop {name: $crop})
MERGE (s)-[:TARGETS_CROP]->(c)
"""

LINK_OFFICER = """
MATCH (s:Scheme {chunk_id: $chunk_id})
MERGE (o:Officer {title: $officer})
MERGE (s)-[:CONTACT_OFFICER]->(o)
"""

LINK_BENEFIT = """
MATCH (s:Scheme {chunk_id: $chunk_id})
MERGE (b:Benefit {benefit_id: $benefit_id})
SET b.text = $benefit_text
MERGE (s)-[:OFFERS_BENEFIT]->(b)
"""

COUNT_NODES = """
MATCH (n)
RETURN labels(n)[0] AS name, count(n) AS total
ORDER BY name
"""

COUNT_RELATIONSHIPS = """
MATCH ()-[r]->()
RETURN type(r) AS name, count(r) AS total
ORDER BY name
"""


# ---------------------------------------------------------------
# STEP 1: Read the chunks
# ---------------------------------------------------------------
def load_chunks():
    """Read chunks.json and return a list of dictionaries."""
    json_text = CHUNKS_FILE.read_text(encoding="utf-8")
    return json.loads(json_text)


# ---------------------------------------------------------------
# STEP 2: Connect to Neo4j
# ---------------------------------------------------------------
def connect():
    """Return a Neo4j driver that is connected and checked."""
    load_dotenv()

    # os.environ[...] stops with an error if a setting is missing in .env.
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]

    driver = GraphDatabase.driver(uri, auth=(user, password))

    # The driver connects only when it is needed. This line forces a
    # connection now, so a wrong password fails here and not later.
    driver.verify_connectivity()
    return driver


# ---------------------------------------------------------------
# STEP 3: Create the constraints
# ---------------------------------------------------------------
def create_constraints(driver):
    """Tell Neo4j that two nodes may not share the same key."""
    for label, key in NODE_KEYS.items():
        # Labels cannot be sent as $values, so we write them into the
        # query. This is safe because they come from our own settings.
        query = (
            f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )
        driver.execute_query(query)


# ---------------------------------------------------------------
# STEP 4: Remove the old graph
# ---------------------------------------------------------------
def remove_old_graph(driver):
    """Delete the nodes of our six labels, and nothing else."""
    for label in NODE_KEYS:
        # DETACH also deletes the relationships of each node.
        driver.execute_query(f"MATCH (n:{label}) DETACH DELETE n")


# ---------------------------------------------------------------
# STEP 5: Create the nodes and relationships
# ---------------------------------------------------------------
def load_one_chunk(driver, chunk):
    """Create one Scheme node and connect it to everything it needs."""
    chunk_id = chunk["chunk_id"]

    # Step 5a: The Scheme node.
    driver.execute_query(CREATE_SCHEME, {
        "chunk_id": chunk_id,
        "title": chunk["scheme_title"],
        "aliases": chunk["aliases"],
        "source_url": chunk["source_url"],
    })

    # Step 5b: Every scheme has exactly one level, state and crop.
    driver.execute_query(LINK_LEVEL, {
        "chunk_id": chunk_id,
        "level": chunk["level"],
    })
    driver.execute_query(LINK_STATE, {
        "chunk_id": chunk_id,
        "state": chunk["state"],
    })
    driver.execute_query(LINK_CROP, {
        "chunk_id": chunk_id,
        "crop": chunk["crop"],
    })

    # Step 5c: A scheme can have many officers, or none.
    for officer in chunk["officers"]:
        driver.execute_query(LINK_OFFICER, {
            "chunk_id": chunk_id,
            "officer": officer,
        })

    # Step 5d: A scheme can have many benefits, or none.
    for number, benefit_text in enumerate(chunk["subsidies"]):
        driver.execute_query(LINK_BENEFIT, {
            "chunk_id": chunk_id,
            "benefit_id": f"{chunk_id}_benefit_{number}",
            "benefit_text": benefit_text,
        })


# ---------------------------------------------------------------
# STEP 6: Check the counts
# ---------------------------------------------------------------
def count_expected(chunks):
    """Work out from chunks.json how many of each we should find."""
    officer_links = 0
    benefit_links = 0
    for chunk in chunks:
        officer_links += len(chunk["officers"])
        benefit_links += len(chunk["subsidies"])

    return {
        "Scheme": len(chunks),
        "Benefit": benefit_links,
        "HAS_LEVEL": len(chunks),
        "APPLIES_TO": len(chunks),
        "TARGETS_CROP": len(chunks),
        "CONTACT_OFFICER": officer_links,
        "OFFERS_BENEFIT": benefit_links,
    }


def check_graph(driver, chunks):
    """Print the counts and compare them with chunks.json."""
    found = {}

    for title, query in [("Nodes", COUNT_NODES),
                         ("Relationships", COUNT_RELATIONSHIPS)]:
        print(" ", title)
        result = driver.execute_query(query)
        for record in result.records:
            found[record["name"]] = record["total"]
            print("   ", record["name"].ljust(16), record["total"])

    for name, expected in count_expected(chunks).items():
        if found.get(name) != expected:
            raise ValueError(
                f"{name}: expected {expected}, found {found.get(name)}"
            )
    print("  OK: the graph matches chunks.json")


# ---------------------------------------------------------------
# Run all the steps in order
# ---------------------------------------------------------------
def main():
    print("STEP 1: Reading chunks.json")
    chunks = load_chunks()

    print("STEP 2: Connecting to Neo4j")
    driver = connect()

    # "with" closes the connection for us, even if an error happens.
    with driver:
        print("STEP 3: Creating the constraints")
        create_constraints(driver)

        print("STEP 4: Removing the old graph")
        remove_old_graph(driver)

        print("STEP 5: Loading", len(chunks), "chunks")
        for chunk in chunks:
            load_one_chunk(driver, chunk)

        print("STEP 6: Checking the graph")
        check_graph(driver, chunks)

    print("DONE")


if __name__ == "__main__":
    main()