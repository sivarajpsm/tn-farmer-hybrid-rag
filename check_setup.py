import importlib
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()
print("Python:", sys.version.split()[0])

packages = ["fastapi", "uvicorn", "requests", "bs4", "numpy", "faiss",
            "neo4j", "rank_bm25", "openai", "langsmith", "streamlit",
            "pyvis", "pytest"]
for name in packages:
    try:
        importlib.import_module(name)
        print("OK   ", name)
    except Exception as e:
        print("FAIL ", name, "->", e)

try:
    with open("config/urls.json") as f:
        print("OK    urls.json has", list(json.load(f)))
except Exception as e:
    print("FAIL  urls.json ->", e)

try:
    from openai import OpenAI
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    result = OpenAI().embeddings.create(model=model, input="paddy subsidy")
    print("OK    OpenAI embedding size", len(result.data[0].embedding))
except Exception as e:
    print("FAIL  OpenAI ->", e)
