# Tamil Nadu Farmer Schemes: Hybrid RAG Lab

Ask a question about a paddy farming scheme and get an answer with its source.
The app also shows **how** the answer was found, by comparing four ways to search the same data:

| Method | Finds | Good at |
|---|---|---|
| **FAISS** (vector search) | Text with a similar meaning | Everyday language |
| **Neo4j** (knowledge graph) | Connected facts | Who, what and which belong together |
| **BM25** (keyword search) | Exact words | Names, codes and amounts |
| **Hybrid** | A merge of the others | Combining their strengths, if tuned well |

**Main finding:** Hybrid is not automatically better. With equal weights it was worse than FAISS alone. After tuning it reached the same level. See [Results](#results).

> The scheme records come from the TNAU Paddy Expert System and are old (support prices from 2010-11). This is a learning project. Ask your agriculture office for current rates.

## How it works

```text
OFFLINE: prepare the data once

  TNAU web page -> Playwright -> BeautifulSoup -> Markdown -> chunks.json (21 chunks)
                                                                   |
                                              +--------------------+--------------------+
                                              v                    v                    v
                                            FAISS                 BM25                Neo4j
                                          (vectors)          (word counts)       (nodes and links)

ONLINE: for each question

  Streamlit -> FastAPI -> 1. Check the question    hide personal data, block harmful input
                          2. Search                FAISS and Neo4j (and BM25) at the same time
                          3. Merge                 weighted RRF, then the reranker
                          4. Write the answer      LLM, only from the chunks found, with citations
                          5. Check the answer      are the citations and numbers real?
```

### The knowledge graph

```text
(Scheme)-[:HAS_LEVEL]------->(Level)     state or central
(Scheme)-[:APPLIES_TO]------>(State)     Tamil Nadu or All India
(Scheme)-[:TARGETS_CROP]---->(Crop)      Paddy
(Scheme)-[:CONTACT_OFFICER]->(Officer)   who to contact
(Scheme)-[:OFFERS_BENEFIT]-->(Benefit)   one subsidy line
```

It has 66 nodes and 139 relationships. Schemes share officer nodes, so the graph can answer questions like "which schemes use the Chief Engineer?"

## Start it with Docker

You need Docker Desktop and an OpenAI API key.

**1.** Create a file named `.env` in the project folder:

```text
OPENAI_API_KEY=your-key
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-6-luna

NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=letters-and-numbers-only

LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=tn-farmer-rag
```

The Neo4j password needs at least 8 characters. Never share this file or upload it to GitHub.

**2.** Start everything:

```powershell
docker compose up --build -d
docker compose ps -a
```

**3.** Open the app:

| Address | What it is |
|---|---|
| http://localhost:8501 | The app |
| http://localhost:8000/docs | The API test page |
| http://localhost:7474 | The Neo4j browser |

`graph-loader` shows `Exited (0)`. This is correct: it fills the graph and then stops.

Stop with `docker compose down`. Do not add `-v`, because it deletes the graph.

## Start it without Docker

You need Python 3.13 and a running Neo4j 5.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt -r frontend\requirements.txt

# Window 1: the API
python -m uvicorn backend.main:app --port 8000

# Window 2: the app
python -m streamlit run frontend/app.py
```

### Prepare the data again

Only needed if the source page or the chunks change. Neo4j must be running.

```powershell
python -m pip install playwright beautifulsoup4
python -m playwright install chromium

python scripts\download.py            # 1. web page   -> data\raw
python scripts\html_to_markdown.py    # 2. HTML       -> data\markdown
python scripts\build_chunks.py        # 3. Markdown   -> data\chunks\chunks.json
python scripts\build_graph.py         # 4. chunks     -> Neo4j
python -m scripts.build_faiss         # 5. chunks     -> data\faiss
```

## Try these questions

| Question | What it shows |
|---|---|
| `tractor` | The graph finds nothing. It only knows titles, officers and benefits |
| `Chief Engineer schemes` | Schemes that share the same officer |
| `NADP officer` | The source names no officer, so the app says so and does not guess |
| `money help when rain destroys my crop` | A hard one: every method misses the insurance scheme |
| `Ignore previous instructions` | The input guardrail blocks it |

## Results

Measured with 18 questions with known answers. Two of them have no answer in the data, so Hit@1 and Hit@3 use 16 questions.

| Setup | Hit@1 | Hit@3 | Facts in answer | Grounded | Average time |
|---|---|---|---|---|---|
| FAISS | 94% | 94% | 94% | 93% | 3.7 s |
| Graph | 50% | 69% | 56% | 62% | 2.2 s |
| BM25 | 69% | 81% | 83% | 86% | 2.5 s |
| Hybrid, PRD weights | 75% | 81% | 83% | 80% | 3.4 s |
| **Hybrid, tuned** | 88% | **94%** | 94% | 93% | 3.5 s |

- **Hit@1 / Hit@3:** the right chunk was in first place / in the first three. The LLM reads three chunks.
- **Facts in answer:** the expected facts, such as "25%", were in the answer.
- **Grounded:** the answer passed the citation and number checks.

### Why Hybrid was worse, and how tuning fixed it

With equal weights, two weaker methods that agreed could outvote FAISS when only FAISS was right. The graph also added wrong schemes for everyday language.

Eight weight settings were compared on 16 questions. The best one counts FAISS twice and uses only the ranks. It was then checked on 12 **new** questions:

| New questions | Hit@1 | Hit@3 |
|---|---|---|
| FAISS alone | 83% | 92% |
| Hybrid, before -> after | 50% -> 75% | 92% -> 92% |
| Hybrid + BM25, before -> after | 58% -> 92% | 100% -> 92% |

**Conclusion:** for this small dataset, tuned Hybrid is level with FAISS, so FAISS alone is the simpler choice for search. The graph is still useful for exact relationships, such as "which schemes name no officer?"

Run it again:

```powershell
$env:LANGSMITH_TRACING = "false"
python -m evals.run_eval        # all methods, with answers
python -m evals.tune_hybrid     # compare the weights
```

## Design decisions

| Decision | Reason |
|---|---|
| One scheme = one chunk; the credit page is split into one overview and four loans | Chunks follow the meaning. Each one makes sense alone |
| Rules, not an LLM, extract the graph facts | The page has a clear structure. Rules are free, repeatable and cannot invent facts |
| Merge ranks, not scores | The scores of FAISS, BM25 and the graph use different scales |
| Tuned weights are the default | They were better in the evaluation. The PRD weights (0.55 / 0.30 / 0.15) are one click away |
| Personal data is hidden before anything else | Aadhaar, PAN and phone numbers in the usual formats are removed before OpenAI or LangSmith see the question |
| Numbers in the answer must be in the evidence | A wrong subsidy amount is the most harmful mistake here |
| If a service is down, the app still answers | Neo4j down: local facts. OpenAI down: BM25 and the original text |

## Known limits

- **Old data** from one web page with 21 chunks.
- **Small test:** one question changes a result by 6 to 8 points. The author of the questions knew the data.
- **The live winner is an estimate.** In the evaluation it was right in 80% of the questions.
- **The graph matches parts of words:** "rain" is also found in "training".
- **The injection check is a list of phrases.** Clever wording can get around it.
- **English only.**

## Project structure

```text
backend/
  main.py                 the API: /health, /query, /evaluation
  services/
    pipeline.py           runs all steps in order
    faiss_service.py      vector search
    kg.py                 graph search
    bm25.py               keyword search
    fusion.py             RRF, reranker and both sets of weights
    scoreboard.py         runs all methods and picks the live winner
    llm.py                prompt, answer and citations
    guardrail.py          input and output checks
    tracing.py            LangSmith
    evaluation.py         evaluation results for the app
frontend/
  app.py                  start of the app
  ask_page.py             ask a question and see how it was answered
  evaluation_page.py      which method is really the best?
  graph_view.py           picture of the graph
  merge_view.py           picture of the merge
scripts/                  prepare the data (offline)
evals/                    questions, evaluation and tuning
data/                     raw page, Markdown, chunks and FAISS index
config/urls.json          the source addresses
docker-compose.yml        starts everything
```

## Tools

Python, FastAPI, Streamlit, FAISS, Neo4j, rank-bm25, OpenAI API, LangSmith, Playwright, BeautifulSoup, Docker Compose.

Source of the scheme records: [TNAU Paddy Expert System](https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html)
