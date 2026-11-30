# LexAdaptive: Data-Driven Adaptive Retrieval for Sri Lankan Family and Property Law

**CS5998 Capstone · MSc Data Science and Artificial Intelligence · University of Moratuwa**
Abishan Jerad · 268444K

A supervised controller chooses one of four retrieval strategies (BM25, dense, hybrid, hierarchical) for each legal question. The selected strategy searches uploaded legal documents, a cross-encoder checks evidence sufficiency, the system retries once with an alternative strategy if evidence is weak, and an answer is generated only from cited passages, or the system abstains.

**Research question:** can learned routing preserve evidence relevance (nDCG@10) while reducing retrieval latency compared with the strongest fixed retriever?

**Bounded scope:** information retrieval + multiclass strategy selection · English legal text · NLP, supervised ML, comparative evaluation · end-to-end pipeline with a lightweight interface.

## Milestone 2 (Technical Checkpoint) status

| Requirement | Where |
| --- | --- |
| Data preprocessing | [notebooks/legal_data_preprocessing.ipynb](notebooks/legal_data_preprocessing.ipynb): recovers 4,798 records from a malformed JSON-lines file, profiles duplicates and citation conflicts, curates 250 scenarios into 1,000 queries, grouped 800/100/100 split with leakage checks |
| Exploratory data analysis | Same notebook: length distributions, duplication, topic coverage, cross-split similarity screen |
| Baseline + improved method | (1) Router: majority baseline vs seven TF-IDF classifiers in [notebooks/legal_retrieval_router.ipynb](notebooks/legal_retrieval_router.ipynb). (2) Retrieval: four fixed strategies vs learned routing vs oracle in [rag-service/evals/retrieval_benchmark.py](rag-service/evals/retrieval_benchmark.py) |
| System architecture diagram | [digram/Legal Retrieval System Architecture Diagram.png](digram/Legal%20Retrieval%20System%20Architecture%20Diagram.png) |
| Code / system | This repository: FastAPI service in [rag-service/](rag-service/), React UI in [frontend/](frontend/) |
| Demo video | Link submitted with the checkpoint |

## Results so far

### 1. Router classifier (agreement with provisional route labels)

| Model | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Majority-class baseline | 25% | n/a |
| **Logistic regression, word 1–2 + char 3–5 TF-IDF, C=4** | **94%** (95% scenario-bootstrap CI 90–98%) | **0.940** |

Selected by five topic-held-out folds and validation macro-F1 before the test set was scored. Train 100%, validation 92%.

### 2. Retrieval benchmark (test split, 100 queries)

Gold evidence is each query's source passage; candidates are reranked with `ms-marco-MiniLM-L6-v2`; latency includes query embedding, retrieval and reranking on CPU.

| System | Recall@10 | MRR@10 | nDCG@10 | Median ms | p95 ms |
| --- | --- | --- | --- | --- | --- |
| BM25 (fixed) | 0.54 | 0.430 | 0.456 | 1897 | 2467 |
| Dense (fixed) | 0.61 | 0.470 | 0.504 | 1292 | 1567 |
| **Hybrid (fixed, strongest baseline)** | **0.65** | **0.487** | **0.526** | 2020 | 2525 |
| Hierarchical (fixed) | 0.43 | 0.374 | 0.388 | 666 | 937 |
| **Learned router** | 0.57 | 0.431 | 0.465 | **1484** | 2309 |
| Provisional label (rubric) | 0.58 | 0.441 | 0.475 | 1477 | 2425 |
| Oracle (best strategy per query) | 0.66 | 0.520 | 0.554 | 735 | 1894 |

**Reading the result.** Against the Milestone 1 target (median latency at least 15% lower with nDCG@10 loss of at most 0.02):

- Latency: the router is **26.5% faster** than Hybrid at the median, so that part of the target is met.
- Relevance: nDCG@10 is **0.061 lower** (paired bootstrap 95% CI −0.113 to −0.017), so that part is **not met**.
- The cause is the training labels. The rubric label matches the empirically best strategy for only 27% of queries, and the router faithfully reproduces the rubric (its scores are close to the rubric row).
- Headroom exists: the oracle beats Hybrid on both relevance (0.554) and latency (735 ms), so a router trained on measured winners could plausibly close the gap.
- Caveats: 34% of queries are missed by every strategy; ties are broken towards the faster strategy, which inflates Hierarchical's oracle wins (76 of 100). Each benchmark record is a single section, which also makes Hierarchical cheaper to rerank than it would be on long documents.

Next step for Milestone 3: relabel the 800 training queries with their measured winners (run the benchmark on `train`), retrain, and re-evaluate on the untouched test split.

Per-query results and the summary are saved in [rag-service/evals/results/](rag-service/evals/results/).

## How the LLM is used (disclosure required by the CS5998 guide)

| | |
| --- | --- |
| Solved by our logic | Query routing (trained classifier), four retrieval strategies (BM25 implemented in SQL, pgvector dense search, reciprocal rank fusion, section-to-passage hierarchical search), cross-encoder reranking, evidence threshold, one-step escalation, abstention, citation validation |
| Solved by the LLM | Writing the final answer from at most five supplied passages, with a passage ID on every claim |
| Model | Google Gemini `gemini-3.1-flash-lite` through LangChain structured output |
| Cost | Free tier during development and demo (US$0); roughly 1,000 input tokens per answered question (five 100-word passages plus instructions) |
| Dependency risk | External API availability, rate limits and model changes; question text and excerpts are sent to Google |
| Hallucination control | Claims citing passages that were not supplied are rejected; an empty claim list triggers escalation, then abstention |
| Fallback | If generation fails (outage, 503, timeout, quota, missing key), the API returns the retrieved passages with citations and `fallback=true` instead of an error |

## Changes from the Milestone 1 project definition

| Planned | Current state | Plan |
| --- | --- | --- |
| Corpus of lawyer-provided scans processed by OCR | Router trained on queries derived from a 4,798-record Sri Lankan legal Q&A dataset; live documents are uploaded as PDFs and scanned pages are OCR'd in the browser (Tesseract.js) | Grow the uploaded document corpus |
| Route labels derived from measured strategy performance | Labels are provisional (assigned by a routing rubric); `empirical_label` is empty | Relabel training queries with the benchmark's per-query winner and retrain |
| Local Qwen3-1.7B generator, no API spend | Gemini API (free tier) with an extractive fallback | Evaluate a local generator for the final submission |
| Validation-tuned evidence threshold | Fixed cross-encoder threshold of 0.5 | Calibrate on answerable vs unanswerable validation questions |

## Run locally (Windows)

Requirements: Python 3.12, Node 20+, Docker Desktop.

```powershell
# Backend and database
cd rag-service
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env          # then set GEMINI_API_KEY
docker compose up -d --wait
.\.venv\Scripts\python.exe -m app.db.connection
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# Frontend (second terminal)
cd frontend
npm ci
npm run dev                           # http://localhost:5173
```

Upload PDFs on the Documents page, review the extracted text, select **Index document**, then ask questions in the chat. API docs: http://localhost:8000/docs.

**Tests and evaluation**

```powershell
cd rag-service
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evals.verify_router          # reproduces all 1,000 saved predictions
docker exec newfolder-postgres-1 createdb -U legal legal_bench
$env:BENCH_DATABASE_URL = "postgresql://legal:legal_local@127.0.0.1:5433/legal_bench"
.\.venv\Scripts\python.exe -m evals.retrieval_benchmark index
.\.venv\Scripts\python.exe -m evals.retrieval_benchmark run
```

The benchmark uses its own database so the evaluation corpus never mixes with uploaded documents.

## Repository layout

```
data/          source Q&A dataset, query splits (train/test) and saved router predictions
notebooks/     preprocessing + EDA, router training and evaluation
rag-service/   FastAPI service: routing, retrieval, reranking, generation, tests, evals
frontend/      React + Tailwind chat and document library (PDF text extraction and OCR)
digram/        system architecture diagrams
```

## Limitations

- Route labels are provisional, so router accuracy measures agreement with a rubric, not with the best-performing retriever.
- The test split covers 25 scenarios, concentrated on custody/adoption and tenancy.
- Benchmark relevance uses one gold passage per query; other relevant passages count as misses.
- Outputs are informational and are not legal advice.
