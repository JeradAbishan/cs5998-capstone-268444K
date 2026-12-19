# Experimental environment

All reported results were produced on this machine and software stack. Latency figures are only
comparable within this environment.

## Hardware

| Component | Value |
|---|---|
| Machine | Laptop, Windows 11 Home (10.0.26300) |
| CPU | Intel Core i7-1355U, 10 cores / 12 threads |
| RAM | 13.6 GB |
| GPU | None used (Intel Iris Xe integrated graphics only); all models run on the CPU |

## Software

| Component | Version |
|---|---|
| Python | 3.12.5 |
| Python packages | Exact versions in [`rag-service/requirements.lock.txt`](../rag-service/requirements.lock.txt); compatible ranges in `rag-service/requirements.txt` |
| Node.js (frontend) | 22.14.0, exact packages in `frontend/package-lock.json` |
| Docker | 27.3.1 |
| Database | PostgreSQL 17.12 with pgvector 0.8.7 (`pgvector/pgvector:pg17` image) |

## Models

| Role | Model | Revision |
|---|---|---|
| Sentence embeddings (384-d) | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Reranker (cross-encoder) | `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Answer generator (external API) | Google `gemini-3.1-flash-lite`, free tier | Hosted model, no revision pinning available |
| Strategy router v2 (final) | `rag-service/model/legal_retrieval_router_v2.joblib` (scikit-learn 1.6.1) | Committed artefact |
| Strategy router v1 (Milestone 2) | `rag-service/model/legal_retrieval_router.joblib` (scikit-learn 1.6.1) | Committed artefact |

Model revisions are pinned in `app/rag/embeddings/encoder.py` and `app/rag/retrieval/reranker.py`,
so a fresh download fetches the same weights.

## Random seeds

| Where | Seed |
|---|---|
| Router v1 training (`notebooks/legal_retrieval_router.ipynb`, Milestone 2) | `SEED = 2718` |
| Retrieval benchmark: query order and scenario bootstrap (`rag-service/evals/retrieval_benchmark.py`) | `SEED = 42` |
| Router v2: model fitting and cross-validation (`rag-service/evals/routing.py`, reuses the benchmark seed) | `SEED = 42` |
| Out-of-scope tuning/held-out split and the 40-question answer sample (`evals/answers.py`) | `42` |
