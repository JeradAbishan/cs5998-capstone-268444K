# Legal retrieval API

FastAPI loads the fitted scikit-learn pipeline from `model/legal_retrieval_router.joblib` relative to this service directory. Send a raw legal question to `POST /route` to inspect its prediction, or use `POST /ask` to run the predicted strategy against your indexed sources.

| Router label | Retrieval |
| --- | --- |
| BM25 | PostgreSQL ranks matching passages using term frequency, inverse document frequency and length normalization. |
| Dense | pgvector ranks passage embeddings by cosine distance. |
| Hybrid | Reciprocal rank fusion combines the BM25 and dense rankings. |
| Hierarchical | pgvector selects three parent sections by centroid similarity and ranks passages within those sections. |

The local MiniLM cross-encoder reranks candidates. The service sends up to five qualifying passages and the question to Gemini through LangChain. Each generated statement must reference IDs from those passages. If the evidence score is low, Gemini reports insufficient evidence, or citation IDs fail validation, the service tries one alternative strategy. A final abstention includes the best available passages. If Gemini fails (outage, rate limit, timeout or missing key) after sufficient evidence was found, the response returns those passages with citations and `fallback: true`. A database failure returns HTTP 503.

## Project layout

`app/api/v1` defines the HTTP endpoints. `app/core` holds configuration, `app/schemas` defines API models, and `app/db` provides the PostgreSQL connection and schema. `app/rag` contains ingestion, embeddings, vector storage, retrieval and generation. `app/services` coordinates question answering. Router evaluation runs from `evals`, and `tests/unit` and `tests/integration` hold the test suites.

## Run locally on Windows

From this directory, create a service-local Python 3.12 environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env`. You can change `GEMINI_MODEL` to a structured-output chat model available to your Google account. For the local database in `compose.yaml`, run:

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe -m app.db.connection
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For an existing PostgreSQL database, set `DATABASE_URL` to its connection string and skip the Docker command. Install pgvector on that server first. The initialization command creates the vector extension, tables and indexes and can be rerun. The API and database defaults bind to loopback for local use.

Open [interactive API docs](http://127.0.0.1:8000/docs). The route endpoint works with just the Python dependencies and saved router. Indexing and reranking download their English-language model weights from Hugging Face on first use. Embeddings use `sentence-transformers/all-MiniLM-L6-v2` with 384 dimensions. Gemini receives the question and shortlisted excerpts during answer generation.

## Index a source and ask a question

Use `PUT /documents/{source_id}` once per source, supplying its title, section headings and verbatim text. Reusing a source ID replaces that source atomically. The following PowerShell smoke test uses a fictional document. Index your legal corpus for legal questions.

```powershell
$base = 'http://127.0.0.1:8000'
$document = @{
    title = 'Fictional archive handbook'
    sections = @(@{ heading = 'Opening days'; text = 'The fictional archive opens every Tuesday.' })
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Put -Uri "$base/documents/demo-archive" -ContentType 'application/json' -Body $document
$question = @{ question = 'When does the fictional archive open?' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/route" -ContentType 'application/json' -Body $question
Invoke-RestMethod -Method Post -Uri "$base/ask" -ContentType 'application/json' -Body $question | ConvertTo-Json -Depth 6
```

The answer includes the predicted route, attempted strategies, abstention status and sources. Match each bracketed citation to a source's `id`. Its `source_id`, title, section, passage ordinal and text identify the excerpt. The default `EVIDENCE_THRESHOLD=0.5` is a cross-encoder score cutoff. Calibrate it against a held-out set of answerable and unanswerable questions from your corpus. The router's supplied evaluation uses provisional retrieval labels and measures routing accuracy only.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evals.verify_router
```

Set `TEST_DATABASE_URL` to an empty, disposable pgvector database to include SQL and ingestion tests. These tests exercise the actual saved router and use deterministic stand-ins for embeddings, reranking and generation. Live Gemini generation requires your API key.
