# LexAdaptive: Data-Driven Adaptive Retrieval for Sri Lankan Family and Property Law

**CS5998 Capstone · MSc Data Science and Artificial Intelligence · University of Moratuwa**
Abishan Jerad · 268444K

**Demo video (5 minutes):** https://youtu.be/4fdkGDFPf7E

For each legal question, a learned router picks one of four retrieval strategies: BM25, dense, hybrid or hierarchical. The chosen strategy searches the indexed legal documents. A cross-encoder then reranks the candidates and checks whether the evidence is strong enough. If it is weak, the system retries once with an alternative strategy. It generates an answer only from cited passages that pass the check; otherwise it abstains.

**Research question:** can learned routing preserve evidence relevance (nDCG@10) while reducing retrieval latency compared with the strongest fixed retriever?

**Target (Milestone 1):** at least 15% lower median latency than the best fixed strategy, with an nDCG@10 loss of at most 0.02.

## Final results (Milestone 3)

All choices were made on the train and validation splits. The router was committed (`013eb0a`) before the test split was scored, and test was scored once. The frozen settings are in [configs/final.json](configs/final.json).

### 1. Retrieval: test split, 100 questions

The best fixed strategy was chosen on validation: Hybrid. Relevance uses duplicate-aware gold, meaning records with an identical normalised answer count as one relevant item. Latency is measured on a CPU-only laptop and covers query embedding, retrieval and cross-encoder reranking of 16 candidates.

| System | nDCG@10 | Median ms | p95 ms | Loss vs Hybrid | Faster than Hybrid |
| --- | --- | --- | --- | --- | --- |
| BM25 (fixed) | 0.631 | 1664 | 2474 | 0.077 | 8% |
| Dense (fixed) | 0.665 | 1118 | 1487 | 0.042 | 38% |
| **Hybrid (fixed, best on validation)** | **0.707** | 1801 | 2421 | n/a | n/a |
| Hierarchical (fixed) | 0.515 | 590 | 929 | 0.193 | 67% |
| Rule-based routing (no ML) | 0.649 | 1487 | 2125 | 0.058 | 17% |
| Router v1 (Milestone 2, rubric labels) | 0.617 | 1320 | 2153 | 0.090 | 27% |
| **Router v2 (final)** | **0.673** | **1379** | 2021 | **0.034** | **23%** |
| Oracle (best strategy per question) | 0.738 | 720 | 1609 | −0.030 | 60% |

**Reading the result:**
- **Latency target met for the first search.** Router v2 is 23.4% faster than Hybrid at the median. The frozen run's routing step was multi-threaded; run single-threaded it takes 33 ms instead of about 190 ms, which makes the router **34.7% faster** with identical decisions.
- **Relevance target missed.** The nDCG@10 loss is 0.034 against a limit of 0.02. The 95% scenario-bootstrap CI for the difference is −0.082 to +0.002, so it includes zero. On validation the same configuration lost only 0.007 while being 27% faster.
- **Measured labels help.** Router v2 cuts router v1's loss from 0.090 to 0.034. Router v1 was trained on rubric labels that matched the best strategy for only 27% of questions.
- **Headroom remains.** The oracle beats Hybrid on relevance (0.738) and speed (720 ms), so better per-question choices are possible in principle.

**How router v2 works.** Classifiers trained on the measured "best" strategy did poorly. Logistic regression, random forest and XGBoost were tried at 16 label settings, and at every one the best classifier had a higher cross-validated utility regret than the rule-based router (0.149–0.174 against 0.097–0.145). The cost of a wrong route is asymmetric, and a classification target ignores that. Router v2 instead predicts the expected nDCG@10 of every strategy from pre-retrieval query-performance features: IDF statistics, out-of-vocabulary rate, legal-reference cues and question word. It then picks the strategy with the best expected nDCG minus a latency penalty (λ = 0.25). The model is a random forest (300 trees, `min_samples_leaf=10`), chosen by topic-grouped 5-fold cross-validation on train.

### 2. Evidence check, escalation and abstention (test)

The evidence threshold of 0.87 was tuned on validation by Youden's J (AUC 0.775). Tuning used 100 answerable questions and 10 out-of-scope questions. The test numbers below use 100 answerable questions and 20 held-out out-of-scope questions ([data/challenge.csv](data/challenge.csv)).

| Setting | Answered | Unsupported among answered | Out-of-scope abstention | nDCG@10 | Median ms |
| --- | --- | --- | --- | --- | --- |
| **Threshold 0.87 with escalation (final)** | 60% | **16.7%** | **90%** | **0.697** | 1701 |
| Threshold 0.87, no escalation | 59% | 16.9% | 90% | 0.673 | 1140 |
| Threshold 0.5 (Milestone 2) | 74% | 24.3% | 75% | 0.691 | 1388 |

"Unsupported among answered" means the system answered but the gold passage was not in its top-5 evidence. Latencies in this table exclude the routing step (33 ms median). Escalation raises nDCG by 0.024 at a cost of about 560 ms. The tuned threshold cuts unsupported answers by about a third and abstains on 90% of out-of-scope questions. The cost is answering fewer in-scope questions.

**Complete loop against fixed Hybrid.** The savings in section 1 cover the first search only. With the evidence check, retries and routing counted, router v2's median on test is 1,734 ms against 2,016 ms for Hybrid in the same loop: 14% faster, just under the 15% target. Its nDCG@10 is 0.697 against 0.707, a loss of 0.010 (95% CI −0.034 to +0.006), inside the 0.02 limit. On validation the saving is only 2% (2,205 ms against 2,242 ms), with router v2 0.016 more relevant. Source: [test_results.json](rag-service/evals/results/adaptive/test_results.json).

### 3. Ablations (test)

| Ablation | Result |
| --- | --- |
| Cross-encoder reranker removed | nDCG@10 falls for every strategy: BM25 −0.046, Dense −0.082, Hybrid −0.044, Hierarchical −0.015, router v2 −0.062. Median latency falls by about 0.4–0.9 s |
| One passage per section instead of 100-word windows | Router v2 nDCG@10 0.700 vs 0.673, but 620 ms slower because longer passages cost more to rerank. BM25, Dense and Hybrid are 410–620 ms slower; Hierarchical is 130 ms faster |
| Escalation removed | See table 2: −0.024 nDCG@10, about 560 ms faster |
| Routing overhead | 33 ms median per question (single-threaded random forest) |

### 4. End-to-end answers (40 test questions, Gemini)

| | Router v2 | Fixed Hybrid |
| --- | --- | --- |
| Answered | 60% | 57.5% |
| Gold passage cited, among generated answers | 79.2% | 78.3% |
| Median total time per answer | 2.9 s | 3.2 s |
| Median generation time | 1.5 s | 1.3 s |
| Mean tokens (input / output) | 657 / 132 | 658 / 141 |
| Generator failures (fallback used) | 0 | 0 |
| Claims fully supported by the cited passage | 86.0% (37 of 43) | 90.9% (40 of 44) |
| Claims not supported by the cited passage | 0 | 0 |
| Answers whose every claim is fully supported | 79.2% (19 of 24) | 91.3% (21 of 23) |

The claim rows come from a blinded citation audit ([data/review/citation_audit.csv](data/review/citation_audit.csv)), labelled by an AI judge and checked by the student (section 6). No claim from either system was unsupported (0 of 87; the 95% upper bound is 3.4% by the rule of three). Seven of the 10 partly supported claims connect points that the passage keeps separate; the other three add a detail the passage does not state or apply it to a different situation. The differences between the two systems are not significant (Fisher's exact test: p = 0.52 for claims, 0.42 for answers).

### 5. Real-document check (15 questions, two uploaded PDFs)

The benchmark corpus is made of short Q&A records. To test real documents, 15 questions were asked over the 58 pages (328 passages) of two family-law PDFs indexed through the app ([rag-service/evals/pdf_check.py](rag-service/evals/pdf_check.py)). Relevance was labelled on a blinded pool of 121 passages, made of each strategy's top 5 (section 6 explains the labelling). For copyright reasons the PDFs are not in the repository, and passage text from them, which one early commit contained, has been removed; only the labels are published ([data/review/ai_labels/pdf.csv](data/review/ai_labels/pdf.csv)).

| | BM25 | Dense | Hybrid | Hierarchical | Router v2 |
| --- | --- | --- | --- | --- | --- |
| nDCG@5 (relevant = 1, partly = 0.5) | 0.763 | **0.854** | 0.845 | 0.799 | **0.854** |
| Precision@5 (relevant or partly) | 0.56 | 0.64 | 0.61 | 0.57 | 0.64 |
| Top passage relevant or partly relevant | 13 of 15 | 13 of 15 | 13 of 15 | 13 of 15 | 13 of 15 |
| Median ms | 984 | 1001 | 1087 | 941 | 1040 |

- **Routing:** router v2 chose Dense for 13 questions and BM25 for 2, and matched the best fixed strategy. On this small collection every strategy costs about 1 s, mostly reranking, so routing saves no time; it adds a median of 38 ms.
- **Same top passage:** all four strategies return the same top passage for 10 of 15 questions, so routing matters much less here than on the 10,026-passage benchmark.
- **Page proxy (no labels needed):** every strategy except Hierarchical put the page each question was drafted from in its top 5 for 14 of 15 questions; Hierarchical managed 13.
- **Evidence check:** with the 0.87 threshold the system answers 13 of 15 questions. Every answered question had at least a partly relevant passage in its evidence, and 11 of 13 had a fully relevant one. The two weaker answers (divorce grounds under section 19; objecting to an intended marriage) passed with reranker scores of 0.96–0.99, although no strategy had a fully relevant passage in its top 5. The system abstained on the other two even though a relevant passage was retrieved. The protection-order question's top passage scored 0.84, just under the threshold; for the adoption-age question the relevant passage ranked fourth, at 0.30. The threshold tuned on the benchmark therefore transfers only roughly to long textbook passages.

### 6. Review labels: an AI judge checked against a blinded human sample

Three review sheets were labelled in full by Claude (Anthropic), acting as an LLM judge under [docs/labeling_guidelines.md](docs/labeling_guidelines.md). The sheets cover 87 citation claims, 200 gold answers and 121 PDF passages. Claude belongs to a different model family from the Gemini generator, and its labels were committed before any human label was seen ([data/review/ai_labels/](data/review/ai_labels/)). The student then marked a seeded random sample of 30 rows per sheet without seeing the AI labels ([data/review/human_sample_labels.csv](data/review/human_sample_labels.csv)).

| Sheet | Rows compared | Agreement | Cohen's κ | Agreement on any support vs none |
| --- | --- | --- | --- | --- |
| Citation claims (supported / partly / unsupported) | 30 | 93.3% | 0.76 | 100% |
| Gold answers (yes / partly / no) | 30 | 93.3% | 0.76 | 100% |
| PDF passages (yes / partly / no) | 30 | 90.0% | 0.85 | 90.0% |
| All three | 90 | 92.2% | 0.85 | 96.7% |

All 7 disagreements are one step apart on the scale; none sets "yes" against "no". The AI was stricter than the student on 2 citation claims and 3 PDF passages, and more lenient on 2 gold answers. Neither the AI nor the student marked any sampled citation claim unsupported. Overall κ = 0.85 is "almost perfect" agreement on the Landis–Koch scale, and 0.76 is "substantial". Source: [agreement.json](rag-service/evals/results/review/agreement.json).

**Gold answers.** The AI judge found that 90% of the gold answers in validation and 90% in test answer their question, and 10% only partly; none fails. Of the 20 partial ones, 9 are "What is X?" questions whose gold answer discusses the term without defining it. The other 11 answer only part of the question, for example without naming the exact provision. On the 90 test questions whose gold answer is fully valid, router v2 scores 0.704 nDCG@10 against Hybrid's 0.745. That gap of 0.042 compares with 0.034 on all 100 questions, and the order of the five strategies is unchanged. On validation the gap is 0.008 (0.007 on all). The conclusions therefore do not depend on the partly valid gold answers. Source: [rates.json](rag-service/evals/results/review/rates.json).

### Figures

All figures are generated from the saved results by [rag-service/evals/figures.py](rag-service/evals/figures.py).

| Figure | Content |
| --- | --- |
| [tradeoff_test.png](docs/figures/tradeoff_test.png) | nDCG@10 vs median latency for every system on test |
| [tradeoff_validation.png](docs/figures/tradeoff_validation.png) | The same on validation, where the configuration was chosen |
| [ablation_reranker.png](docs/figures/ablation_reranker.png) | Reranker on/off |
| [failure_heatmap_test.png](docs/figures/failure_heatmap_test.png) | Mean nDCG@10 of each strategy by question type (rubric label) |
| [router_v2_feature_importance.png](docs/figures/router_v2_feature_importance.png) | Which query features the router relies on |

## Correction to the Milestone 2 results

The Milestone 2 benchmark indexed source records as `L733.1`, while the split files use zero-padded IDs (`L0733.1`). Gold passages from source lines 1–999 could never match, so 24 of the 100 test questions were scored as misses by every strategy. This understated every relevance figure; for example, Hybrid's test nDCG@10 was reported as 0.526. With the IDs corrected it is 0.677, and 0.707 with the duplicate-aware gold introduced afterwards. The defect was fixed in `298c4b2`, together with a unit test that fails on the old code. The original files are kept unchanged in [rag-service/evals/results/m2_snapshot/](rag-service/evals/results/m2_snapshot/).

## Data

- **Source:** a question-answer dataset of 4,798 records on Sri Lankan family and property law, created by a fellow student and included here with the creator's permission. It is public on Kaggle as [SL_LAW_QA](https://www.kaggle.com/datasets/mathusigansenthan/sl-law-qa), and [data/data.json](data/data.json) is byte-identical to the published file. The data card [data/DATASET.md](data/DATASET.md) gives its provenance, known issues and terms of use.
- **Preprocessing:** [notebooks/legal_data_preprocessing.ipynb](notebooks/legal_data_preprocessing.ipynb) recovers the records from a malformed JSON-lines file, profiles duplicates and citation conflicts, and curates 250 scenarios into 1,000 questions.
- **Splits:** 800 train / 100 validation / 100 test, grouped by scenario so that no scenario crosses splits. Four topics never appear in training: marriage formation and servitudes (validation only), child custody and adoption and residential tenancy (test only). [scripts/rebuild_validation_split.py](scripts/rebuild_validation_split.py) regenerates `validation.csv` and first proves its method by rebuilding `train.csv` and `test.csv` byte for byte.
- **Out-of-scope set:** [data/challenge.csv](data/challenge.csv) has 30 questions: non-legal, other Sri Lankan law, foreign family/property law, and in-domain questions not covered by the corpus. They are split 10 tuning / 20 held out. The questions were drafted with AI assistance and approved by the student on 12 Dec 2026; authorship is recorded in the file.

## How the LLM is used (disclosure required by the CS5998 guide)

| | |
| --- | --- |
| Solved by our logic | Query routing (a learned expected-relevance model), four retrieval strategies (BM25 in SQL, pgvector dense search, reciprocal rank fusion, section-to-passage hierarchical search), cross-encoder reranking, the evidence threshold, one-step escalation, abstention and citation validation |
| Solved by the LLM | Writing the final answer from at most five supplied passages that passed the evidence check, with passage IDs on every claim |
| Model | Google Gemini `gemini-3.1-flash-lite` through LangChain structured output |
| Cost | Free tier (US$0). About 660 input and 130 output tokens per answered question, roughly US$0.36 per 1,000 answers at paid-tier list prices (December 2026) |
| Dependency risk | External API availability, rate limits and model changes. Question text and excerpts are sent to Google |
| Hallucination control | Claims citing passages that were not supplied are rejected. An empty claim list triggers escalation, then abstention. Measured by the citation audit above |
| Fallback | If generation fails (outage, 503, timeout, quota or missing key), the API returns the retrieved passages with citations and `fallback=true` instead of an error |

## Changes from the Milestone 1 project definition

| Planned | Final state |
| --- | --- |
| Corpus of lawyer-provided scans processed by OCR | The router and benchmark use a 4,798-record Sri Lankan legal Q&A dataset created by a fellow student. Live documents are uploaded as PDFs, and scanned pages are OCR'd in the browser (Tesseract.js) |
| Route labels from measured strategy performance | Done. The labels showed that a classifier is the wrong tool, so router v2 predicts each strategy's expected relevance instead |
| Local Qwen3-1.7B generator, no API spend | Gemini API (free tier) with an extractive fallback. A local generator is left as future work |
| Validation-tuned evidence threshold | Done: 0.87 by Youden's J on validation (Milestone 2 used a fixed 0.5) |

## Reproduce the results

One command recomputes the retrieval, routing, threshold and ablation results from the committed ranking logs. The generated answers and the PDF check are not re-run, because they need a Gemini key and the uploaded documents; their saved outputs are committed. It takes about 45 minutes, mostly the router cross-validation; relevance numbers reproduce exactly, and only router v2's own routing time is re-timed.

```powershell
# Windows (run from the repository root)
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1          # add -Full to re-index and re-run every retrieval (~2 h)
```
```bash
# Linux / macOS
bash scripts/reproduce.sh                                             # add --full for the full rerun
```

The script creates `rag-service/.venv` from [rag-service/requirements.lock.txt](rag-service/requirements.lock.txt) if it is missing. The first run downloads the two revision-pinned MiniLM models (about 170 MB). `-Full` / `--full` also needs Docker.

**Clean-room check (19 December 2026).** The default script was run in a fresh clone from GitHub, with a new environment built from the lock file, and completed end to end with the unit tests passing. Every relevance number came out identical. The same router model and λ were selected, and router v2 made the same 1,000 routing decisions ([data/predictions_v2.csv](data/predictions_v2.csv)). Only timings moved. For example, the router v2 test median was 1,182 ms (34% faster than Hybrid), against 1,379 ms (23%) in the frozen run, whose routing step had used several threads. An earlier attempt found a setup bug in the Windows script, which was fixed before this run.

### Reproducibility checklist (Student Guide Appendix A)

| Item | Where |
| --- | --- |
| Dependencies | [rag-service/requirements.txt](rag-service/requirements.txt), exact versions in [requirements.lock.txt](rag-service/requirements.lock.txt), [frontend/package-lock.json](frontend/package-lock.json) |
| Hardware | [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md): Intel i7-1355U, 13.6 GB RAM, no GPU, Windows 11 |
| Random seeds | Listed in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) (42 for the benchmark and router v2; 2718 for router v1) |
| Data availability | All source data and splits are committed in [data/](data/); the source dataset is also public on [Kaggle](https://www.kaggle.com/datasets/mathusigansenthan/sl-law-qa) ([data card](data/DATASET.md)) |
| Splits | 800 / 100 / 100 by scenario; out-of-scope 10 tuning / 20 held out |
| Preprocessing | [notebooks/legal_data_preprocessing.ipynb](notebooks/legal_data_preprocessing.ipynb) |
| Hyperparameters | [configs/final.json](configs/final.json), checked against the code by a unit test |
| Independent rerun | Clean-room check above: a fresh clone and environment reproduced every relevance number |
| Model architecture | MiniLM-L6-v2 embeddings (384-d) and the ms-marco-MiniLM-L6-v2 cross-encoder, both revision-pinned; random-forest router; Gemini model name |

## Run the application locally (Windows)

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

Upload PDFs on the Documents page, review the extracted text, select **Index document**, then ask questions in the chat. The answer panel shows the chosen strategy, each strategy's expected relevance and the cited passages. API docs: http://localhost:8000/docs.

**One-command demo.** After the one-time setup above, `powershell -ExecutionPolicy Bypass -File scripts\demo.ps1` starts the database, opens the API and the web app in their own windows (close them to stop), serves a production build of the web app, and warms up the models so that the first question answers in about a second.

**Tests**

```powershell
cd rag-service
.\.venv\Scripts\python.exe -m unittest discover -s tests/unit -v   # no database needed
.\.venv\Scripts\python.exe -m evals.verify_router                  # v1 and v2 reproduce 1,000 saved predictions each
```

The integration tests (`tests/integration`) need the database. The benchmark uses its own databases (`legal_bench`, `legal_bench_section`), so the evaluation corpus never mixes with uploaded documents.

## Repository layout

```
configs/       frozen final configuration
data/          source dataset, splits, out-of-scope set, router predictions, review sheets
docs/          environment record and report figures
notebooks/     preprocessing + EDA, router v1 training
rag-service/   FastAPI service (routing, retrieval, reranking, generation), tests, evals and results
frontend/      React + Tailwind chat and document library (PDF text extraction and OCR)
scripts/       one-command reproduction and the validation-split rebuild
digram/        system architecture diagrams
```

## Limitations

- **Small evaluation sets.** Test has 100 questions from 25 scenarios, so confidence intervals are wide; the relevance loss on test is not statistically distinguishable from zero.
- **Benchmark corpus.** The benchmark corpus is the Q&A dataset's own answers, not full statutes or case law. Each record is short, which makes hierarchical search cheaper than it would be on long documents.
- **Gold labels.** Gold evidence comes from the dataset. The AI judge found that 180 of the 200 validation and test gold answers answer their question and 20 do so only partly; none fails. The student's blinded sample agreed on 28 of 30 ([data/review/gold_evidence_review.csv](data/review/gold_evidence_review.csv), section 6).
- **AI-judged review labels.** The citation, gold-answer and PDF relevance labels come from an LLM judge. The student checked 30 rows per sheet (κ 0.76–0.85), so the unchecked rows may contain errors.
- **Shortcut risk.** Question length is the router's strongest feature, which may not transfer to differently written questions.
- **Latency.** All latencies are from one CPU-only laptop.
- **Not legal advice.** Outputs are informational only.

## Use of AI tools

Development was assisted by an AI coding agent (Claude Code, Anthropic) for code, evaluation scripts and documentation drafts. Claude also labelled the three review sheets as an LLM judge. The student checked those labels by marking a blinded random sample of 90 rows; an AI tool was used only to polish the English of the student's optional notes on that sample (section 6). The student set the research question, directed and reviewed the work, and approved the out-of-scope and real-document questions that Claude drafted. Gemini is used only inside the system, as the answer generator described above.
