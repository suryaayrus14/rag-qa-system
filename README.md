# PolicyLens

PolicyLens is a permission-aware question-answering tool for a synthetic ACME Corp document corpus. It combines keyword and semantic search, uses only chunks available to the selected role, and cites the source of each answer. It returns a standard refusal when the available evidence is insufficient.<br>**[Watch the PolicyLens demo video](https://drive.google.com/file/d/1hK3XDowhMgZ3QLVts9jBQV06pyMlKVZJ/view?usp=drive_link)**

## How it works

1. **Ingest.** The pipeline reads Markdown, TXT, DOCX and text-based PDFs from `data/docs/`. It builds chunks from heading sections, splits oversized sections at paragraph boundaries, and stores the heading path on each chunk. DOCX tables are converted to Markdown blocks. Sentence Transformers generates embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and ChromaDB stores the chunks and vectors locally.
2. **Retrieve.** ChromaDB filters semantic search by role. The BM25 index for each role is built from a filtered ChromaDB read. Reciprocal rank fusion combines the two rankings and returns up to five chunks by default. The search CLI also supports semantic-only and keyword-only modes.
3. **Answer and trace.** The engine rechecks document permissions before sending numbered chunks to a Groq chat model. Each generated claim must cite evidence, and a second model call verifies the claim against its cited chunks. The engine returns a standard refusal if the evidence is insufficient or validation fails. The local trace records the question, role, access filter, retrieval scores, model prompts, raw generation response, final citations, and stage timings.

Each chunk carries `doc_id`, `title`, `department`, `sensitivity`, `allowed_roles`, and `last_updated`, plus chunk metadata and role flags. Rules are keyed by filename stem. A missing rule or empty role list defaults to restricted and is inaccessible to the five supported roles.

## Project files

| Path | Purpose |
| --- | --- |
| [`rag_pipeline.py`](rag_pipeline.py), [`fs_tools.py`](fs_tools.py) | Ingestion, format readers, chunking, indexing and retrieval |
| [`qa_engine.py`](qa_engine.py) | Q&A CLI, Groq client, citations and tracing |
| [`data/docs/`](data/docs/), [`data/access_rules.json`](data/access_rules.json) | 34 synthetic documents across five departments, with 33 explicit rules and one intentionally unlabeled fixture |
| [`generate_corpus.py`](generate_corpus.py) | Recreates the synthetic dataset and access rules. The bundled corpus is ready for ingestion |
| [`evals/`](evals/), [`evals.yml`](.github/workflows/evals.yml) | 33 eval questions, metric thresholds, evaluation runner and GitHub Actions workflow |
| [`analysis.ipynb`](analysis.ipynb) | Chunking and retrieval experiments, trace inspection and saved metrics |
| [`requirements.txt`](requirements.txt) | Python dependencies, including ChromaDB, Sentence Transformers, rank-bm25, Groq, pypdf, python-docx and notebook tooling |

## Setup on Windows

Use Python 3.11 to match CI. The first setup requires network access for dependencies and the embedding model. Q&A with retrieved context and full evaluation also require access to the Groq API.

From the repository root in PowerShell, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For Q&A, create a local `.env` in the repository root or set the same variables in your shell. Replace the placeholder with your own key.

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

`GROQ_MODEL` is optional and defaults to the value shown. Local ingestion and retrieval-only evaluation can run without a Groq key. The repository ignores `.env`. For GitHub Actions, configure `GROQ_API_KEY` as a repository secret.

## Ingest and ask questions

```powershell
.\.venv\Scripts\python.exe rag_pipeline.py ingest
.\.venv\Scripts\python.exe rag_pipeline.py search "What is the daily meal limit when travelling?" --role employee --mode hybrid --k 5
.\.venv\Scripts\python.exe qa_engine.py "What is the daily meal limit when travelling?" --role employee
.\.venv\Scripts\python.exe qa_engine.py "What was Q3 2026 revenue?" --role intern
.\.venv\Scripts\python.exe qa_engine.py "What was Q3 2026 revenue?" --role finance_manager
```

Ingestion recreates the `company_docs` collection under `chroma_db/`. Re-ingest after changing documents or access rules. The search command prints the filter, stage timings, and ranked chunk IDs with scores. Both CLIs default to `employee`. Supported roles are `intern`, `employee`, `hr_manager`, `finance_manager`, and `executive`.

The Q&A command prints JSON with `question`, `user_role`, `answer`, `citations`, `grounded`, and `trace_id`. The meal-policy source gives a daily limit of $75. Its Meals chunk is `hr_travel_policy:1`. Each citation includes a `ref`, `doc_id`, `title`, `chunk_id`, and `excerpt`.

In the verified Q3 run, the finance manager received **$48.2 million**, cited to `fin_q3_revenue_report:0`. The intern received “I don't have enough information to answer that.” with empty citations and `grounded: false`. The intern's prompts contained no restricted report or revenue figures.

To inspect a trace, replace the example ID with the one returned by the Q&A command:

```powershell
Get-Content -Raw -LiteralPath .\traces\tr_123abc.json
```

## Evaluation and notebook

Run these commands after ingestion. The full suite makes model calls for answer generation and faithfulness judging.

```powershell
.\.venv\Scripts\python.exe evals/run_evals.py --retrieval-only
.\.venv\Scripts\python.exe evals/run_evals.py --pace-seconds 2.2
```

The 33 cases include 20 answerable questions, nine permission traps, and four unanswerable questions. Both modes write `evals/results.md` and `evals/results.json`, replacing the previous reports. Full evaluation also writes local per-question traces and checks outbound model prompts for leaks. GitHub Actions runs the full suite for pull requests targeting `main` and on normal manual dispatch. The runner exits with status 1 when a configured threshold fails, including any detected permission leak. GitHub Actions uploads the two eval reports as `eval-artifacts`.

Open [`analysis.ipynb`](analysis.ipynb) in a Jupyter-capable editor with the `.venv` Python kernel. Ingest and run the full suite before running all cells. The trace and metrics cells require the full `results.json` and its referenced trace files. The notebook compares structure-aware and fixed-size chunks, compares the three search modes, and explains how Unicode whitespace caused the correct answer to `q18` to fail the old keyword check.

### Verified GitHub Actions results

The hosted pull-request run evaluated 33 cases and passed every configured threshold. The `eval-artifacts` download contains the Markdown summary and per-question JSON results. [Passing PR run](https://github.com/suryaayrus14/rag-qa-system/actions/runs/48999097057)

| Metric | Result |
| --- | ---: |
| Recall@5 | 1.00 |
| MRR | 1.00 |
| Answer correctness | 1.00 |
| Citation accuracy | 0.95 |
| Faithfulness | 1.00 |
| Refusal accuracy | 1.00 |
| Permission leak rate | 0.00 (0 of 33) |
| Prompt leaks | 0 |
| Paired Q3 check | Pass |

| Latency stage | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Semantic search | 8.91 | 9.80 |
| Keyword search | 0.20 | 3.92 |
| Rank fusion | 0.02 | 0.02 |
| Answer generation | 2,573.42 | 4,495.56 |
| Claim validation | 502.28 | 4,547.10 |
| End to end | 2,837.08 | 7,437.59 |

In a separate manual CI run, the intentional wrong-citation fixture reduced citation accuracy and faithfulness to 0.00. The quality gate exited with status 1. [Intentional regression run](https://github.com/suryaayrus14/rag-qa-system/actions/runs/48998476167)

## Known limitations

- The assignment uses synthetic data and a caller-supplied role. Model requests and local traces can include excerpts available to that role.
- Claim verification uses a model judge and reports support against the cited chunks.
- PDF extraction uses heading heuristics. OCR and PDF table reconstruction are outside its scope.
