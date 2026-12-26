# RAG Service

Upload Markdown, text or PDF files into a collection and ask questions about them. Answers cite their sources, and the service says "I don't know" when the passages don't cover a question.

Built with FastAPI, PostgreSQL + pgvector and Gemini.

## Features
- Upload, list and delete documents, grouped into collections
- Heading-based chunking with a size fallback; PDF tables are kept with their titles
- Vector search with cited answers
- Follow-up questions using chat history sent by the caller
- Optional model-based reranking (off by default)
- Retrieval evals and automated tests

## How it works
```
upload -> extract text -> chunk -> embed -> pgvector
ask -> rewrite follow-up -> embed -> search collection -> Gemini answers with citations
```

## Setup
Needs Python, Docker and a Gemini API key.

```bash
docker run -d --name ragdb -e POSTGRES_PASSWORD=dev -p 5433:5432 pgvector/pgvector:pg17
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in both keys
uvicorn app.main:app --reload
```

If the container already exists, run `docker start ragdb`. Open http://127.0.0.1:8000/docs.

## API
Every request needs the `x-api-key` header.

| Endpoint | Does |
|---|---|
| `POST /documents` | Upload a file to a collection (10 MB limit) |
| `GET /documents` | List the files in a collection |
| `DELETE /documents` | Delete one file |
| `POST /search` | Return matching passages |
| `POST /ask` | Answer with sources; accepts `history` |

```json
{"question": "Who approves a NPR 40,000 purchase?", "collection": "procurement"}
```

## Tests and evals
```bash
pip install pytest httpx
python -m pytest -q                                      # code tests, no Gemini calls
python -m evals.run                                      # sample procurement policy
python -m evals.retrieval_check evals/research.json      # needs the paper uploaded to "research"
```

The research paper used for testing is not included: Klesel and Wittmann, *Retrieval-Augmented Generation (RAG)*, https://doi.org/10.1007/s12599-025-00945-3

## Results
Small test sets, so read these as indicators.

**Procurement policy (made-up, 25 answerable questions, top 3):**

| Setup | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| Vector search | 0.76 | 0.94 | 0.91 |
| Hybrid (vector + keyword) | 0.68 | 0.88 | 0.85 |
| Query rewriting | 0.80 | 0.94 | 0.94 |

Hybrid and rewriting were tried in an earlier script. Vector search is used: hybrid scored lower, and the rewriting gain was small for an extra model call.

**Research paper (12 questions):** the expected text was in the top 3 for 11. Reranking did not change this.

**Fixed failure:** a table question returned 1 of 5 items because the table was split across chunks. Keeping the table whole returned 5 of 5.

## Limitations
- One shared API key; collections organise data but are not access control
- No scanned-document or image support as a tested feature
- Heading detection in PDFs is not always correct
- Files are processed during the upload request, so large files are slow
- Free-tier AI services may use prompts, so use only public or made-up documents