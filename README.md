# Puls-Events: a RAG assistant for cultural events in Paris

[![CI](https://github.com/TheMoJd/RAG_Pulse_Events/actions/workflows/ci.yml/badge.svg)](https://github.com/TheMoJd/RAG_Pulse_Events/actions/workflows/ci.yml)

Ask in plain French what to do in Paris and get recommendations grounded in real, upcoming events from the public **Open Agenda** dataset: FAISS retrieval over Mistral embeddings, a Mistral chat model for the answer, served by FastAPI and a React chat UI.

![Puls-Events chat UI answering a question about exhibitions, with event source cards](assets/screenshot.png)

## Stack

| Layer | Choice |
|---|---|
| Data | Open Agenda via the public Opendatasoft dataset `evenements-publics-openagenda` (no API key) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (1,500 chars, 150 overlap) |
| Embeddings | `mistral-embed` (1,024 dims) |
| Vector store | FAISS `IndexFlatIP` on L2-normalised vectors (exact cosine search) |
| Generation | Mistral chat model set by `MISTRAL_MODEL` (default `mistral-medium-latest`), temperature 0.4 |
| API | FastAPI + Uvicorn |
| Frontend | React 18, Vite, TypeScript, Tailwind CSS |
| Evaluation | Ragas (faithfulness, answer relevancy, context precision and recall) |
| Packaging | Docker Compose (API + nginx-served frontend) |

## Architecture

```mermaid
flowchart LR
    OA[(Open Agenda<br/>Opendatasoft API)] -->|fetch upcoming events| IDX[Indexing pipeline<br/>utils/indexing.py]
    IDX -->|chunks| EMB[mistral-embed]
    EMB --> FAISS[(FAISS index<br/>vector_db/)]
    UI[React chat UI] -->|POST /api/ask| API[FastAPI]
    API -->|top-k search| FAISS
    API -->|system prompt + events context| LLM[Mistral chat model]
    LLM --> API --> UI
```

1. `fetch_city_events` pulls events of `TARGET_CITY` that are not over yet and start within `LOOKAHEAD_DAYS` (ODSQL filter on `lastdate_end` and `firstdate_begin`, paginated).
2. Each event becomes a document (title, description, dates, venue, keywords) with metadata (URL, image, dates).
3. Documents are chunked, embedded in batches of 32 and stored in FAISS, persisted to `vector_db/`.
4. `/ask` retrieves the top 5 chunks, wraps them in `<event>` blocks with their ISO dates, and asks the model to recommend only upcoming events from that context. The system prompt includes today's date and refuses instructions injected in the question.

## Quick start

Requirements: Python 3.11+, Node.js 20+, a [Mistral API key](https://console.mistral.ai).

```bash
git clone git@github.com:TheMoJd/RAG_Pulse_Events.git && cd RAG_Pulse_Events
cp .env.example .env                       # set MISTRAL_API_KEY (and ADMIN_TOKEN if you need /rebuild)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m scripts.indexer                  # fetch Open Agenda + build the FAISS index
uvicorn app.main:app --reload              # API on http://localhost:8000/docs

cd frontend && npm ci && npm run dev       # UI on http://localhost:5173 (proxies /api to :8000)
```

With Docker, build the index first (it is mounted as a volume), then run `docker compose up --build` and open http://localhost.

### Scripts

| Command | Purpose |
|---|---|
| `python -m scripts.fetch_events [--city Lyon] [--lookahead-days 60]` | Save a raw Open Agenda snapshot to `data/raw/` (git-ignored) |
| `python -m scripts.indexer [--use-snapshot]` | Build the FAISS index from the live API or the latest snapshot |
| `python -m scripts.evaluate_rag` | Run the Ragas evaluation on `tests/qa_dataset.json` |
| `python -m scripts.regenerate_qa_dataset` | Draft new ground truths from the bot's answers, for human review |

Raw snapshots can contain organisers' contact details: they stay local and are never committed. Tests use the small fixture in `tests/fixtures/events_sample.json`.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status, index size and configured model |
| `POST /ask` | `{"question": "..."}` → `{"answer": "...", "sources": [{title, url, daterange, location_name, image, score}]}` |
| `POST /rebuild` | Rebuild the index (`{"use_snapshot": false}`). Requires `Authorization: Bearer $ADMIN_TOKEN` |

```bash
curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Quelles expositions à Paris en juin ?"}'
```

### Security

- `POST /rebuild` triggers paid embedding calls, so it requires an admin token compared in constant time. When `ADMIN_TOKEN` is unset the endpoint is disabled (503).
- CORS only allows the origins listed in `CORS_ORIGINS`. In Docker the frontend reaches the API through the nginx proxy on the same origin.
- Secrets live in `.env`, which is git-ignored.

## Configuration

| Variable | Default | Role |
|---|---|---|
| `MISTRAL_API_KEY` | required | Mistral API key |
| `MISTRAL_MODEL` | `mistral-medium-latest` | Chat model used for answers (and as the Ragas judge) |
| `TARGET_CITY` | `Paris` | City filter on `location_city` |
| `LOOKAHEAD_DAYS` | `120` | Index events starting within the next N days |
| `ADMIN_TOKEN` | empty (disabled) | Bearer token for `POST /rebuild` |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost` | Comma-separated allowed origins |

## Evaluation

Ragas on 15 annotated questions (`tests/qa_dataset.json`): venue-specific, thematic, open recommendations and out-of-scope questions. Ground truths were drafted from the bot's answers, then reviewed by hand. Mistral is used both as the generator and as the judge.

| Metric | Score |
|---|---|
| Faithfulness | 0.50 |
| Answer relevancy | 0.63 |
| Context precision | 0.46 |
| Context recall | 0.66 |

Faithfulness and context precision are the weak spots. Open Agenda also lists non-cultural events (recruiting, professional training, trade fairs) that pure dense search can surface. Next steps would be a reranker, hybrid BM25 + dense search, and filtering non-cultural categories at indexing time.

## Tests and quality

```bash
ruff check .
pytest -m "not live"      # 24 offline tests, Mistral is mocked
pytest -m live            # smoke test against the real Open Agenda API
```

CI (GitHub Actions) runs ruff, the offline tests and the frontend build on every push and pull request.

## Limitations

- The index is a snapshot: events go stale until the next `/rebuild` (no scheduled refresh).
- Single city per deployment, no conversation memory, no streaming.
- Ragas scores rely on a small 15-question set and an LLM judge, so treat them as indicative.

## Context

Built as a proof of concept for a fictional client (Puls-Events) during the OpenClassrooms AI Engineer program ("Develop an assistant for cultural event recommendations"). The starting point was the course's `SimpleRAGMistral` skeleton. Event data comes from [Open Agenda](https://openagenda.com) through [Opendatasoft](https://public.opendatasoft.com).

## License

Source-available for non-commercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE).
