# Tiny RAG Chatbot

A compact retrieval-augmented generation service in roughly 350 lines of Python. Upload a PDF, ask a question, and get a concise answer that is grounded in the document with cited source filenames. Embeddings are computed once with OpenAI and held in an in-memory numpy matrix; retrieval is plain cosine similarity; the chat model is asked to answer only from the provided context.

## Architecture

```
Ingestion path
--------------
  PDF file ──► pypdf ──► raw text ──► chunk_text (500 tok / 50 overlap)
                                            │
                                            ▼
                           OpenAI text-embedding-3-small
                                            │
                                            ▼
                       numpy matrix  (N, dim)  +  parallel
                                                 chunks[] / sources[]

Query path
----------
  question ──► embed ──► cosine_similarity(q, matrix) ──► top-k chunks
                                                              │
                                                              ▼
                              gpt-4o-mini  (system prompt + context + Q)
                                                              │
                                                              ▼
                                                  answer + sources[]
```

## Quick start

```bash
git clone <this-repo> && cd rag-chatbot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # then edit .env and add your key
```

Run the API:

```bash
uvicorn app:app --reload
```

Then open http://localhost:8000/docs for the Swagger UI.

Or run the one-shot CLI:

```bash
python demo.py path/to/file.pdf "What is the refund policy?"
```

## API usage

### `POST /ingest`

```bash
curl -F "file=@handbook.pdf" http://localhost:8000/ingest
```

Response:

```json
{
  "filename": "handbook.pdf",
  "chunks_added": 42,
  "total_chunks": 42
}
```

### `POST /ask`

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "k": 4}'
```

Response:

```json
{
  "answer": "Refunds are available within 30 days of purchase (handbook.pdf).",
  "sources": [
    {
      "source": "handbook.pdf",
      "score": 0.8123,
      "preview": "Refund policy: customers may request a refund within thirty (30) days..."
    }
  ]
}
```

### `GET /stats`

```bash
curl http://localhost:8000/stats
```

```json
{
  "total_chunks": 42,
  "sources": {"handbook.pdf": 42}
}
```

## Project layout

```
rag-chatbot/
├── rag.py            # Core: PDF load, chunk, embed, cosine retrieve, answer
├── app.py            # FastAPI service exposing /ingest, /ask, /stats
├── demo.py           # CLI: index one PDF and ask one question
├── test_rag.py       # Offline tests (chunking + cosine similarity)
├── requirements.txt  # Pinned-floor dependencies
├── README.md         # This file
├── .env.example      # Template for OPENAI_API_KEY and model overrides
├── .gitignore        # Ignores .env, __pycache__, .venv, uploaded PDFs
└── data/             # Where uploaded PDFs are saved (contents gitignored)
```

## Technical decisions and tradeoffs

| Decision | Why | Alternative |
| --- | --- | --- |
| In-memory numpy store | Zero infra, fastest possible setup, fits comfortably for thousands of chunks | FAISS / Chroma / pgvector for larger corpora and persistence |
| `text-embedding-3-small` | Cheap (~$0.02 / 1M tokens), 1536-dim, strong quality/cost ratio | `text-embedding-3-large` for higher recall at ~6× cost |
| `gpt-4o-mini` | Fast, inexpensive, sufficient for grounded extractive Q&A | `gpt-4o` for harder reasoning, longer answers |
| Paragraph-aware chunking | Respects semantic boundaries so chunks read naturally | Fixed-stride sliding window (simpler but cuts mid-sentence) |
| 500 tokens / 50 overlap | Good signal-to-noise per chunk; overlap preserves cross-boundary context | Larger chunks reduce calls but dilute matches; smaller chunks raise top-k count |
| `temperature=0.2` | Stable, near-deterministic answers from the same context | `0` for fully greedy; higher for creative paraphrasing (not wanted here) |
| Grounded system prompt | Forces citations and an explicit "I don't know" fallback to curb hallucinations | Free-form prompt — faster but unsafe for factual claims |

## How retrieval works

1. The user's question is embedded with the same model used at ingestion time.
2. Cosine similarity is computed against every stored chunk vector in one matmul.
3. The top-k chunks (default 4) are pulled out along with their source filenames.
4. Those chunks are concatenated into the prompt and the chat model is asked to answer using only that context, citing the source filename in parentheses.

The cosine similarity formula:

```
sim(q, d) = (q · d) / (||q|| * ||d||)
```

## Testing

```bash
python test_rag.py
```

Covers paragraph-aware chunking on short, long, oversized, and empty inputs, and cosine similarity behaviour including the zero-vector edge case. No API key or network access is required.

## Possible extensions

- Persist embeddings (pickle / SQLite / Parquet) so restarts don't re-embed.
- Swap the numpy matrix for FAISS or hnswlib for sub-linear retrieval at scale.
- Add a cross-encoder re-ranking pass over the top-k.
- Multi-query expansion: generate a few paraphrases of the question and union their hits.
- Streaming responses via Server-Sent Events for a chat UI feel.
- Character-level or sentence-level citations rather than chunk-level.
- Eval harness with a small labelled QA set to track regressions.

## License

MIT.
