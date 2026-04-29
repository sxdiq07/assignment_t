"""Core RAG module.

Covers PDF loading via pypdf, token-aware paragraph chunking, OpenAI
embeddings, in-memory cosine similarity search, and grounded answer
generation. All heavy initialisation (tiktoken encoder, OpenAI client) is
lazy so importing this module never crashes — even with no API key or no
network connection — which keeps the offline test suite runnable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from pypdf import PdfReader

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

_ENCODER = None
_ENCODER_FAILED = False
_CLIENT = None


def _get_encoder():
    """Return a cached tiktoken encoder, or None if unavailable."""
    global _ENCODER, _ENCODER_FAILED
    if _ENCODER is not None:
        return _ENCODER
    if _ENCODER_FAILED:
        return None
    try:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
        return _ENCODER
    except Exception:
        _ENCODER_FAILED = True
        return None


def _encode(text: str) -> list:
    enc = _get_encoder()
    if enc is None:
        return list(text)
    return enc.encode(text)


def _decode(tokens: list) -> str:
    enc = _get_encoder()
    if enc is None:
        return "".join(tokens)
    return enc.decode(tokens)


def _get_client():
    """Lazily construct an OpenAI client on first use."""
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI()
    return _CLIENT


def load_pdf(path: str) -> str:
    """Read all pages from a PDF and join non-empty text with blank lines."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Paragraph-aware token-bounded chunking.

    Splits on blank lines first. A paragraph that on its own exceeds
    ``chunk_size`` is hard-split into windows of ``chunk_size`` tokens
    advancing by ``chunk_size - overlap`` each step. Otherwise paragraphs
    accumulate into a buffer; when adding the next paragraph would
    overflow we flush the current buffer and seed the next one with the
    last ``overlap`` tokens for continuity.
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buffer_tokens: list = []
    step = max(1, chunk_size - overlap)

    def flush():
        if buffer_tokens:
            chunks.append(_decode(buffer_tokens).strip())

    for para in paragraphs:
        para_tokens = _encode(para)

        if len(para_tokens) > chunk_size:
            # Flush whatever is queued before tackling this oversized paragraph.
            flush()
            buffer_tokens = []
            for start in range(0, len(para_tokens), step):
                window = para_tokens[start : start + chunk_size]
                if not window:
                    continue
                chunks.append(_decode(window).strip())
            continue

        if len(buffer_tokens) + len(para_tokens) > chunk_size and buffer_tokens:
            flush()
            buffer_tokens = buffer_tokens[-overlap:] if overlap > 0 else []

        if buffer_tokens:
            buffer_tokens = buffer_tokens + _encode("\n\n") + para_tokens
        else:
            buffer_tokens = para_tokens

    flush()
    return [c for c in chunks if c]


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of texts in a single API call."""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32)
    client = _get_client()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in resp.data]
    return np.asarray(vectors, dtype=np.float32)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between a query vector and rows of a matrix."""
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)

    q = np.asarray(query, dtype=np.float32)
    m = np.asarray(matrix, dtype=np.float32)

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return np.zeros((m.shape[0],), dtype=np.float32)

    row_norms = np.linalg.norm(m, axis=1)
    row_norms = np.where(row_norms == 0.0, 1.0, row_norms)

    return (m @ q) / (row_norms * q_norm)


class RAGStore:
    """Tiny in-memory vector store backed by a numpy matrix."""

    def __init__(self) -> None:
        self.chunks: List[str] = []
        self.sources: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def add_pdf(self, path: str) -> int:
        """Load, chunk, embed, and append a PDF. Returns chunks added."""
        text = load_pdf(path)
        new_chunks = chunk_text(text)
        if not new_chunks:
            return 0
        new_embeddings = embed_texts(new_chunks)
        filename = Path(path).name

        self.chunks.extend(new_chunks)
        self.sources.extend([filename] * len(new_chunks))
        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        return len(new_chunks)

    def retrieve(self, query: str, k: int = 4) -> List[dict]:
        """Return the top-k most similar chunks to ``query``."""
        if not self.chunks or self.embeddings is None or self.embeddings.size == 0:
            return []
        q_vec = embed_texts([query])[0]
        scores = cosine_similarity(q_vec, self.embeddings)
        k = min(k, len(self.chunks))
        top_idx = np.argsort(-scores)[:k]
        return [
            {
                "chunk": self.chunks[i],
                "source": self.sources[i],
                "score": float(scores[i]),
            }
            for i in top_idx
        ]


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly from the "
    "provided context. If the answer is not contained in the context, reply "
    "exactly: I don't have enough information to answer that. "
    "Cite the source filename in parentheses after the relevant statement, "
    "e.g. (handbook.pdf). Be concise."
)


def answer_question(question: str, retrieved: List[dict]) -> str:
    """Build a grounded prompt from retrieved chunks and call the chat model."""
    context_blocks = [
        f"[Source: {item['source']}]\n{item['chunk']}" for item in retrieved
    ]
    context = "\n\n---\n\n".join(context_blocks)

    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )

    client = _get_client()
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return resp.choices[0].message.content
