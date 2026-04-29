"""Offline tests for the RAG module. No API key or network required."""

import numpy as np

from rag import chunk_text, cosine_similarity


def test_chunking_short_text() -> None:
    chunks = chunk_text("Hello world.")
    assert len(chunks) == 1, f"expected 1 chunk, got {len(chunks)}"
    assert "Hello world." in chunks[0]


def test_chunking_long_text() -> None:
    paragraph = ("This is a sentence that we will repeat many times. " * 40).strip()
    text = "\n\n".join([paragraph] * 8)
    chunks = chunk_text(text)
    assert len(chunks) > 1, f"expected multiple chunks, got {len(chunks)}"
    assert all(c.strip() for c in chunks), "all chunks should be non-empty"


def test_chunking_oversized_paragraph() -> None:
    text = "word " * 1000
    chunks = chunk_text(text)
    assert len(chunks) > 1, f"expected multiple chunks via hard-split, got {len(chunks)}"
    assert all(c.strip() for c in chunks)


def test_chunking_empty() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n   ") == []


def test_cosine_similarity_basic() -> None:
    matrix = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    query = np.array([1, 0, 0], dtype=np.float32)
    scores = cosine_similarity(query, matrix)
    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 0
    assert abs(float(scores[0]) - 1.0) < 1e-5


def test_cosine_similarity_zero_vector() -> None:
    matrix = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    query = np.array([1, 0, 0], dtype=np.float32)
    scores = cosine_similarity(query, matrix)
    assert scores.shape == (2,)
    assert np.all(np.isfinite(scores))


if __name__ == "__main__":
    tests = [
        test_chunking_short_text,
        test_chunking_long_text,
        test_chunking_oversized_paragraph,
        test_chunking_empty,
        test_cosine_similarity_basic,
        test_cosine_similarity_zero_vector,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print("All offline tests passed.")
