"""CLI demo for the tiny RAG chatbot.

Usage:
    python demo.py path/to/file.pdf "your question here"
"""

import sys

from dotenv import load_dotenv

load_dotenv()

from rag import RAGStore, answer_question


def main() -> None:
    if len(sys.argv) != 3:
        print('Usage: python demo.py path/to/file.pdf "your question"')
        sys.exit(1)

    pdf_path = sys.argv[1]
    question = sys.argv[2]

    print(f"Indexing {pdf_path}...")
    store = RAGStore()
    chunks_added = store.add_pdf(pdf_path)
    print(f"Indexed {chunks_added} chunks.")

    print(f"Q: {question}")
    retrieved = store.retrieve(question, k=4)
    answer = answer_question(question, retrieved)
    print(f"A: {answer}")

    print("Top sources:")
    for item in retrieved:
        preview = item["chunk"][:120].replace("\n", " ")
        print(f"  [{item['score']:.3f}] {item['source']}: {preview}...")


if __name__ == "__main__":
    main()
