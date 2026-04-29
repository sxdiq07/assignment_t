"""FastAPI app for the tiny RAG chatbot.

Endpoints:
- GET  /        — service info and indexed chunk count.
- GET  /stats   — total chunks and per-source counts.
- POST /ingest  — multipart PDF upload; chunks, embeds, and indexes it.
- POST /ask     — JSON {question, k}; returns a grounded answer + sources.
"""

from collections import Counter
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import RAGStore, answer_question

app = FastAPI(
    title="Tiny RAG Chatbot",
    description="Upload PDFs and ask questions grounded in their contents.",
    version="0.1.0",
)

store = RAGStore()
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

STATIC_DIR = Path("static")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(4, ge=1, le=10)


class Source(BaseModel):
    source: str
    score: float
    preview: str


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks: int


@app.get("/")
def root():
    index = STATIC_DIR / "index.html    "
    if index.exists():
        return FileResponse(index)
    return {
        "service": "Tiny RAG Chatbot",
        "indexed_chunks": len(store.chunks),
        "endpoints": ["/", "/stats", "/ingest", "/ask"],
    }


@app.get("/api/info")
def info():
    return {
        "service": "Tiny RAG Chatbot",
        "indexed_chunks": len(store.chunks),
        "endpoints": ["/", "/api/info", "/stats", "/ingest", "/ask"],
    }


@app.get("/stats")
def stats():
    return {
        "total_chunks": len(store.chunks),
        "sources": dict(Counter(store.sources)),
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    dest = DATA_DIR / file.filename
    contents = await file.read()
    dest.write_bytes(contents)

    try:
        chunks_added = store.add_pdf(str(dest))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}")

    if chunks_added == 0:
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from this PDF.",
        )

    return IngestResponse(
        filename=file.filename,
        chunks_added=chunks_added,
        total_chunks=len(store.chunks),
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not store.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. POST a PDF to /ingest first.",
        )

    retrieved = store.retrieve(req.question, k=req.k)
    answer = answer_question(req.question, retrieved)

    sources = [
        Source(
            source=item["source"],
            score=round(item["score"], 4),
            preview=(
                item["chunk"][:200] + "..."
                if len(item["chunk"]) > 200
                else item["chunk"]
            ),
        )
        for item in retrieved
    ]
    return AskResponse(answer=answer, sources=sources)
