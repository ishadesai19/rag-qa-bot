"""
RAG Q&A Bot — FastAPI + LangChain + ChromaDB + Gemini
Author: Isha Desai
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from app.rag_pipeline import RAGPipeline
from app.config import settings

app = FastAPI(
    title="RAG Q&A Bot",
    description="Upload a PDF and ask questions — powered by LangChain + ChromaDB + Gemini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.LLM_MODEL}


@app.post("/upload", summary="Upload a PDF to the knowledge base")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document. It will be chunked, embedded,
    and stored in ChromaDB for retrieval.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    result = rag.ingest_pdf(content, filename=file.filename)
    return {
        "message": "Document ingested successfully",
        "filename": file.filename,
        "chunks_created": result["chunks"],
        "collection": result["collection"],
    }


@app.post("/ask", response_model=QueryResponse, summary="Ask a question about uploaded documents")
def ask_question(request: QueryRequest):
    """
    Ask a natural language question. The RAG pipeline retrieves
    relevant chunks from ChromaDB and generates an answer via Gemini.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = rag.query(question=request.question, top_k=request.top_k)
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=result["chunks_used"],
    )


@app.delete("/reset", summary="Clear the knowledge base")
def reset_collection():
    """Delete all documents from ChromaDB and start fresh."""
    rag.reset()
    return {"message": "Knowledge base cleared."}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
