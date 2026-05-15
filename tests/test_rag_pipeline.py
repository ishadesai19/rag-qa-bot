"""
Unit tests for RAG Q&A Bot
Run: pytest tests/
"""

from unittest.mock import MagicMock, patch
import pytest


# --- Test: PDF ingestion produces chunks ---
def test_ingest_returns_chunk_count():
    with patch("app.rag_pipeline.chromadb.PersistentClient"), \
         patch("app.rag_pipeline.genai.configure"), \
         patch("app.rag_pipeline.genai.GenerativeModel"), \
         patch("app.rag_pipeline.embedding_functions.GoogleGenerativeAiEmbeddingFunction"):

        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()

        # Mock collection upsert
        pipeline.collection = MagicMock()

        # Mock PyPDFLoader
        mock_doc = MagicMock()
        mock_doc.page_content = "This is test content about financial data."
        mock_doc.metadata = {"page": 0}

        with patch("app.rag_pipeline.PyPDFLoader") as mock_loader, \
             patch("app.rag_pipeline.tempfile.NamedTemporaryFile"), \
             patch("app.rag_pipeline.os.unlink"):
            mock_loader.return_value.load.return_value = [mock_doc] * 5
            result = pipeline.ingest_pdf(b"fake pdf bytes", "test.pdf")

        assert "chunks" in result
        assert result["chunks"] > 0


# --- Test: Empty question raises gracefully ---
def test_query_empty_collection():
    with patch("app.rag_pipeline.chromadb.PersistentClient"), \
         patch("app.rag_pipeline.genai.configure"), \
         patch("app.rag_pipeline.genai.GenerativeModel"), \
         patch("app.rag_pipeline.embedding_functions.GoogleGenerativeAiEmbeddingFunction"):

        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()

        pipeline.collection = MagicMock()
        pipeline.collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
        }

        result = pipeline.query("What is the revenue?")
        assert "No relevant context" in result["answer"]
        assert result["chunks_used"] == 0


# --- Test: Query returns answer with sources ---
def test_query_returns_answer():
    with patch("app.rag_pipeline.chromadb.PersistentClient"), \
         patch("app.rag_pipeline.genai.configure"), \
         patch("app.rag_pipeline.genai.GenerativeModel") as mock_model_cls, \
         patch("app.rag_pipeline.embedding_functions.GoogleGenerativeAiEmbeddingFunction"):

        from app.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()

        pipeline.collection = MagicMock()
        pipeline.collection.query.return_value = {
            "documents": [["Revenue was ₹29.9 Cr in FY2025."]],
            "metadatas": [[{"source": "annual_report.pdf", "page": 3, "chunk_index": 0}]],
        }

        mock_llm = MagicMock()
        mock_llm.generate_content.return_value.text = "Revenue was ₹29.9 Cr."
        pipeline.llm = mock_llm

        result = pipeline.query("What was the revenue?")
        assert result["answer"] == "Revenue was ₹29.9 Cr."
        assert "annual_report.pdf" in result["sources"]
        assert result["chunks_used"] == 1
