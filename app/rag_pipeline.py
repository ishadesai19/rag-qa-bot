__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import hashlib
import tempfile
import os
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from google import genai

from app.config import settings


class RAGPipeline:
    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50,
            separators=["\n\n", "\n", ".", " "],
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
        )
        return [e.values for e in response.embeddings]

    def ingest_pdf(self, pdf_bytes: bytes, filename: str) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
        finally:
            os.unlink(tmp_path)

        chunks = self.splitter.split_documents(pages)
        ids, texts, metadatas = [], [], []
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{filename}-{i}-{chunk.page_content}".encode()).hexdigest()
            ids.append(chunk_id)
            texts.append(chunk.page_content)
            metadatas.append({"source": filename, "page": chunk.metadata.get("page", 0), "chunk_index": i})

        all_embeddings = []
        for i in range(0, len(texts), 100):
            all_embeddings.extend(self._embed(texts[i:i + 100]))

        self.collection.upsert(ids=ids, documents=texts, embeddings=all_embeddings, metadatas=metadatas)
        return {"chunks": len(chunks), "collection": settings.COLLECTION_NAME}

    def query(self, question: str, top_k: int = 4) -> dict[str, Any]:
        question_embedding = self._embed([question])[0]
        results = self.collection.query(query_embeddings=[question_embedding], n_results=top_k)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        if not documents:
            return {"answer": "No relevant context found. Please upload a document first.", "sources": [], "chunks_used": 0}

        context = "\n\n---\n\n".join(documents)
        prompt = f"""Answer using ONLY the context below. If not found, say "I don't have enough information."

Context:
{context}

Question: {question}
Answer:"""

        response = self.client.models.generate_content(model=settings.LLM_MODEL, contents=prompt)
        return {"answer": response.text.strip(), "sources": list({m["source"] for m in metadatas}), "chunks_used": len(documents)}

    def reset(self):
        self.chroma_client.delete_collection(settings.COLLECTION_NAME)
        self.collection = self.chroma_client.get_or_create_collection(name=settings.COLLECTION_NAME)