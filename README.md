# 📄 RAG Q&A Bot

A production-ready **Retrieval-Augmented Generation (RAG)** API built with **FastAPI**, **LangChain**, **ChromaDB**, and **Gemini**. Upload any PDF and ask natural language questions — answers are grounded in your document, not hallucinated.

---

## Architecture

```
PDF Upload
    │
    ▼
PyPDFLoader → RecursiveCharacterTextSplitter (500 chars, 50 overlap)
    │
    ▼
Gemini Embeddings (gemini-embedding-001)
    │
    ▼
ChromaDB (persistent local vector store)
    │
    ▼
Query → Semantic Retrieval (top-k chunks)
    │
    ▼
Gemini 2.5 Flash → Grounded Answer + Sources
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| API Framework | FastAPI |
| RAG Orchestration | LangChain |
| Vector Store | ChromaDB (persistent) |
| Embeddings | Gemini `gemini-embedding-001` |
| LLM | Gemini 2.5 Flash |
| PDF Parsing | PyPDF + LangChain PyPDFLoader |
| Config | Pydantic Settings + `.env` |
| Tests | pytest |

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/rag-qa-bot.git
cd rag-qa-bot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install pysqlite3-binary      # required on Linux (SQLite version fix)
```

### 2. Set up environment

```bash
cp .env.example .env
# Edit .env and add your Gemini API key
# Get one free at: https://aistudio.google.com/app/apikey
```

Your `.env` should look like:
```
GEMINI_API_KEY=your_key_here
LLM_MODEL=gemini-2.5-flash
CHROMA_PATH=./chroma_db
COLLECTION_NAME=rag_documents
```

### 3. Fix SQLite on Linux (add to top of app/rag_pipeline.py)

> Already included in the code. Required for ChromaDB on Ubuntu/Linux systems with older SQLite.

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

API docs: **http://localhost:8000/docs**

---

## API Reference

### `POST /upload`
Upload a PDF to the knowledge base.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{
  "message": "Document ingested successfully",
  "filename": "your_document.pdf",
  "chunks_created": 42,
  "collection": "rag_documents"
}
```

---

### `POST /ask`
Ask a question about uploaded documents.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?", "top_k": 4}'
```

**Response:**
```json
{
  "answer": "The document discusses...",
  "sources": ["your_document.pdf"],
  "chunks_used": 4
}
```

---

### `GET /health`
Check server status.

### `DELETE /reset`
Clear the knowledge base.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
rag-qa-bot/
├── app/
│   ├── main.py           # FastAPI app, routes
│   ├── rag_pipeline.py   # Core RAG logic (ingest + query)
│   └── config.py         # Settings via pydantic-settings
├── tests/
│   └── test_rag_pipeline.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Design Decisions

- **Persistent ChromaDB** — vector store survives server restarts
- **Upsert over insert** — re-uploading the same PDF won't create duplicate chunks (MD5-based IDs)
- **Context-grounded prompting** — LLM answers only from retrieved context, reducing hallucination
- **Manual embeddings** — bypasses ChromaDB's built-in embedding function for full control over the Gemini SDK version
- **pysqlite3-binary** — patches SQLite version on Linux systems where ChromaDB requires SQLite ≥ 3.35.0

---

## Known Setup Notes

- Tested on Ubuntu / Python 3.13
- Gemini free tier has rate limits — use `gemini-2.0-flash-lite` if hitting quota errors
- ChromaDB requires SQLite ≥ 3.35.0 — fixed via `pysqlite3-binary` (see Quickstart)

---

## Author

**Isha Desai** — Senior Platform Engineer | AI/ML Systems  
[linkedin.com/in/ishii-desai](https://linkedin.com/in/ishii-desai)
