# ResearchMate AI
![CI](https://github.com/ramyasribattula/ResearchMate-AI/actions/workflows/ci.yml/badge.svg)
A local, privacy-first **Retrieval-Augmented Generation (RAG)** document assistant built with **FastAPI**, **FAISS**, **SQLite (SQLAlchemy)**, **Ollama (`qwen2.5:3b`)**, and **Streamlit**. Upload PDFs, ask natural-language questions, and receive grounded answers with deduplicated page citations, hallucination guardrails, and persistent Q&A audit logs.

---

## System Architecture

```mermaid
flowchart LR
    User["User (Browser)"] --> UI["Streamlit Frontend<br/>(:8501)"]
    UI -- "HTTP REST<br/>(API_BASE_URL)" --> API["FastAPI Backend<br/>(:8000)"]
    API --> Pipe["RAG Pipeline<br/>(PyMuPDF + MiniLM-L6-v2)"]
    Pipe --> FAISS["FAISS Vector Store<br/>(Persistent Disk Indexes)"]
    API --> DB["SQLite + SQLAlchemy<br/>(documents & query_logs)"]
    Pipe -- "Grounded Context<br/>(OLLAMA_BASE_URL)" --> LLM["Ollama Local LLM<br/>(qwen2.5:3b)"]
```

---

## Key Engineering Features

- **Persistent Per-Document Vector Indexing:** Extracts PDF text page-by-page using PyMuPDF, splits content into overlapping chunks with page metadata, generates 384-dimensional embeddings (`all-MiniLM-L6-v2`), and persists FAISS indexes to disk across server restarts.
- **Two-Stage Hallucination Guardrail:**
  1. **Pre-LLM Retrieval Gate:** Filters chunks by similarity threshold and short-circuits out-of-domain queries in `< 50 ms` without invoking the LLM.
  2. **Strict Grounding Prompt:** Constrains `qwen2.5:3b` to answer strictly from retrieved document context and deduplicates cited page numbers.
- **Decoupled Backend & Frontend:** FastAPI serves a stateless REST API using `lifespan` model initialization (loading the embedding model once at boot) and threadpool-safe sync endpoints for blocking ML/HTTP calls. Streamlit communicates strictly over HTTP via `API_BASE_URL`.
- **Relational Audit Logging (SQLite + SQLAlchemy):** Tracks uploaded document metadata (`documents`) and full query telemetry (`query_logs` — question, answer, sources, retrieved chunk count, latency, UTC timestamp) with idempotent disk-to-DB startup sync.
- **Container-Ready Configuration:** Environment-driven settings (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `API_BASE_URL`), separate lightweight frontend/backend Dockerfiles, CPU-only PyTorch wheel optimization, and `docker-compose.yml` volume persistence.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | Streamlit, Requests |
| **Document Parsing** | PyMuPDF (`fitz`) |
| **Embeddings & Vector Search** | Sentence-Transformers (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`) |
| **Local LLM** | Ollama (`qwen2.5:3b`) |
| **Database & ORM** | SQLite, SQLAlchemy |
| **Containerization** | Docker, Docker Compose |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root service status |
| `GET` | `/health` | Health check and indexed document count |
| `GET` | `/documents` | List all indexed documents with metadata |
| `GET` | `/documents/{doc_id}/history` | Fetch persisted Q&A audit logs for a document |
| `POST` | `/upload` | Upload a PDF, build its FAISS index, and save metadata |
| `POST` | `/ask` | Run RAG retrieval, hallucination gate, LLM answer, and audit logging |

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

---

## Running Locally

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed locally with the model pulled:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/ramyasribattula/ResearchMate-AI.git](https://github.com/ramyasribattula/ResearchMate-AI.git)
cd ResearchMate-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend (Terminal 1)
```bash
python -m uvicorn backend.main:app --reload
```

### 3. Start the Streamlit Frontend (Terminal 2)
```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

---

## Running with Docker Compose

Ensure Ollama is running on the host machine (`ollama serve`), then run:

```bash
docker compose up --build
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`http://host.docker.internal:11434` in Docker) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local LLM model tag |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend URL used by Streamlit (`http://backend:8000` in Docker) |
