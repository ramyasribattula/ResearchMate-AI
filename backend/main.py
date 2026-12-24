from contextlib import asynccontextmanager
import json
import os
import shutil
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.db import crud
from backend.db.database import Base, SessionLocal, engine, get_db
from backend.services.rag_pipeline import RAGPipeline

UPLOADS_DIR = os.path.join("storage", "uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    Base.metadata.create_all(bind=engine)

    app.state.pipeline = RAGPipeline()

    db = SessionLocal()
    try:
        crud.sync_disk_documents(db, app.state.pipeline.list_documents())
    finally:
        db.close()

    yield


app = FastAPI(
    title="ResearchMate AI",
    description="Intelligent Research and Document Assistant Using RAG",
    version="1.0.0",
    lifespan=lifespan
)


class AskRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, description="ID of the uploaded document")
    question: str = Field(..., min_length=1, description="Question to ask about the document")


def serialize_document(doc):
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "uploaded_at": doc.uploaded_at.isoformat()
    }


@app.get("/")
def home():
    return {
        "message": "Welcome to ResearchMate AI",
        "status": "Running"
    }


@app.get("/health")
def health(db: Session = Depends(get_db)):
    docs = crud.list_documents(db)
    return {
        "status": "healthy",
        "indexed_documents": len(docs)
    }


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = crud.list_documents(db)
    return {
        "count": len(docs),
        "documents": [serialize_document(doc) for doc in docs]
    }


@app.get("/documents/{doc_id}/history")
def get_history(doc_id: str, db: Session = Depends(get_db)):
    document = crud.get_document(db, doc_id)
    if document is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found."
        )

    logs = crud.get_document_history(db, doc_id)

    return {
        "doc_id": document.doc_id,
        "filename": document.filename,
        "total_queries": len(logs),
        "history": [
            {
                "query_id": log.id,
                "question": log.question,
                "answer": log.answer,
                "sources": json.loads(log.sources_json),
                "retrieved_chunks": log.retrieved_chunks,
                "latency_sec": log.latency_sec,
                "created_at": log.created_at.isoformat()
            }
            for log in logs
        ]
    }


@app.post("/upload")
def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    doc_id = uuid.uuid4().hex[:8]
    saved_pdf_path = os.path.join(UPLOADS_DIR, f"{doc_id}.pdf")

    try:
        with open(saved_pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        metadata = request.app.state.pipeline.ingest_pdf(
            pdf_path=saved_pdf_path,
            original_filename=file.filename,
            doc_id=doc_id
        )

        saved_doc = crud.create_document(
            db=db,
            doc_id=metadata["doc_id"],
            filename=metadata["filename"],
            page_count=metadata["page_count"],
            chunk_count=metadata["chunk_count"]
        )
        return serialize_document(saved_doc)

    except ValueError as error:
        db.rollback()
        if os.path.exists(saved_pdf_path):
            os.remove(saved_pdf_path)
        raise HTTPException(status_code=400, detail=str(error)) from error

    except Exception as error:
        db.rollback()
        if os.path.exists(saved_pdf_path):
            os.remove(saved_pdf_path)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process PDF: {error}"
        ) from error

    finally:
        file.file.close()


@app.post("/ask")
def ask_question(
    payload: AskRequest,
    request: Request,
    db: Session = Depends(get_db)
):
    try:
        result = request.app.state.pipeline.ask(
            doc_id=payload.doc_id,
            question=payload.question
        )

        log_entry = crud.create_query_log(
            db=db,
            doc_id=result["doc_id"],
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            retrieved_chunks=result["retrieved_chunks"],
            latency_sec=result["latency_sec"]
        )

        result["query_id"] = log_entry.id
        return result

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error