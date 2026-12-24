import json
from sqlalchemy.orm import Session

from backend.db.models import Document, QueryLog


def create_document(
    db: Session,
    doc_id: str,
    filename: str,
    page_count: int,
    chunk_count: int
) -> Document:
    document = Document(
        doc_id=doc_id,
        filename=filename,
        page_count=page_count,
        chunk_count=chunk_count
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def get_document(db: Session, doc_id: str):
    return db.query(Document).filter(Document.doc_id == doc_id).first()


def list_documents(db: Session):
    return db.query(Document).order_by(Document.uploaded_at.desc()).all()


def sync_disk_documents(db: Session, disk_documents: list):
    added = 0
    for item in disk_documents:
        existing = get_document(db, item["doc_id"])
        if existing is None:
            db.add(
                Document(
                    doc_id=item["doc_id"],
                    filename=item["filename"],
                    page_count=item["page_count"],
                    chunk_count=item["chunk_count"]
                )
            )
            added += 1

    if added > 0:
        db.commit()

    return added


def create_query_log(
    db: Session,
    doc_id: str,
    question: str,
    answer: str,
    sources: list,
    retrieved_chunks: int,
    latency_sec: float
) -> QueryLog:
    log_entry = QueryLog(
        doc_id=doc_id,
        question=question,
        answer=answer,
        sources_json=json.dumps(sources, ensure_ascii=False),
        retrieved_chunks=retrieved_chunks,
        latency_sec=latency_sec
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    return log_entry


def get_document_history(db: Session, doc_id: str):
    return (
        db.query(QueryLog)
        .filter(QueryLog.doc_id == doc_id)
        .order_by(QueryLog.id.desc())
        .all()
    )