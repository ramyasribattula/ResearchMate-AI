import json
import os
import time
import uuid

from backend.services.chunking import chunk_text
from backend.services.embeddings import EmbeddingModel
from backend.services.llm_service import LLMService
from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.vector_store import VectorStore


class RAGPipeline:

    def __init__(
        self,
        storage_dir="storage",
        chunk_size=1000,
        overlap=200,
        top_k=3,
        min_score=0.35,
        score_margin=0.18
    ):
        self.storage_dir = storage_dir
        self.indexes_dir = os.path.join(storage_dir, "indexes")
        os.makedirs(self.indexes_dir, exist_ok=True)

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.min_score = min_score
        self.score_margin = score_margin

        # Load shared models once at startup
        self.embedding_model = EmbeddingModel()
        self.embedding_dim = (
            self.embedding_model.model.get_embedding_dimension() or 384
        )
        self.llm_service = LLMService()

        # In-memory cache: doc_id -> VectorStore
        self.vector_stores = {}

    def _validate_doc_id(self, doc_id):
        if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
            raise ValueError("Invalid document ID.")

    def _get_index_dir(self, doc_id):
        self._validate_doc_id(doc_id)
        return os.path.join(self.indexes_dir, doc_id)

    def ingest_pdf(self, pdf_path, original_filename=None, doc_id=None):
        doc_id = doc_id or uuid.uuid4().hex[:8]
        index_dir = self._get_index_dir(doc_id)

        pages = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(
            pages,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        if not chunks:
            raise ValueError(
                "No extractable text was found in this PDF (it may be a scanned image)."
            )

        embeddings = self.embedding_model.generate_embeddings(
            [chunk["text"] for chunk in chunks]
        )

        vector_store = VectorStore(dimension=embeddings.shape[1])
        vector_store.add_documents(chunks, embeddings)
        vector_store.save(index_dir)

        metadata = {
            "doc_id": doc_id,
            "filename": original_filename or os.path.basename(pdf_path),
            "page_count": len(pages),
            "chunk_count": len(chunks)
        }

        metadata_path = os.path.join(index_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

        self.vector_stores[doc_id] = vector_store
        return metadata

    def _get_vector_store(self, doc_id):
        self._validate_doc_id(doc_id)

        if doc_id in self.vector_stores:
            return self.vector_stores[doc_id]

        index_dir = self._get_index_dir(doc_id)
        if not os.path.isdir(index_dir):
            raise FileNotFoundError(f"Document '{doc_id}' not found.")

        vector_store = VectorStore(dimension=self.embedding_dim)
        vector_store.load(index_dir)
        self.vector_stores[doc_id] = vector_store
        return vector_store

    def list_documents(self):
        documents = []

        if not os.path.isdir(self.indexes_dir):
            return documents

        for entry in sorted(os.listdir(self.indexes_dir)):
            meta_path = os.path.join(self.indexes_dir, entry, "metadata.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as file:
                    documents.append(json.load(file))

        return documents

    def ask(self, doc_id, question):
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        vector_store = self._get_vector_store(doc_id)

        start_time = time.time()

        query_embedding = self.embedding_model.generate_embeddings([cleaned_question])
        retrieved_chunks = vector_store.search(
            query_embedding,
            top_k=self.top_k,
            min_score=self.min_score,
            score_margin=self.score_margin
        )

        result = self.llm_service.generate_answer(cleaned_question, retrieved_chunks)
        latency = round(time.time() - start_time, 2)

        return {
            "doc_id": doc_id,
            "question": cleaned_question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": len(retrieved_chunks),
            "latency_sec": latency
        }