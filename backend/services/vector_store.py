import json
import os
import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add_documents(self, chunks, embeddings):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings count mismatch."
            )

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(
                "Embedding dimension mismatch."
            )

        if not chunks:
            return

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=3, min_score=None, score_margin=None):

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError(
                "Query embedding dimension mismatch."
            )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        valid_candidates = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            valid_candidates.append((float(score), idx))

        if not valid_candidates:
            return []

        top_score = valid_candidates[0][0]
        results = []

        for similarity, idx in valid_candidates:

            if min_score is not None and similarity < min_score:
                continue

            if score_margin is not None and (top_score - similarity) > score_margin:
                continue

            results.append({
                "score": similarity,
                "chunk": self.chunks[idx]
            })

        return results

    def save(self, directory):

        os.makedirs(directory, exist_ok=True)

        index_path = os.path.join(directory, "index.faiss")
        chunks_path = os.path.join(directory, "chunks.json")

        faiss.write_index(self.index, index_path)

        with open(chunks_path, "w", encoding="utf-8") as file:
            json.dump(self.chunks, file, indent=2, ensure_ascii=False)

    def load(self, directory):

        index_path = os.path.join(directory, "index.faiss")
        chunks_path = os.path.join(directory, "chunks.json")

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError(
                f"Saved vector store files not found in '{directory}'."
            )

        loaded_index = faiss.read_index(index_path)

        with open(chunks_path, "r", encoding="utf-8") as file:
            loaded_chunks = json.load(file)

        if loaded_index.d != self.dimension:
            raise ValueError(
                f"Loaded index dimension ({loaded_index.d}) does not match expected ({self.dimension})."
            )

        if loaded_index.ntotal != len(loaded_chunks):
            raise ValueError(
                "Corrupted vector store: FAISS vector count does not match chunk count."
            )

        self.index = loaded_index
        self.chunks = loaded_chunks