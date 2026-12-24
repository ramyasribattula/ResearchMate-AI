
from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.chunking import chunk_text
from backend.services.embeddings import EmbeddingModel
from backend.services.vector_store import VectorStore


# Step 1: Extract PDF text
print("Extracting PDF text...")

pages = extract_text_from_pdf("sample.pdf")

print("Pages extracted:", len(pages))


# Step 2: Generate chunks
print("\nCreating chunks...")

chunks = chunk_text(
    pages,
    chunk_size=1000,
    overlap=200
)

print("Total chunks:", len(chunks))


# Step 3: Load embedding model
print("\nLoading embedding model...")

model = EmbeddingModel()

# Step 4: Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

document_embeddings = model.generate_embeddings(texts)

print("Embedding shape:", document_embeddings.shape)


# Step 5: Create FAISS vector store
print("\nCreating FAISS index...")

vector_store = VectorStore(dimension=384)

vector_store.add_documents(
    chunks,
    document_embeddings
)

print("FAISS index created!")
print("Vectors stored:", vector_store.index.ntotal)


# Step 6: Search using a user question
question = "What are the conditions for total internal reflection?"

print("\nUser question:", question)

query_embedding = model.generate_embeddings([question])

results = vector_store.search(
    query_embedding,
    top_k=3
)


# Step 7: Display retrieved results
print("\nRelevant document passages:")

for result in results:

    print("\nSimilarity score:", round(result["score"], 4))

    print("Page number:",
          result["chunk"]["page_number"])

    print("Retrieved text:",
          result["chunk"]["text"])

    print("-" * 60)
