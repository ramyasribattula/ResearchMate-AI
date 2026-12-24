
print("STEP 1: Test file started")

from backend.services.embeddings import EmbeddingModel

print("STEP 2: Import successful")

# Initialize embedding model
print("STEP 3: Loading embedding model...")

embedding_model = EmbeddingModel()

print("STEP 4: Model loaded successfully!")

texts = [
    "Artificial Intelligence helps machines perform intelligent tasks.",
    "Machine Learning enables computers to learn from data.",
    "I enjoy eating pizza."
]

print("STEP 5: Generating embeddings...")

vectors = embedding_model.generate_embeddings(texts)

print("STEP 6: Embeddings generated!")

print("Number of texts:", len(texts))
print("Embedding shape:", vectors.shape)

for index, vector in enumerate(vectors):
    print(f"\nText {index + 1}: {texts[index]}")
    print("Vector dimensions:", len(vector))
    print("First 5 values:", vector[:5])

print("\nEmbedding test completed!")
