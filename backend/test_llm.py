import time
from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.chunking import chunk_text
from backend.services.embeddings import EmbeddingModel
from backend.services.vector_store import VectorStore
from backend.services.llm_service import LLMService

MIN_SCORE = 0.35
SCORE_MARGIN = 0.18

print("1. Extracting PDF...")
pages = extract_text_from_pdf("sample.pdf")

print("2. Creating chunks...")
chunks = chunk_text(pages, chunk_size=1000, overlap=200)

print("3. Loading embedding model...")
embedding_model = EmbeddingModel()
embeddings = embedding_model.generate_embeddings(
    [chunk["text"] for chunk in chunks]
)

print("4. Building FAISS index...")
vector_store = VectorStore(dimension=embeddings.shape[1])
vector_store.add_documents(chunks, embeddings)

llm = LLMService()

test_questions = [
    ("In-domain (Concept)", "What are the conditions for total internal reflection?"),
    ("In-domain (Formula)", "What is the relation between focal length and radius of curvature of a spherical mirror?"),
    ("Out-of-domain", "Who invented the telephone?"),
    ("Near-domain (Missing)", "What is Newton's second law of motion?")
]

for category, question in test_questions:
    print("\n" + "=" * 65)
    print(f"CATEGORY : {category}")
    print(f"QUESTION : {question}")
    print("=" * 65)

    query_embedding = embedding_model.generate_embeddings([question])

    # Unfiltered search: inspect raw scores and see which rule drops each chunk
    raw_results = vector_store.search(query_embedding, top_k=3)
    top_score = raw_results[0]["score"] if raw_results else 0.0

    print("\nRaw Top-3 FAISS scores:")
    for item in raw_results:
        score = item["score"]
        if score < MIN_SCORE:
            status = "DROP (min_score)"
        elif (top_score - score) > SCORE_MARGIN:
            status = "DROP (margin)"
        else:
            status = "PASS"
        print(
            f"  [{status}] Score: {score:.4f} | Page: {item['chunk']['page_number']}"
        )

    # Two-stage filtered search passed to the LLM
    filtered_chunks = vector_store.search(
        query_embedding,
        top_k=3,
        min_score=MIN_SCORE,
        score_margin=SCORE_MARGIN
    )
    print(f"\nChunks passed to Qwen: {len(filtered_chunks)} / {len(raw_results)}")

    start_time = time.time()
    result = llm.generate_answer(question, filtered_chunks)
    elapsed = time.time() - start_time

    print(f"\nAnswer ({elapsed:.2f}s):")
    print(result["answer"])

    print("\nSources:")
    if not result["sources"]:
        print("  None")
    else:
        for source in result["sources"]:
            print(f"  Page: {source['page_number']}")

print("\nAll retrieval filter tests completed!")