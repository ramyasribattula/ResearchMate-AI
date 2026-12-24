import json
import time
from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.chunking import chunk_text
from backend.services.embeddings import EmbeddingModel
from backend.services.vector_store import VectorStore
from backend.services.llm_service import LLMService

PDF_PATH = "sample.pdf"
DATASET_PATH = "evaluation/eval_dataset.json"
REPORT_PATH = "evaluation/eval_results.json"

TOP_K = 3
MIN_SCORE = 0.35
SCORE_MARGIN = 0.18


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_pipeline(pdf_path):
    print("Building RAG pipeline for evaluation...")
    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(pages, chunk_size=1000, overlap=200)

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.generate_embeddings(
        [chunk["text"] for chunk in chunks]
    )

    vector_store = VectorStore(dimension=embeddings.shape[1])
    vector_store.add_documents(chunks, embeddings)

    llm = LLMService()
    return embedding_model, vector_store, llm


def run_evaluation():
    dataset = load_dataset(DATASET_PATH)
    embedding_model, vector_store, llm = build_pipeline(PDF_PATH)

    results = []

    answerable_total = 0
    retrieval_hits = 0
    valid_answered = 0

    unanswerable_total = 0
    correct_refusals = 0

    answered_latencies = []
    refused_latencies = []

    for case in dataset:
        qid = case["id"]
        category = case["category"]
        question = case["question"]
        should_answer = case["should_answer"]
        expected_pages = case["expected_pages"]

        query_embedding = embedding_model.generate_embeddings([question])

        raw_results = vector_store.search(query_embedding, top_k=TOP_K)
        top_raw_score = round(raw_results[0]["score"], 4) if raw_results else 0.0

        filtered_chunks = vector_store.search(
            query_embedding,
            top_k=TOP_K,
            min_score=MIN_SCORE,
            score_margin=SCORE_MARGIN
        )

        start_time = time.time()
        output = llm.generate_answer(question, filtered_chunks)
        latency = round(time.time() - start_time, 2)

        answer = output["answer"]
        cited_pages = [s["page_number"] for s in output["sources"]]
        is_refusal = (
            answer.strip().lower() == llm.NO_ANSWER_MESSAGE.lower()
            and len(cited_pages) == 0
        )

        if should_answer:
            answerable_total += 1
            hit = any(page in cited_pages for page in expected_pages)
            passed = (not is_refusal) and hit

            if hit:
                retrieval_hits += 1
            if not is_refusal:
                valid_answered += 1
                answered_latencies.append(latency)
            else:
                refused_latencies.append(latency)
        else:
            unanswerable_total += 1
            hit = None
            passed = is_refusal

            if is_refusal:
                correct_refusals += 1
                refused_latencies.append(latency)
            else:
                answered_latencies.append(latency)

        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {qid} ({category}) | "
            f"TopScore: {top_raw_score:.4f} | "
            f"Cited: {cited_pages} | Expected: {expected_pages} | "
            f"Time: {latency:.2f}s"
        )

        results.append({
            "id": qid,
            "category": category,
            "question": question,
            "should_answer": should_answer,
            "expected_pages": expected_pages,
            "top_raw_score": top_raw_score,
            "chunks_passed": len(filtered_chunks),
            "cited_pages": cited_pages,
            "is_refusal": is_refusal,
            "retrieval_hit": hit,
            "passed": passed,
            "latency_sec": latency,
            "answer": answer
        })

    summary = {
        "config": {
            "pdf": PDF_PATH,
            "top_k": TOP_K,
            "min_score": MIN_SCORE,
            "score_margin": SCORE_MARGIN
        },
        "metrics": {
            "total_cases": len(dataset),
            "overall_pass_rate": round(
                sum(r["passed"] for r in results) / len(dataset) * 100, 1
            ),
            "retrieval_hit_rate": round(
                retrieval_hits / answerable_total * 100, 1
            ),
            "valid_answer_rate": round(
                valid_answered / answerable_total * 100, 1
            ),
            "refusal_accuracy": round(
                correct_refusals / unanswerable_total * 100, 1
            ),
            "avg_answered_latency_sec": round(
                sum(answered_latencies) / len(answered_latencies), 2
            ) if answered_latencies else 0.0,
            "avg_refused_latency_sec": round(
                sum(refused_latencies) / len(refused_latencies), 2
            ) if refused_latencies else 0.0
        },
        "results": results
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        json.dump(summary, report_file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    for key, value in summary["metrics"].items():
        print(f"  {key}: {value}")
    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()