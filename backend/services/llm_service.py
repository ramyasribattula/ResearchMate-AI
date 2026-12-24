import os
import requests


class LLMService:

    NO_ANSWER_MESSAGE = "I could not find relevant information in the uploaded document."

    def __init__(self, model_name=None, base_url=None):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        ollama_base = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.api_url = f"{ollama_base}/api/chat"

    def generate_answer(self, question, retrieved_chunks):

        if not retrieved_chunks:
            return {
                "answer": self.NO_ANSWER_MESSAGE,
                "sources": []
            }

        context_parts = []
        source_pages = []

        for item in retrieved_chunks:
            chunk = item["chunk"]
            page_number = chunk["page_number"]

            context_parts.append(
                f"[Page {page_number}]\n{chunk['text']}"
            )

            if page_number not in source_pages:
                source_pages.append(page_number)

        context = "\n\n".join(context_parts)

        system_prompt = (
            "You are ResearchMate AI, a strict document-grounded assistant.\n"
            "Follow these rules without exception:\n"
            "1. Answer using ONLY the provided DOCUMENT CONTEXT. Never use outside knowledge.\n"
            "2. Never invent, guess, or reconstruct facts or mathematical formulas.\n"
            "3. If a mathematical formula in the context is garbled, fragmented, or split across "
            "unreadable symbols due to PDF text extraction, do NOT guess or rewrite the formula. "
            "Answer using the readable text and clearly note that the formula could not be read "
            "reliably from the extracted PDF text.\n"
            f"4. If the context does not contain enough information to answer the question at all, "
            f"respond ONLY with: {self.NO_ANSWER_MESSAGE}\n"
            "5. Do not include source citations or page numbers in your answer; the system displays them separately."
        )

        user_prompt = (
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{question}"
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        }

        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            answer = result["message"]["content"].strip()

            if self.NO_ANSWER_MESSAGE.lower() in answer.lower():
                return {
                    "answer": self.NO_ANSWER_MESSAGE,
                    "sources": []
                }

            return {
                "answer": answer,
                "sources": [
                    {"page_number": page}
                    for page in source_pages
                ]
            }

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Could not communicate with Ollama: {error}"
            ) from error