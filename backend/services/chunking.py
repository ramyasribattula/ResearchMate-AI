
def chunk_text(pages, chunk_size=1000, overlap=200):
    """
    Split extracted PDF text into smaller chunks
    while preserving page numbers.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []
    chunk_id = 1

    step = chunk_size - overlap

    for page in pages:

        text = page["text"].strip()
        page_number = page["page_number"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # Prefer ending at a word boundary
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page_number": page_number,
                    "text": chunk
                })

                chunk_id += 1

            if end >= len(text):
                break

            start = max(start + 1, end - overlap)

    return chunks
