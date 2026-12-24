
from backend.services.pdf_processor import extract_text_from_pdf
from backend.services.chunking import chunk_text

# Step 1: Extract PDF text
pages = extract_text_from_pdf("sample.pdf")

# Step 2: Split extracted text into chunks
chunks = chunk_text(
    pages,
    chunk_size=1000,
    overlap=200
)

# Step 3: Display results
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

for chunk in chunks:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Text:", chunk["text"])
    print("-" * 50)
