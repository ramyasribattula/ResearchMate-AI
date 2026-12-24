
from backend.services.pdf_processor import extract_text_from_pdf

pdf_path = "sample.pdf"

pages = extract_text_from_pdf(pdf_path)

print("Total pages extracted:", len(pages))

for page in pages:
    print(f"\nPage: {page['page_number']}")
    print(page["text"])
    print("-" * 50)
