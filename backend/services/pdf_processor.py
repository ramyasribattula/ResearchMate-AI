import pymupdf as fitz


def extract_text_from_pdf(pdf_path):
    """
    Extract text from every page of a PDF.
    """
    extracted_pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")

            extracted_pages.append({
                "page_number": page_number,
                "text": text
            })

    return extracted_pages