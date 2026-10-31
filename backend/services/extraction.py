class ExtractionError(ValueError):
    """PDF could not be converted to usable judgment text."""


def extract_pdf_text(content: bytes) -> str:
    if not content.startswith(b"%PDF-"):
        raise ExtractionError("Uploaded file is not a valid PDF.")
    try:
        from pypdf import PdfReader
        from io import BytesIO
        text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
    except Exception as exc:
        raise ExtractionError("PDF text extraction failed; the file may be damaged or encrypted.") from exc
    if not text.strip():
        raise ExtractionError("No text could be extracted. Scanned PDFs require OCR and are not supported yet.")
    return text
