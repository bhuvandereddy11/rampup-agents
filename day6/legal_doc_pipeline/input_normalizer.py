"""Format-agnostic input detection + text extraction (with OCR fallback)."""

import io
import zipfile

from PIL import Image
import pdfplumber
import pypdfium2 as pdfium
import pytesseract
from docx import Document as DocxDocument


def detect_input_type(raw_input: bytes | str) -> str:
    if isinstance(raw_input, str):
        return "text"

    if raw_input.startswith(b"%PDF"):
        return "pdf"

    if raw_input.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_input)) as zf:
                if "word/document.xml" in zf.namelist():
                    return "docx"
        except zipfile.BadZipFile:
            pass

    try:
        Image.open(io.BytesIO(raw_input)).verify()
        return "image"
    except Exception:
        pass

    return "text"


def _ocr_pdf(raw_bytes: bytes) -> str:
    pages_text = []
    pdf = pdfium.PdfDocument(raw_bytes)
    for page in pdf:
        bitmap = page.render(scale=2.0)
        pil_image = bitmap.to_pil()
        pages_text.append(pytesseract.image_to_string(pil_image))
    return "\n".join(pages_text)


def _extract_pdf(raw_bytes: bytes) -> str:
    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    if text.strip():
        return text
    return _ocr_pdf(raw_bytes)


def _extract_docx(raw_bytes: bytes) -> str:
    doc = DocxDocument(io.BytesIO(raw_bytes))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_image(raw_bytes: bytes) -> str:
    image = Image.open(io.BytesIO(raw_bytes))
    return pytesseract.image_to_string(image)


def normalize_to_text(raw_input: bytes | str, input_type: str) -> str:
    if input_type == "text":
        return raw_input if isinstance(raw_input, str) else raw_input.decode("utf-8", errors="replace")
    if input_type == "pdf":
        return _extract_pdf(raw_input)
    if input_type == "docx":
        return _extract_docx(raw_input)
    if input_type == "image":
        return _extract_image(raw_input)
    raise ValueError(f"Unsupported input_type: {input_type}")
