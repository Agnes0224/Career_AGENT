"""Resume file text extraction helpers for Streamlit uploads."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO


@dataclass
class ResumeExtractionResult:
    text: str
    metadata: dict


def extract_resume_file(file_obj: BinaryIO, filename: str) -> ResumeExtractionResult:
    """Extract resume text from a TXT or text-based PDF upload."""
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == "txt":
        return extract_txt_resume(file_obj)
    if suffix == "pdf":
        return extract_pdf_resume(file_obj)
    raise ValueError("Unsupported resume file type. Upload a .pdf or .txt file.")


def extract_txt_resume(file_obj: BinaryIO) -> ResumeExtractionResult:
    raw = file_obj.read()
    text = raw.decode("utf-8", errors="replace")
    warning = None if text.strip() else "Uploaded TXT file is empty."
    return ResumeExtractionResult(
        text=text,
        metadata={
            "input_type": "text",
            "page_count": 0,
            "char_count": len(text),
            "empty_pages": 0,
            "extraction_warning": warning,
        },
    )


def extract_pdf_resume(file_obj: BinaryIO) -> ResumeExtractionResult:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required to extract PDF resumes. Install requirements.txt.") from exc

    data = file_obj.read()
    texts = []
    empty_pages = 0
    with pdfplumber.open(BytesIO(data)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if not page_text.strip():
                empty_pages += 1
            texts.append(page_text.strip())
    text = "\n\n".join(part for part in texts if part)
    warning = None
    if not text.strip():
        warning = "No selectable text found in PDF. Scanned/image-only PDFs are not supported yet."
    elif empty_pages:
        warning = f"{empty_pages} PDF page(s) had no extractable text."
    return ResumeExtractionResult(
        text=text,
        metadata={
            "input_type": "pdf",
            "page_count": page_count,
            "char_count": len(text),
            "empty_pages": empty_pages,
            "extraction_warning": warning,
        },
    )


def manual_resume_metadata(text: str) -> dict:
    return {
        "input_type": "manual",
        "page_count": 0,
        "char_count": len(text),
        "empty_pages": 0,
        "extraction_warning": None if text.strip() else "Resume text is empty.",
    }
