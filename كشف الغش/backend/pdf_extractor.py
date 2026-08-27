"""PDF-to-text extraction boundary for future document analysis endpoints."""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import fitz


PDF_SIGNATURE = b"%PDF"
DEFAULT_MAX_FILE_SIZE = 25 * 1024 * 1024
DEFAULT_MAX_PAGES = 500
PAGE_SEPARATOR = "\n"


class PDFExtractionError(Exception):
    """Base class for controlled PDF input/extraction failures."""


class InvalidPDFError(PDFExtractionError):
    """The input is missing, empty, or does not have a PDF signature."""


class CorruptedPDFError(PDFExtractionError):
    """The input has a PDF signature but cannot be opened or read."""


class NoExtractableTextError(PDFExtractionError):
    """The PDF is readable but contains no machine-readable text."""


def _read_pdf_bytes(pdf_input: bytes | bytearray | memoryview | BinaryIO) -> bytes:
    if pdf_input is None:
        raise InvalidPDFError("PDF input is required.")
    if hasattr(pdf_input, "read"):
        data = pdf_input.read()
    else:
        data = bytes(pdf_input)
    if not data:
        raise InvalidPDFError("PDF file is empty.")
    return data


def extract_pdf_text(
    pdf_input: bytes | bytearray | memoryview | BinaryIO,
    *,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> str:
    """Extract page text in order, preserving PyMuPDF's text representation.

    ``pdf_input`` may be bytes or a binary file-like object, which maps directly
    to a future FastAPI ``UploadFile.file`` without requiring temporary files.
    One ``PAGE_SEPARATOR`` is inserted between every page, including blank pages.
    """
    data = _read_pdf_bytes(pdf_input)
    if max_file_size <= 0 or len(data) > max_file_size:
        raise InvalidPDFError("PDF file exceeds the maximum allowed size.")
    if not data.startswith(PDF_SIGNATURE):
        raise InvalidPDFError("Input is not a PDF file.")

    try:
        document = fitz.open(stream=BytesIO(data), filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError("PDF file is corrupted or malformed.") from exc

    try:
        if document.page_count > max_pages:
            raise InvalidPDFError("PDF exceeds the maximum allowed page count.")
        pages = [page.get_text("text") for page in document]
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise CorruptedPDFError("PDF text extraction failed.") from exc
    finally:
        document.close()

    extracted_text = PAGE_SEPARATOR.join(pages)
    if not extracted_text.strip():
        raise NoExtractableTextError(
            "The PDF does not contain machine-readable text. OCR is not supported."
        )
    return extracted_text
