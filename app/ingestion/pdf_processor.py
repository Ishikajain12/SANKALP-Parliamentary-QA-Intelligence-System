"""Text extraction from selectable-text PDFs using PyMuPDF.

The processor only reads original PDFs. Processed text is written to a separate
directory, so the official source files are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.utils.logger import get_logger

logger = get_logger(__name__)


class PdfProcessingError(RuntimeError):
    """Raised when a source PDF cannot be opened or has no selectable text."""


@dataclass(frozen=True, slots=True)
class ExtractedPdf:
    """Immutable result of extracting one official PDF."""

    filename: str
    source_path: Path
    page_count: int
    pages: tuple[str, ...]

    @property
    def text(self) -> str:
        """Return all pages while retaining a clear boundary for auditability."""
        return "\n\n".join(self.pages)


class PdfProcessor:
    """Extract page-level selectable text with PyMuPDF (fitz)."""

    def extract(self, pdf_path: Path) -> ExtractedPdf:
        """Read one PDF without changing it and return its page text."""
        pdf_path = pdf_path.resolve()
        if not pdf_path.is_file():
            raise PdfProcessingError(f"PDF file was not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise PdfProcessingError(f"Expected a .pdf file, received: {pdf_path.name}")

        fitz = self._load_fitz()
        try:
            with fitz.open(pdf_path) as document:
                pages = tuple(self._normalise_page(page.get_text("text")) for page in document)
                page_count = len(document)
        except Exception as exc:  # PyMuPDF has several document-specific error types.
            raise PdfProcessingError(f"Could not extract text from {pdf_path.name}: {exc}") from exc

        if not any(pages):
            raise PdfProcessingError(
                f"{pdf_path.name} contains no selectable text. OCR is intentionally out of scope."
            )
        logger.info("Extracted %s page(s) from %s", page_count, pdf_path.name)
        return ExtractedPdf(pdf_path.name, pdf_path, page_count, pages)

    def save_text(self, extracted: ExtractedPdf, output_dir: Path) -> Path:
        """Save derived text separately, preserving the original PDF unchanged."""
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{Path(extracted.filename).stem}.txt"
        output_path.write_text(extracted.text, encoding="utf-8")
        logger.info("Saved derived text to %s", output_path)
        return output_path

    @staticmethod
    def _normalise_page(text: str) -> str:
        return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip()

    @staticmethod
    def _load_fitz() -> Any:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PdfProcessingError(
                "PyMuPDF is not installed. Run: python -m pip install -r requirements.txt"
            ) from exc
        return fitz
