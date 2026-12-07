from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.ingestion.pdf_processor import ExtractedPdf, PdfProcessingError, PdfProcessor


class FakeDocument:
    def __init__(self) -> None:
        self.pages = [SimpleNamespace(get_text=lambda _mode: "Page one  \r\n"), SimpleNamespace(get_text=lambda _mode: " Page two\n")]

    def __enter__(self): return self
    def __exit__(self, *_args): return False
    def __iter__(self): return iter(self.pages)
    def __len__(self): return len(self.pages)


class PdfProcessorTests(unittest.TestCase):
    source = Path("data/raw/pdfs/AU1527_O6kJQX.pdf")

    def test_extracts_clean_page_level_text(self) -> None:
        with self.subTest("valid pdf"):
            self.assertTrue(self.source.is_file(), "The supplied sample PDF must remain available.")
            fake_fitz = SimpleNamespace(open=lambda _path: FakeDocument())
            with patch.dict(sys.modules, {"fitz": fake_fitz}):
                result = PdfProcessor().extract(self.source)
            self.assertEqual(result.page_count, 2)
            self.assertEqual(result.pages, ("Page one", "Page two"))

    def test_rejects_missing_source(self) -> None:
        with self.assertRaises(PdfProcessingError):
            PdfProcessor().extract(Path("missing.pdf"))

    def test_saves_derived_text_outside_source(self) -> None:
        extracted = ExtractedPdf("official.pdf", self.source, 2, ("Page one", "Page two"))
        output_dir = Path("data/processed/text")
        expected_output = output_dir / "official.txt"
        with patch.object(Path, "mkdir") as mkdir, patch.object(Path, "write_text") as write_text:
            output = PdfProcessor().save_text(extracted, output_dir)
        mkdir.assert_called_once_with(parents=True, exist_ok=True)
        write_text.assert_called_once_with("Page one\n\nPage two", encoding="utf-8")
        self.assertEqual(output, expected_output)
        self.assertEqual(extracted.source_path, self.source)


if __name__ == "__main__":
    unittest.main()
