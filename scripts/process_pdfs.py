"""Extract selectable text from manually supplied Rajya Sabha PDFs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# A script is executed from its own folder, so make the project package visible.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_processor import PdfProcessingError, PdfProcessor


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract text from official Rajya Sabha PDFs.")
    parser.add_argument("input_dir", type=Path, help="Folder containing manually downloaded PDFs")
    parser.add_argument("output_dir", type=Path, help="Folder for derived .txt files")
    args = parser.parse_args()

    pdfs = sorted(args.input_dir.glob("*.pdf"))
    if not pdfs:
        parser.error(f"No PDF files found in {args.input_dir}")

    processor = PdfProcessor()
    failures = 0
    for pdf_path in pdfs:
        try:
            processor.save_text(processor.extract(pdf_path), args.output_dir)
        except PdfProcessingError as exc:
            failures += 1
            print(f"ERROR: {exc}")
    print(f"Processed {len(pdfs) - failures}/{len(pdfs)} PDF(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
