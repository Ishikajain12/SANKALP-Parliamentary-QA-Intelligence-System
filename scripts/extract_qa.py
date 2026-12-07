"""Create structured JSON records from manually supplied official PDFs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_processor import PdfProcessingError, PdfProcessor
from app.ingestion.qa_extractor import QaExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract structured Rajya Sabha Q&A records.")
    parser.add_argument("input_dir", type=Path, help="Folder containing manually downloaded PDFs")
    parser.add_argument("output_dir", type=Path, help="Folder for derived JSON records")
    args = parser.parse_args()
    pdfs = sorted(args.input_dir.glob("*.pdf"))
    if not pdfs:
        parser.error(f"No PDF files found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processor, extractor = PdfProcessor(), QaExtractor()
    failures = 0
    for pdf_path in pdfs:
        try:
            record = extractor.extract(processor.extract(pdf_path))
            output = args.output_dir / f"{pdf_path.stem}.json"
            output.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Created {output}")
        except PdfProcessingError as exc:
            failures += 1
            print(f"ERROR: {exc}")
    print(f"Structured {len(pdfs) - failures}/{len(pdfs)} PDF(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
