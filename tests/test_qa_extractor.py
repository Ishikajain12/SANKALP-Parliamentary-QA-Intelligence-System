from __future__ import annotations

from pathlib import Path
import unittest

from app.ingestion.pdf_processor import PdfProcessor
from app.ingestion.qa_extractor import QaExtractor


class QaExtractorTests(unittest.TestCase):
    input_dir = Path("data/raw/pdfs")

    def extract(self, name: str):
        return QaExtractor().extract(PdfProcessor().extract(self.input_dir / name))

    def test_egramswaraj_record_preserves_metadata_text_and_annexure_pages(self) -> None:
        record = self.extract("AU1527_O6kJQX.pdf")
        self.assertEqual(record.question_number, "1527")
        self.assertEqual(record.question_title, "E-GRAMSWARAJ")
        self.assertEqual(record.question_type, "UNSTARRED")
        self.assertEqual(record.answer_date, "12.03.2025")
        self.assertEqual(record.question_pages, [1])
        self.assertEqual(record.answer_pages, [1, 2])
        self.assertEqual(record.minister_name, "PROF. S.P. SINGH BAGHEL")
        self.assertEqual([part.label for part in record.subquestions], ["(a)", "(b)", "(c)", "(d)"])
        self.assertIn("Will the Minister of PANCHAYATI RAJ", record.question_text or "")
        self.assertIn("The Ministry is continuously enhancing", record.answer_text or "")
        self.assertEqual([(item.title, item.pages) for item in record.annexures], [("Annexure-I", [3]), ("Annexure-II", [4])])

    def test_carbon_neutral_record_tracks_answer_across_two_pages(self) -> None:
        record = self.extract("AU1528_HMZfRH.pdf")
        self.assertEqual(record.question_number, "1528")
        self.assertEqual(record.question_title, "CARBON NEUTRAL PANCHAYAT")
        self.assertEqual(record.question_pages, [1])
        self.assertEqual(record.answer_pages, [1, 2])
        self.assertEqual([part.label for part in record.subquestions], ["(a)", "(b)", "(c)", "(d)", "(e)"])
        self.assertIn("(b) & (c)", record.answer_text or "")
        self.assertIn("(d) & (e)", record.answer_text or "")
        self.assertEqual(record.annexures, [])

    def test_question_242_accepts_hash_after_printed_number(self) -> None:
        record = self.extract("AU242_wy6n4a.pdf")
        self.assertEqual(record.question_number, "242")
        self.assertEqual(record.question_title, "MINIMUM EDUCATIONAL CRITERIA IN PANCHAYAT RAJ ELECTIONS")
        self.assertEqual(record.question_pages, [1])
        self.assertEqual(record.answer_pages, [1])
        self.assertIn("compulsory minimum qualifications", record.question_text or "")
        self.assertEqual(record.answer_text, "(a) No, Sir.\n(b) Does not arise.\n_____")


if __name__ == "__main__":
    unittest.main()
