import unittest

import pymupdf

from open_deep_research.api.documents import DocumentError, extract_document, safe_filename


class DocumentTests(unittest.TestCase):
    def test_text_file_is_split_and_filename_is_sanitized(self):
        text = ("资料研究需要明确来源。" * 180).encode("utf-8")
        parsed = extract_document("..\\private\\notes.md", text)
        self.assertEqual(parsed["filename"], "notes.md")
        self.assertGreater(len(parsed["chunks"]), 1)
        self.assertTrue(all(chunk["content"] for chunk in parsed["chunks"]))

    def test_rejects_unsupported_extension(self):
        with self.assertRaises(DocumentError):
            extract_document("payload.exe", b"not a document")

    def test_safe_filename_strips_directories(self):
        self.assertEqual(safe_filename("C:\\private\\report.pdf"), "report.pdf")

    def test_pdf_chunks_keep_page_number_for_citations(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Research evidence should be cited with its source page.")
        content = document.tobytes()
        document.close()

        parsed = extract_document("report.pdf", content)
        self.assertEqual(parsed["chunks"][0]["page_number"], 1)
        self.assertIn("source page", parsed["chunks"][0]["content"])


if __name__ == "__main__":
    unittest.main()
