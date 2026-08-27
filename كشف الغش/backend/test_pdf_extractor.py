from io import BytesIO
import unittest

import fitz

from pdf_extractor import (
    CorruptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
    PAGE_SEPARATOR,
    extract_pdf_text,
)


def make_pdf(*page_texts):
    document = fitz.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontname="helv")
    data = document.tobytes()
    document.close()
    return data


class PDFExtractorTests(unittest.TestCase):
    def test_extracts_one_page_and_supports_file_like_input(self):
        result = extract_pdf_text(BytesIO(make_pdf("English text 123.")))
        self.assertIn("English text 123.", result)

    def test_extracts_pages_in_order_with_deterministic_separator(self):
        pdf = make_pdf("PAGE ONE", "PAGE TWO", "PAGE THREE")
        result = extract_pdf_text(pdf)
        self.assertLess(result.index("PAGE ONE"), result.index("PAGE TWO"))
        self.assertLess(result.index("PAGE TWO"), result.index("PAGE THREE"))
        self.assertEqual(result, extract_pdf_text(pdf))
        self.assertIn(PAGE_SEPARATOR, result)

    def test_blank_page_is_preserved_in_page_joining(self):
        result = extract_pdf_text(make_pdf("PAGE ONE", "", "PAGE THREE"))
        self.assertLess(result.index("PAGE ONE"), result.index("PAGE THREE"))
        self.assertGreaterEqual(result.count(PAGE_SEPARATOR), 2)

    def test_invalid_inputs_raise_controlled_errors(self):
        cases = (
            (None, InvalidPDFError),
            (b"", InvalidPDFError),
            (b"not a pdf", InvalidPDFError),
            (b"%PDF-corrupt", CorruptedPDFError),
        )
        for value, exception in cases:
            with self.subTest(value=value, exception=exception):
                with self.assertRaises(exception):
                    extract_pdf_text(value)

    def test_image_only_pdf_requires_text_layer(self):
        document = fitz.open()
        document.new_page()
        data = document.tobytes()
        document.close()
        with self.assertRaisesRegex(NoExtractableTextError, "machine-readable text"):
            extract_pdf_text(data)

    def test_extracted_text_is_safe_for_future_offsets(self):
        result = extract_pdf_text(make_pdf("Known highlighted substring."))
        known = "Known highlighted substring."
        start = result.index(known)
        end = start + len(known)
        self.assertEqual(result[start:end], known)

    def test_numbers_and_punctuation_are_preserved(self):
        result = extract_pdf_text(make_pdf("English 123, mixed text!"))
        self.assertIn("123, mixed text!", result)


if __name__ == "__main__":
    unittest.main()
