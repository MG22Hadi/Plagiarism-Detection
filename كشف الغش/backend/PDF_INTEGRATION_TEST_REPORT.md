# PDF Integration Test Report

## 1. Test environment

- Python 3.11.9
- FastAPI 0.138.2
- httpx 0.28.1
- PyMuPDF 1.28.2
- Existing XGBoost and fine-tuned Sentence Transformer models
- Tests executed through an in-memory `httpx.ASGITransport`; no server process or permanent PDF storage was used.

## 2. Test PDFs created

The validation harness [`validate_pdf_pipeline.py`](./validate_pdf_pipeline.py) creates deterministic PDFs in memory:

- Identical two-sentence documents.
- Partially copied document with one copied and one unrelated sentence.
- Clearly unrelated documents.
- Two-page document with one matching sentence per page.
- Unicode/Arabic fixture using the Windows Arial Unicode font.
- Empty/textless PDF.
- Oversized input and 501-page input for configured-limit checks.

No large or external PDF fixtures were added.

## 3. Extraction results

The extractor returned the exact page-order strings without normalization:

```text
Identical suspicious length: 104
'This is a machine learning document.\nMachine learning is an important field of artificial intelligence.\n'
```

The two-page fixture returned:

```text
'Machine learning improves modern systems.\n\nArtificial intelligence supports automation.\n'
```

The double newline is expected: PyMuPDF returned a trailing newline for page 1, and the extractor inserted one deterministic page separator.

## 4. API tests

`POST /analyze-pdf` returned HTTP 200 and the required fields for all valid fixtures:

- `success`
- `total_matches`
- `matches`
- `passages`
- `plagiarism_percentage`
- `suspicious_text`

Actual model results:

| Fixture | Matches | Passages | Percentage |
|---|---:|---:|---:|
| Identical | 2 | 1 | 99 |
| Partial overlap | 1 | 1 | 56 |
| Unrelated | 0 | 0 | 0 |
| Two-page identical | 2 | 1 | 99 |

These are recorded model outputs, not threshold or algorithm changes.

The returned `suspicious_text` was byte-for-byte/string-for-string equal to the direct `extract_pdf_text()` result for every valid fixture.

## 5. Offset tests

All returned match and passage offsets satisfied:

```text
0 <= start_char <= end_char <= len(suspicious_text)
```

Example from the identical fixture:

```text
start_char: 0
end_char: 103
substring:
'This is a machine learning document.\nMachine learning is an important field of artificial intelligence.'
```

The trailing extracted newline is not included in the matched passage, which is correct because the sentence span ends before that newline.

Every `suspicious_text[start_char:end_char]` slice was non-empty and matched the corresponding analyzed suspicious sentence/passage span.

## 6. Multi-page tests

The two-page fixture contained one matched sentence on each page. The extracted text preserved the page boundary, and the combined passage was:

```text
'Machine learning improves modern systems.\n\nArtificial intelligence supports automation.'
```

The separator introduced no off-by-one error. Both sentence offsets and the merged passage remained within the returned extracted string.

## 7. Unicode/Arabic tests

The Unicode test fixture used Arabic plus numbers. PyMuPDF extracted:

```text
' ������� �����123.\n'
```

The generated PDF font/text encoding did not preserve the Arabic glyphs correctly; replacement characters were returned. This demonstrates a PDF text-layer/font-encoding limitation, not a change in the API pipeline.

The API still returned HTTP 200 and the existing pipeline produced one match because the extracted representation contained numeric content. This must not be interpreted as full Arabic support. Arabic-only behavior remains constrained by the existing `has_meaningful_text()` predicate, which checks `[A-Za-z0-9]`.

The conceptual frontend operation is lossless for the returned string:

```text
Python:     suspicious_text[start_char:end_char]
JavaScript: suspicious_text.slice(start_index, end_index)
```

For ordinary BMP Unicode text, the bounds represent the same string positions. No actual Python/JavaScript incompatibility was found in this validation. Future tests should include real browser-side strings containing astral Unicode characters if those become a requirement.

## 8. Error-handling tests

| Case | Status | Result |
|---|---:|---|
| Missing suspicious file | 422 | FastAPI required-field validation |
| Missing source file | 422 | FastAPI required-field validation |
| Both files missing | 422 | FastAPI required-field validation |
| Non-PDF extension | 400 | Clear extension error |
| Wrong MIME type | 400 | Clear MIME error |
| Empty file | 400 | `PDF file is empty` |
| Corrupted PDF | 400 | `PDF file is corrupted or malformed` |
| Image/textless PDF | 422 | OCR-not-supported message |
| File over 25 MB | 400 | Maximum-size error |
| Over 500 pages | 400 | Maximum-page-count error |

No unnecessary low-level parser details were exposed.

## 9. Backward compatibility tests

The following all passed after PDF integration:

- `POST /analyze-document`: HTTP 200 with existing Fusion response behavior.
- `POST /compare`: HTTP 200.
- `GET /health`: HTTP 200 and models ready.
- Existing `test_fusion_api.py`: all integration checks passed.

## 10. Actual response example

For the partial-overlap fixture, the important response values were:

```json
{
  "success": true,
  "total_matches": 1,
  "plagiarism_percentage": 56,
  "suspicious_text": "Machine learning improves modern systems.\nThe weather is pleasant today.\n",
  "passages": [
    {
      "passage_id": 0,
      "start_char": 0,
      "end_char": 41,
      "score": 0.9984
    }
  ]
}
```

The percentage is consistent with the existing implementation: the matched span covers 41 of 73 extracted characters, rounded to 56 percent.

## 11. Known limitations

- PDF extraction quality depends on the source PDF text layer and font encoding.
- Arabic glyph preservation was not demonstrated by the generated fixture; replacement glyphs were extracted.
- Arabic-only text may produce no analysis records because the existing meaningful-text predicate recognizes only ASCII letters/digits.
- Passage percentage uses the existing span-summing implementation, including any existing behavior around separators/overlap.
- Missing multipart fields use FastAPI's standard 422 response rather than the custom 400 handler.
- No OCR is implemented.

## 12. Final status

**PASS — PDF analysis is ready for frontend integration.**

The complete path works:

```text
PDF → extraction → existing Fusion model → offsets → passages → percentage → API response
```

Offsets are safe for the existing highlighting contract because the exact extracted suspicious string is returned unchanged. Multi-page PDFs work with deterministic separators. Existing text endpoints remain compatible. No model, threshold, text-analysis, or React changes were made.
