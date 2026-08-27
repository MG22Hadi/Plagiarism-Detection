# API Contract

Base URL: `http://localhost:8000`

## Endpoints

### `POST /compare` (legacy XGBoost-only path)

Compares each suspicious sentence with the best source sentence using the legacy
XGBoost-only implementation (`analyze_documents`). The request `threshold` is
accepted as a number from 0 to 100 (default `80`) and is converted to the
XGBoost decision cutoff. Match objects contain `suspicious_sentence_id`,
`source_sentence_id`, `prediction`, and rounded `score`. This endpoint does not
run Fusion and does not return Fusion component fields or offsets.

### `POST /analyze-document` (Fusion path)

Compares sentences using `analyze_documents_fusion`, returns offsets, and builds
highlightable passages. The request has the same shape for compatibility, but
`threshold` is ignored by this endpoint. Fusion configuration is fixed in the
backend and is not user-controlled:

| Setting | Value |
| --- | ---: |
| XGBoost threshold | `0.80` |
| Fine-Tuned threshold | `0.47` |
| Fusion alpha | `0.30` |
| Fusion threshold | `0.495` |

The Fusion calculation is:

```text
fusion_score = 0.30 * normalized_xgb + 0.70 * normalized_ft
prediction = 1 when fusion_score >= 0.495, otherwise 0
```

`normalized_xgb`, `normalized_ft`, and `fusion_score` are constrained to
`[0, 1]`. The exposed `score` is `round(fusion_score, 4)` for passage
compatibility. It is not an XGBoost probability and not a raw cosine
similarity.

### `POST /analyze-pdf` (PDF input, Fusion path)

Accepts `multipart/form-data` with two required uploaded files:

- `suspicious_pdf`
- `source_pdf`

Both uploads must have a filename ending in `.pdf` and, when supplied, content
type `application/pdf`. The backend also validates the PDF signature and parses
the files in memory with PyMuPDF. It does not rely on filename or MIME type
alone and does not save uploads permanently.

The extracted strings are passed unchanged to `analyze_documents_fusion` with
offsets enabled. The endpoint then uses the same `build_passages` and plagiarism
percentage calculation as `/analyze-document`. Its response has the same fields
as `/analyze-document` plus `suspicious_text`, containing the exact extracted
string against which all `start_char` and `end_char` values are measured.

Missing multipart fields receive FastAPI's validation response (`422`). Invalid
extensions, MIME types, empty uploads, invalid signatures, and malformed PDFs
return `400` in the normal `{ "success": false, "error": "..." }` format. A
readable PDF without machine-readable text returns `422` and explains that OCR
is not supported. Model and unexpected server failures return `500` through the
existing exception handler.

### `GET /health`

Returns model readiness. The response always has `status`, `model_loaded`,
`fine_tuned_model_loaded`, `fusion_ready`, and `error` (the error value can be
`null`).

## Request

Both POST endpoints accept:

```json
{
  "suspicious_text": "...",
  "source_text": "...",
  "threshold": 80
}
```

`suspicious_text` and `source_text` are required strings. They must contain
non-whitespace text. `threshold` is optional, defaults to `80`, and must be in
`[0, 100]`; it affects only `/compare`.

## Responses

### `/compare` success

For `suspicious_text` and `source_text` both equal to
`"Machine learning improves systems."`:

```json
{
  "success": true,
  "total_matches": 1,
  "matches": [
    {
      "suspicious_sentence_id": 0,
      "source_sentence_id": 0,
      "prediction": 1,
      "score": 1.0
    }
  ]
}
```

`total_matches` counts records whose `prediction` is `1`; it is not the total
number of sentence records.

### `/analyze-document` success

For `suspicious_text` and `source_text` both equal to
`"Machine learning improves systems."`:

```json
{
  "success": true,
  "total_matches": 1,
  "matches": [
    {
      "suspicious_sentence_id": 0,
      "source_sentence_id": 0,
      "prediction": 1,
      "score": 0.978,
      "score_xgb": 0.999991774559021,
      "score_ft": 0.9667381048202515,
      "normalized_xgb": 0.9999794363975525,
      "normalized_ft": 0.9686208536040108,
      "fusion_score": 0.9780284284420733,
      "start_char": 0,
      "end_char": 34
    }
  ],
  "passages": [
    {
      "passage_id": 0,
      "start_char": 0,
      "end_char": 34,
      "score": 0.978
    }
  ],
  "plagiarism_percentage": 100
}
```

Fusion match fields:

- `score_xgb`: XGBoost positive-class probability.
- `score_ft`: cosine similarity from the Fine-Tuned Sentence Transformer; it is
  **not** a probability.
- `normalized_xgb`, `normalized_ft`: transformed component scores used by
  Fusion, each in `[0, 1]`.
- `fusion_score`: final normalized Fusion score in `[0, 1]`.
- `score`: rounded Fusion score (`round(fusion_score, 4)`), exposed for passage
  compatibility; not an XGBoost probability or raw cosine similarity.
- `prediction`: `1` when `fusion_score >= 0.495`, otherwise `0`.

`start_char` is inclusive and `end_char` is exclusive. For JavaScript
highlighting use `text.slice(start_char, end_char)` (or `substring` with the
same bounds).

`passages` contains contiguous runs of matched (`prediction == 1`) sentences.
Each passage has `passage_id`, `start_char`, `end_char`, and `score`; passage
`score` is the rounded average of the member match `score` values.

`plagiarism_percentage` is the rounded percentage of suspicious-text
characters covered by matched passages:

```text
round(min(text_length, sum(end_char - start_char)) / text_length * 100)
```

It is `0` when the suspicious text length is zero. Overlapping passage spans
are summed as implemented and are capped at the text length.

## Errors

Validation errors return HTTP `400` with:

```json
{"success": false, "error": "suspicious_text must not be empty"}
```

The message can combine both empty-field errors with `; `. A threshold outside
`[0, 100]` returns HTTP `400` with `threshold must be between 0 and 100`.
Malformed JSON or missing/wrongly typed required fields are FastAPI validation
errors (HTTP `422`). Unexpected backend/model failures return HTTP `500` as
`{"success": false, "error": "..."}`.

Whitespace-only text returns HTTP `400`. Non-whitespace text without an
alphanumeric character (for example, `"---"`) passes request validation but
produces an empty result (`matches: []`, `total_matches: 0`;
`/analyze-document` also returns `passages: []` and
`plagiarism_percentage: 0`).

## Health example

```json
{
  "status": "ok",
  "model_loaded": true,
  "fine_tuned_model_loaded": true,
  "fusion_ready": true,
  "error": null
}
```
