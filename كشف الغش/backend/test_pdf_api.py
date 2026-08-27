"""Focused ASGI tests for the PDF analysis transport layer."""

import asyncio
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pymupdf

import app
from pdf_extractor import extract_pdf_text


def make_pdf(*page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def fake_analysis(suspicious_text, source_text, include_offsets=False):
    assert include_offsets is True
    end = suspicious_text.find(".") + 1
    if end <= 0:
        end = len(suspicious_text)
    return [{
        "suspicious_sentence_id": 0,
        "source_sentence_id": 0,
        "prediction": 1,
        "score": 0.9,
        "fusion_score": 0.9,
        "start_char": 0,
        "end_char": end,
    }]


@contextmanager
def mocked_analysis():
    with patch.object(app, "analyze_documents_fusion", side_effect=fake_analysis):
        yield


async def post_pdf(client, suspicious, source, **overrides):
    files = {
        "suspicious_pdf": ("suspicious.pdf", suspicious, "application/pdf"),
        "source_pdf": ("source.pdf", source, "application/pdf"),
    }
    files.update(overrides)
    return await client.post("/analyze-pdf", files=files)


async def main():
    transport = httpx.ASGITransport(app=app.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        one_page = make_pdf("Known suspicious sentence.")
        source = make_pdf("Known source sentence.")
        with mocked_analysis():
            response = await post_pdf(client, one_page, source)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["success"] is True
        assert body["suspicious_text"] == extract_pdf_text(one_page)
        assert body["total_matches"] == 1

        multi_page = make_pdf("PAGE ONE.", "PAGE TWO.")
        with mocked_analysis():
            response = await post_pdf(client, multi_page, source)
        assert response.status_code == 200, response.text
        body = response.json()
        assert "PAGE ONE." in body["suspicious_text"]
        assert "PAGE TWO." in body["suspicious_text"]
        for passage in body["passages"]:
            selected = body["suspicious_text"][passage["start_char"]:passage["end_char"]]
            assert selected == body["suspicious_text"][:passage["end_char"]]

        response = await client.post(
            "/analyze-pdf",
            files={"source_pdf": ("source.pdf", source, "application/pdf")},
        )
        assert response.status_code == 422

        response = await client.post(
            "/analyze-pdf",
            files={"suspicious_pdf": ("suspicious.pdf", one_page, "application/pdf")},
        )
        assert response.status_code == 422

        invalid_cases = (
            ("not-pdf.txt", b"not a pdf", "text/plain"),
            ("empty.pdf", b"", "application/pdf"),
            ("bad.pdf", b"not a pdf", "application/pdf"),
            ("corrupt.pdf", b"%PDF-corrupt", "application/pdf"),
        )
        for filename, content, content_type in invalid_cases:
            response = await post_pdf(
                client,
                content,
                source,
                suspicious_pdf=(filename, content, content_type),
            )
            assert response.status_code == 400, response.text
            assert response.json()["success"] is False

        image_only = make_pdf("")
        response = await post_pdf(client, image_only, source)
        assert response.status_code == 422, response.text
        assert "OCR is not supported" in response.json()["error"]

        with mocked_analysis():
            response = await client.post(
                "/analyze-document",
                json={"suspicious_text": "Existing text.", "source_text": "Source text."},
            )
        assert response.status_code == 200, response.text
        assert response.json()["success"] is True

    print("All PDF API integration checks passed")


if __name__ == "__main__":
    asyncio.run(main())
