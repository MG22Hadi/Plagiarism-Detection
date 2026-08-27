"""End-to-end validation harness for the PDF analysis API."""

import asyncio
import json
from pathlib import Path

import httpx
import pymupdf

import app
from pdf_extractor import DEFAULT_MAX_FILE_SIZE, DEFAULT_MAX_PAGES, extract_pdf_text


def make_pdf(*pages, fontfile=None):
    document = pymupdf.open()
    for page_text in pages:
        page = document.new_page()
        if page_text:
            fontname = "helv"
            if fontfile:
                fontname = "UnicodeFont"
                page.insert_font(fontname=fontname, fontfile=fontfile)
            page.insert_text((72, 72), page_text, fontname=fontname)
    data = document.tobytes()
    document.close()
    return data


def validate_body(body, extracted):
    assert body["success"] is True
    assert body["suspicious_text"] == extracted
    assert body["total_matches"] == sum(item["prediction"] == 1 for item in body["matches"])
    for item in body["matches"]:
        assert 0 <= item["start_char"] <= item["end_char"] <= len(extracted)
        assert extracted[item["start_char"]:item["end_char"]].strip()
    for passage in body["passages"]:
        assert 0 <= passage["start_char"] <= passage["end_char"] <= len(extracted)
        assert extracted[passage["start_char"]:passage["end_char"]].strip()
    covered = sum(max(0, p["end_char"] - p["start_char"]) for p in body["passages"])
    expected_percentage = round(min(len(extracted), covered) / len(extracted) * 100) if extracted else 0
    assert body["plagiarism_percentage"] == expected_percentage


async def main():
    fixtures = {
        "identical": (
            make_pdf("This is a machine learning document.\nMachine learning is an important field of artificial intelligence."),
            make_pdf("This is a machine learning document.\nMachine learning is an important field of artificial intelligence."),
        ),
        "partial": (
            make_pdf("Machine learning improves modern systems.\nThe weather is pleasant today."),
            make_pdf("Machine learning improves modern systems.\nOcean currents affect climate."),
        ),
        "unrelated": (
            make_pdf("Quantum mechanics describes microscopic particles."),
            make_pdf("The football team won the championship yesterday."),
        ),
        "multi_page": (
            make_pdf("Machine learning improves modern systems.", "Artificial intelligence supports automation."),
            make_pdf("Machine learning improves modern systems.", "Artificial intelligence supports automation."),
        ),
    }

    extracted = {}
    for name, (suspicious, source) in fixtures.items():
        extracted[name] = (extract_pdf_text(suspicious), extract_pdf_text(source))
        print(f"EXTRACT {name}: suspicious_len={len(extracted[name][0])} source_len={len(extracted[name][1])}")
        print(repr(extracted[name][0]))
        print(repr(extracted[name][1]))

    arabic = make_pdf("مرحبا بالعالم 123.", fontfile=r"C:\Windows\Fonts\arialuni.ttf")
    arabic_text = extract_pdf_text(arabic)
    print(f"ARABIC extracted={repr(arabic_text)}")

    results = {}
    transport = httpx.ASGITransport(app=app.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for name, (suspicious, source) in fixtures.items():
            response = await client.post(
                "/analyze-pdf",
                files={
                    "suspicious_pdf": (f"{name}-suspicious.pdf", suspicious, "application/pdf"),
                    "source_pdf": (f"{name}-source.pdf", source, "application/pdf"),
                },
            )
            body = response.json()
            assert response.status_code == 200, body
            validate_body(body, extracted[name][0])
            results[name] = body
            print(f"API {name}: status={response.status_code} matches={body['total_matches']} passages={len(body['passages'])} percentage={body['plagiarism_percentage']}")
            for passage in body["passages"]:
                print("PASSAGE", passage["start_char"], passage["end_char"], repr(body["suspicious_text"][passage["start_char"]:passage["end_char"]]))

        errors = [
            ("missing suspicious", {"source_pdf": ("source.pdf", fixtures["identical"][1], "application/pdf")}, 422, ""),
            ("missing source", {"suspicious_pdf": ("s.pdf", fixtures["identical"][0], "application/pdf")}, 422, ""),
            ("both missing", {}, 422, ""),
            ("bad extension", {"suspicious_pdf": ("s.txt", b"%PDF-bad", "application/pdf"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 400, ""),
            ("wrong mime", {"suspicious_pdf": ("s.pdf", fixtures["identical"][0], "text/plain"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 400, ""),
            ("empty", {"suspicious_pdf": ("s.pdf", b"", "application/pdf"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 400, ""),
            ("corrupt", {"suspicious_pdf": ("s.pdf", b"%PDF-corrupt", "application/pdf"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 400, ""),
            ("image only", {"suspicious_pdf": ("s.pdf", make_pdf(""), "application/pdf"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 422, "OCR is not supported"),
            ("oversize", {"suspicious_pdf": ("s.pdf", b"%PDF" + b"x" * (DEFAULT_MAX_FILE_SIZE + 1), "application/pdf"), "source_pdf": ("s.pdf", fixtures["identical"][1], "application/pdf")}, 400, "maximum allowed size"),
        ]
        for name, files, expected_status, expected_message in errors:
            response = await client.post("/analyze-pdf", files=files)
            body = response.json()
            assert response.status_code == expected_status, (name, response.status_code, body)
            if expected_message:
                assert expected_message in body["error"]
            print(f"ERROR {name}: status={response.status_code} message={body.get('error')}")

        page_limit_pdf = make_pdf(*(["Page text."] * (DEFAULT_MAX_PAGES + 1)))
        response = await client.post(
            "/analyze-pdf",
            files={
                "suspicious_pdf": ("pages.pdf", page_limit_pdf, "application/pdf"),
                "source_pdf": ("source.pdf", fixtures["identical"][1], "application/pdf"),
            },
        )
        assert response.status_code == 400
        assert "maximum allowed page count" in response.json()["error"]
        print(f"ERROR page limit: status={response.status_code} message={response.json()['error']}")

        arabic_response = await client.post(
            "/analyze-pdf",
            files={
                "suspicious_pdf": ("arabic.pdf", arabic, "application/pdf"),
                "source_pdf": ("arabic-source.pdf", arabic, "application/pdf"),
            },
        )
        assert arabic_response.status_code == 200
        print(f"ARABIC API: status=200 extracted={repr(arabic_response.json()['suspicious_text'])} matches={arabic_response.json()['total_matches']}")

        text = "Machine learning improves systems."
        for endpoint, kwargs in (
            ("/analyze-document", {"json": {"suspicious_text": text, "source_text": text}}),
            ("/compare", {"json": {"suspicious_text": text, "source_text": text}}),
            ("/health", {}),
        ):
            response = await client.post(endpoint, **kwargs) if endpoint != "/health" else await client.get(endpoint)
            assert response.status_code == 200, response.text
            print(f"REGRESSION {endpoint}: status=200")

    Path("pdf_validation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
