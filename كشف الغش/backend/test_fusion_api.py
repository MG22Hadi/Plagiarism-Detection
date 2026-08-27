"""ASGI integration tests for the FastAPI Fusion endpoint."""
import asyncio
import math

import httpx

import app


async def post_analyze(client, suspicious_text, source_text):
    return await client.post(
        "/analyze-document",
        json={
            "suspicious_text": suspicious_text,
            "source_text": source_text,
            "threshold": 80,
        },
    )


def validate_success_response(response, suspicious_text):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["total_matches"] == sum(
        item["prediction"] == 1 for item in body["matches"]
    )
    for item in body["matches"]:
        assert item["prediction"] in (0, 1)
        assert math.isfinite(item["score"])
        assert 0.0 <= item["score"] <= 1.0
        assert item["score"] == round(item["fusion_score"], 4)
        assert math.isfinite(item["score_xgb"])
        assert math.isfinite(item["score_ft"])
        assert 0.0 <= item["normalized_xgb"] <= 1.0
        assert 0.0 <= item["normalized_ft"] <= 1.0
        assert 0.0 <= item["fusion_score"] <= 1.0
        assert 0 <= item["start_char"] < item["end_char"] <= len(suspicious_text)
    for passage in body["passages"]:
        assert math.isfinite(passage["score"])
        assert 0.0 <= passage["score"] <= 1.0
        assert 0 <= passage["start_char"] < passage["end_char"] <= len(suspicious_text)
    return body


async def main():
    transport = httpx.ASGITransport(app=app.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_response = await client.get("/health")
        assert health_response.status_code == 200
        health = health_response.json()
        assert health["model_loaded"] is True
        assert health["fine_tuned_model_loaded"] is True
        assert health["fusion_ready"] is True
        print("Health: 200", health)

        identical = "Machine learning is a branch of artificial intelligence."
        response = await post_analyze(client, identical, identical)
        body = validate_success_response(response, identical)
        assert body["total_matches"] >= 1
        assert any(item["prediction"] == 1 for item in body["matches"])
        print("Identical: 200", f"matches={body['total_matches']}", f"passages={len(body['passages'])}")

        unrelated_source = "The football team won the championship after a difficult season."
        response = await post_analyze(client, identical, unrelated_source)
        body = validate_success_response(response, identical)
        assert body["total_matches"] == 0
        assert body["passages"] == []
        print("Unrelated: 200 matches=0 passages=0")

        multiple_suspicious = (
            "Machine learning is a branch of artificial intelligence. "
            "The football team won the championship. "
            "The quick brown fox jumps over the lazy dog."
        )
        multiple_source = (
            "The quick brown fox jumps over the lazy dog. "
            "Machine learning is a branch of artificial intelligence. "
            "Ocean currents affect weather patterns."
        )
        response = await post_analyze(client, multiple_suspicious, multiple_source)
        body = validate_success_response(response, multiple_suspicious)
        assert body["total_matches"] >= 2
        assert len(body["passages"]) >= 1
        assert len({item["suspicious_sentence_id"] for item in body["matches"]}) == 3
        print("Multiple: 200", f"matches={body['total_matches']}", f"passages={len(body['passages'])}")

        for name, suspicious_text, source_text in (
            ("Empty suspicious", "", identical),
            ("Empty source", identical, ""),
            ("Both empty", "", ""),
        ):
            response = await post_analyze(client, suspicious_text, source_text)
            assert response.status_code == 400, response.text
            assert response.json()["success"] is False
            print(f"{name}: 400")

        compare_response = await client.post(
            "/compare",
            json={"suspicious_text": identical, "source_text": identical, "threshold": 80},
        )
        assert compare_response.status_code == 200
        assert compare_response.json()["success"] is True
        print("Compare regression: 200")

    print("All FastAPI Fusion integration checks passed")


if __name__ == "__main__":
    asyncio.run(main())
