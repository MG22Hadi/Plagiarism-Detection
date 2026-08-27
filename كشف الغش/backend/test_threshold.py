import asyncio

import app
import model_service


def test_threshold_changes_prediction_at_precise_score(monkeypatch):
    """A score of 0.9991 is below 99.99% but above 99.90%."""

    monkeypatch.setattr(
        model_service,
        "predict_pair",
        lambda suspicious_sentence, source_sentence: (1, 0.9991),
    )

    at_99_99 = model_service.compare_documents(
        "suspicious sentence.",
        "source sentence.",
        threshold=99.99,
    )
    at_99_90 = model_service.compare_documents(
        "suspicious sentence.",
        "source sentence.",
        threshold=99.90,
    )

    assert at_99_99[0]["score"] == 0.9991
    assert at_99_99[0]["prediction"] == 0
    assert at_99_90[0]["prediction"] == 1


def test_unrelated_documents_have_no_plagiarism(monkeypatch):
    suspicious = "Artificial intelligence is transforming modern agriculture."
    source = "The history of marine navigation spans thousands of years."

    monkeypatch.setattr(
        model_service,
        "predict_pair",
        lambda suspicious_sentence, source_sentence: (0, 0.01),
    )

    response = asyncio.run(
        app.analyze_document(
            app.CompareRequest(
                suspicious_text=suspicious,
                source_text=source,
            )
        )
    )

    assert response["total_matches"] == 0
    assert response["passages"] == []
    assert response["plagiarism_percentage"] == 0
