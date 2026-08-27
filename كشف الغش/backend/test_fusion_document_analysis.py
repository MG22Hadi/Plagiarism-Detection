"""Document-level tests for the fixed Fusion analysis path."""
import math

import model_service


SCORE_FIELDS = (
    "score_xgb",
    "score_ft",
    "normalized_xgb",
    "normalized_ft",
    "fusion_score",
)


def validate_results(suspicious_text, results):
    for item in results:
        assert all(math.isfinite(item[field]) for field in SCORE_FIELDS)
        assert 0.0 <= item["normalized_xgb"] <= 1.0
        assert 0.0 <= item["normalized_ft"] <= 1.0
        assert 0.0 <= item["fusion_score"] <= 1.0
        assert item["prediction"] in (0, 1)
        assert item["score"] == round(item["fusion_score"], 4)
        assert item["start_char"] >= 0
        assert item["end_char"] <= len(suspicious_text)
        assert item["start_char"] < item["end_char"]
        highlighted = suspicious_text[item["start_char"]:item["end_char"]]
        assert highlighted.strip()


def run_case(name, suspicious_text, source_text):
    results = model_service.analyze_documents_fusion(
        suspicious_text, source_text, include_offsets=True
    )
    validate_results(suspicious_text, results)
    matched = [item for item in results if item["prediction"] == 1]
    print(f"{name}: sentences={len(results)} matched={len(matched)}")
    for item in results:
        region = suspicious_text[item["start_char"]:item["end_char"]]
        print(
            f"  suspicious_id={item['suspicious_sentence_id']} "
            f"source_id={item['source_sentence_id']} prediction={item['prediction']} "
            f"fusion_score={item['fusion_score']:.6f} region={region!r}"
        )
    return results, matched


def main():
    assert model_service.model is not None, model_service.model_load_error
    assert model_service._load_fine_tuned_model() is not None, model_service.fine_tuned_model_load_error

    identical = "Machine learning is a branch of artificial intelligence."
    _, matched = run_case("Identical", identical, identical)
    assert matched

    unrelated_suspicious = "Machine learning is a branch of artificial intelligence."
    unrelated_source = "The football team won the championship after a difficult season."
    _, matched = run_case("Clearly unrelated", unrelated_suspicious, unrelated_source)
    assert not matched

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
    results, matched = run_case("Multiple sentences", multiple_suspicious, multiple_source)
    assert len(matched) >= 2
    assert len({item["suspicious_sentence_id"] for item in matched}) >= 2

    passages = model_service.build_passages(results)
    for passage in passages:
        assert passage["start_char"] >= 0
        assert passage["end_char"] <= len(multiple_suspicious)
        assert passage["start_char"] < passage["end_char"]
        assert multiple_suspicious[passage["start_char"]:passage["end_char"]].strip()
    print(f"Passages: {len(passages)}; all character boundaries valid")
    print("All document-level Fusion checks passed")


if __name__ == "__main__":
    main()
