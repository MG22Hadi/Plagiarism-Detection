"""Local verification of the fixed two-model fusion service."""
import math

import model_service


PAIRS = [
    ("Identical", "Machine learning is a branch of artificial intelligence.", "Machine learning is a branch of artificial intelligence."),
    ("Clearly different", "Machine learning is a branch of artificial intelligence.", "The football team won the championship after a difficult season."),
    ("Semantic paraphrase", "Machine learning is a branch of artificial intelligence.", "Artificial intelligence includes machine learning as one of its major fields."),
    ("Likely plagiarism", "The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog."),
]


def main():
    assert model_service.model is not None, model_service.model_load_error
    print("XGBoost model loaded successfully")
    assert model_service._load_fine_tuned_model() is not None, model_service.fine_tuned_model_load_error
    print("Fine-Tuned model loaded successfully")
    for name, sentence1, sentence2 in PAIRS:
        result = model_service.predict_fusion_pair(sentence1, sentence2)
        score_keys = ("score_xgb", "score_ft", "normalized_xgb", "normalized_ft", "fusion_score")
        values = [result[key] for key in score_keys]
        assert all(math.isfinite(value) for value in values)
        assert 0.0 <= result["normalized_xgb"] <= 1.0
        assert 0.0 <= result["normalized_ft"] <= 1.0
        assert 0.0 <= result["fusion_score"] <= 1.0
        assert result["prediction"] in (0, 1)
        scores = " ".join(f"{key}={result[key]:.6f}" for key in score_keys)
        print(name, "|", scores, f"prediction={result['prediction']}")

    assert model_service.fusion_prediction(0.495) == 1
    assert model_service.fusion_prediction(0.494999999) == 0
    print("Boundary: 0.495 -> 1; 0.494999999 -> 0")


if __name__ == "__main__":
    main()
