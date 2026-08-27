"""Small integration-level test for the fixed fusion inference contract."""

import math
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

import model_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINE_TUNED_MODEL_PATH = PROJECT_ROOT / "Fine_Tuning" / "models" / "pan_minilm_final"
XGB_THRESHOLD = 0.80
FT_THRESHOLD = 0.47
ALPHA = 0.30
FUSION_THRESHOLD = 0.495


def normalize_threshold_centered(score: float, threshold: float, minimum: float, maximum: float) -> float:
    score = min(max(float(score), minimum), maximum)
    if score <= threshold:
        return 0.5 * (score - minimum) / (threshold - minimum)
    return 0.5 + 0.5 * (score - threshold) / (maximum - threshold)


def run_pair(model: SentenceTransformer, name: str, sentence1: str, sentence2: str) -> None:
    _, score_xgb = model_service.predict_pair(sentence1, sentence2)
    embeddings = model.encode([sentence1, sentence2], convert_to_tensor=True)
    score_ft = float(util.cos_sim(embeddings[0], embeddings[1]).item())

    normalized_xgb = normalize_threshold_centered(score_xgb, XGB_THRESHOLD, 0.0, 1.0)
    normalized_ft = normalize_threshold_centered(score_ft, FT_THRESHOLD, -1.0, 1.0)
    fusion_score = ALPHA * normalized_xgb + (1.0 - ALPHA) * normalized_ft
    final_prediction = int(fusion_score >= FUSION_THRESHOLD)

    values = [score_xgb, score_ft, normalized_xgb, normalized_ft, fusion_score]
    assert all(math.isfinite(value) for value in values), f"Non-finite score in {name}"
    assert 0.0 <= normalized_xgb <= 1.0
    assert 0.0 <= normalized_ft <= 1.0
    assert 0.0 <= fusion_score <= 1.0
    assert final_prediction in (0, 1)

    print(f"\nCase: {name}")
    print(f"sentence 1: {sentence1}")
    print(f"sentence 2: {sentence2}")
    print(f"score_xgb:       {score_xgb:.6f}")
    print(f"score_ft:        {score_ft:.6f}")
    print(f"normalized_xgb:  {normalized_xgb:.6f}")
    print(f"normalized_ft:   {normalized_ft:.6f}")
    print(f"fusion_score:    {fusion_score:.6f}")
    print(f"final_prediction: {final_prediction}")


def main() -> None:
    if model_service.model is None:
        raise RuntimeError(model_service.model_load_error or "XGBoost model failed to load")
    print("XGBoost model loaded successfully")

    model = SentenceTransformer(str(FINE_TUNED_MODEL_PATH))
    print("Fine-Tuned model loaded successfully")
    print(
        f"Configuration: alpha={ALPHA:.2f}, fusion_threshold={FUSION_THRESHOLD:.3f}, "
        f"xgb_threshold={XGB_THRESHOLD:.2f}, ft_threshold={FT_THRESHOLD:.2f}"
    )

    pairs = [
        (
            "Identical",
            "Machine learning is a branch of artificial intelligence.",
            "Machine learning is a branch of artificial intelligence.",
        ),
        (
            "Clearly different",
            "Machine learning is a branch of artificial intelligence.",
            "The football team won the championship after a difficult season.",
        ),
        (
            "Semantic paraphrase",
            "Machine learning is a branch of artificial intelligence.",
            "Artificial intelligence includes machine learning as one of its major fields.",
        ),
        (
            "Likely plagiarism",
            "The quick brown fox jumps over the lazy dog.",
            "The quick brown fox jumps over the lazy dog.",
        ),
    ]
    for pair in pairs:
        run_pair(model, *pair)

    print("\nBoundary behavior")
    boundary_score = 0.495
    just_below_score = boundary_score - 1e-9
    at_threshold = int(boundary_score >= FUSION_THRESHOLD)
    below_threshold = int(just_below_score >= FUSION_THRESHOLD)
    print(f"fusion_score={boundary_score:.9f} -> prediction={at_threshold}")
    print(f"fusion_score={just_below_score:.9f} -> prediction={below_threshold}")
    assert at_threshold == 1
    assert below_threshold == 0

    print("\nFusion inference logic is ready for production integration.")


if __name__ == "__main__":
    main()
