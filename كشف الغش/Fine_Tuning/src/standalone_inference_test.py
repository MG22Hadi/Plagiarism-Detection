"""Standalone sanity check for the fine-tuned Sentence Transformer.

This deliberately does not import FastAPI, the XGBoost service, or the React
application. It only loads the saved Sentence Transformer and computes cosine
similarity for three representative sentence pairs.
"""

from pathlib import Path

from sentence_transformers import SentenceTransformer, util


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "pan_minilm_final"

PAIRS = (
    (
        "Identical",
        "Machine learning is a branch of artificial intelligence.",
        "Machine learning is a branch of artificial intelligence.",
    ),
    (
        "Completely different",
        "Machine learning is a branch of artificial intelligence.",
        "The football team won the championship after a difficult season.",
    ),
    (
        "Paraphrase",
        "Machine learning is a branch of artificial intelligence.",
        "Artificial intelligence includes machine learning as one of its major fields.",
    ),
)


def main() -> None:
    print(f"Loading fine-tuned model from: {MODEL_PATH}")
    model = SentenceTransformer(str(MODEL_PATH), device="cpu")

    print("\nStandalone cosine-similarity results")
    print("=" * 40)
    for name, sentence_a, sentence_b in PAIRS:
        embeddings = model.encode(
            [sentence_a, sentence_b],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        score = float(util.cos_sim(embeddings[0], embeddings[1]).item())
        print(f"{name}: {score:.6f}")
        print(f"  A: {sentence_a}")
        print(f"  B: {sentence_b}")


if __name__ == "__main__":
    main()
