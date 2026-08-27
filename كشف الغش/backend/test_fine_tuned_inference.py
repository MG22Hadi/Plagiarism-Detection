"""Temporary standalone inference test for the fine-tuned model."""

import math

from sentence_transformers import SentenceTransformer, util


def main() -> None:
    model = SentenceTransformer("Fine_Tuning/models/pan_minilm_final")
    print("model loaded successfully")

    pairs = [
        (
            "Identical sentences",
            "Machine learning is a branch of artificial intelligence.",
            "Machine learning is a branch of artificial intelligence.",
        ),
        (
            "Completely different sentences",
            "Machine learning is a branch of artificial intelligence.",
            "The football team won the championship after a difficult season.",
        ),
        (
            "Semantic paraphrase",
            "Machine learning is a branch of artificial intelligence.",
            "Artificial intelligence includes machine learning as one of its major fields.",
        ),
    ]

    scores = []
    embedding_dimension = None

    for case_name, sentence1, sentence2 in pairs:
        embeddings = model.encode(
            [sentence1, sentence2],
            convert_to_tensor=True,
        )
        if embedding_dimension is None:
            embedding_dimension = int(embeddings.shape[-1])

        score_ft = util.cos_sim(
            embeddings[0],
            embeddings[1]
        ).item()
        scores.append(float(score_ft))

        print(f"\ncase name: {case_name}")
        print(f"sentence 1: {sentence1}")
        print(f"sentence 2: {sentence2}")
        print(f"cosine similarity score: {score_ft:.6f}")

    print(f"\nembedding dimension: {embedding_dimension}")
    print(f"scores are finite: {all(math.isfinite(score) for score in scores)}")
    print(f"minimum score: {min(scores):.6f}")
    print(f"maximum score: {max(scores):.6f}")


if __name__ == "__main__":
    main()
