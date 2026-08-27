"""Optimize a Fine-Tuned similarity-score threshold on validation data only."""

from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, util


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "Fine_Tuning" / "models" / "pan_minilm_final"
VALIDATION_PATH = PROJECT_ROOT / "Fine_Tuning" / "data" / "val_pan_dataset"
BATCH_SIZE = 64
THRESHOLDS = np.round(np.arange(0.0, 1.001, 0.01), 2)


def calculate_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predictions = (scores >= threshold).astype(np.int64)
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labels)

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def print_score_statistics(scores: np.ndarray, labels: np.ndarray) -> None:
    print("\nFine-Tuned similarity score statistics")
    print("label | count | minimum | maximum | mean     | median")
    print("------|-------|---------|---------|----------|--------")
    for label in (0, 1):
        values = scores[labels == label]
        print(
            f"{label:>5} | {len(values):>5} | {values.min():.6f} | "
            f"{values.max():.6f} | {values.mean():.6f} | {np.median(values):.6f}"
        )


def main() -> None:
    validation = load_from_disk(str(VALIDATION_PATH))
    labels = np.asarray(validation["label"], dtype=np.int64)
    print(f"Validation dataset loaded: {VALIDATION_PATH}")
    print(f"Validation samples: {len(validation)}")

    model = SentenceTransformer(str(MODEL_PATH))
    print(f"Fine-tuned model loaded: {MODEL_PATH}")

    score_batches = []
    for start in range(0, len(validation), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(validation))
        batch = validation.select(range(start, stop))
        embeddings1 = model.encode(
            batch["sentence1"],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        embeddings2 = model.encode(
            batch["sentence2"],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        batch_scores = util.pairwise_cos_sim(embeddings1, embeddings2)
        score_batches.append(batch_scores.cpu().numpy())
        print(f"Scored {stop}/{len(validation)} pairs", end="\r", flush=True)

    scores = np.concatenate(score_batches).astype(np.float64)
    print(f"Scored {len(scores)}/{len(validation)} pairs")
    print(f"All scores finite: {bool(np.isfinite(scores).all())}")

    results = [calculate_metrics(labels, scores, threshold) for threshold in THRESHOLDS]
    best_f1 = max(result["f1"] for result in results)
    tied = [result for result in results if np.isclose(result["f1"], best_f1, atol=1e-12)]

    # Deterministic tie rule: choose the lowest threshold among equal best-F1 results.
    best = min(tied, key=lambda result: result["threshold"])

    print("\nBest validation result")
    print(f"Tied best thresholds: {[result['threshold'] for result in tied]}")
    print("Tie rule: choose the lowest tied threshold")
    print(f"Best threshold: {best['threshold']:.2f}")
    print(f"Best F1: {best['f1']:.6f}")
    print(f"Precision: {best['precision']:.6f}")
    print(f"Recall: {best['recall']:.6f}")
    print(f"Accuracy: {best['accuracy']:.6f}")
    print(
        f"TP: {best['tp']} | TN: {best['tn']} | "
        f"FP: {best['fp']} | FN: {best['fn']}"
    )

    best_index = next(
        index for index, result in enumerate(results)
        if result["threshold"] == best["threshold"]
    )
    lower = max(0, best_index - 3)
    upper = min(len(results), best_index + 4)
    print("\nThresholds around the optimum")
    print("threshold | precision | recall   | F1       | accuracy")
    print("----------|-----------|----------|----------|---------")
    for result in results[lower:upper]:
        print(
            f"{result['threshold']:.2f}      | {result['precision']:.6f}  | "
            f"{result['recall']:.6f} | {result['f1']:.6f} | "
            f"{result['accuracy']:.6f}"
        )

    print_score_statistics(scores, labels)

    close_mask = np.abs(scores - best["threshold"]) <= 0.01
    close_labels = labels[close_mask]
    print("\nSamples close to selected threshold (within +/-0.01)")
    print(f"Total: {int(close_mask.sum())}")
    print(f"Label 0: {int(np.sum(close_labels == 0))}")
    print(f"Label 1: {int(np.sum(close_labels == 1))}")


if __name__ == "__main__":
    main()
