"""Experimental XGBoost/Fine-Tuned fusion without production integration."""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, util
from sklearn.model_selection import train_test_split

import model_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PATH = PROJECT_ROOT / "Fine_Tuning" / "data" / "val_pan_dataset"
FINE_TUNED_MODEL_PATH = PROJECT_ROOT / "Fine_Tuning" / "models" / "pan_minilm_final"
THRESHOLD_XGB = 0.80
THRESHOLD_FT = 0.47
BATCH_SIZE = 64
RANDOM_SEED = 42
ALPHAS = np.round(np.arange(0.0, 1.001, 0.05), 2)
FUSION_THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.001), 3)


def calculate_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labels)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def threshold_centered_normalize(
    scores: np.ndarray,
    decision_threshold: float,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    """Map minimum->0, decision threshold->0.5, and maximum->1."""
    clipped = np.clip(scores, minimum, maximum)
    normalized = np.empty_like(clipped, dtype=np.float64)
    below = clipped <= decision_threshold
    normalized[below] = (
        0.5 * (clipped[below] - minimum) / (decision_threshold - minimum)
    )
    normalized[~below] = 0.5 + (
        0.5 * (clipped[~below] - decision_threshold)
        / (maximum - decision_threshold)
    )
    return normalized


def score_fine_tuned(model: SentenceTransformer, validation) -> np.ndarray:
    batches = []
    for start in range(0, len(validation), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(validation))
        batch = validation.select(range(start, stop))
        embeddings1 = model.encode(
            batch["sentence1"], convert_to_tensor=True, normalize_embeddings=True
        )
        embeddings2 = model.encode(
            batch["sentence2"], convert_to_tensor=True, normalize_embeddings=True
        )
        batches.append(util.pairwise_cos_sim(embeddings1, embeddings2).cpu().numpy())
        if stop % 512 == 0 or stop == len(validation):
            print(f"Fine-Tuned scoring: {stop}/{len(validation)}", flush=True)
    return np.concatenate(batches).astype(np.float64)


def score_xgboost(validation) -> np.ndarray:
    if model_service.model is None:
        raise RuntimeError(model_service.model_load_error or "XGBoost model failed to load")

    rows = []
    for index, (sentence1, sentence2) in enumerate(
        zip(validation["sentence1"], validation["sentence2"]), start=1
    ):
        rows.append(model_service.create_features(sentence1, sentence2))
        if index % 1000 == 0 or index == len(validation):
            print(f"XGBoost feature extraction: {index}/{len(validation)}", flush=True)
    features = pd.concat(rows, ignore_index=True)
    return np.asarray(model_service.model.predict_proba(features)[:, 1], dtype=np.float64)


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    candidates = []
    for threshold in FUSION_THRESHOLDS:
        result = calculate_metrics(labels, (scores >= threshold).astype(np.int64))
        candidates.append((float(threshold), result))
    best_f1 = max(result["f1"] for _, result in candidates)
    tied = [item for item in candidates if np.isclose(item[1]["f1"], best_f1, atol=1e-12)]
    # Deterministic rule: lowest threshold among equal training F1 values.
    return min(tied, key=lambda item: item[0])


def main() -> None:
    validation = load_from_disk(str(VALIDATION_PATH))
    labels = np.asarray(validation["label"], dtype=np.int64)
    indices = np.arange(len(validation))
    train_indices, evaluation_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    print(f"Fusion-training samples: {len(train_indices)}")
    print(f"Fusion-evaluation samples: {len(evaluation_indices)}")
    print("Final test dataset is not loaded or accessed.")

    fine_tuned_model = SentenceTransformer(str(FINE_TUNED_MODEL_PATH))
    score_ft = score_fine_tuned(fine_tuned_model, validation)
    score_xgb = score_xgboost(validation)

    normalized_xgb = threshold_centered_normalize(
        score_xgb, THRESHOLD_XGB, 0.0, 1.0
    )
    normalized_ft = threshold_centered_normalize(
        score_ft, THRESHOLD_FT, -1.0, 1.0
    )
    print("\nNormalization")
    print("normalized_xgb: 0->0, threshold 0.80->0.5, 1->1")
    print("normalized_ft: -1->0, threshold 0.47->0.5, 1->1")
    print("normalized_ft is a normalized similarity score, not a probability.")

    candidates = []
    for alpha in ALPHAS:
        fusion_score = alpha * normalized_xgb + (1.0 - alpha) * normalized_ft
        threshold, training_metrics = select_threshold(
            labels[train_indices], fusion_score[train_indices]
        )
        evaluation_metrics = calculate_metrics(
            labels[evaluation_indices],
            (fusion_score[evaluation_indices] >= threshold).astype(np.int64),
        )
        candidates.append({
            "alpha": float(alpha),
            "threshold": threshold,
            "training": training_metrics,
            "evaluation": evaluation_metrics,
        })

    best_training_f1 = max(item["training"]["f1"] for item in candidates)
    tied_best = [
        item for item in candidates
        if np.isclose(item["training"]["f1"], best_training_f1, atol=1e-12)
    ]
    # Alpha is selected only from fusion-training results; lowest alpha breaks ties.
    selected = min(tied_best, key=lambda item: item["alpha"])

    print("\nFusion candidates (threshold selected on fusion-training only)")
    print("alpha | threshold | train_F1 | eval_precision | eval_recall | eval_F1  | eval_accuracy")
    print("------|-----------|----------|----------------|-------------|----------|--------------")
    for item in candidates:
        result = item["evaluation"]
        marker = " *" if item is selected else ""
        print(
            f"{item['alpha']:.2f}  | {item['threshold']:.3f}     | "
            f"{item['training']['f1']:.6f} | {result['precision']:.6f}       | "
            f"{result['recall']:.6f}    | {result['f1']:.6f} | "
            f"{result['accuracy']:.6f}{marker}"
        )

    evaluation_labels = labels[evaluation_indices]
    baseline_xgb = calculate_metrics(
        evaluation_labels,
        (score_xgb[evaluation_indices] >= THRESHOLD_XGB).astype(np.int64),
    )
    baseline_ft = calculate_metrics(
        evaluation_labels,
        (score_ft[evaluation_indices] >= THRESHOLD_FT).astype(np.int64),
    )

    print("\nHeld-out fusion-evaluation comparison")
    print("model       | precision | recall   | F1       | accuracy | TP | TN | FP | FN")
    print("------------|-----------|----------|----------|----------|----|----|----|---")
    for name, result in (
        ("XGBoost", baseline_xgb),
        ("Fine-Tuned", baseline_ft),
        ("Fusion", selected["evaluation"]),
    ):
        print(
            f"{name:<11} | {result['precision']:.6f}  | {result['recall']:.6f} | "
            f"{result['f1']:.6f} | {result['accuracy']:.6f} | "
            f"{result['tp']} | {result['tn']} | {result['fp']} | {result['fn']}"
        )

    result = selected["evaluation"]
    print("\nSelected fusion candidate")
    print(f"Alpha: {selected['alpha']:.2f}")
    print(f"Fusion threshold: {selected['threshold']:.3f}")
    print(f"Fusion-training F1: {selected['training']['f1']:.6f}")
    print(f"Fusion-evaluation F1: {result['f1']:.6f}")
    print(f"Precision: {result['precision']:.6f}")
    print(f"Recall: {result['recall']:.6f}")
    print(f"Accuracy: {result['accuracy']:.6f}")
    print(
        f"TP={result['tp']} TN={result['tn']} FP={result['fp']} FN={result['fn']}"
    )


if __name__ == "__main__":
    main()
