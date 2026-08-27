"""Final evaluation of the fixed fusion configuration on the untouched test set."""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, util

import model_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = PROJECT_ROOT / "Fine_Tuning" / "data" / "test_pan_dataset"
MODEL_PATH = PROJECT_ROOT / "Fine_Tuning" / "models" / "pan_minilm_final"
BATCH_SIZE = 64

THRESHOLD_XGB = 0.80
THRESHOLD_FT = 0.47
ALPHA = 0.30
FUSION_THRESHOLD = 0.495


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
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


def normalize_threshold_centered(
    scores: np.ndarray, threshold: float, minimum: float, maximum: float
) -> np.ndarray:
    clipped = np.clip(scores, minimum, maximum)
    normalized = np.empty_like(clipped, dtype=np.float64)
    below = clipped <= threshold
    normalized[below] = 0.5 * (clipped[below] - minimum) / (threshold - minimum)
    normalized[~below] = 0.5 + 0.5 * (
        clipped[~below] - threshold
    ) / (maximum - threshold)
    return normalized


def score_fine_tuned(model: SentenceTransformer, dataset) -> np.ndarray:
    batches = []
    for start in range(0, len(dataset), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(dataset))
        batch = dataset.select(range(start, stop))
        first = model.encode(
            batch["sentence1"], convert_to_tensor=True, normalize_embeddings=True
        )
        second = model.encode(
            batch["sentence2"], convert_to_tensor=True, normalize_embeddings=True
        )
        batches.append(util.pairwise_cos_sim(first, second).cpu().numpy())
        if stop % 512 == 0 or stop == len(dataset):
            print(f"Fine-Tuned scoring: {stop}/{len(dataset)}", flush=True)
    return np.concatenate(batches).astype(np.float64)


def score_xgboost(dataset) -> np.ndarray:
    if model_service.model is None:
        raise RuntimeError(model_service.model_load_error or "XGBoost model failed to load")
    rows = []
    for index, (sentence1, sentence2) in enumerate(
        zip(dataset["sentence1"], dataset["sentence2"]), start=1
    ):
        rows.append(model_service.create_features(sentence1, sentence2))
        if index % 1000 == 0 or index == len(dataset):
            print(f"XGBoost feature extraction: {index}/{len(dataset)}", flush=True)
    features = pd.concat(rows, ignore_index=True)
    return np.asarray(model_service.model.predict_proba(features)[:, 1], dtype=np.float64)


def main() -> None:
    test = load_from_disk(str(TEST_PATH))
    labels = np.asarray(test["label"], dtype=np.int64)
    print(f"Test samples: {len(test)}")
    print("Test set is evaluation-only; no selection or tuning is performed.")
    print(f"Fixed alpha: {ALPHA:.2f}")
    print(f"Fixed fusion threshold: {FUSION_THRESHOLD:.3f}")

    model = SentenceTransformer(str(MODEL_PATH))
    score_ft = score_fine_tuned(model, test)
    score_xgb = score_xgboost(test)

    normalized_xgb = normalize_threshold_centered(score_xgb, THRESHOLD_XGB, 0.0, 1.0)
    normalized_ft = normalize_threshold_centered(score_ft, THRESHOLD_FT, -1.0, 1.0)
    fusion_score = ALPHA * normalized_xgb + (1.0 - ALPHA) * normalized_ft

    predictions_xgb = (score_xgb >= THRESHOLD_XGB).astype(np.int64)
    predictions_ft = (score_ft >= THRESHOLD_FT).astype(np.int64)
    predictions_fusion = (fusion_score >= FUSION_THRESHOLD).astype(np.int64)

    results = {
        "XGBoost": metrics(labels, predictions_xgb),
        "Fine-Tuned": metrics(labels, predictions_ft),
        "Fusion": metrics(labels, predictions_fusion),
    }

    print("\nFinal test comparison")
    print("model       | precision | recall   | F1       | accuracy | TP | TN | FP | FN")
    print("------------|-----------|----------|----------|----------|----|----|----|---")
    for name, result in results.items():
        print(
            f"{name:<11} | {result['precision']:.6f}  | {result['recall']:.6f} | "
            f"{result['f1']:.6f} | {result['accuracy']:.6f} | "
            f"{result['tp']} | {result['tn']} | {result['fp']} | {result['fn']}"
        )

    wrong_xgb = predictions_xgb != labels
    wrong_ft = predictions_ft != labels
    disagreements = int(np.sum(predictions_xgb != predictions_ft))
    both_wrong = int(np.sum(wrong_xgb & wrong_ft))
    only_xgb_wrong = int(np.sum(wrong_xgb & ~wrong_ft))
    only_ft_wrong = int(np.sum(~wrong_xgb & wrong_ft))

    print("\nAgreement and error overlap")
    print(f"XGBoost/Fine-Tuned disagreements: {disagreements}")
    print(f"Both wrong: {both_wrong}")
    print(f"Only XGBoost wrong: {only_xgb_wrong}")
    print(f"Only Fine-Tuned wrong: {only_ft_wrong}")

    xgb = results["XGBoost"]
    ft = results["Fine-Tuned"]
    fusion = results["Fusion"]
    print("\nFusion improvement over XGBoost")
    print(f"F1 absolute difference: {fusion['f1'] - xgb['f1']:+.6f}")
    print(f"Accuracy absolute difference: {fusion['accuracy'] - xgb['accuracy']:+.6f}")
    print(f"Recall difference: {fusion['recall'] - xgb['recall']:+.6f}")
    print(f"FN reduction: {xgb['fn'] - fusion['fn']:+d}")

    print("\nFusion improvement over Fine-Tuned")
    print(f"F1 absolute difference: {fusion['f1'] - ft['f1']:+.6f}")
    print(f"Accuracy absolute difference: {fusion['accuracy'] - ft['accuracy']:+.6f}")
    print(f"Recall difference: {fusion['recall'] - ft['recall']:+.6f}")
    print(f"FN reduction: {ft['fn'] - fusion['fn']:+d}")

    print("\nMethodology confirmation")
    print("Test set was evaluation-only.")
    print("No alpha or threshold was optimized on Test.")
    print("The fusion configuration was fixed before Test evaluation.")


if __name__ == "__main__":
    main()
