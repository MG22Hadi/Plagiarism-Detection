"""Compare the existing XGBoost and fine-tuned models on one validation set."""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, util

import model_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PATH = PROJECT_ROOT / "Fine_Tuning" / "data" / "val_pan_dataset"
FINE_TUNED_MODEL_PATH = PROJECT_ROOT / "Fine_Tuning" / "models" / "pan_minilm_final"
THRESHOLD_FT = 0.47
THRESHOLD_XGB = 0.80  # Existing compare_documents/app default: 80 percent.
BATCH_SIZE = 64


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


def score_fine_tuned(model: SentenceTransformer, validation) -> np.ndarray:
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
        score_batches.append(
            util.pairwise_cos_sim(embeddings1, embeddings2).cpu().numpy()
        )
        print(f"Fine-Tuned scoring: {stop}/{len(validation)}", end="\r", flush=True)
    print(f"Fine-Tuned scoring: {len(validation)}/{len(validation)}")
    return np.concatenate(score_batches).astype(np.float64)


def score_xgboost(validation) -> np.ndarray:
    if model_service.model is None:
        raise RuntimeError(model_service.model_load_error or "XGBoost model failed to load")

    feature_rows = []
    for index, (sentence1, sentence2) in enumerate(
        zip(validation["sentence1"], validation["sentence2"]), start=1
    ):
        feature_rows.append(model_service.create_features(sentence1, sentence2))
        if index % 500 == 0 or index == len(validation):
            print(f"XGBoost feature extraction: {index}/{len(validation)}", end="\r", flush=True)
    print(f"XGBoost feature extraction: {len(validation)}/{len(validation)}")

    features = pd.concat(feature_rows, ignore_index=True)
    return np.asarray(model_service.model.predict_proba(features)[:, 1], dtype=np.float64)


def print_score_statistics(name: str, scores: np.ndarray) -> None:
    print(
        f"{name:<10} | {scores.min():.6f} | {scores.max():.6f} | "
        f"{scores.mean():.6f} | {np.median(scores):.6f}"
    )


def main() -> None:
    validation = load_from_disk(str(VALIDATION_PATH))
    labels = np.asarray(validation["label"], dtype=np.int64)
    print(f"Validation samples: {len(validation)}")
    print(f"Fine-Tuned threshold: {THRESHOLD_FT:.2f}")
    print(f"XGBoost threshold: {THRESHOLD_XGB:.2f} (existing production default 80%)")

    fine_tuned_model = SentenceTransformer(str(FINE_TUNED_MODEL_PATH))
    scores_ft = score_fine_tuned(fine_tuned_model, validation)
    scores_xgb = score_xgboost(validation)

    predictions_ft = (scores_ft >= THRESHOLD_FT).astype(np.int64)
    predictions_xgb = (scores_xgb >= THRESHOLD_XGB).astype(np.int64)
    metrics_ft = metrics(labels, predictions_ft)
    metrics_xgb = metrics(labels, predictions_xgb)

    print("\nModel comparison")
    print("model       | precision | recall   | F1       | accuracy")
    print("------------|-----------|----------|----------|---------")
    for name, result in (("XGBoost", metrics_xgb), ("Fine-Tuned", metrics_ft)):
        print(
            f"{name:<11} | {result['precision']:.6f}  | {result['recall']:.6f} | "
            f"{result['f1']:.6f} | {result['accuracy']:.6f}"
        )
        print(
            f"  TP={result['tp']} TN={result['tn']} "
            f"FP={result['fp']} FN={result['fn']}"
        )

    both_1 = int(np.sum((predictions_xgb == 1) & (predictions_ft == 1)))
    both_0 = int(np.sum((predictions_xgb == 0) & (predictions_ft == 0)))
    xgb_1_ft_0 = int(np.sum((predictions_xgb == 1) & (predictions_ft == 0)))
    xgb_0_ft_1 = int(np.sum((predictions_xgb == 0) & (predictions_ft == 1)))
    agreement = (both_1 + both_0) / len(labels)

    print("\nAgreement matrix")
    print(f"Both predict 1: {both_1}")
    print(f"Both predict 0: {both_0}")
    print(f"XGBoost 1, Fine-Tuned 0: {xgb_1_ft_0}")
    print(f"XGBoost 0, Fine-Tuned 1: {xgb_0_ft_1}")
    print(f"Agreement: {agreement:.6%}")

    wrong_xgb = predictions_xgb != labels
    wrong_ft = predictions_ft != labels
    both_wrong = int(np.sum(wrong_xgb & wrong_ft))
    only_xgb_wrong = int(np.sum(wrong_xgb & ~wrong_ft))
    only_ft_wrong = int(np.sum(~wrong_xgb & wrong_ft))

    print("\nError overlap")
    print(f"Both models wrong: {both_wrong}")
    print(f"Only XGBoost wrong: {only_xgb_wrong}")
    print(f"Only Fine-Tuned wrong: {only_ft_wrong}")

    print("\nScore statistics")
    print("score      | minimum   | maximum  | mean     | median")
    print("-----------|-----------|----------|----------|--------")
    print_score_statistics("score_xgb", scores_xgb)
    print_score_statistics("score_ft", scores_ft)
    print("score_xgb is an XGBoost positive-class probability.")
    print("score_ft is a Fine-Tuned cosine similarity score.")


if __name__ == "__main__":
    main()
