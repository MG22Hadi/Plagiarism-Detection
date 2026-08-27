"""Broad deterministic smoke/diagnostic suite for real Fusion inference."""
import csv
import math
from pathlib import Path

import model_service


CASES = [
    ("identical_short", "The cat sat on the mat.", "The cat sat on the mat.", 1),
    ("identical_long", "Machine learning is a branch of artificial intelligence.", "Machine learning is a branch of artificial intelligence.", 1),
    ("copy_with_punctuation", "The quick brown fox jumps over the lazy dog!", "The quick brown fox jumps over the lazy dog.", 1),
    ("paraphrase", "Machine learning is a branch of artificial intelligence.", "Artificial intelligence includes machine learning as one of its major fields.", 1),
    ("paraphrase_weather", "Rainfall can reduce outdoor visibility.", "Heavy rain may make it harder to see outside.", 1),
    ("different_topic", "Machine learning is a branch of artificial intelligence.", "The football team won the championship after a difficult season.", 0),
    ("different_topic_2", "The capital of France is Paris.", "Bananas are a good source of potassium.", 0),
    ("same_words_different_number", "The company reported a profit of 10 million dollars.", "The company reported a loss of 10 million dollars.", 0),
    ("same_topic_different_claim", "The patient improved after treatment.", "The patient deteriorated after treatment.", 0),
    ("numbers_changed", "The meeting starts at 09:00 on Monday.", "The meeting starts at 17:00 on Friday.", 0),
    ("short_same", "Hello world.", "Hello world.", 1),
    ("short_different", "Hello world.", "Goodbye moon.", 0),
    ("whitespace", "  Data science uses statistics.  ", "Data science uses statistics.", 1),
    ("case_change", "Python Is Popular.", "python is popular.", 1),
    ("word_order", "The dog chased the cat.", "The cat chased the dog.", 0),
    ("related_but_distinct", "A solar eclipse occurs when the Moon blocks sunlight.", "A lunar eclipse occurs when Earth blocks sunlight from the Moon.", 0),
    ("technical_paraphrase", "A database stores and organizes information.", "Databases keep data in a structured and searchable form.", 1),
    ("unrelated_question", "How do I reset my password?", "Photosynthesis converts light into chemical energy.", 0),
    ("copy_with_extra", "The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog in the park.", 1),
    ("empty_left", "", "A real sentence.", 0),
    ("empty_right", "A real sentence.", "", 0),
]


def main():
    if model_service.model is None:
        raise RuntimeError(model_service.model_load_error or "XGBoost failed to load")
    if model_service._load_fine_tuned_model() is None:
        raise RuntimeError(model_service.fine_tuned_model_load_error or "Fine-Tuned failed to load")

    rows = []
    counts = {"pass": 0, "fail": 0}
    for name, left, right, expected in CASES:
        result = model_service.predict_fusion_pair(left, right)
        values = [result[k] for k in ("score_xgb", "score_ft", "normalized_xgb", "normalized_ft", "fusion_score")]
        valid = all(math.isfinite(v) for v in values)
        valid = valid and 0 <= result["normalized_xgb"] <= 1 and 0 <= result["normalized_ft"] <= 1
        valid = valid and 0 <= result["fusion_score"] <= 1 and result["prediction"] in (0, 1)
        passed = valid and result["prediction"] == expected
        counts["pass" if passed else "fail"] += 1
        rows.append({"case": name, "expected": expected, "actual": result["prediction"], "pass": passed, **result})
        print(f"{name:24} expected={expected} actual={result['prediction']} "
              f"fusion={result['fusion_score']:.6f} xgb={result['score_xgb']:.6f} ft={result['score_ft']:.6f} "
              f"{'PASS' if passed else 'FAIL'}")

    unstable = []
    for name, left, right, _ in CASES:
        repeated = [model_service.predict_fusion_pair(left, right) for _ in range(3)]
        signatures = {
            (item["prediction"], round(item["fusion_score"], 9))
            for item in repeated
        }
        if len(signatures) != 1:
            unstable.append(name)

    report = Path(__file__).with_name("fusion_broad_report.csv")
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSummary: {counts['pass']} passed, {counts['fail']} failed, total={len(CASES)}")
    print(f"Repeatability: {len(CASES) - len(unstable)}/{len(CASES)} stable across 3 repeated runs")
    print(f"Unstable cases: {unstable or 'none'}")
    print(f"CSV report: {report}")
    print("Failures indicate a disagreement with the pre-labelled diagnostic expectation; they are not threshold tuning.")


if __name__ == "__main__":
    main()
