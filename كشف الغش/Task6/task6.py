import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent


# ==========================================
# LOAD DATASET
# ==========================================

DATA_PATH = PROJECT_DIR / "Task1" / "final_output" / "features_dataset.csv"

df = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = [
    "jaccard_similarity",
    "tfidf_cosine_similarity",
    "word_overlap_ratio",
    "char_ngram_similarity",
    "length_difference"
]

X = df[FEATURE_COLUMNS]
y = df["label"]

# ==========================================
# RECREATE TEST SPLIT
# ==========================================

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# LOAD FINAL MODEL
# ==========================================

model = joblib.load(PROJECT_DIR / "Task2" / "Final_output" / "best_model_80.pkl")

# ==========================================
# PREDICT
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# METRICS
# ==========================================

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred
)

print("\nPrecision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1 Score  :", round(f1, 4))

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(report)

# ==========================================
# PLOT CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Plagiarism", "Plagiarism"],
    yticklabels=["Not Plagiarism", "Plagiarism"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.show()
