import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "passage_dataset.csv")

# --------------------
# Positive samples
# --------------------
positive_df = df.copy()
positive_df["label"] = 1

# --------------------
# Negative samples
# --------------------
negative_df = df.copy()

shuffled_sources = np.random.permutation(
    negative_df["source_text"].values
)

negative_df["source_text"] = shuffled_sources
negative_df["label"] = 0

# إزالة التطابقات العرضية
negative_df = negative_df[
    negative_df["suspicious_text"] != negative_df["source_text"]
]

# مساواة العدد مع الـ positives
negative_df = negative_df.sample(
    n=len(positive_df),
    random_state=42
)

# --------------------
# Final dataset
# --------------------
final_df = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print(final_df["label"].value_counts())

final_df.to_csv(
    "balanced_plagiarism_dataset.csv",
    index=False
)
