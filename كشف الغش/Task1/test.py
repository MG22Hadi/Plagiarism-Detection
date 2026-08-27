import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# features_df = pd.read_csv(BASE_DIR / "features_dataset.csv")
balance = pd.read_csv(BASE_DIR / "balanced_plagiarism_dataset.csv", encoding='utf-8')
# print(features_df.isnull().sum())

print(balance.head())
