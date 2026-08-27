import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

df = pd.read_csv(BASE_DIR / "balanced_plagiarism_dataset.csv")
    
df["suspicious_text"] = df["suspicious_text"].apply(clean_text)
df["source_text"] = df["source_text"].apply(clean_text)
