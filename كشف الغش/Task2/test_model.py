import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "Final_output" / "best_model.pkl")

print(type(model))
print(model)


sample = pd.DataFrame([{
    "jaccard_similarity": 0.90,
    "tfidf_cosine_similarity": 0.95,
    "word_overlap_ratio": 0.88,
    "char_ngram_similarity": 0.85,
    "length_difference": 3
}])

prediction = model.predict(sample)

print(prediction)

sample = pd.DataFrame([{
    "jaccard_similarity": 0.02,
    "tfidf_cosine_similarity": 0.03,
    "word_overlap_ratio": 0.01,
    "char_ngram_similarity": 0.05,
    "length_difference": 5000
}])

prediction = model.predict(sample)

print(prediction)

proba = model.predict_proba(sample)

print(proba)
