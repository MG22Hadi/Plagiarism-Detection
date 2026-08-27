import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "Final_output" / "best_model.pkl")

samples = pd.DataFrame([

    {
        "jaccard_similarity": 0.92,
        "tfidf_cosine_similarity": 0.94,
        "word_overlap_ratio": 0.89,
        "char_ngram_similarity": 0.91,
        "length_difference": 5
    },

    {
        "jaccard_similarity": 0.01,
        "tfidf_cosine_similarity": 0.02,
        "word_overlap_ratio": 0.01,
        "char_ngram_similarity": 0.03,
        "length_difference": 10000
    }

])

predictions = model.predict(samples)
probabilities = model.predict_proba(samples)

print("Predictions:")
print(predictions)

print("\nProbabilities:")
print(probabilities)
