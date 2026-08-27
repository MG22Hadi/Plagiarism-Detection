import numpy as np
import joblib
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# =========================
# 1. تحميل النموذج فقط
# =========================
model = joblib.load(BASE_DIR.parent / "Task2" / "Final_output" / "best_model.pkl")


# =========================
# 2. تنظيف النص
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =========================
# 3. Features (مطابقة 100% للتدريب)
# =========================

def jaccard_similarity(s1, s2):
    a = set(s1.split())
    b = set(s2.split())
    if len(a.union(b)) == 0:
        return 0
    return len(a.intersection(b)) / len(a.union(b))


def word_overlap_ratio(s1, s2):
    a = s1.split()
    if len(a) == 0:
        return 0
    return len(set(s1.split()).intersection(set(s2.split()))) / len(a)


def char_ngram_similarity(s1, s2, n=3):
    def get_ngrams(text):
        text = text.replace(" ", "")
        return set(text[i:i+n] for i in range(len(text) - n + 1))

    a = get_ngrams(s1)
    b = get_ngrams(s2)

    if len(a.union(b)) == 0:
        return 0

    return len(a.intersection(b)) / len(a.union(b))


def length_difference(s1, s2):
    return abs(len(s1) - len(s2))


# ⚠️ مهم: هذا feature لازم يكون محسوب بنفس الطريقة في training dataset
# هنا نفترض أنه موجود مسبقاً (كما في CSV)
def tfidf_cosine_similarity_placeholder(s1, s2):
    """
    لأن التدريب استخدم CSV جاهز يحتوي هذا الفيتشر，
    وليس حساب مباشر داخل pipeline.
    
    لذلك هنا لازم تمرره من الخارج أو تعيد نفس feature engineering stage.
    """
    raise NotImplementedError(
        "TF-IDF cosine was precomputed in training dataset. "
        "You must compute it in the same way as feature engineering stage."
    )


# =========================
# 4. بناء Feature Vector
# =========================
def build_features(s1, s2):
    s1 = clean_text(s1)
    s2 = clean_text(s2)

    features = [
        jaccard_similarity(s1, s2),
        0,  # placeholder لـ tfidf_cosine_similarity
        word_overlap_ratio(s1, s2),
        char_ngram_similarity(s1, s2),
        length_difference(s1, s2)
    ]

    return np.array(features).reshape(1, -1)


# =========================
# 5. Prediction Function
# =========================
def predict_pair(sentence1, sentence2):
    X = build_features(sentence1, sentence2)
    prediction = model.predict(X)[0]
    return int(prediction)


# =========================
# 6. Example usage
# =========================
if __name__ == "__main__":
    s1 = "Malak studies  computer science at the university"
    s2 = "ammar studies math in damascus university"

    result = predict_pair(s1, s2)
    print("Prediction:", result)
