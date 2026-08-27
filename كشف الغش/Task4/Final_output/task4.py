import re
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import xgboost as xgb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# =====================================================
# 1. LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = BASE_DIR.parent.parent / "Task2" / "Final_output" / "best_model_100.pkl"

model = joblib.load(MODEL_PATH)

# =====================================================
# 2. FEATURE FUNCTIONS
# (Same functions used during training)
# =====================================================

def jaccard_similarity(text1, text2):

    set1 = set(str(text1).lower().split())
    set2 = set(str(text2).lower().split())

    union = set1.union(set2)

    if len(union) == 0:
        return 0.0

    intersection = set1.intersection(set2)

    return len(intersection) / len(union)


def word_overlap_ratio(text1, text2):

    words1 = set(str(text1).lower().split())
    words2 = set(str(text2).lower().split())

    common_words = words1.intersection(words2)

    denominator = min(len(words1), len(words2))

    if denominator == 0:
        return 0.0

    return len(common_words) / denominator


def char_ngrams(text, n=3):

    text = str(text).lower()

    if len(text) < n:
        return {text}

    return {
        text[i:i+n]
        for i in range(len(text) - n + 1)
    }


def char_ngram_similarity(text1, text2, n=3):

    grams1 = char_ngrams(text1, n)
    grams2 = char_ngrams(text2, n)

    union = grams1.union(grams2)

    if len(union) == 0:
        return 0.0

    intersection = grams1.intersection(grams2)

    return len(intersection) / len(union)


def length_difference(text1, text2):

    return abs(len(str(text1)) - len(str(text2)))


def tfidf_cosine_similarity(text1, text2):

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        [str(text1), str(text2)]
    )

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    return similarity


# =====================================================
# 3. CREATE FEATURE VECTOR
# =====================================================

def create_features(text1, text2):

    return pd.DataFrame({

        "jaccard_similarity": [
            jaccard_similarity(text1, text2)
        ],

        "tfidf_cosine_similarity": [
            tfidf_cosine_similarity(text1, text2)
        ],

        "word_overlap_ratio": [
            word_overlap_ratio(text1, text2)
        ],

        "char_ngram_similarity": [
            char_ngram_similarity(text1, text2)
        ],

        "length_difference": [
            length_difference(text1, text2)
        ]

    })


# =====================================================
# 4. SENTENCE-LEVEL PREDICTION
# =====================================================

def predict_pair(text1, text2):

    features = create_features(text1, text2)

    try:
        prediction = model.predict(features)[0]
        score = model.predict_proba(features)[0][1]

        return prediction, score

    except ValueError as e:
        # Fallback for XGBoost models serialized with feature names
        msg = str(e)
        if 'data did not contain feature names' in msg:
            # get booster from pipeline or estimator
            try:
                booster = None
                # if pipeline
                if hasattr(model, 'named_steps'):
                    # take last step
                    last_est = list(model.named_steps.values())[-1]
                    booster = last_est.get_booster()
                elif hasattr(model, 'get_booster'):
                    booster = model.get_booster()

                if booster is None:
                    raise

                expected = booster.feature_names

                # ensure columns order
                X_vals = features[expected].values

                dmat = xgb.DMatrix(X_vals, feature_names=expected)

                proba = booster.predict(dmat)

                pred = int(float(proba[0]) > 0.5)

                return pred, float(proba[0])

            except Exception:
                # re-raise original error if fallback fails
                raise

        raise


# =====================================================
# 5. SPLIT DOCUMENT INTO SENTENCES
# =====================================================

def split_sentences(text):

    sentences = re.split(r'[.!?;\n]+', text)

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


# =====================================================
# 6. DOCUMENT-TO-DOCUMENT COMPARISON
# =====================================================

def compare_documents(
        suspicious_document,
        source_document
):

    suspicious_sentences = split_sentences(
        suspicious_document
    )

    source_sentences = split_sentences(
        source_document
    )

    results = []

    for suspicious_id, suspicious_sentence in enumerate(
            suspicious_sentences
    ):

        best_source_id = None
        best_prediction = None
        best_score = -1

        for source_id, source_sentence in enumerate(
                source_sentences
        ):

            prediction, score = predict_pair(
                suspicious_sentence,
                source_sentence
            )

            if score > best_score:

                best_score = score
                best_prediction = prediction
                best_source_id = source_id

        results.append({

            "suspicious_sentence_id":
                suspicious_id,

            "source_sentence_id":
                best_source_id,

            "prediction":
                int(best_prediction),

            "score":
                round(float(best_score), 4)

        })

    results_df = pd.DataFrame(results)

    return results_df


def analyze_documents(suspicious_text, source_text):

    results_df = compare_documents(
        suspicious_text,
        source_text
    )

    return results_df.to_dict(orient='records')
