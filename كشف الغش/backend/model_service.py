import os
import re
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import xgboost as xgb

XGB_THRESHOLD = 0.80
FT_THRESHOLD = 0.47
FUSION_ALPHA = 0.30
FUSION_THRESHOLD = 0.495

class ModelLoadError(Exception):
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_100.pkl")
FINE_TUNED_MODEL_PATH = os.path.join(
    os.path.dirname(BASE_DIR), "Fine_Tuning", "models", "pan_minilm_final"
)

model = None
model_load_error = None
try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    model_load_error = str(exc)

fine_tuned_model = None
fine_tuned_model_load_error = None
sentence_transformer_util = None


def _load_fine_tuned_model():
    global fine_tuned_model, fine_tuned_model_load_error, sentence_transformer_util
    if fine_tuned_model is None and fine_tuned_model_load_error is None:
        try:
            from sentence_transformers import SentenceTransformer, util

            fine_tuned_model = SentenceTransformer(FINE_TUNED_MODEL_PATH)
            sentence_transformer_util = util
        except Exception as exc:
            fine_tuned_model_load_error = str(exc)
    return fine_tuned_model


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

    return {text[i:i+n] for i in range(len(text) - n + 1)}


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


def has_meaningful_text(value):
    return bool(value) and bool(re.search(r'[A-Za-z0-9]', str(value)))


def tfidf_cosine_similarity(text1, text2):
    if not has_meaningful_text(text1) or not has_meaningful_text(text2):
        return 0.0

    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([str(text1), str(text2)])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except ValueError:
        return 0.0


def create_features(text1, text2):
    return pd.DataFrame({
        "jaccard_similarity": [jaccard_similarity(text1, text2)],
        "tfidf_cosine_similarity": [tfidf_cosine_similarity(text1, text2)],
        "word_overlap_ratio": [word_overlap_ratio(text1, text2)],
        "char_ngram_similarity": [char_ngram_similarity(text1, text2)],
        "length_difference": [length_difference(text1, text2)],
    })


def normalize_threshold_centered(score, threshold, minimum, maximum):
    """Map minimum->0, decision threshold->0.5, and maximum->1."""
    score = min(max(float(score), minimum), maximum)
    if score <= threshold:
        return 0.5 * (score - minimum) / (threshold - minimum)
    return 0.5 + 0.5 * (score - threshold) / (maximum - threshold)


def _xgboost_score(text1, text2):
    if model is None:
        raise ModelLoadError(model_load_error or "Model failed to load")
    features = create_features(text1, text2)
    try:
        return float(model.predict_proba(features)[0][1])
    except ValueError as exc:
        if "data did not contain feature names" not in str(exc):
            raise
        booster = None
        if hasattr(model, "named_steps"):
            last_est = list(model.named_steps.values())[-1]
            booster = last_est.get_booster()
        elif hasattr(model, "get_booster"):
            booster = model.get_booster()
        if booster is None:
            raise
        expected = booster.feature_names
        dmat = xgb.DMatrix(features[expected].values, feature_names=expected)
        return float(booster.predict(dmat)[0])


def _fine_tuned_score(text1, text2):
    fine_tuned = _load_fine_tuned_model()
    if fine_tuned is None:
        raise ModelLoadError(
            fine_tuned_model_load_error or "Fine-Tuned model failed to load"
        )
    embeddings = fine_tuned.encode(
        [str(text1), str(text2)], convert_to_tensor=True, normalize_embeddings=True
    )
    return float(sentence_transformer_util.cos_sim(embeddings[0], embeddings[1]).item())


def _encode_sentences(sentences):
    """Encode a document's sentences once, preserving input order."""
    fine_tuned = _load_fine_tuned_model()
    if fine_tuned is None:
        raise ModelLoadError(
            fine_tuned_model_load_error or "Fine-Tuned model failed to load"
        )
    return fine_tuned.encode(
        [str(sentence) for sentence in sentences],
        convert_to_tensor=True,
        normalize_embeddings=True,
    )


def _predict_fusion_pair_with_embeddings(
    suspicious_sentence,
    source_sentence,
    suspicious_embedding,
    source_embedding,
):
    """Run the existing fusion calculation with precomputed embeddings."""
    if not has_meaningful_text(suspicious_sentence) or not has_meaningful_text(source_sentence):
        return {
            "score_xgb": 0.0, "score_ft": 0.0, "normalized_xgb": 0.0,
            "normalized_ft": 0.0, "fusion_score": 0.0, "prediction": 0,
        }
    score_xgb = _xgboost_score(suspicious_sentence, source_sentence)
    score_ft = float(
        sentence_transformer_util.cos_sim(
            suspicious_embedding,
            source_embedding,
        ).item()
    )
    normalized_xgb = normalize_threshold_centered(score_xgb, XGB_THRESHOLD, 0.0, 1.0)
    normalized_ft = normalize_threshold_centered(score_ft, FT_THRESHOLD, -1.0, 1.0)
    fusion_score = FUSION_ALPHA * normalized_xgb + (1.0 - FUSION_ALPHA) * normalized_ft
    return {
        "score_xgb": score_xgb, "score_ft": score_ft,
        "normalized_xgb": normalized_xgb, "normalized_ft": normalized_ft,
        "fusion_score": fusion_score, "prediction": fusion_prediction(fusion_score),
    }


def fusion_prediction(fusion_score):
    return int(float(fusion_score) >= FUSION_THRESHOLD)


def predict_fusion_pair(suspicious_sentence, source_sentence):
    """Return auditable XGBoost/Fine-Tuned fusion inference for one pair."""
    if not has_meaningful_text(suspicious_sentence) or not has_meaningful_text(source_sentence):
        return {
            "score_xgb": 0.0, "score_ft": 0.0, "normalized_xgb": 0.0,
            "normalized_ft": 0.0, "fusion_score": 0.0, "prediction": 0,
        }
    score_xgb = _xgboost_score(suspicious_sentence, source_sentence)
    score_ft = _fine_tuned_score(suspicious_sentence, source_sentence)
    normalized_xgb = normalize_threshold_centered(score_xgb, XGB_THRESHOLD, 0.0, 1.0)
    normalized_ft = normalize_threshold_centered(score_ft, FT_THRESHOLD, -1.0, 1.0)
    fusion_score = FUSION_ALPHA * normalized_xgb + (1.0 - FUSION_ALPHA) * normalized_ft
    return {
        "score_xgb": score_xgb, "score_ft": score_ft,
        "normalized_xgb": normalized_xgb, "normalized_ft": normalized_ft,
        "fusion_score": fusion_score, "prediction": fusion_prediction(fusion_score),
    }


def predict_pair(text1, text2):
    if not has_meaningful_text(text1) or not has_meaningful_text(text2):
        return 0, 0.0

    if model is None:
        error_message = model_load_error or "Model failed to load"
        raise ModelLoadError(error_message)

    features = create_features(text1, text2)

    try:
        prediction = model.predict(features)[0]
        score = model.predict_proba(features)[0][1]
        return int(prediction), float(score)

    except ValueError as e:
        msg = str(e)
        if 'data did not contain feature names' in msg:
            booster = None
            if hasattr(model, 'named_steps'):
                last_est = list(model.named_steps.values())[-1]
                booster = last_est.get_booster()
            elif hasattr(model, 'get_booster'):
                booster = model.get_booster()

            if booster is None:
                raise

            expected = booster.feature_names
            X_vals = features[expected].values
            dmat = xgb.DMatrix(X_vals, feature_names=expected)
            proba = booster.predict(dmat)
            pred = int(float(proba[0]) > 0.5)
            return pred, float(proba[0])

        raise


def split_sentences(text):
    sentences = re.split(r'[.!?;\n]+', text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def split_sentences_with_positions(text):
    sentences = []
    for match in re.finditer(r'[^.!?;\n]+(?:[.!?;\n]+|$)', text):
        raw = match.group()
        sentence = raw.strip()
        if not sentence:
            continue

        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        start_char = match.start() + leading
        end_char = match.end() - trailing

        sentences.append({
            "sentence": sentence,
            "start_char": start_char,
            "end_char": end_char,
        })

    return sentences


def compare_documents(suspicious_document, source_document, include_offsets=False, threshold=80):
    if suspicious_document is None or source_document is None:
        return []

    if not str(suspicious_document).strip() or not str(source_document).strip():
        return []

    if not has_meaningful_text(suspicious_document) or not has_meaningful_text(source_document):
        return []

    threshold_value = max(0.0, min(1.0, threshold / 100.0))

    if include_offsets:
        suspicious_sentences = split_sentences_with_positions(suspicious_document)
    else:
        suspicious_sentences = [{"sentence": s} for s in split_sentences(suspicious_document)]

    source_sentences = split_sentences(source_document)

    suspicious_sentences = [
        item for item in suspicious_sentences
        if has_meaningful_text(item.get("sentence", item))
    ]
    source_sentences = [
        sentence for sentence in source_sentences
        if has_meaningful_text(sentence)
    ]

    if not suspicious_sentences or not source_sentences:
        return []

    results = []
    for suspicious_id, suspicious_item in enumerate(suspicious_sentences):
        suspicious_sentence = suspicious_item["sentence"]
        best_source_id = None
        best_prediction = None
        best_score = -1

        for source_id, source_sentence in enumerate(source_sentences):
            prediction, score = predict_pair(suspicious_sentence, source_sentence)
            if score > best_score:
                best_score = score
                best_prediction = prediction
                best_source_id = source_id

        effective_prediction = 1 if best_score >= threshold_value else 0
        result = {
            "suspicious_sentence_id": suspicious_id,
            "source_sentence_id": best_source_id,
            "prediction": int(effective_prediction),
            "score": round(float(best_score), 4),
        }

        if include_offsets:
            result["start_char"] = suspicious_item["start_char"]
            result["end_char"] = suspicious_item["end_char"]

        results.append(result)

    return results


def compare_documents_fusion(suspicious_document, source_document, include_offsets=False):
    """Compare documents using the fixed Fusion decision for every sentence pair."""
    if suspicious_document is None or source_document is None:
        return []

    if not str(suspicious_document).strip() or not str(source_document).strip():
        return []

    if not has_meaningful_text(suspicious_document) or not has_meaningful_text(source_document):
        return []

    if include_offsets:
        suspicious_sentences = split_sentences_with_positions(suspicious_document)
    else:
        suspicious_sentences = [{"sentence": s} for s in split_sentences(suspicious_document)]

    source_sentences = split_sentences(source_document)
    suspicious_sentences = [
        item for item in suspicious_sentences
        if has_meaningful_text(item.get("sentence", item))
    ]
    source_sentences = [
        sentence for sentence in source_sentences
        if has_meaningful_text(sentence)
    ]

    if not suspicious_sentences or not source_sentences:
        return []

    suspicious_embeddings = _encode_sentences(
        [item["sentence"] for item in suspicious_sentences]
    )
    source_embeddings = _encode_sentences(source_sentences)

    results = []
    for suspicious_id, suspicious_item in enumerate(suspicious_sentences):
        suspicious_sentence = suspicious_item["sentence"]
        best_source_id = None
        best_fusion = None

        for source_id, source_sentence in enumerate(source_sentences):
            fusion = _predict_fusion_pair_with_embeddings(
                suspicious_sentence,
                source_sentence,
                suspicious_embeddings[suspicious_id],
                source_embeddings[source_id],
            )
            if best_fusion is None or fusion["fusion_score"] > best_fusion["fusion_score"]:
                best_fusion = fusion
                best_source_id = source_id

        result = {
            "suspicious_sentence_id": suspicious_id,
            "source_sentence_id": best_source_id,
            "prediction": int(best_fusion["prediction"]),
            "score": round(float(best_fusion["fusion_score"]), 4),
            "score_xgb": float(best_fusion["score_xgb"]),
            "score_ft": float(best_fusion["score_ft"]),
            "normalized_xgb": float(best_fusion["normalized_xgb"]),
            "normalized_ft": float(best_fusion["normalized_ft"]),
            "fusion_score": float(best_fusion["fusion_score"]),
        }

        if include_offsets:
            result["start_char"] = suspicious_item["start_char"]
            result["end_char"] = suspicious_item["end_char"]

        results.append(result)

    return results


def build_passages(results):
    passages = []
    current_passage = None
    passage_id = 0

    for item in results:
        prediction = item.get("prediction")
        start_char = item.get("start_char")
        end_char = item.get("end_char")
        score = float(item.get("score", 0.0) or 0.0)

        if prediction == 1 and current_passage is None:
            current_passage = {
                "passage_id": passage_id,
                "start_char": start_char,
                "end_char": end_char,
                "scores": [score],
            }

        elif prediction == 1 and current_passage is not None:
            current_passage["end_char"] = end_char
            current_passage["scores"].append(score)

        elif prediction == 0 and current_passage is not None:
            average_score = sum(current_passage["scores"]) / len(current_passage["scores"])
            passages.append({
                "passage_id": current_passage["passage_id"],
                "start_char": current_passage["start_char"],
                "end_char": current_passage["end_char"],
                "score": round(float(average_score), 4),
            })
            passage_id += 1
            current_passage = None

    if current_passage is not None:
        average_score = sum(current_passage["scores"]) / len(current_passage["scores"])
        passages.append({
            "passage_id": current_passage["passage_id"],
            "start_char": current_passage["start_char"],
            "end_char": current_passage["end_char"],
            "score": round(float(average_score), 4),
        })

    return passages


def analyze_documents(suspicious_text, source_text, include_offsets=False, threshold=80):
    return compare_documents(suspicious_text, source_text, include_offsets=include_offsets, threshold=threshold)


def analyze_documents_fusion(suspicious_text, source_text, include_offsets=False):
    return compare_documents_fusion(
        suspicious_text, source_text, include_offsets=include_offsets
    )


def health_status():
    _load_fine_tuned_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_error": model_load_error,
        "fine_tuned_model_loaded": fine_tuned_model is not None,
        "fine_tuned_model_error": fine_tuned_model_load_error,
        "fusion_ready": model is not None and fine_tuned_model is not None,
    }
