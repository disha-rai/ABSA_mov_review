from flask import Flask, render_template, request, jsonify
import joblib
import re
import numpy as np
from collections import Counter
from pathlib import Path

from summarizer import create_summary

app = Flask(__name__)


# =========================
# LOAD MODELS
# =========================

# ── Sentiment model (train_sentiment.py) ──────────────────
_sent_bundle     = joblib.load("models/imdb_sentiment_model.joblib")
_sent_lr         = _sent_bundle["lr_model"]
_sent_svm        = _sent_bundle["svm_model"]
_sent_vectorizer = _sent_bundle["vectorizer"]
_sent_classes    = _sent_bundle["classes"]

# ── Aspect model (train_aspect.py) ────────────────────────
_aspect_bundle      = joblib.load("models/aspect_sentiment_model.joblib")
_aspect_lr          = _aspect_bundle["aspect_lr"]
_aspect_svm         = _aspect_bundle["aspect_svm"]
_sentiment_lr       = _aspect_bundle["sentiment_lr"]
_sentiment_svm      = _aspect_bundle["sentiment_svm"]
_vec_aspect         = _aspect_bundle["vectorizer_aspect"]
_vec_sentiment      = _aspect_bundle["vectorizer_sentiment"]
_aspect_classes     = _aspect_bundle["aspect_classes"]
_sentiment_classes  = _aspect_bundle["sentiment_classes"]
_aspect_pattern     = _aspect_bundle["aspect_pattern"]

print("✅ All models loaded successfully.")


# =========================
# TEXT CLEANING
# =========================

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'<.*?>',    '',  text)   # remove HTML tags
    text = re.sub(r'http\S+',  '',  text)   # remove URLs
    text = re.sub(r'[^a-z\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+',      ' ', text).strip()
    return text


# =========================
# CLAUSE SPLITTER
# =========================

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:"
    r"\.|;|!|\?"
    r"|\bbut\b"
    r"|\bhowever\b"
    r"|\balthough\b"
    r"|\bthough\b"
    r"|\bwhile\b"
    r"|\bwhereas\b"
    r"|\bunfortunately\b"
    r"|\byet\b"
    r"|\bdespite\b"
    r"|\bnevertheless\b"
    r")\s*",
    flags=re.IGNORECASE,
)

def split_clauses(text: str) -> list:
    return [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(text) if c.strip()]


# =========================
# HYBRID HELPERS
# =========================

def _hybrid_predict(lr, svm, X_vec, classes) -> np.ndarray:
    avg = (lr.predict_proba(X_vec) + svm.predict_proba(X_vec)) / 2
    return classes[np.argmax(avg, axis=1)]


def _hybrid_confidence(lr, svm, X_vec) -> list:
    """Returns confidence % for the winning class."""
    avg = (lr.predict_proba(X_vec) + svm.predict_proba(X_vec)) / 2
    return [round(float(np.max(row)) * 100, 1) for row in avg]


# =========================
# PREDICTION HELPERS
# =========================

def predict_sentiment(texts: list) -> list:
    """
    Runs texts through hybrid sentiment model.
    Returns list of dicts with label + confidence.
    """
    cleaned = [clean_text(t) for t in texts]
    X_vec   = _sent_vectorizer.transform(cleaned)
    labels  = _hybrid_predict(_sent_lr, _sent_svm, X_vec, _sent_classes)
    confs   = _hybrid_confidence(_sent_lr, _sent_svm, X_vec)
    return [
        {"label": label, "confidence": conf}
        for label, conf in zip(labels, confs)
    ]


def predict_aspects(text: str) -> list:
    """
    Splits text into clauses, runs hybrid aspect + sentiment
    detection on each clause.
    Returns list of dicts: clause, aspect, sentiment, confidence.
    """
    clauses = split_clauses(text)
    if not clauses:
        return []

    cleaned_clauses = [clean_text(c) for c in clauses]

    # aspect prediction
    X_a     = _vec_aspect.transform(cleaned_clauses)
    aspects = _hybrid_predict(_aspect_lr, _aspect_svm, X_a, _aspect_classes)
    a_confs = _hybrid_confidence(_aspect_lr, _aspect_svm, X_a)

    # sentiment prediction
    X_s        = _vec_sentiment.transform(cleaned_clauses)
    sentiments = _hybrid_predict(_sentiment_lr, _sentiment_svm, X_s, _sentiment_classes)
    s_confs    = _hybrid_confidence(_sentiment_lr, _sentiment_svm, X_s)

    results = []
    for clause, aspect, sentiment, a_conf, s_conf in zip(
        clauses, aspects, sentiments, a_confs, s_confs
    ):
        # fallback to general if no explicit aspect keyword found
        if not _aspect_pattern.search(clause):
            aspect = "general"

        results.append({
            "clause"              : clause,
            "aspect"              : aspect,
            "sentiment"           : sentiment,
            "aspect_confidence"   : a_conf,
            "sentiment_confidence": s_conf,
        })

    return results


def get_overall_sentiment(sentiment_results: list) -> str:
    """
    Weighted overall sentiment using confidence scores.
    More accurate than simple majority vote.
    """
    pos_score = sum(r["confidence"] for r in sentiment_results if r["label"] == "positive")
    neg_score = sum(r["confidence"] for r in sentiment_results if r["label"] == "negative")

    if pos_score > neg_score:
        return "positive"
    elif neg_score > pos_score:
        return "negative"
    return "mixed"


def group_aspects(aspects: list) -> dict:
    """
    Groups aspect predictions by aspect name.
    Counts positive/negative/neutral/mixed per aspect.
    """
    grouped = {}
    for item in aspects:
        aspect = item["aspect"]
        if aspect not in grouped:
            grouped[aspect] = {
                "positive": 0,
                "negative": 0,
                "neutral" : 0,
                "mixed"   : 0,
            }
        sentiment = item["sentiment"]
        if sentiment in grouped[aspect]:
            grouped[aspect][sentiment] += 1
        else:
            grouped[aspect]["neutral"] += 1
    return grouped


# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    return render_template("index.html")


# -------------------------
# SINGLE REVIEW
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data   = request.json or {}
    review = data.get("review", "").strip()

    if not review:
        return jsonify({"error": "No review provided"}), 400

    sentiment_result = predict_sentiment([review])[0]
    aspects          = predict_aspects(review)
    grouped          = group_aspects(aspects)

    return jsonify({
        "sentiment"        : sentiment_result["label"],
        "confidence"       : sentiment_result["confidence"],
        "aspects"          : aspects,
        "grouped_aspects"  : grouped,
    })


# -------------------------
# BATCH REVIEWS
# -------------------------
@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    data    = request.json or {}
    reviews = data.get("reviews", [])

    if not reviews:
        return jsonify({"error": "No reviews provided"}), 400

    # sentiment for all reviews
    sentiment_results = predict_sentiment(reviews)
    sentiments_labels = [r["label"] for r in sentiment_results]

    # aspect prediction across all reviews
    aspect_data = []
    for review in reviews:
        aspect_data.extend(predict_aspects(review))

    # overall sentiment (confidence weighted)
    overall = get_overall_sentiment(sentiment_results)

    # grouped aspects summary
    grouped = group_aspects(aspect_data)

    # summary via Gemini / local fallback
    summary = create_summary(
        reviews,
        sentiments_labels,
        overall,
        aspect_data,
    )

    return jsonify({
        "reviews"          : reviews,
        "sentiments"       : sentiment_results,
        "overall_sentiment": overall,
        "aspects"          : aspect_data,
        "grouped_aspects"  : grouped,
        "summary"          : summary,
    })


# -------------------------
# HEALTH CHECK
# -------------------------
@app.route("/health", methods=["GET"])
def health():
    """Quick check to confirm models are loaded."""
    return jsonify({
        "status"          : "ok",
        "sentiment_model" : "hybrid (LR + SGD)",
        "aspect_model"    : "hybrid (LR + SGD)",
        "sentiment_classes": list(_sent_classes),
        "aspect_classes"  : list(_aspect_classes),
        "sentiment_classes_aspect": list(_sentiment_classes),
    })


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)