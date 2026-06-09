from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATASET_PATH = Path(r"D:\sentiment_analysis_ml\sentiment_analysis\aspect_sentiment_ds (2).xlsx")
MODEL_PATH   = Path("models/aspect_sentiment_model.joblib")

TEXT_COLUMN_CANDIDATES      = ("review", "text")
ASPECT_COLUMN_CANDIDATES    = ("aspect",)
SENTIMENT_COLUMN_CANDIDATES = ("aspect sentiment", "sentiment")
GENERAL_TERMS               = ["movie", "film", "experience", "overall", "it", "everything"]

SENTIMENT_PHRASES = {
    "positive": [
        "amazing", "excellent", "fantastic", "beautiful", "impressive",
        "brilliant", "nice", "good", "great", "enjoyable", "strong",
        "powerful", "unforgettable", "loved",
    ],
    "negative": [
        "boring", "bad", "terrible", "disappointing", "weak", "confusing",
        "poor", "awful", "dull", "flat", "predictable", "worst", "messy",
    ],
    "neutral": ["fine", "average", "okay", "decent", "adequate", "ordinary"],
    "mixed":   ["a mixed bag", "good in parts", "hit and miss", "inconsistent", "uneven"],
}

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:"
    r"\.|,|;|!|\?"
    r"|\bbut\b"
    r"|\bhowever\b"
    r"|\balthough\b"
    r"|\bthough\b"
    r"|\bwhile\b"
    r"|\bwhereas\b"
    r"|\band\b"
    r")\s*",
    flags=re.IGNORECASE,
)


# ── Builders ───────────────────────────────────────────────

def build_tfidf():
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )


def build_lr():
    return LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        class_weight="balanced",
    )


def build_svm():
    sgd = SGDClassifier(
        loss="hinge",
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    return CalibratedClassifierCV(sgd, cv=3)


# ── Hybrid helpers ─────────────────────────────────────────

def hybrid_predict(lr, svm, X_vec, classes):
    avg = (lr.predict_proba(X_vec) + svm.predict_proba(X_vec)) / 2
    return classes[np.argmax(avg, axis=1)]


# ── Data helpers ───────────────────────────────────────────

def first_existing_column(df, candidates):
    cols = {str(c).lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    raise ValueError(
        f"Could not find any of: {', '.join(candidates)}. "
        f"Available: {', '.join(map(str, df.columns))}"
    )


def load_dataset():
    df = pd.read_excel(DATASET_PATH)

    text_col      = first_existing_column(df, TEXT_COLUMN_CANDIDATES)
    aspect_col    = first_existing_column(df, ASPECT_COLUMN_CANDIDATES)
    sentiment_col = first_existing_column(df, SENTIMENT_COLUMN_CANDIDATES)

    df = df[[text_col, aspect_col, sentiment_col]].copy()
    df.columns = ["text", "aspect", "sentiment"]

    df = df.dropna(subset=["text", "aspect", "sentiment"]).copy()
    df["text"]      = df["text"].astype(str).str.strip()
    df["aspect"]    = df["aspect"].astype(str).str.lower().str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[(df["text"] != "") & (df["aspect"] != "") & (df["sentiment"] != "")]

    return add_common_training_phrases(df)


def add_common_training_phrases(df):
    extra_rows   = []
    aspect_terms = sorted(set(df["aspect"].tolist()) | {"general"})

    for aspect in aspect_terms:
        terms = GENERAL_TERMS if aspect == "general" else [aspect]
        for sentiment, phrases in SENTIMENT_PHRASES.items():
            for term in terms:
                for phrase in phrases:
                    extra_rows.append({
                        "text":      f"The {term} was {phrase}.",
                        "aspect":    aspect,
                        "sentiment": sentiment,
                    })

    return pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)


def stratify_labels(df):
    combined = df["aspect"] + "|" + df["sentiment"]
    return combined if combined.value_counts().min() >= 2 else df["sentiment"]


# ── Clause / pattern helpers ───────────────────────────────

def split_review_into_clauses(review):
    clauses = CLAUSE_SPLIT_PATTERN.split(str(review))
    return [c.strip() for c in clauses if c.strip()]


def make_aspect_pattern(aspects):
    terms = set(aspects) - {"general"}
    for aspect in list(terms):
        terms.update(aspect.split())
    escaped = sorted(
        (re.escape(t) for t in terms if len(t) > 2),
        key=len, reverse=True
    )
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def has_explicit_aspect(clause, aspect_pattern):
    return bool(aspect_pattern.search(clause))


# ── Prediction (uses saved hybrid) ────────────────────────

def predict_aspect_sentiment_clauses(review, model_path=MODEL_PATH):
    saved          = joblib.load(model_path)
    aspect_pattern = saved["aspect_pattern"]
    classes_a      = saved["aspect_classes"]
    classes_s      = saved["sentiment_classes"]

    clauses = split_review_into_clauses(review)
    if not clauses:
        return []

    aspects    = hybrid_predict(
        saved["aspect_lr"],  saved["aspect_svm"],  
        saved["vectorizer_aspect"].transform(clauses),  classes_a
    )
    sentiments = hybrid_predict(
        saved["sentiment_lr"], saved["sentiment_svm"],
        saved["vectorizer_sentiment"].transform(clauses), classes_s
    )

    results = []
    for clause, aspect, sentiment in zip(clauses, aspects, sentiments):
        if not has_explicit_aspect(clause, aspect_pattern):
            aspect = "general"
        results.append({"clause": clause, "aspect": aspect, "sentiment": sentiment})
    return results


def predict_aspect_sentiment(texts, model_path=MODEL_PATH):
    return [
        {"review": t, "predictions": predict_aspect_sentiment_clauses(t, model_path)}
        for t in texts
    ]


# ── Print helper ───────────────────────────────────────────

def print_results(title, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, zero_division=0))
    return acc


# ── Main ───────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ASPECT-BASED SENTIMENT ANALYSIS")
    print("  LR + SVM (SGD) + HYBRID")
    print("=" * 60)

    df = load_dataset()
    print(f"\nDataset loaded: {len(df)} rows (including synthetic phrases)")

    x_train, x_test, \
    y_aspect_train, y_aspect_test, \
    y_sent_train,   y_sent_test = train_test_split(
        df["text"],
        df["aspect"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=stratify_labels(df),
    )

    # ── TF-IDF (separate for aspect and sentiment) ─────────
    print("\nFitting TF-IDF vectorizers...")
    vec_aspect    = build_tfidf()
    vec_sentiment = build_tfidf()

    X_train_a = vec_aspect.fit_transform(x_train)
    X_test_a  = vec_aspect.transform(x_test)

    X_train_s = vec_sentiment.fit_transform(x_train)
    X_test_s  = vec_sentiment.transform(x_test)

    # ── ASPECT models ──────────────────────────────────────
    print("\nTraining Aspect — Logistic Regression...")
    aspect_lr = build_lr()
    aspect_lr.fit(X_train_a, y_aspect_train)
    aspect_lr_preds = aspect_lr.predict(X_test_a)
    aspect_lr_acc   = print_results("ASPECT — Logistic Regression", y_aspect_test, aspect_lr_preds)

    print("\nTraining Aspect — SVM (SGDClassifier)...")
    aspect_svm = build_svm()
    aspect_svm.fit(X_train_a, y_aspect_train)
    aspect_svm_preds = aspect_svm.predict(X_test_a)
    aspect_svm_acc   = print_results("ASPECT — SVM (SGD)", y_aspect_test, aspect_svm_preds)

    print("\nRunning Aspect — Hybrid...")
    aspect_classes       = aspect_lr.classes_
    aspect_hybrid_preds  = hybrid_predict(aspect_lr, aspect_svm, X_test_a, aspect_classes)
    aspect_hybrid_acc    = print_results("ASPECT — Hybrid (LR + SVM)", y_aspect_test, aspect_hybrid_preds)

    # ── SENTIMENT models ───────────────────────────────────
    print("\nTraining Sentiment — Logistic Regression...")
    sentiment_lr = build_lr()
    sentiment_lr.fit(X_train_s, y_sent_train)
    sentiment_lr_preds = sentiment_lr.predict(X_test_s)
    sentiment_lr_acc   = print_results("SENTIMENT — Logistic Regression", y_sent_test, sentiment_lr_preds)

    print("\nTraining Sentiment — SVM (SGDClassifier)...")
    sentiment_svm = build_svm()
    sentiment_svm.fit(X_train_s, y_sent_train)
    sentiment_svm_preds = sentiment_svm.predict(X_test_s)
    sentiment_svm_acc   = print_results("SENTIMENT — SVM (SGD)", y_sent_test, sentiment_svm_preds)

    print("\nRunning Sentiment — Hybrid...")
    sentiment_classes      = sentiment_lr.classes_
    sentiment_hybrid_preds = hybrid_predict(sentiment_lr, sentiment_svm, X_test_s, sentiment_classes)
    sentiment_hybrid_acc   = print_results("SENTIMENT — Hybrid (LR + SVM)", y_sent_test, sentiment_hybrid_preds)

    # ── Summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ACCURACY SUMMARY")
    print("=" * 60)
    print(f"  ASPECT DETECTION")
    print(f"    Logistic Regression : {aspect_lr_acc*100:.2f}%")
    print(f"    SVM (SGD)           : {aspect_svm_acc*100:.2f}%")
    print(f"    Hybrid (LR + SVM)   : {aspect_hybrid_acc*100:.2f}%")
    print(f"\n  SENTIMENT DETECTION")
    print(f"    Logistic Regression : {sentiment_lr_acc*100:.2f}%")
    print(f"    SVM (SGD)           : {sentiment_svm_acc*100:.2f}%")
    print(f"    Hybrid (LR + SVM)   : {sentiment_hybrid_acc*100:.2f}%")
    print("=" * 60)

    # ── Save ───────────────────────────────────────────────
    aspect_labels = sorted(df["aspect"].unique().tolist())
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "aspect_lr"          : aspect_lr,
        "aspect_svm"         : aspect_svm,
        "sentiment_lr"       : sentiment_lr,
        "sentiment_svm"      : sentiment_svm,
        "vectorizer_aspect"  : vec_aspect,
        "vectorizer_sentiment": vec_sentiment,
        "aspect_classes"     : aspect_classes,
        "sentiment_classes"  : sentiment_classes,
        "aspect_labels"      : aspect_labels,
        "sentiment_labels"   : sorted(df["sentiment"].unique().tolist()),
        "aspect_pattern"     : make_aspect_pattern(aspect_labels),
    }, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH.resolve()}")

    # ── Sample predictions ─────────────────────────────────
    examples = [
        "The acting was amazing but the story was boring.",
        "The cinematography was beautiful, although the music was disappointing.",
        "The direction was fine and the acting was excellent.",
        "The movie was amazing.",
        "The film was nice.",
        "Amazing.",
    ]

    print("\nSample Hybrid Predictions:")
    for result in predict_aspect_sentiment(examples):
        print(f"\nReview: {result['review']}")
        for p in result["predictions"]:
            print(f"  - {p['clause']} => {p['aspect']} — {p['sentiment']}")
        
    # ── Charts ─────────────────────────────────────────────
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_fscore_support

    print("\nGenerating charts...")
    Path("charts").mkdir(exist_ok=True)

    # Chart 1 — Aspect accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    models  = ["LR", "SVM (SGD)", "Hybrid"]
    accs    = [aspect_lr_acc * 100, aspect_svm_acc * 100, aspect_hybrid_acc * 100]
    colors  = ["#378ADD", "#1D9E75", "#D85A30"]
    bars    = ax.bar(models, accs, color=colors, width=0.5, edgecolor="white")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{acc:.2f}%",
            ha="center", va="bottom", fontsize=12, fontweight="bold"
        )

    ax.set_ylim(60, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Aspect Detection — Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("charts/aspect_accuracy_comparison.png", dpi=150)
    plt.close()
    print("  Saved: charts/aspect_accuracy_comparison.png")

    # Chart 2 — Sentiment accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    accs_s  = [sentiment_lr_acc * 100, sentiment_svm_acc * 100, sentiment_hybrid_acc * 100]
    bars    = ax.bar(models, accs_s, color=colors, width=0.5, edgecolor="white")

    for bar, acc in zip(bars, accs_s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{acc:.2f}%",
            ha="center", va="bottom", fontsize=12, fontweight="bold"
        )

    ax.set_ylim(60, 105)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Sentiment Detection — Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("charts/sentiment_detection_accuracy_comparison.png", dpi=150)
    plt.close()
    print("  Saved: charts/sentiment_detection_accuracy_comparison.png")

    # Chart 3 — Aspect F1 per class (Hybrid)
    from sklearn.metrics import classification_report as cr
    report  = cr(
        y_aspect_test, aspect_hybrid_preds,
        output_dict=True, zero_division=0
    )
    labels  = [k for k in report if k not in ("accuracy", "macro avg", "weighted avg")]
    f1s     = [report[l]["f1-score"] * 100 for l in labels]
    sorted_pairs = sorted(zip(f1s, labels), reverse=True)
    f1s, labels  = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.4)))
    bars    = ax.barh(labels, f1s, color="#534AB7", edgecolor="white")
    ax.set_xlim(0, 110)
    ax.set_xlabel("F1-score (%)", fontsize=12)
    ax.set_title("Aspect Detection — F1-score per Class (Hybrid)", fontsize=14, fontweight="bold")

    for bar, val in zip(bars, f1s):
        ax.text(
            val + 1, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=9
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("charts/aspect_f1_per_class.png", dpi=150)
    plt.close()
    print("  Saved: charts/aspect_f1_per_class.png")

    # Chart 4 — Sentiment confusion matrix (Hybrid)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_sent_test, sentiment_hybrid_preds,
        colorbar=False,
        cmap="Greens",
        ax=ax,
    )
    ax.set_title("Sentiment Detection — Confusion Matrix (Hybrid)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/aspect_sentiment_confusion_matrix.png", dpi=150)
    plt.close()
    print("  Saved: charts/aspect_sentiment_confusion_matrix.png")

    print("\nAll aspect charts saved to: charts/")


if __name__ == "__main__":
    main()