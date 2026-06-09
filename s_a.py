from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_fscore_support
import re
from collections import defaultdict

DATASET_PATH = Path(r"D:\sentiment_analysis_ml\sentiment_analysis\IMDB Dataset.csv")
MODEL_PATH = Path("models/imdb_sentiment_model.joblib")
ASPECT_MODEL_PATH = Path("models/aspect_model.joblib")

# ── Aspect Analysis Components ──────────────────────────────
class AspectExtractor:
    """Extract aspects and their associated sentiment"""
    
    ASPECT_KEYWORDS = {
        'acting': ['acting', 'actor', 'actress', 'performance', 'cast', 'played'],
        'plot': ['plot', 'story', 'narrative', 'script', 'screenplay'],
        'direction': ['direction', 'director', 'directed', 'filmmaking'],
        'visuals': ['visual', 'cinematography', 'effects', 'cgi', 'graphics', 'special effects'],
        'sound': ['sound', 'music', 'score', 'audio', 'soundtrack'],
        'pacing': ['pacing', 'rhythm', 'slow', 'fast-paced', 'dragged'],
        'dialogue': ['dialogue', 'dialog', 'lines', 'conversation'],
        'character': ['character', 'protagonist', 'antagonist', 'casting']
    }
    
    @staticmethod
    def extract_aspects(review):
        """Extract aspects mentioned in the review"""
        review_lower = review.lower()
        aspects_found = []
        
        for aspect, keywords in AspectExtractor.ASPECT_KEYWORDS.items():
            if any(keyword in review_lower for keyword in keywords):
                aspects_found.append(aspect)
        
        return aspects_found if aspects_found else ['general']
    
    @staticmethod
    def extract_aspect_sentiment(review, sentiment_model, vectorizer, lr_model, svm_model, classes):
        """Extract sentiment per aspect using contextual clues"""
        aspects = AspectExtractor.extract_aspects(review)
        aspect_sentiments = {}
        
        # Use the hybrid model for overall sentiment
        review_vec = vectorizer.transform([review])
        overall_sentiment = hybrid_predict(lr_model, svm_model, review_vec, classes)[0]
        
        # Simple rule-based aspect sentiment (improved with keyword proximity)
        review_lower = review.lower()
        sentences = re.split(r'[.!?]+', review_lower)
        
        for aspect in aspects:
            aspect_sentiment = overall_sentiment  # default to overall sentiment
            aspect_keywords = AspectExtractor.ASPECT_KEYWORDS.get(aspect, [])
            
            # Look for aspect-specific sentiment in nearby sentences
            for sentence in sentences:
                if any(keyword in sentence for keyword in aspect_keywords):
                    # Check for sentiment indicators
                    positive_words = ['great', 'good', 'excellent', 'amazing', 'brilliant', 'fantastic', 'wonderful']
                    negative_words = ['bad', 'poor', 'terrible', 'awful', 'boring', 'disappointing', 'horrible']
                    
                    if any(word in sentence for word in positive_words):
                        aspect_sentiment = 'positive'
                    elif any(word in sentence for word in negative_words):
                        aspect_sentiment = 'negative'
                    break
            
            aspect_sentiments[aspect] = aspect_sentiment
        
        return aspect_sentiments

# ── Pipelines (Fixed) ──────────────────────────────────────

def build_tfidf(max_features=50000):  # Reduced from 100k to 50k
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max_features,  # Configurable
        min_df=2,
        sublinear_tf=True,  # Added for better scaling
    )

def hybrid_predict_proba(lr_model, svm_model, X_vec):
    """Fixed: Ensure both models output probabilities"""
    lr_probs = lr_model.predict_proba(X_vec)
    svm_probs = svm_model.predict_proba(X_vec)
    
    # Handle potential shape mismatches
    if lr_probs.shape != svm_probs.shape:
        raise ValueError(f"Probability shape mismatch: LR {lr_probs.shape} vs SVM {svm_probs.shape}")
    
    return (lr_probs + svm_probs) / 2

def hybrid_predict(lr_model, svm_model, X_vec, classes):
    avg_probs = hybrid_predict_proba(lr_model, svm_model, X_vec)
    return classes[np.argmax(avg_probs, axis=1)]

def print_results(title, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    return acc

def analyze_aspects(reviews, lr_model, svm_model, vectorizer, classes):
    """Perform aspect-based sentiment analysis on reviews"""
    aspect_results = []
    
    for review in reviews:
        aspects = AspectExtractor.extract_aspect_sentiment(
            review, None, vectorizer, lr_model, svm_model, classes
        )
        aspect_results.append(aspects)
    
    return aspect_results

def main():
    print("=" * 60)
    print("  SENTIMENT & ASPECT ANALYSIS — LR + SVM (SGD) + HYBRID")
    print("=" * 60)

    # Load dataset
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["review", "sentiment"])
    df["sentiment"] = df["sentiment"].str.lower().str.strip()
    
    # Fix: Ensure only binary classes
    df = df[df["sentiment"].isin(["positive", "negative"])]
    print(f"\nDataset loaded: {len(df)} reviews")
    print(f"Classes: {df['sentiment'].unique()}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"],
    )

    # TF-IDF with reduced features
    print("\nFitting TF-IDF vectorizer...")
    vectorizer = build_tfidf(max_features=50000)  # Reduced from 100k
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}")

    # Model 1: Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_model = LogisticRegression(
        max_iter=1000,
        solver='lbfgs',  # Changed from liblinear for better performance
        random_state=42,
        n_jobs=-1,
        C=1.0,  # Added regularization parameter
    )
    lr_model.fit(X_train_vec, y_train)
    lr_preds = lr_model.predict(X_test_vec)
    lr_acc = print_results("LOGISTIC REGRESSION", y_test, lr_preds)

    # Model 2: SVM via LinearSVC (more efficient)
    print("\nTraining SVM (LinearSVC)...")
    svm_base = LinearSVC(
        max_iter=2000,
        random_state=42,
        C=1.0,
        dual='auto'  # Handle sparse matrices better
    )
    svm_model = CalibratedClassifierCV(svm_base, cv=3, method='sigmoid')
    svm_model.fit(X_train_vec, y_train)
    svm_preds = svm_model.predict(X_test_vec)
    svm_acc = print_results("SVM (LinearSVC)", y_test, svm_preds)

    # Hybrid Model
    print("\nRunning Hybrid (Soft Voting)...")
    classes = lr_model.classes_  # Fixed: Now correct
    hybrid_preds = hybrid_predict(lr_model, svm_model, X_test_vec, classes)
    hybrid_acc = print_results("HYBRID (LR + SVM)", y_test, hybrid_preds)

    # Summary
    print("\n" + "=" * 60)
    print("  ACCURACY SUMMARY")
    print("=" * 60)
    print(f"  Logistic Regression : {lr_acc*100:.2f}%")
    print(f"  SVM (LinearSVC)      : {svm_acc*100:.2f}%")
    print(f"  Hybrid (LR + SVM)   : {hybrid_acc*100:.2f}%")
    print("=" * 60)

    # Aspect Analysis Example
    print("\n" + "=" * 60)
    print("  ASPECT-BASED ANALYSIS")
    print("=" * 60)
    
    sample_reviews = [
        "The acting was brilliant, but the plot was predictable and boring.",
        "Great visuals and amazing special effects, though the pacing was too slow.",
        "The director did an excellent job with the character development.",
        "Terrible dialogue and wooden acting ruined an otherwise interesting story."
    ]
    
    for review in sample_reviews:
        aspects = analyze_aspects([review], lr_model, svm_model, vectorizer, classes)[0]
        print(f"\nReview: {review}")
        print(f"Aspect Sentiments:")
        for aspect, sentiment in aspects.items():
            print(f"  - {aspect}: {sentiment.upper()}")

    # Save models
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "lr_model": lr_model,
        "svm_model": svm_model,
        "vectorizer": vectorizer,
        "classes": classes,
    }, MODEL_PATH)
    
    # Save aspect extractor separately
    joblib.dump(AspectExtractor, ASPECT_MODEL_PATH)
    print(f"\nModels saved to: {MODEL_PATH.resolve()} and {ASPECT_MODEL_PATH.resolve()}")

    # Sample predictions with aspects
    def predict_with_aspects(texts):
        vec = vectorizer.transform(texts)
        sentiments = hybrid_predict(lr_model, svm_model, vec, classes)
        aspects_list = analyze_aspects(texts, lr_model, svm_model, vectorizer, classes)
        return sentiments, aspects_list

    test_samples = [
        "The movie was absolutely amazing and fantastic.",
        "The story was boring and the acting was terrible.",
        "It wasn't great but I didn't hate it either.",
    ]
    
    print("\n" + "=" * 60)
    print("  SAMPLE PREDICTIONS WITH ASPECTS")
    print("=" * 60)
    for text in test_samples:
        sent, aspects = predict_with_aspects([text])
        print(f"\nReview: {text}")
        print(f"Overall Sentiment: {sent[0].upper()}")
        print(f"Aspect Details: {aspects[0]}")

    # Visualization (as in your original code)
    print("\nGenerating charts...")
    Path("charts").mkdir(exist_ok=True)

    # Accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ["Logistic\nRegression", "SVM\n(LinearSVC)", "Hybrid\n(LR + SVM)"]
    accs = [lr_acc * 100, svm_acc * 100, hybrid_acc * 100]
    colors = ["#378ADD", "#1D9E75", "#D85A30"]
    bars = ax.bar(models, accs, color=colors, width=0.5, edgecolor="white")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{acc:.2f}%",
            ha="center", va="bottom", fontsize=12, fontweight="bold"
        )

    ax.set_ylim(85, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Sentiment Model — Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("charts/sentiment_accuracy_comparison.png", dpi=150)
    plt.close()
    print("  Saved: charts/sentiment_accuracy_comparison.png")

    # Precision/Recall/F1 for hybrid
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, hybrid_preds, labels=["negative", "positive"]
    )
    x = np.arange(2)
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, precision * 100, width, label="Precision", color="#378ADD")
    ax.bar(x, recall * 100, width, label="Recall", color="#1D9E75")
    ax.bar(x + width, f1 * 100, width, label="F1-score", color="#D85A30")

    ax.set_xticks(x)
    ax.set_xticklabels(["Negative", "Positive"], fontsize=12)
    ax.set_ylim(80, 100)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Hybrid Model — Precision / Recall / F1", fontsize=14, fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("charts/sentiment_precision_recall_f1.png", dpi=150)
    plt.close()
    print("  Saved: charts/sentiment_precision_recall_f1.png")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, hybrid_preds,
        display_labels=["Negative", "Positive"],
        colorbar=False,
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Hybrid Model — Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/sentiment_confusion_matrix.png", dpi=150)
    plt.close()
    print("  Saved: charts/sentiment_confusion_matrix.png")

    # Aspect distribution chart
    all_aspects = []
    for review in df["review"].sample(min(1000, len(df))):
        aspects = AspectExtractor.extract_aspects(review)
        all_aspects.extend(aspects)
    
    aspect_counts = pd.Series(all_aspects).value_counts()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    aspect_counts.plot(kind='barh', ax=ax, color='#378ADD')
    ax.set_xlabel("Frequency", fontsize=12)
    ax.set_ylabel("Aspect Category", fontsize=12)
    ax.set_title("Aspect Distribution in Movie Reviews", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/aspect_distribution.png", dpi=150)
    plt.close()
    print("  Saved: charts/aspect_distribution.png")

    print("\nAll charts saved to: charts/")
    print("\n✅ Sentiment and Aspect Analysis pipeline completed successfully!")

if __name__ == "__main__":
    main()