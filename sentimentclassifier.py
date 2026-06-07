"""
Task 2: Intelligent Multi-Class Natural Language Text Sentiment Classifier
- Multi-class classification: Positive, Negative, Neutral, Mixed
- Preprocessing: stopword removal + lemmatization
- Vectorization: TF-IDF
- Model: Logistic Regression (Scikit-Learn)
- Evaluation: F1-score matrix (per-class + weighted)
"""

import re
import os
import nltk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Auto-download NLTK data (runs once) ──────────────────────────────────────
for _pkg in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# ── 1. Dataset ────────────────────────────────────────────────────────────────
LABELS = {0: "Negative", 1: "Neutral", 2: "Positive", 3: "Mixed"}

RAW_DATA = [
    # Positive
    ("I absolutely love this product! It exceeded all my expectations.", 2),
    ("Amazing experience, highly recommend to everyone!", 2),
    ("The customer service was fantastic and very helpful.", 2),
    ("Best purchase I have ever made. Works perfectly.", 2),
    ("Brilliant quality, fast delivery, very happy customer.", 2),
    ("This is outstanding! I am thrilled with the results.", 2),
    ("Wonderful app, smooth and intuitive interface.", 2),
    ("Superb performance and excellent build quality.", 2),
    ("Delighted with the service, will definitely come back.", 2),
    ("Incredible value for money, truly impressive.", 2),
    ("Very satisfied, the team went above and beyond.", 2),
    ("Five stars! Exactly what I was looking for.", 2),
    ("The product is great and shipping was super fast.", 2),
    ("Loving every feature, this makes my life easier.", 2),
    ("Top-notch quality. I am so happy with this.", 2),
    # Negative
    ("This is the worst product I have ever bought.", 0),
    ("Terrible quality, broke after one day.", 0),
    ("Complete waste of money. Do not buy this.", 0),
    ("Customer support was rude and unhelpful.", 0),
    ("Very disappointed. Nothing as described.", 0),
    ("Awful experience, would not recommend to anyone.", 0),
    ("Poor build quality, feels very cheap.", 0),
    ("Delivery took forever and item arrived damaged.", 0),
    ("Absolutely horrible. Regret this purchase.", 0),
    ("Defective product and no refund offered.", 0),
    ("Unacceptable performance. Crashes constantly.", 0),
    ("Disgusting packaging and broken items inside.", 0),
    ("The instructions are useless and confusing.", 0),
    ("Scam product. Nothing like the advertised photo.", 0),
    ("Returned immediately. Total garbage.", 0),
    # Neutral
    ("The package arrived on Tuesday as scheduled.", 1),
    ("The product is standard, nothing special about it.", 1),
    ("It functions as described in the manual.", 1),
    ("The item is average, meets basic requirements.", 1),
    ("Shipping took the usual number of days.", 1),
    ("Product is okay, neither great nor bad.", 1),
    ("The color is as shown in the picture.", 1),
    ("It works fine for the intended purpose.", 1),
    ("Received the order. It is what it is.", 1),
    ("The app loads and performs basic tasks.", 1),
    ("No complaints but no praise either.", 1),
    ("Does the job, nothing more to add.", 1),
    ("Item is as expected based on the description.", 1),
    ("Average product at a typical price point.", 1),
    ("The device powers on and runs standard functions.", 1),
    # Mixed
    ("Great product but shipping took too long.", 3),
    ("Love the design, however the battery life is poor.", 3),
    ("Good quality but the price is a bit high.", 3),
    ("Fast delivery but the item was slightly damaged.", 3),
    ("Works well overall, although setup was frustrating.", 3),
    ("The features are impressive but support is lacking.", 3),
    ("Nice look and feel, but crashes occasionally.", 3),
    ("Mostly happy with it, wish the screen was brighter.", 3),
    ("Excellent hardware, but the software needs work.", 3),
    ("Good value for money, though instructions unclear.", 3),
    ("I like the concept but execution needs improvement.", 3),
    ("Comfortable to use, but runs hot after a while.", 3),
    ("Looks great in photos but smaller than expected.", 3),
    ("The product itself is solid, packaging was poor.", 3),
    ("Generally satisfied but a few minor issues remain.", 3),
]

texts  = [d[0] for d in RAW_DATA]
labels = [d[1] for d in RAW_DATA]

# ── 2. Text Preprocessing ─────────────────────────────────────────────────────
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

processed_texts = [preprocess(t) for t in texts]

# ── 3. Train / Test Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    processed_texts, labels, test_size=0.25, random_state=42, stratify=labels
)

# ── 4. Pipeline: TF-IDF + Logistic Regression ────────────────────────────────
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=1.0,
        solver="lbfgs",
    )),
])

pipeline.fit(X_train, y_train)

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
target_names = [LABELS[i] for i in sorted(LABELS)]

report = classification_report(y_test, y_pred, target_names=target_names, digits=4)
weighted_f1 = f1_score(y_test, y_pred, average="weighted")
macro_f1    = f1_score(y_test, y_pred, average="macro")

print("=" * 60)
print("  MULTI-CLASS SENTIMENT CLASSIFIER  —  F1 REPORT")
print("=" * 60)
print(report)
print(f"  Weighted F1 : {weighted_f1:.4f}")
print(f"  Macro    F1 : {macro_f1:.4f}")
print("=" * 60)

# ── 6. Save Confusion Matrix + F1 Bar Chart ───────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=sorted(LABELS))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0f0f1a")

ax1 = axes[0]
ax1.set_facecolor("#0f0f1a")
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(ax=ax1, colorbar=False, cmap="YlOrRd")
ax1.set_title("Confusion Matrix", color="white", fontsize=13, pad=10)
ax1.tick_params(colors="white")
ax1.xaxis.label.set_color("white")
ax1.yaxis.label.set_color("white")
for spine in ax1.spines.values():
    spine.set_edgecolor("#333")
plt.setp(ax1.get_xticklabels(), color="white", fontsize=9)
plt.setp(ax1.get_yticklabels(), color="white", fontsize=9)
disp.im_.set_clim(0, max(cm.max(), 1))

ax2 = axes[1]
ax2.set_facecolor("#0f0f1a")
per_class_f1 = f1_score(y_test, y_pred, average=None, labels=sorted(LABELS))
colors = ["#ff4d6d", "#adb5bd", "#52b788", "#f4a261"]
bars = ax2.bar(target_names, per_class_f1, color=colors, width=0.5, edgecolor="#222")
ax2.set_ylim(0, 1.1)
ax2.set_title("Per-Class F1 Score", color="white", fontsize=13, pad=10)
ax2.tick_params(colors="white")
ax2.spines["bottom"].set_color("#444")
ax2.spines["left"].set_color("#444")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
plt.setp(ax2.get_xticklabels(), color="white", fontsize=10)
plt.setp(ax2.get_yticklabels(), color="white")
for bar, val in zip(bars, per_class_f1):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             val + 0.03, f"{val:.2f}",
             ha="center", va="bottom", color="white", fontsize=11, fontweight="bold")

fig.suptitle("NLP Multi-Class Sentiment Classifier — Evaluation",
             color="white", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()

# Save to same folder as this script (works on Windows, Mac, Linux)
save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sentiment_evaluation.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print(f"\nPlot saved → {save_path}")

# ── 7. Prediction Function ────────────────────────────────────────────────────
def predict_sentiment(text: str):
    processed = preprocess(text)
    probs = pipeline.predict_proba([processed])[0]
    pred  = pipeline.predict([processed])[0]
    print(f"\n  Input    : {text}")
    print(f"  Sentiment: {LABELS[pred].upper()}")
    print("  Probabilities:")
    for idx, label in LABELS.items():
        bar = "█" * int(probs[idx] * 30)
        print(f"    {label:10s} {probs[idx]:.3f}  {bar}")

# ── 8. Demo Predictions ───────────────────────────────────────────────────────
print("\n── DEMO PREDICTIONS ──────────────────────────────────────")
for t in [
    "This phone is fantastic, best I have ever owned!",
    "The product stopped working after two days. Very frustrating.",
    "It arrived on time and does what it says.",
    "Good camera but the battery drains really fast.",
]:
    predict_sentiment(t)

print("\n✓ All done.")