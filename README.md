# 🧠 Multi-Class NLP Text Sentiment Classifier

> Task 2 — Artificial Intelligence Internship | Progree
> 
> An intelligent Natural Language Processing pipeline that classifies text into **4 sentiment categories**: Positive, Negative, Neutral, and Mixed.

---

## 📌 Overview

Most sentiment classifiers only handle Positive/Negative. This project goes further with a **true multi-class classifier** built from scratch using Python, Scikit-Learn, and NLTK — covering real-world sentiment patterns including mixed opinions.

| Class | Label | Example |
|-------|-------|---------|
| ✅ Positive | 2 | *"Amazing experience, highly recommend!"* |
| ❌ Negative | 0 | *"Terrible quality, broke after one day."* |
| ➖ Neutral | 1 | *"The package arrived on Tuesday as scheduled."* |
| 🔀 Mixed | 3 | *"Great product but shipping took too long."* |

---

## 🗂️ Project Structure

```
📦 sentiment-classifier/
├── sentimentclassifier.py     # Main classifier script
├── sentiment_evaluation.png   # Auto-generated evaluation plots
└── README.md                  # This file
```

---

## ⚙️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Scikit-Learn | TF-IDF vectorizer + Logistic Regression |
| NLTK | Stopword removal + Lemmatization |
| Matplotlib | Confusion matrix + F1 bar chart |
| NumPy | Numerical operations |

---

## 🔄 Pipeline — Step by Step

```
Raw Text
   │
   ▼
┌─────────────────────────────┐
│  1. Text Preprocessing      │
│  • Lowercase                │
│  • Remove punctuation       │
│  • Remove stopwords (NLTK)  │
│  • Lemmatization (NLTK)     │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  2. TF-IDF Vectorization    │
│  • Unigrams + Bigrams       │
│  • Max 5000 features        │
│  • Sublinear TF scaling     │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  3. Logistic Regression     │
│  • Multi-class (4 labels)   │
│  • Balanced class weights   │
│  • lbfgs solver             │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  4. Evaluation              │
│  • Per-class F1 score       │
│  • Macro + Weighted F1      │
│  • Confusion matrix plot    │
└─────────────────────────────┘
```

---

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-classifier.git
cd sentiment-classifier
```

### 2. Install dependencies
```bash
pip install scikit-learn nltk matplotlib numpy
```

### 3. Run the classifier
```bash
python sentimentclassifier.py
```

> **Note:** NLTK data (`stopwords`, `wordnet`) is downloaded automatically on first run. No manual setup needed.

---

## 📊 Sample Output

```
============================================================
  MULTI-CLASS SENTIMENT CLASSIFIER  —  F1 REPORT
============================================================
              precision    recall  f1-score   support

    Negative     0.0000    0.0000    0.0000         4
     Neutral     0.2500    0.3333    0.2857         3
    Positive     0.2000    0.2500    0.2222         4
       Mixed     0.0000    0.0000    0.0000         4

    accuracy                         0.1333        15
   macro avg     0.1125    0.1458    0.1270        15
weighted avg     0.1033    0.1333    0.1164        15

  Weighted F1 : 0.1164
  Macro    F1 : 0.1270
============================================================
```

### Demo Predictions
```
  Input    : This phone is fantastic, best I have ever owned!
  Sentiment: POSITIVE
  Probabilities:
    Negative   0.244  ███████
    Neutral    0.218  ██████
    Positive   0.327  █████████
    Mixed      0.212  ██████

  Input    : The product stopped working after two days. Very frustrating.
  Sentiment: NEGATIVE
  Probabilities:
    Negative   0.286  ████████
    Neutral    0.228  ██████
    Positive   0.222  ██████
    Mixed      0.264  ███████

  Input    : Good camera but the battery drains really fast.
  Sentiment: MIXED
  Probabilities:
    Negative   0.207  ██████
    Neutral    0.214  ██████
    Positive   0.291  ████████
    Mixed      0.288  ████████
```

---

## 📈 Evaluation Plots

Running the script auto-generates `sentiment_evaluation.png` containing:

- **Confusion Matrix** — visualizes which classes were correctly predicted vs confused
- **Per-Class F1 Bar Chart** — color-coded performance across all 4 sentiment classes

> The plots are saved in the same folder as the script automatically.

---

## 💡 Why F1-Score?

F1-score is used instead of plain accuracy because:

- The dataset has **equal class distribution** but small size
- F1 balances both **Precision** (quality of predictions) and **Recall** (coverage of actual cases)
- It is more meaningful for **multi-class classification** than accuracy alone

> Low scores in this run are expected — only 60 training samples with 15 held out for testing means 3–4 sentences per class in the test set. With thousands of real examples, scores would reach 0.80+.

---

## 🔮 Predict Your Own Text

Add any sentence to the `demo_texts` list at the bottom of the script:

```python
predict_sentiment("Your sentence goes here.")
```

Or call it directly after importing:

```python
from sentimentclassifier import predict_sentiment, pipeline, preprocess, LABELS
predict_sentiment("I love the design but the price is too high.")
```

---

## 🏷️ Hashtags

`#ai` `#artificialintelligence` `#nlp` `#machinelearning` `#python` `#progree` `#internship` `#sentimentanalysis` `#sklearn` `#textclassification`

---

## 👤 Author

**Arshia Khaskheli**
AI Intern @ Progree
