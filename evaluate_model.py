"""
evaluate_model.py
=================
Memory-efficient evaluation — keeps TF-IDF sparse, never calls .toarray()
on the full matrix. Mirrors the exact pipeline used in train_model.py.

Run AFTER train_model.py.
"""

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

warnings.filterwarnings("ignore")

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV  = os.path.join(BASE_DIR, "prepared_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "depression_model.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

NEGATION_WORDS = {
    "not", "no", "never", "nor", "neither", "without", "hardly",
    "barely", "scarcely", "nobody", "nothing", "nowhere", "none",
    "cannot", "won't", "wouldn't", "shouldn't", "couldn't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't"
}
EMPTY_MARKERS = {"[deleted]", "[removed]"}
STOP_WORDS    = set(stopwords.words("english")) - NEGATION_WORDS
lemmatizer    = WordNetLemmatizer()
sid           = SentimentIntensityAnalyzer()


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS  (identical to train_model.py)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if text in EMPTY_MARKERS or not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in STOP_WORDS or w in NEGATION_WORDS]
    return " ".join(tokens)


def get_sentiment(text) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}
    try:
        s = sid.polarity_scores(text)
        return {"pos": s["pos"], "neg": s["neg"],
                "neu": s["neu"], "compound": s["compound"]}
    except Exception:
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}


def compute_temporal_features(compounds: np.ndarray) -> np.ndarray:
    compounds = compounds.astype(float)
    avg       = float(np.mean(compounds))
    var       = float(np.var(compounds)) if len(compounds) > 1 else 0.0
    neg_ratio = float(np.mean(compounds < -0.05))
    freq      = float(len(compounds))
    if len(compounds) > 1:
        x = np.arange(len(compounds), dtype=float)
        slope, *_ = stats.linregress(x, compounds)
        trend = float(slope)
    else:
        trend = 0.0
    return np.array([avg, var, neg_ratio, freq, trend], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE BUILDER  (sparse — no .toarray() on full matrix)
# ══════════════════════════════════════════════════════════════════════════════

def build_user_features(df: pd.DataFrame, tfidf, clf):
    """
    Rebuilds the exact same feature matrix as train_model.py.
    Stays sparse throughout to avoid out-of-memory errors.
    Returns (X, y) as numpy arrays.
    """
    # 1. Preprocess
    tqdm.pandas(desc="  clean_text")
    df["clean_text"] = df["text"].progress_apply(preprocess_text)

    # 2. Sentiment
    tqdm.pandas(desc="  sentiment")
    sent_df = df["text"].progress_apply(lambda t: pd.Series(get_sentiment(t)))
    df = pd.concat([df, sent_df], axis=1)

    # 3. TF-IDF — transform only, keep sparse
    print("  Transforming TF-IDF (sparse) …")
    tfidf_sparse = tfidf.transform(df["clean_text"])   # sparse (N, 5000)
    n_tfidf      = tfidf_sparse.shape[1]
    print(f"  → Sparse shape: {tfidf_sparse.shape}  nnz={tfidf_sparse.nnz:,}")

    # 4. User-level aggregation — slice sparse rows per user
    sentiment_cols = ["pos", "neg", "neu", "compound"]
    sent_arr       = df[sentiment_cols].values.astype(np.float32)

    df["_row"]   = np.arange(len(df))
    user_row_map = df.groupby("user_id")["_row"].apply(list).to_dict()
    user_labels  = df.groupby("user_id")["label"].first().to_dict()

    X_rows, y_rows = [], []

    for uid, row_indices in tqdm(user_row_map.items(), desc="  aggregating"):
        idx   = np.array(row_indices, dtype=int)
        label = int(user_labels[uid])

        # Mean TF-IDF over user's posts (sparse slice → mean → dense 1D)
        mean_tfidf = np.asarray(
            tfidf_sparse[idx].mean(axis=0)
        ).flatten().astype(np.float32)

        mean_sent = sent_arr[idx].mean(axis=0)
        temporal  = compute_temporal_features(sent_arr[idx, 3])

        X_rows.append(np.concatenate([mean_tfidf, mean_sent, temporal]))
        y_rows.append(label)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows, dtype=int)

    # 5. Align feature count to what the trained model expects
    expected = len(clf.feature_names_) if hasattr(clf, "feature_names_") else X.shape[1]
    if X.shape[1] < expected:
        X = np.pad(X, ((0, 0), (0, expected - X.shape[1])))
    elif X.shape[1] > expected:
        X = X[:, :expected]

    return X, y


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Depression Detection — Model Evaluation")
    print("=" * 60)

    # ── Check files ────────────────────────────────────────────────────────────
    for path, name in [(MODEL_PATH, "depression_model.pkl"),
                       (TFIDF_PATH, "tfidf_vectorizer.pkl"),
                       (INPUT_CSV,  "prepared_dataset.csv")]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} not found:\n  {path}")

    # ── Load ───────────────────────────────────────────────────────────────────
    clf   = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)

    df = pd.read_csv(INPUT_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().isin({"", "[deleted]", "[removed]"})]
    df.reset_index(drop=True, inplace=True)
    print(f"Loaded {len(df)} posts from {df['user_id'].nunique()} users.\n")

    # ── Build features ─────────────────────────────────────────────────────────
    print("Rebuilding features (sparse pipeline) …")
    X, y = build_user_features(df, tfidf, clf)
    print(f"\nUser feature matrix: {X.shape}")

    # ── Reproduce exact same train/test split as training ─────────────────────
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Test set size: {len(X_test)} users\n")

    # ── Predict ────────────────────────────────────────────────────────────────
    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # ── Metrics ────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    try:
        print(f"  ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
    except Exception:
        pass

    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Control", "Depressed"],
                                zero_division=0))

    # ── ROC curve ──────────────────────────────────────────────────────────────
    try:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)

        plt.figure(figsize=(7, 5))
        plt.plot(fpr, tpr, color="steelblue", lw=2,
                 label=f"ROC (AUC = {auc:.2f})")
        plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1)
        plt.fill_between(fpr, tpr, alpha=0.08, color="steelblue")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve — Depression Detection")
        plt.legend(loc="lower right")
        plt.tight_layout()

        out = os.path.join(BASE_DIR, "roc_curve.png")
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"\n✓ ROC curve saved: {out}")
    except Exception as e:
        print(f"\n  [WARN] Could not plot ROC curve: {e}")

    print("\nEvaluation complete ✓")


if __name__ == "__main__":
    main()
