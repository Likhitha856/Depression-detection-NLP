"""
train_model.py
==============
Memory-efficient version — keeps TF-IDF matrix SPARSE throughout.
Never calls .toarray() on the full 419k x 5000 matrix.
Aggregates per user directly from sparse rows.
"""

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
import scipy.sparse as sp

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)

warnings.filterwarnings("ignore")

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV  = os.path.join(BASE_DIR, "prepared_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODELS_DIR, "depression_model.pkl")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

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
#  TEXT PREPROCESSING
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


# ══════════════════════════════════════════════════════════════════════════════
#  SENTIMENT
# ══════════════════════════════════════════════════════════════════════════════

def get_sentiment(text) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}
    try:
        s = sid.polarity_scores(text)
        return {"pos": s["pos"], "neg": s["neg"],
                "neu": s["neu"], "compound": s["compound"]}
    except Exception:
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}


# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORAL FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def compute_temporal_features(compounds: np.ndarray) -> np.ndarray:
    """Returns [avg_sentiment, variance, negative_ratio, freq, trend]"""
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
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Depression Detection — Model Training")
    print("=" * 60)

    # ── 1. Load CSV ────────────────────────────────────────────────────────────
    if not os.path.isfile(INPUT_CSV):
        raise FileNotFoundError(f"Run dataset_preparation.py first.\n  {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().isin({"", "[deleted]", "[removed]"})]
    df.reset_index(drop=True, inplace=True)
    print(f"\nLoaded {len(df)} posts from {df['user_id'].nunique()} users.")

    # ── 2. Preprocess text ────────────────────────────────────────────────────
    print("\nPreprocessing text …")
    tqdm.pandas(desc="  clean_text")
    df["clean_text"] = df["text"].progress_apply(preprocess_text)

    # ── 3. VADER sentiment ────────────────────────────────────────────────────
    print("Computing VADER sentiment …")
    tqdm.pandas(desc="  sentiment")
    sent_df = df["text"].progress_apply(lambda t: pd.Series(get_sentiment(t)))
    df = pd.concat([df, sent_df], axis=1)

    # ── 4. TF-IDF — keep SPARSE, never call .toarray() on full matrix ─────────
    print("Fitting TF-IDF vectorizer …")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                            stop_words="english", dtype=np.float32)
    # sparse matrix: shape (419186, 5000)  ~  only ~50 MB in sparse format
    tfidf_sparse = tfidf.fit_transform(df["clean_text"])
    n_tfidf      = tfidf_sparse.shape[1]
    joblib.dump(tfidf, TFIDF_PATH)
    print(f"  → Vectorizer saved: {TFIDF_PATH}")
    print(f"  → Sparse TF-IDF shape: {tfidf_sparse.shape}  "
          f"(nnz={tfidf_sparse.nnz:,})")

    # ── 5. User-level aggregation — sparse slice per user ─────────────────────
    print("\nAggregating features at user level …")

    # Build an index map: user_id → list of row indices in df
    df["_row"] = np.arange(len(df))
    user_row_map = df.groupby("user_id")["_row"].apply(list).to_dict()
    user_labels  = df.groupby("user_id")["label"].first().to_dict()

    sentiment_cols = ["pos", "neg", "neu", "compound"]
    sent_arr       = df[sentiment_cols].values.astype(np.float32)  # (N, 4)

    X_rows = []
    y_rows = []

    for uid, row_indices in tqdm(user_row_map.items(), desc="  users"):
        idx   = np.array(row_indices, dtype=int)
        label = int(user_labels[uid])

        # Mean TF-IDF over user's posts — sparse slice then mean (stays float32)
        user_tfidf_sparse = tfidf_sparse[idx]          # (k, 5000) sparse
        mean_tfidf        = np.asarray(
            user_tfidf_sparse.mean(axis=0)             # (1, 5000)
        ).flatten().astype(np.float32)                 # (5000,)

        # Mean sentiment
        mean_sent = sent_arr[idx].mean(axis=0)         # (4,)

        # Temporal features
        compounds = sent_arr[idx, 3]                   # compound column
        temporal  = compute_temporal_features(compounds)  # (5,)

        # Concatenate: 5000 + 4 + 5 = 5009 features
        row = np.concatenate([mean_tfidf, mean_sent, temporal])
        X_rows.append(row)
        y_rows.append(label)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows, dtype=int)

    print(f"\nFinal feature matrix: {X.shape}")
    print(f"Classes — 0 (control): {(y==0).sum()}  |  1 (depressed): {(y==1).sum()}")

    # ── 6. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── 7. Train ───────────────────────────────────────────────────────────────
    print("\nTraining RandomForestClassifier (200 trees) …")
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── 8. Evaluate ────────────────────────────────────────────────────────────
    y_pred = clf.predict(X_test)
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Control", "Depressed"],
                                zero_division=0))

    # ── 9. Save model ──────────────────────────────────────────────────────────
    clf.feature_names_ = (
        [f"tfidf_{i}" for i in range(n_tfidf)]
        + ["mean_pos", "mean_neg", "mean_neu", "mean_compound"]
        + ["avg_sentiment", "sentiment_variance", "negative_ratio",
           "posting_frequency", "sentiment_trend"]
    )
    clf.n_tfidf_feats_ = n_tfidf
    joblib.dump(clf, MODEL_PATH)
    print(f"\n✓ Model saved: {MODEL_PATH}")
    print("Training complete ✓")


if __name__ == "__main__":
    main()
