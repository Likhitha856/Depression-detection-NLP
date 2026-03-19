"""
evaluate_model.py — Updated for Ensemble Model
================================================
Loads the saved XGB+LGB+RF ensemble, rebuilds features
using the exact same pipeline as train_model.py, evaluates
on the held-out test set, and saves:
  - roc_curve.png
  - confusion_matrix.png
  - feature_importance.png
  - evaluation_report.txt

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
import matplotlib.colors as mcolors
from tqdm import tqdm
from scipy import stats

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
import textstat

warnings.filterwarnings("ignore")

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV      = os.path.join(BASE_DIR, "prepared_dataset.csv")
MODEL_PATH     = os.path.join(BASE_DIR, "models", "depression_model.pkl")
TFIDF_PATH     = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "threshold.pkl")
SCALER_PATH    = os.path.join(BASE_DIR, "models", "scaler.pkl")
IMPUTER_PATH   = os.path.join(BASE_DIR, "models", "imputer.pkl")

# ── NLP setup ─────────────────────────────────────────────────────────────────
NEGATION_WORDS = {
    "not", "no", "never", "nor", "neither", "without", "hardly",
    "barely", "scarcely", "nobody", "nothing", "nowhere", "none",
    "cannot", "won't", "wouldn't", "shouldn't", "couldn't",
    "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't"
}
EMPTY_MARKERS  = {"[deleted]", "[removed]"}
STOP_WORDS     = set(stopwords.words("english")) - NEGATION_WORDS
lemmatizer     = WordNetLemmatizer()
sid            = SentimentIntensityAnalyzer()

ABSOLUTIST_WORDS = {
    "always", "never", "nothing", "everything", "everyone", "nobody",
    "completely", "absolutely", "totally", "entirely", "forever",
    "impossible", "certain", "definitely", "must", "all", "every",
    "none", "no one", "constant", "constantly"
}
FIRST_PERSON_SINGULAR = {"i", "me", "my", "mine", "myself"}
FIRST_PERSON_PLURAL   = {"we", "us", "our", "ours", "ourselves"}
COGNITIVE_DISTORTION  = {
    "worthless", "useless", "hopeless", "helpless", "stupid", "idiot",
    "pathetic", "failure", "loser", "burden", "weak", "broken",
    "damaged", "ruined", "destroyed", "empty", "hollow", "numb",
    "pointless", "meaningless", "exhausted", "drained", "overwhelmed"
}
DEPRESSION_PHRASES = [
    "want to die", "wanna die", "wana die", "kill myself",
    "end my life", "end it all", "no reason to live",
    "don't want to live", "tired of living", "sick of life",
    "can't go on", "give up", "giving up", "no hope",
    "no point", "what's the point", "whats the point",
    "nobody cares", "no one cares", "all alone", "feel empty",
    "feel nothing", "feel numb", "hate myself", "hate my life",
    "can't sleep", "cant sleep", "can't eat", "lost interest",
    "don't care anymore", "feel worthless", "feel hopeless",
    "feel useless", "feel broken", "feel invisible",
    "disappear forever", "not worth it", "better off dead",
    "better off without me", "world without me",
]
POSITIVE_EMOTION  = {
    "happy", "happiness", "joy", "joyful", "excited", "excitement",
    "love", "loved", "wonderful", "amazing", "great", "good",
    "grateful", "thankful", "blessed", "proud", "motivated",
    "hope", "hopeful", "optimistic", "positive", "better",
    "improve", "improving", "progress", "succeed", "success",
    "laugh", "laughing", "smile", "smiling", "fun", "enjoy"
}
ISOLATION_WORDS = {
    "alone", "lonely", "isolated", "isolating", "isolation",
    "nobody", "no one", "friendless", "abandoned", "rejected",
    "unwanted", "invisible", "ignored", "excluded", "withdrawn"
}
SOMATIC_WORDS = {
    "insomnia", "sleep", "tired", "fatigue", "exhausted", "weak",
    "appetite", "eating", "weight", "pain", "ache", "headache",
    "nausea", "sick", "ill", "unwell", "body", "physical"
}


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION (identical to train_model.py)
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


def extract_linguistic_features(text) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {k: 0.0 for k in [
            "absolutist_ratio", "first_person_singular_ratio",
            "first_person_plural_ratio", "cognitive_distortion_ratio",
            "positive_emotion_ratio", "isolation_ratio", "somatic_ratio",
            "depression_phrase_count", "avg_word_length", "type_token_ratio",
            "caps_ratio", "punct_density", "exclamation_ratio",
            "question_ratio", "text_length", "sentence_count",
            "avg_sentence_length", "readability_score",
            "neg_pos_ratio", "lexical_density"
        ]}
    raw   = text.strip()
    lower = raw.lower()
    clean = re.sub(r"[^a-z\s]", " ", lower)
    words = clean.split()
    n     = max(len(words), 1)

    absolutist_ratio        = sum(1 for w in words if w in ABSOLUTIST_WORDS) / n
    first_person_sing_ratio = sum(1 for w in words if w in FIRST_PERSON_SINGULAR) / n
    first_person_plur_ratio = sum(1 for w in words if w in FIRST_PERSON_PLURAL) / n
    cognitive_dist_ratio    = sum(1 for w in words if w in COGNITIVE_DISTORTION) / n
    positive_emotion_ratio  = sum(1 for w in words if w in POSITIVE_EMOTION) / n
    isolation_ratio         = sum(1 for w in words if w in ISOLATION_WORDS) / n
    somatic_ratio           = sum(1 for w in words if w in SOMATIC_WORDS) / n
    phrase_count            = sum(1 for p in DEPRESSION_PHRASES if p in lower)
    avg_word_length         = float(np.mean([len(w) for w in words])) if words else 0.0
    type_token              = len(set(words)) / n
    caps_ratio              = sum(1 for c in raw if c.isupper()) / max(len(raw), 1)
    punct_density           = sum(1 for c in raw if c in ".,!?;:") / max(len(raw), 1)
    exclaim_ratio           = raw.count("!") / max(len(raw), 1)
    question_ratio          = raw.count("?") / max(len(raw), 1)
    text_length             = float(len(words))
    sentences               = [s.strip() for s in re.split(r'[.!?]+', raw) if s.strip()]
    sent_count              = max(len(sentences), 1)
    avg_sent_len            = n / sent_count
    try:
        readability = textstat.flesch_reading_ease(raw)
        if readability is None or np.isnan(readability) or np.isinf(readability):
            readability = 50.0
        readability = float(np.clip(readability, -100, 100))
    except Exception:
        readability = 50.0
    neg_count       = sum(1 for w in words if w in COGNITIVE_DISTORTION or w in ISOLATION_WORDS)
    pos_count       = sum(1 for w in words if w in POSITIVE_EMOTION)
    neg_pos_ratio   = neg_count / max(pos_count, 1)
    content_words   = [w for w in words if w not in STOP_WORDS]
    lexical_density = len(content_words) / n

    result = {
        "absolutist_ratio":            absolutist_ratio,
        "first_person_singular_ratio": first_person_sing_ratio,
        "first_person_plural_ratio":   first_person_plur_ratio,
        "cognitive_distortion_ratio":  cognitive_dist_ratio,
        "positive_emotion_ratio":      positive_emotion_ratio,
        "isolation_ratio":             isolation_ratio,
        "somatic_ratio":               somatic_ratio,
        "depression_phrase_count":     float(phrase_count),
        "avg_word_length":             avg_word_length,
        "type_token_ratio":            type_token,
        "caps_ratio":                  caps_ratio,
        "punct_density":               punct_density,
        "exclamation_ratio":           exclaim_ratio,
        "question_ratio":              question_ratio,
        "text_length":                 text_length,
        "sentence_count":              float(sent_count),
        "avg_sentence_length":         avg_sent_len,
        "readability_score":           readability,
        "neg_pos_ratio":               neg_pos_ratio,
        "lexical_density":             lexical_density,
    }
    return {k: (0.0 if (v is None or np.isnan(v) or np.isinf(v)) else v)
            for k, v in result.items()}


def compute_temporal_features(compounds: np.ndarray,
                               ling_features: pd.DataFrame) -> np.ndarray:
    arr = compounds.astype(float)
    avg_sentiment      = float(np.mean(arr))
    sentiment_variance = float(np.var(arr))    if len(arr) > 1 else 0.0
    sentiment_std      = float(np.std(arr))    if len(arr) > 1 else 0.0
    negative_ratio     = float(np.mean(arr < -0.05))
    strong_neg_ratio   = float(np.mean(arr < -0.3))
    very_strong_neg    = float(np.mean(arr < -0.6))
    positive_ratio     = float(np.mean(arr > 0.05))
    posting_frequency  = float(len(arr))
    if len(arr) > 1:
        x = np.arange(len(arr), dtype=float)
        slope, _, r, *_ = stats.linregress(x, arr)
        sentiment_trend  = float(slope)
        trend_confidence = float(abs(r))
    else:
        sentiment_trend = trend_confidence = 0.0
    worsening = 0.0
    if len(arr) > 2:
        half = len(arr) // 2
        worsening = float(np.mean(arr[:half]) - np.mean(arr[half:]))
    neg_runs = cur = 0
    for v in arr:
        if v < -0.05:
            cur += 1
            neg_runs = max(neg_runs, cur)
        else:
            cur = 0
    LING_COLS = list(ling_features.columns)
    return np.array([
        avg_sentiment, sentiment_variance, sentiment_std,
        negative_ratio, strong_neg_ratio, very_strong_neg,
        positive_ratio, posting_frequency,
        sentiment_trend, trend_confidence, worsening, float(neg_runs),
        float(ling_features["absolutist_ratio"].mean()),
        float(ling_features["first_person_singular_ratio"].mean()),
        float(ling_features["cognitive_distortion_ratio"].mean()),
        float(ling_features["positive_emotion_ratio"].mean()),
        float(ling_features["isolation_ratio"].mean()),
        float(ling_features["somatic_ratio"].mean()),
        float(ling_features["depression_phrase_count"].sum()),
        float(ling_features["readability_score"].mean()),
        float(ling_features["neg_pos_ratio"].mean()),
        float(ling_features["text_length"].mean()),
        float(ling_features["type_token_ratio"].mean()),
        float(ling_features["caps_ratio"].mean()),
    ], dtype=np.float32)


def build_features(df, tfidf, clf, imputer, scaler):
    tqdm.pandas(desc="  clean_text")
    df["clean_text"] = df["text"].progress_apply(preprocess_text)
    tqdm.pandas(desc="  sentiment")
    sent_df = df["text"].progress_apply(lambda t: pd.Series(get_sentiment(t)))
    df = pd.concat([df, sent_df], axis=1)
    tqdm.pandas(desc="  linguistic")
    ling_df = df["text"].progress_apply(
        lambda t: pd.Series(extract_linguistic_features(t))
    )
    df = pd.concat([df, ling_df], axis=1)
    LING_COLS = list(ling_df.columns)

    print("  Transforming TF-IDF …")
    tfidf_sparse = tfidf.transform(df["clean_text"])
    n_tfidf      = tfidf_sparse.shape[1]
    sent_arr     = df[["pos", "neg", "neu", "compound"]].values.astype(np.float32)
    ling_arr     = df[LING_COLS].values.astype(np.float32)

    df["_row"]   = np.arange(len(df))
    user_row_map = df.groupby("user_id")["_row"].apply(list).to_dict()
    user_labels  = df.groupby("user_id")["label"].first().to_dict()

    X_rows, y_rows = [], []
    for uid, row_indices in tqdm(user_row_map.items(), desc="  aggregating"):
        idx        = np.array(row_indices, dtype=int)
        label      = int(user_labels[uid])
        mean_tfidf = np.asarray(tfidf_sparse[idx].mean(axis=0)).flatten().astype(np.float32)
        mean_sent  = sent_arr[idx].mean(axis=0)
        std_sent   = sent_arr[idx].std(axis=0) if len(idx) > 1 else np.zeros(4)
        mean_ling  = ling_arr[idx].mean(axis=0)
        max_ling   = ling_arr[idx].max(axis=0)
        temporal   = compute_temporal_features(
            sent_arr[idx, 3],
            pd.DataFrame(ling_arr[idx], columns=LING_COLS)
        )
        X_rows.append(np.concatenate([mean_tfidf, mean_sent, std_sent,
                                       mean_ling, max_ling, temporal]))
        y_rows.append(label)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows, dtype=int)

    # Impute then scale
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    if imputer is not None:
        X[:, n_tfidf:] = imputer.transform(X[:, n_tfidf:])
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    if scaler is not None:
        X[:, n_tfidf:] = scaler.transform(X[:, n_tfidf:])

    # Align to model's expected feature count
    expected = len(clf.feature_names_) if hasattr(clf, "feature_names_") else X.shape[1]
    if X.shape[1] < expected:
        X = np.pad(X, ((0, 0), (0, expected - X.shape[1])))
    elif X.shape[1] > expected:
        X = X[:, :expected]

    return X, y


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc_curve(y_test, y_proba, out_path):
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Colour the curve by threshold value
    points  = np.array([fpr, tpr]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    from matplotlib.collections import LineCollection
    lc = LineCollection(segments, cmap="RdYlGn_r", linewidth=2.5)
    lc.set_array(np.linspace(0, 1, len(fpr)))
    ax.add_collection(lc)
    plt.colorbar(lc, ax=ax, label="Threshold").ax.yaxis.label.set_color("white")

    ax.fill_between(fpr, tpr, alpha=0.08, color="#e74c3c")
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--", lw=1)

    # Mark the operating point
    ax.plot(fpr[np.argmax(tpr - fpr)], tpr[np.argmax(tpr - fpr)],
            "o", color="white", markersize=8, zorder=5,
            label="Optimal operating point")

    ax.set_xlabel("False Positive Rate", color="white", fontsize=12)
    ax.set_ylabel("True Positive Rate", color="white", fontsize=12)
    ax.set_title(f"ROC Curve  —  AUC = {auc:.4f}", color="white", fontsize=14,
                 fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white",
              fontsize=10)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.05)

    # Annotation box
    ax.text(0.55, 0.15,
            f"AUC = {auc:.4f}\nAccuracy = {accuracy:.4f}\n"
            f"Recall (dep) = {recall:.4f}\nF1 (dep) = {f1:.4f}",
            transform=ax.transAxes,
            fontsize=10, color="white",
            bbox=dict(facecolor="#1a1a2e", edgecolor="#7c3aed",
                      boxstyle="round,pad=0.5"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="#0e1117")
    plt.close()
    print(f"✓ ROC curve saved      : {out_path}")


def plot_confusion_matrix(y_test, y_pred, out_path):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cm", ["#0e1117", "#7c3aed", "#e74c3c"]
    )
    im = ax.imshow(cm, cmap=cmap)
    plt.colorbar(im, ax=ax).ax.yaxis.label.set_color("white")

    classes = ["Control", "Depressed"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, color="white", fontsize=12)
    ax.set_yticklabels(classes, color="white", fontsize=12)
    ax.set_xlabel("Predicted", color="white", fontsize=12)
    ax.set_ylabel("Actual",    color="white", fontsize=12)
    ax.set_title("Confusion Matrix", color="white", fontsize=14, fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=22, fontweight="bold",
                    color="white" if cm[i, j] < cm.max() / 2 else "#0e1117")

    # Labels
    ax.text(0, 0, "\nTN", ha="center", va="top",   fontsize=9, color="#aaa")
    ax.text(1, 0, "\nFP", ha="center", va="top",   fontsize=9, color="#aaa")
    ax.text(0, 1, "\nFN", ha="center", va="top",   fontsize=9, color="#aaa")
    ax.text(1, 1, "\nTP", ha="center", va="top",   fontsize=9, color="#aaa")

    for sp in ax.spines.values():
        sp.set_edgecolor("#444")
    ax.tick_params(colors="white")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="#0e1117")
    plt.close()
    print(f"✓ Confusion matrix saved: {out_path}")


def plot_precision_recall(y_test, y_proba, out_path):
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.plot(recall_vals, precision_vals, color="#7c3aed", lw=2.5)
    ax.fill_between(recall_vals, precision_vals, alpha=0.15, color="#7c3aed")
    ax.set_xlabel("Recall",    color="white", fontsize=12)
    ax.set_ylabel("Precision", color="white", fontsize=12)
    ax.set_title(f"Precision-Recall Curve  —  AP = {ap:.4f}",
                 color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor="#0e1117")
    plt.close()
    print(f"✓ PR curve saved       : {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

accuracy = recall = f1 = 0.0   # module-level for annotation box

def main():
    global accuracy, recall, f1

    print("=" * 60)
    print("Depression Detection — Model Evaluation")
    print("=" * 60)

    for path, name in [(MODEL_PATH, "depression_model.pkl"),
                       (TFIDF_PATH, "tfidf_vectorizer.pkl"),
                       (INPUT_CSV,  "prepared_dataset.csv")]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} not found:\n  {path}\n"
                                    "Run train_model.py first.")

    # Load artefacts
    clf       = joblib.load(MODEL_PATH)
    tfidf     = joblib.load(TFIDF_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH)) if os.path.isfile(THRESHOLD_PATH) else 0.3
    scaler    = joblib.load(SCALER_PATH)  if os.path.isfile(SCALER_PATH)  else None
    imputer   = joblib.load(IMPUTER_PATH) if os.path.isfile(IMPUTER_PATH) else None

    # Load data
    df = pd.read_csv(INPUT_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().isin({"", "[deleted]", "[removed]"})]
    df.reset_index(drop=True, inplace=True)
    print(f"\nLoaded {len(df)} posts from {df['user_id'].nunique()} users.")

    # Build features
    print("\nRebuilding features …")
    X, y = build_features(df, tfidf, clf, imputer, scaler)
    print(f"Feature matrix: {X.shape}")

    # Reproduce exact same split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Test set: {len(X_test)} users  "
          f"(control={( y_test==0).sum()}, depressed={(y_test==1).sum()})\n")

    # Predict
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    # Metrics
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    auc       = roc_auc_score(y_test, y_proba)

    print("=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    print(f"  Threshold : {threshold:.2f}")
    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  Depressed correctly identified: {tp}/{tp+fn}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Control", "Depressed"],
                                zero_division=0))

    # Save plots
    print("\nGenerating plots …")
    plot_roc_curve(y_test, y_proba,
                   os.path.join(BASE_DIR, "roc_curve.png"))
    plot_confusion_matrix(y_test, y_pred,
                          os.path.join(BASE_DIR, "confusion_matrix.png"))
    plot_precision_recall(y_test, y_proba,
                          os.path.join(BASE_DIR, "precision_recall_curve.png"))

    # Save text report
    report_path = os.path.join(BASE_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("Depression Detection — Evaluation Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"Threshold : {threshold:.2f}\n")
        f.write(f"Accuracy  : {accuracy:.4f}\n")
        f.write(f"Precision : {precision:.4f}\n")
        f.write(f"Recall    : {recall:.4f}\n")
        f.write(f"F1 Score  : {f1:.4f}\n")
        f.write(f"ROC-AUC   : {auc:.4f}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n")
        f.write(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}\n\n")
        f.write(classification_report(y_test, y_pred,
                                      target_names=["Control", "Depressed"],
                                      zero_division=0))
    print(f"✓ Text report saved    : {report_path}")
    print("\nEvaluation complete ✓")
    print("\nFiles saved in your project folder:")
    print("  roc_curve.png")
    print("  confusion_matrix.png")
    print("  precision_recall_curve.png")
    print("  evaluation_report.txt")



if __name__ == "__main__":
    main()
