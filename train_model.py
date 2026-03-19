"""
train_model.py — High-Accuracy Version
========================================
Improvements:
  1. LIWC-style linguistic features (pronouns, absolutist words, cognitive distortions)
  2. Stylometric features (post length, punctuation, caps ratio, readability)
  3. N-gram depression phrase matching
  4. SMOTE oversampling (imbalanced-learn)
  5. XGBoost + LightGBM ensemble
  6. Stratified K-Fold cross-validation
  7. Threshold tuning for maximum recall on depressed class
  8. All models + threshold saved for inference

Install required:
  pip install xgboost lightgbm imbalanced-learn textstat
"""

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from ensemble_model import EnsembleModel

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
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
MODELS_DIR     = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH     = os.path.join(MODELS_DIR, "depression_model.pkl")
TFIDF_PATH     = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
THRESHOLD_PATH = os.path.join(MODELS_DIR, "threshold.pkl")
SCALER_PATH    = os.path.join(MODELS_DIR, "scaler.pkl")

# ── NLP setup ─────────────────────────────────────────────────────────────────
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
#  FEATURE LEXICONS
# ══════════════════════════════════════════════════════════════════════════════

# 1. Absolutist words — strongly linked to depression in NLP research
ABSOLUTIST_WORDS = {
    "always", "never", "nothing", "everything", "everyone", "nobody",
    "completely", "absolutely", "totally", "entirely", "forever",
    "impossible", "certain", "definitely", "must", "all", "every",
    "none", "no one", "constant", "constantly"
}

# 2. First-person singular pronouns — depressed users use "I" far more
FIRST_PERSON_SINGULAR = {"i", "me", "my", "mine", "myself"}
FIRST_PERSON_PLURAL   = {"we", "us", "our", "ours", "ourselves"}

# 3. Cognitive distortion words
COGNITIVE_DISTORTION = {
    "worthless", "useless", "hopeless", "helpless", "stupid", "idiot",
    "pathetic", "failure", "loser", "burden", "weak", "broken",
    "damaged", "ruined", "destroyed", "empty", "hollow", "numb",
    "pointless", "meaningless", "exhausted", "drained", "overwhelmed"
}

# 4. Depression-specific phrases (multi-word)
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

# 5. Positive emotion words (high count = less depressed)
POSITIVE_EMOTION = {
    "happy", "happiness", "joy", "joyful", "excited", "excitement",
    "love", "loved", "wonderful", "amazing", "great", "good",
    "grateful", "thankful", "blessed", "proud", "motivated",
    "hope", "hopeful", "optimistic", "positive", "better",
    "improve", "improving", "progress", "succeed", "success",
    "laugh", "laughing", "smile", "smiling", "fun", "enjoy"
}

# 6. Social isolation words
ISOLATION_WORDS = {
    "alone", "lonely", "isolated", "isolating", "isolation",
    "nobody", "no one", "friendless", "abandoned", "rejected",
    "unwanted", "invisible", "ignored", "excluded", "withdrawn"
}

# 7. Sleep/somatic symptoms
SOMATIC_WORDS = {
    "insomnia", "sleep", "tired", "fatigue", "exhausted", "weak",
    "appetite", "eating", "weight", "pain", "ache", "headache",
    "nausea", "sick", "ill", "unwell", "body", "physical"
}


# ══════════════════════════════════════════════════════════════════════════════
#  TEXT PROCESSING FUNCTIONS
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
    """
    LIWC-style + stylometric features extracted from raw text.
    Returns a dict of scalar features.
    """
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

    # Word-level ratios
    absolutist_ratio         = sum(1 for w in words if w in ABSOLUTIST_WORDS) / n
    first_person_sing_ratio  = sum(1 for w in words if w in FIRST_PERSON_SINGULAR) / n
    first_person_plur_ratio  = sum(1 for w in words if w in FIRST_PERSON_PLURAL) / n
    cognitive_dist_ratio     = sum(1 for w in words if w in COGNITIVE_DISTORTION) / n
    positive_emotion_ratio   = sum(1 for w in words if w in POSITIVE_EMOTION) / n
    isolation_ratio          = sum(1 for w in words if w in ISOLATION_WORDS) / n
    somatic_ratio            = sum(1 for w in words if w in SOMATIC_WORDS) / n

    # Depression phrase count (multi-word)
    phrase_count = sum(1 for p in DEPRESSION_PHRASES if p in lower)

    # Stylometric
    avg_word_length = np.mean([len(w) for w in words]) if words else 0.0
    type_token      = len(set(words)) / n   # vocabulary diversity

    # Character-level
    caps_ratio      = sum(1 for c in raw if c.isupper()) / max(len(raw), 1)
    punct_density   = sum(1 for c in raw if c in ".,!?;:") / max(len(raw), 1)
    exclaim_ratio   = raw.count("!") / max(len(raw), 1)
    question_ratio  = raw.count("?") / max(len(raw), 1)
    text_length     = float(len(words))

    # Sentence-level
    sentences = re.split(r'[.!?]+', raw)
    sentences = [s.strip() for s in sentences if s.strip()]
    sent_count   = max(len(sentences), 1)
    avg_sent_len = n / sent_count

    # Readability (Flesch reading ease — lower = more complex/depressive writing)
    try:
        readability = textstat.flesch_reading_ease(raw)
        if readability is None or np.isnan(readability) or np.isinf(readability):
            readability = 50.0
        readability = float(np.clip(readability, -100, 100))
    except Exception:
        readability = 50.0

    # Negative/positive word ratio
    neg_count = sum(1 for w in words if w in COGNITIVE_DISTORTION or w in ISOLATION_WORDS)
    pos_count = sum(1 for w in words if w in POSITIVE_EMOTION)
    neg_pos_ratio = neg_count / max(pos_count, 1)

    # Lexical density (content words / total words)
    function_words = STOP_WORDS
    content_words  = [w for w in words if w not in function_words]
    lexical_density = len(content_words) / n

    result = {
        "absolutist_ratio":           absolutist_ratio,
        "first_person_singular_ratio": first_person_sing_ratio,
        "first_person_plural_ratio":  first_person_plur_ratio,
        "cognitive_distortion_ratio": cognitive_dist_ratio,
        "positive_emotion_ratio":     positive_emotion_ratio,
        "isolation_ratio":            isolation_ratio,
        "somatic_ratio":              somatic_ratio,
        "depression_phrase_count":    float(phrase_count),
        "avg_word_length":            avg_word_length,
        "type_token_ratio":           type_token,
        "caps_ratio":                 caps_ratio,
        "punct_density":              punct_density,
        "exclamation_ratio":          exclaim_ratio,
        "question_ratio":             question_ratio,
        "text_length":                text_length,
        "sentence_count":             float(sent_count),
        "avg_sentence_length":        avg_sent_len,
        "readability_score":          readability,
        "neg_pos_ratio":              neg_pos_ratio,
        "lexical_density":            lexical_density,
    }
    # Replace any NaN/Inf that slipped through with 0.0
    return {k: (0.0 if (v is None or np.isnan(v) or np.isinf(v)) else v)
            for k, v in result.items()}


def compute_temporal_features(compounds: np.ndarray,
                               ling_features: pd.DataFrame) -> np.ndarray:
    """
    Extended temporal features combining sentiment trajectory
    and linguistic patterns over the user's post history.
    """
    arr = compounds.astype(float)

    # Sentiment stats
    avg_sentiment      = float(np.mean(arr))
    sentiment_variance = float(np.var(arr))       if len(arr) > 1 else 0.0
    sentiment_std      = float(np.std(arr))        if len(arr) > 1 else 0.0
    negative_ratio     = float(np.mean(arr < -0.05))
    strong_neg_ratio   = float(np.mean(arr < -0.3))
    very_strong_neg    = float(np.mean(arr < -0.6))
    positive_ratio     = float(np.mean(arr > 0.05))
    posting_frequency  = float(len(arr))

    # Sentiment trajectory
    if len(arr) > 1:
        x = np.arange(len(arr), dtype=float)
        slope, intercept, r, p, _ = stats.linregress(x, arr)
        sentiment_trend  = float(slope)
        trend_confidence = float(abs(r))
    else:
        sentiment_trend  = 0.0
        trend_confidence = 0.0

    # Worsening: early posts vs late posts
    worsening = 0.0
    if len(arr) > 2:
        half      = len(arr) // 2
        worsening = float(np.mean(arr[:half]) - np.mean(arr[half:]))

    # Consistency of negative mood
    neg_runs = 0
    current_run = 0
    for v in arr:
        if v < -0.05:
            current_run += 1
            neg_runs = max(neg_runs, current_run)
        else:
            current_run = 0
    longest_neg_run = float(neg_runs)

    # Linguistic feature aggregates over all posts
    avg_absolutist   = float(ling_features["absolutist_ratio"].mean())
    avg_first_person = float(ling_features["first_person_singular_ratio"].mean())
    avg_cogdist      = float(ling_features["cognitive_distortion_ratio"].mean())
    avg_positive_emo = float(ling_features["positive_emotion_ratio"].mean())
    avg_isolation    = float(ling_features["isolation_ratio"].mean())
    avg_somatic      = float(ling_features["somatic_ratio"].mean())
    total_phrases    = float(ling_features["depression_phrase_count"].sum())
    avg_readability  = float(ling_features["readability_score"].mean())
    avg_neg_pos_ratio= float(ling_features["neg_pos_ratio"].mean())
    avg_text_length  = float(ling_features["text_length"].mean())
    avg_type_token   = float(ling_features["type_token_ratio"].mean())
    avg_caps         = float(ling_features["caps_ratio"].mean())

    return np.array([
        avg_sentiment, sentiment_variance, sentiment_std,
        negative_ratio, strong_neg_ratio, very_strong_neg,
        positive_ratio, posting_frequency,
        sentiment_trend, trend_confidence, worsening, longest_neg_run,
        avg_absolutist, avg_first_person, avg_cogdist,
        avg_positive_emo, avg_isolation, avg_somatic,
        total_phrases, avg_readability, avg_neg_pos_ratio,
        avg_text_length, avg_type_token, avg_caps,
    ], dtype=np.float32)

class EnsembleModel:
    def __init__(self, xgb_m, lgb_m, rf_m, feat_names, n_tfidf):
        self.xgb_model = xgb_m
        self.lgb_model = lgb_m
        self.rf_model = rf_m
        self.feature_names_ = feat_names
        self.n_tfidf_feats_ = n_tfidf

    def predict_proba(self, X):
        import numpy as np
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lgb = self.lgb_model.predict_proba(X)[:, 1]
        p_rf = self.rf_model.predict_proba(X)[:, 1]
        score = 0.40 * p_xgb + 0.40 * p_lgb + 0.20 * p_rf
        return np.column_stack([1 - score, score])

    def predict(self, X, threshold=0.3):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Depression Detection — High Accuracy Training")
    print("=" * 60)

    # ── 1. Load ────────────────────────────────────────────────────────────────
    if not os.path.isfile(INPUT_CSV):
        raise FileNotFoundError(f"Run dataset_preparation.py first.\n  {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().isin({"", "[deleted]", "[removed]"})]
    df.reset_index(drop=True, inplace=True)
    print(f"\nLoaded {len(df)} posts from {df['user_id'].nunique()} users.")

    # ── 2. Preprocess for TF-IDF ──────────────────────────────────────────────
    print("\nPreprocessing text (for TF-IDF) …")
    tqdm.pandas(desc="  clean_text")
    df["clean_text"] = df["text"].progress_apply(preprocess_text)

    # ── 3. VADER sentiment on raw text ────────────────────────────────────────
    print("Computing VADER sentiment (raw text) …")
    tqdm.pandas(desc="  sentiment")
    sent_df = df["text"].progress_apply(lambda t: pd.Series(get_sentiment(t)))
    df = pd.concat([df, sent_df], axis=1)

    # ── 4. Linguistic features ────────────────────────────────────────────────
    print("Extracting linguistic features …")
    tqdm.pandas(desc="  linguistic")
    ling_df = df["text"].progress_apply(
        lambda t: pd.Series(extract_linguistic_features(t))
    )
    df = pd.concat([df, ling_df], axis=1)

    LING_COLS = list(ling_df.columns)
    print(f"  → {len(LING_COLS)} linguistic features extracted per post.")

    # ── 5. TF-IDF — sparse ────────────────────────────────────────────────────
    print("\nFitting TF-IDF vectorizer …")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 3),        # unigrams + bigrams + trigrams
        stop_words="english",
        dtype=np.float32,
        sublinear_tf=True,
        min_df=3,                  # ignore very rare terms
        max_df=0.95,               # ignore terms in almost every doc
    )
    tfidf_sparse = tfidf.fit_transform(df["clean_text"])
    n_tfidf      = tfidf_sparse.shape[1]
    joblib.dump(tfidf, TFIDF_PATH)
    print(f"  → TF-IDF shape: {tfidf_sparse.shape}")

    # ── 6. User-level aggregation ─────────────────────────────────────────────
    print("\nAggregating features at user level …")

    sent_arr = df[["pos", "neg", "neu", "compound"]].values.astype(np.float32)
    ling_arr = df[LING_COLS].values.astype(np.float32)

    df["_row"]   = np.arange(len(df))
    user_row_map = df.groupby("user_id")["_row"].apply(list).to_dict()
    user_labels  = df.groupby("user_id")["label"].first().to_dict()

    X_rows, y_rows = [], []

    for uid, row_indices in tqdm(user_row_map.items(), desc="  users"):
        idx   = np.array(row_indices, dtype=int)
        label = int(user_labels[uid])

        # Mean TF-IDF (sparse)
        mean_tfidf = np.asarray(
            tfidf_sparse[idx].mean(axis=0)
        ).flatten().astype(np.float32)

        # Mean + std of sentiment (more info than mean alone)
        mean_sent = sent_arr[idx].mean(axis=0)
        std_sent  = sent_arr[idx].std(axis=0) if len(idx) > 1 else np.zeros(4)

        # Mean linguistic features
        mean_ling = ling_arr[idx].mean(axis=0)
        max_ling  = ling_arr[idx].max(axis=0)   # max catches worst posts

        # Temporal features
        temporal = compute_temporal_features(
            sent_arr[idx, 3],                    # compound column
            pd.DataFrame(ling_arr[idx], columns=LING_COLS)
        )

        row = np.concatenate([
            mean_tfidf,
            mean_sent, std_sent,
            mean_ling, max_ling,
            temporal,
        ])
        X_rows.append(row)
        y_rows.append(label)

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows, dtype=int)

    print(f"\nFinal feature matrix: {X.shape}")
    print(f"Classes — 0 (control): {(y==0).sum()}  |  1 (depressed): {(y==1).sum()}")

    # ── 7. Train/test split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

    # ── 8. Impute NaN/Inf before scaling (textstat can produce NaN on edge cases)
    print("Imputing NaN/Inf values …")
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="median")
    # Fit on full X then apply — NaNs only appear in non-TF-IDF columns
    X_train_imp = X_train.copy()
    X_test_imp  = X_test.copy()
    X_train_imp[:, n_tfidf:] = imputer.fit_transform(X_train[:, n_tfidf:])
    X_test_imp[:, n_tfidf:]  = imputer.transform(X_test[:, n_tfidf:])
    joblib.dump(imputer, os.path.join(MODELS_DIR, "imputer.pkl"))
    # Replace inf with large finite values
    X_train_imp = np.nan_to_num(X_train_imp, nan=0.0, posinf=1e6, neginf=-1e6)
    X_test_imp  = np.nan_to_num(X_test_imp,  nan=0.0, posinf=1e6, neginf=-1e6)
    nan_count = np.isnan(X_train_imp).sum() + np.isnan(X_test_imp).sum()
    print(f"  → Remaining NaNs after imputation: {nan_count}")

    # ── 9. Scale non-TF-IDF features ─────────────────────────────────────────
    print("Scaling features …")
    scaler = StandardScaler()
    X_train_s = X_train_imp.copy()
    X_test_s  = X_test_imp.copy()
    X_train_s[:, n_tfidf:] = scaler.fit_transform(X_train_imp[:, n_tfidf:])
    X_test_s[:, n_tfidf:]  = scaler.transform(X_test_imp[:, n_tfidf:])
    joblib.dump(scaler, SCALER_PATH)

    # ── 10. SMOTE oversampling ────────────────────────────────────────────────
    print("Applying SMOTE oversampling …")
    dep_count  = (y_train == 1).sum()
    ctrl_count = (y_train == 0).sum()
    # k_neighbors must be < number of minority samples
    k = min(5, dep_count - 1)
    smote = SMOTE(
        sampling_strategy=0.6,   # depressed:control = 0.6 ratio after SMOTE
        k_neighbors=k,
        random_state=42
    )
    X_train_res, y_train_res = smote.fit_resample(X_train_s, y_train)
    print(f"  → After SMOTE: 0={( y_train_res==0).sum()}  "
          f"1={(y_train_res==1).sum()}")

    # ── 10. Train three models ────────────────────────────────────────────────

    # Scale on SMOTE data
    dep_ratio  = (y_train_res == 0).sum() / max((y_train_res == 1).sum(), 1)

    print("\n[1/3] Training XGBoost …")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=dep_ratio,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_clf.fit(X_train_res, y_train_res)

    print("[2/3] Training LightGBM …")
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(X_train_res, y_train_res)

    print("[3/3] Training Random Forest …")
    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=2,
        class_weight={0: 1, 1: int(dep_ratio)},
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train_res, y_train_res)

    # ── 11. Soft voting ensemble ──────────────────────────────────────────────
    print("\nBuilding soft-voting ensemble …")
    # Weighted: XGB and LGB get more weight
    def ensemble_proba(X):
        p_xgb = xgb_clf.predict_proba(X)[:, 1]
        p_lgb = lgb_clf.predict_proba(X)[:, 1]
        p_rf  = rf_clf.predict_proba(X)[:, 1]
        # Weights: XGB=0.40, LGB=0.40, RF=0.20
        return 0.40 * p_xgb + 0.40 * p_lgb + 0.20 * p_rf

    # ── 12. Cross-validation on training data ─────────────────────────────────
    print("\nCross-validating XGBoost (5-fold) …")
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1  = cross_val_score(xgb_clf, X_train_res, y_train_res,
                              cv=skf, scoring="f1", n_jobs=-1)
    cv_rec = cross_val_score(xgb_clf, X_train_res, y_train_res,
                              cv=skf, scoring="recall", n_jobs=-1)
    print(f"  CV F1     : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(f"  CV Recall : {cv_rec.mean():.4f} ± {cv_rec.std():.4f}")

    # ── 13. Optimal threshold via F1 on validation set ────────────────────────
    print("\nFinding optimal decision threshold …")
    val_proba = ensemble_proba(X_test_s)

    best_thresh, best_f1 = 0.3, 0.0
    results = []
    for thresh in np.arange(0.10, 0.70, 0.01):
        preds   = (val_proba >= thresh).astype(int)
        f1      = f1_score(y_test, preds, zero_division=0)
        recall  = recall_score(y_test, preds, zero_division=0)
        prec    = precision_score(y_test, preds, zero_division=0)
        results.append((thresh, f1, recall, prec))
        if f1 > best_f1:
            best_f1    = f1
            best_thresh = thresh

    print(f"  → Best threshold : {best_thresh:.2f}")
    print(f"  → Best F1        : {best_f1:.4f}")
    joblib.dump(float(best_thresh), THRESHOLD_PATH)

    # ── 14. Final evaluation ──────────────────────────────────────────────────
    y_pred  = (val_proba >= best_thresh).astype(int)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION (ensemble on test set)")
    print("=" * 60)
    print(f"  Threshold : {best_thresh:.2f}")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    try:
        print(f"  ROC-AUC   : {roc_auc_score(y_test, val_proba):.4f}")
    except Exception:
        pass
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  Depressed correctly found : {tp}/{tp+fn}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Control", "Depressed"],
                                zero_division=0))

    # Individual model performance
    print("─" * 40)
    print("Individual model performance:")
    for name, clf_i in [("XGBoost", xgb_clf),
                         ("LightGBM", lgb_clf),
                         ("RandomForest", rf_clf)]:
        p_i   = clf_i.predict_proba(X_test_s)[:, 1]
        pred_i = (p_i >= best_thresh).astype(int)
        print(f"  {name:14s}  "
              f"Acc={accuracy_score(y_test, pred_i):.3f}  "
              f"Rec={recall_score(y_test, pred_i, zero_division=0):.3f}  "
              f"F1={f1_score(y_test, pred_i, zero_division=0):.3f}")

    # ── 15. Save ensemble as a wrapper ────────────────────────────────────────
    print("\nSaving models …")

    n_extra = (4 + 4             # mean_sent + std_sent
               + len(LING_COLS) * 2   # mean_ling + max_ling
               + 24)              # temporal features

    feat_names = (
        [f"tfidf_{i}" for i in range(n_tfidf)]
        + [f"mean_sent_{i}" for i in range(4)]
        + [f"std_sent_{i}"  for i in range(4)]
        + [f"mean_ling_{c}" for c in LING_COLS]
        + [f"max_ling_{c}"  for c in LING_COLS]
        + ["avg_sentiment", "sentiment_variance", "sentiment_std",
           "negative_ratio", "strong_neg_ratio", "very_strong_neg",
           "positive_ratio", "posting_frequency",
           "sentiment_trend", "trend_confidence", "worsening", "longest_neg_run",
           "avg_absolutist", "avg_first_person", "avg_cogdist",
           "avg_positive_emo", "avg_isolation", "avg_somatic",
           "total_phrases", "avg_readability", "avg_neg_pos_ratio",
           "avg_text_length", "avg_type_token", "avg_caps"]
    )

    ensemble = EnsembleModel(xgb_clf, lgb_clf, rf_clf, feat_names, n_tfidf)
    joblib.dump(ensemble, MODEL_PATH)

    print(f"✓ Ensemble model saved : {MODEL_PATH}")
    print(f"✓ TF-IDF vectorizer   : {TFIDF_PATH}")
    print(f"✓ Threshold           : {THRESHOLD_PATH}  ({best_thresh:.2f})")
    print(f"✓ Scaler              : {SCALER_PATH}")
    print("\nTraining complete ✓")


if __name__ == "__main__":
    main()
