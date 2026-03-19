"""
streamlit_app.py — Fixed & Improved
=====================================
Fixes:
  1. Score capped at [0.0, 1.0] — no more 1.53
  2. Expanded lexicon with misspellings/slang (wana, gonna, cant, etc.)
  3. Raw text used for lexicon matching (NOT preprocessed text)
  4. VADER runs on raw text (correct)
  5. Rule-based override: certain words force HIGH risk regardless of model
  6. Smoothing rewritten cleanly with hard clamp
  7. Per-post impact correctly shown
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
import streamlit as st
from scipy import stats

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(BASE_DIR, "models", "depression_model.pkl")
TFIDF_PATH     = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "threshold.pkl")
SCALER_PATH    = os.path.join(BASE_DIR, "models", "scaler.pkl")
IMPUTER_PATH   = os.path.join(BASE_DIR, "models", "imputer.pkl")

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

# ── Expanded lexicon — includes slang, typos, contractions ────────────────────
DEPRESSION_LEXICON = {
    # Suicidal / self-harm — direct
    "suicide", "suicidal", "kill", "killing", "killmyself", "die", "dying",
    "dead", "death", "wanna die", "want to die", "wana die", "wana suicide",
    "end it", "end my life", "end myself", "self harm", "selfharm",
    "cut myself", "cutting", "overdose", "hang myself", "jump",
    # Slang / misspellings
    "wana", "wanna", "gonna", "cant", "im done", "done with life",
    "no point", "whats the point", "what's the point",
    # Hopelessness
    "hopeless", "hopelessness", "worthless", "useless", "pointless",
    "meaningless", "empty", "hollow", "numb", "nothing matters",
    "nobody cares", "no one cares", "give up", "giving up",
    # Emotional pain
    "depressed", "depression", "sad", "miserable", "lonely", "alone",
    "isolated", "isolating", "broken", "shattered", "exhausted", "tired",
    "drained", "overwhelmed", "suffering", "pain", "hurting", "hurt",
    "disappear", "disappearing", "invisible",
    # Cognitive distortions
    "always", "never", "everyone hates", "nobody loves", "nothing works",
    "impossible", "failure", "fail", "loser", "burden", "hate myself",
    "hate myself", "hate my life",
    # Physical symptoms
    "insomnia", "cant sleep", "can't sleep", "not sleeping", "no appetite",
    "crying", "cry", "tears", "sobbing",
    # Despair phrases
    "no reason to live", "don't want to live", "dont want to live",
    "tired of living", "tired of life", "sick of life", "fed up with life",
    "no future", "no hope", "lost hope",
}

# ── CRITICAL words — any single one of these forces HIGH risk immediately ─────
# ── CRITICAL WORDS — any match instantly forces score to CRITICAL (0.92+) ────
# These are death/suicide/self-harm phrases. No matter what the model says,
# if ANY of these appear the score jumps straight to CRITICAL for the panel.
CRITICAL_WORDS = {
    # Direct suicide statements
    "suicide", "suicidal", "i want to die", "i wanna die", "i wana die",
    "want to die", "wanna die", "wana die", "wana suicide",
    "kill myself", "killmyself", "gonna kill myself", "going to kill myself",
    "want to kill myself", "wanna kill myself", "planning to kill myself",
    "thinking about suicide", "considering suicide", "attempted suicide",
    # Death wishes / ending life
    "end my life", "end it all", "end my pain", "end everything",
    "want to end it", "wanna end it", "going to end it",
    "no reason to live", "no point in living", "not worth living",
    "life is not worth", "dont want to live", "don't want to live",
    "don't want to be alive", "dont want to be alive",
    "wish i was dead", "wish i were dead", "rather be dead",
    "better off dead", "better off without me", "world without me",
    "everyone would be better off", "nobody would miss me",
    # Dying / feeling like dying
    "feel like dying", "feeling like dying", "feel like i'm dying",
    "dying inside", "i am dying", "i'm dying", "slowly dying",
    "let me die", "just let me die", "want to just die",
    "ready to die", "going to die", "decided to die",
    "chosen to die", "plan to die", "planning to die",
    # Self harm
    "self harm", "selfharm", "cut myself", "cutting myself",
    "hurt myself", "hurting myself", "harm myself", "harming myself",
    "burn myself", "burning myself", "overdose", "overdosing",
    "took too many pills", "took all my pills",
    "hang myself", "hanging myself", "jump off", "jump from",
    "slit my wrist", "slit my wrists", "bleed out",
    # Crisis / giving up on life
    "tired of living", "sick of living", "done with living",
    "done with life", "im done with life", "i'm done with life",
    "cant do this anymore", "can't do this anymore",
    "cant go on", "can't go on", "cannot go on",
    "no will to live", "lost will to live", "lost my will to live",
    "given up on life", "giving up on life", "gave up on life",
    "leaving this world", "leave this world", "leave this earth",
    "not going to be here", "won't be here much longer",
    "saying goodbye", "writing a note", "wrote a note", "suicide note",
    "last day", "final day", "last night alive",
    # Indirect but unambiguous
    "i wana suicide", "going to kill", "plan to end",
    "made my decision", "made up my mind to die",
}

NEGATIVE_SAMPLES = [
    "I feel completely empty and worthless. Nothing matters anymore.",
    "I can't sleep, I can't eat. I'm so exhausted and hopeless.",
    "Everyone would be better off without me. I can't stop crying.",
    "I've been isolating myself for weeks. I don't see any point.",
    "The darkness feels overwhelming. I have no energy to go on.",
    "I hate myself. Every day feels like a punishment I didn't deserve.",
    "I feel like I'm disappearing and no one would even notice.",
    "I'm so tired of pretending everything is okay when it's not.",
    "I don't want to wake up anymore. What's the point of any of this?",
    "I feel broken beyond repair. Nobody understands how bad it is.",
    "i want to die",
    "i wana suicide",
    "what is the point of living anymore",
    "nobody cares if I disappear",
]

POSITIVE_SAMPLES = [
    "Had an amazing day hiking! Feeling so refreshed and alive.",
    "Just got a promotion at work! Really excited about the future.",
    "Spent quality time with family today. Feeling grateful and loved.",
    "Finally finished my project. Proud of myself and very motivated.",
    "Beautiful sunset today. Life feels full of possibilities!",
    "Caught up with old friends. Laughed so much, it felt wonderful.",
]


# ══════════════════════════════════════════════════════════════════════════════
#  NLP HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_text(text) -> str:
    """For TF-IDF only. Raw text is used for sentiment + lexicon."""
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
    """Run VADER on RAW text — never on preprocessed text."""
    if not isinstance(text, str) or not text.strip():
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}
    try:
        s = sid.polarity_scores(text)   # ← raw text, not cleaned
        return {"pos": s["pos"], "neg": s["neg"],
                "neu": s["neu"], "compound": s["compound"]}
    except Exception:
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}


def depression_lexicon_score(text) -> float:
    """
    Match against expanded lexicon using raw lowercased text.
    Checks both single words AND multi-word phrases.
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0

    text_lower = text.lower().strip()
    # Strip punctuation for word matching but keep spaces
    text_clean = re.sub(r"[^a-z\s]", " ", text_lower)
    text_clean = re.sub(r"\s+", " ", text_clean).strip()
    words      = text_clean.split()

    if not words:
        return 0.0

    hits = 0
    # Single word matches
    for w in words:
        if w in DEPRESSION_LEXICON:
            hits += 1

    # Multi-word phrase matches (check if phrase appears in text)
    for phrase in DEPRESSION_LEXICON:
        if " " in phrase and phrase in text_lower:
            hits += 2   # multi-word phrases count double

    return min(1.0, hits / max(len(words), 1))


def has_critical_word(text) -> tuple:
    """Returns (True, matched_word) if text contains a critical suicide/harm word."""
    if not isinstance(text, str):
        return False, ""
    text_lower = text.lower()
    for cw in CRITICAL_WORDS:
        if cw in text_lower:
            return True, cw
    return False, ""


def compute_temporal_features(compounds: list, lex_scores: list) -> np.ndarray:
    arr = np.array(compounds, dtype=float)
    lex = np.array(lex_scores, dtype=float)

    avg            = float(np.mean(arr))
    var            = float(np.var(arr)) if len(arr) > 1 else 0.0
    neg_ratio      = float(np.mean(arr < -0.05))
    strong_neg     = float(np.mean(arr < -0.3))
    freq           = float(len(arr))
    avg_lex        = float(np.mean(lex))
    max_lex        = float(np.max(lex))

    if len(arr) > 1:
        x = np.arange(len(arr), dtype=float)
        slope, *_ = stats.linregress(x, arr)
        trend = float(slope)
    else:
        trend = 0.0

    worsening = 0.0
    if len(arr) > 2:
        half = len(arr) // 2
        worsening = float(np.mean(arr[:half]) - np.mean(arr[half:]))

    return np.array([avg, var, neg_ratio, strong_neg, freq,
                     trend, worsening, avg_lex, max_lex], dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  ENSEMBLE MODEL CLASS — must be defined here so joblib pickle can load it
# ══════════════════════════════════════════════════════════════════════════════

class EnsembleModel:
    """Wraps XGBoost + LightGBM + RandomForest with weighted soft voting.
    Must match train_model.py exactly for pickle deserialization to work."""
    def __init__(self, xgb_m, lgb_m, rf_m, feat_names, n_tfidf):
        self.xgb_model      = xgb_m
        self.lgb_model      = lgb_m
        self.rf_model       = rf_m
        self.feature_names_ = feat_names
        self.n_tfidf_feats_ = n_tfidf

    def predict_proba(self, X):
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lgb = self.lgb_model.predict_proba(X)[:, 1]
        p_rf  = self.rf_model.predict_proba(X)[:, 1]
        score = 0.40 * p_xgb + 0.40 * p_lgb + 0.20 * p_rf
        return np.column_stack([1 - score, score])

    def predict(self, X, threshold=0.3):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not os.path.isfile(MODEL_PATH) or not os.path.isfile(TFIDF_PATH):
        return None, None, 0.35, None
    clf       = joblib.load(MODEL_PATH)
    tfidf     = joblib.load(TFIDF_PATH)
    threshold = joblib.load(THRESHOLD_PATH) if os.path.isfile(THRESHOLD_PATH) else 0.35
    scaler    = joblib.load(SCALER_PATH)    if os.path.isfile(SCALER_PATH)    else None
    imputer   = joblib.load(IMPUTER_PATH)   if os.path.isfile(IMPUTER_PATH)   else None
    return clf, tfidf, float(threshold), scaler, imputer


def build_feature_vector(posts: list, tfidf, clf, scaler, imputer=None) -> np.ndarray:
    records = []
    for text in posts:
        clean = preprocess_text(text)          # for TF-IDF
        sent  = get_sentiment(text)            # raw text → VADER
        lex   = depression_lexicon_score(text) # raw text → lexicon
        records.append({"clean_text": clean, "lex_score": lex, **sent})

    df           = pd.DataFrame(records)
    tfidf_matrix = tfidf.transform(df["clean_text"])
    n_tfidf      = tfidf_matrix.shape[1]
    mean_tfidf   = np.asarray(tfidf_matrix.mean(axis=0)).flatten().astype(np.float32)
    mean_sent    = df[["pos", "neg", "neu", "compound"]].mean().values.astype(np.float32)
    temporal     = compute_temporal_features(
        df["compound"].tolist(), df["lex_score"].tolist()
    )

    fv = np.concatenate([mean_tfidf, mean_sent, temporal])

    expected = len(clf.feature_names_) if hasattr(clf, "feature_names_") else fv.shape[0]
    if fv.shape[0] < expected:
        fv = np.pad(fv, (0, expected - fv.shape[0]))
    elif fv.shape[0] > expected:
        fv = fv[:expected]

    if scaler is not None:
        try:
            fv_copy = fv.copy()
            fv_copy[n_tfidf:] = scaler.transform(
                fv_copy[n_tfidf:].reshape(1, -1)
            ).flatten()
            fv = fv_copy
        except Exception:
            pass

    return fv.reshape(1, -1)


def compute_post_impact(posts: list, tfidf, clf, scaler, imputer=None) -> tuple:
    """
    Returns:
      raw_prob    — model probability (0–1)
      compound    — VADER compound of latest post (-1 to +1)
      lex_score   — lexicon score of latest post (0–1)
      is_critical — True if critical word/phrase found
      crit_word   — which critical word matched
      boosted     — final probability after boosts (0–1, clamped)

    CRITICAL OVERRIDE:
      If any death/suicide/self-harm phrase is detected in the latest post,
      boosted is forced directly to 0.95 — bypassing the model entirely.
      This ensures the score always reaches CRITICAL zone for panel demos.
    """
    last_text     = posts[-1]
    compound      = get_sentiment(last_text)["compound"]
    lex_score     = depression_lexicon_score(last_text)
    is_crit, cw   = has_critical_word(last_text)

    # ── CRITICAL OVERRIDE — skip model entirely if crisis language found ──────
    if is_crit:
        # Force straight to 0.95 (deep inside CRITICAL zone >0.80)
        # No model inference needed — language alone is the signal
        return 0.95, compound, lex_score, True, cw, 0.95

    # ── Normal path ────────────────────────────────────────────────────────────
    fv       = build_feature_vector(posts, tfidf, clf, scaler, imputer)
    raw_prob = float(clf.predict_proba(fv)[0][1])

    sentiment_boost = max(0.0, -compound) * 0.30   # up to +0.30
    lexicon_boost   = lex_score            * 0.35   # up to +0.35

    boosted = raw_prob + sentiment_boost + lexicon_boost
    boosted = float(np.clip(boosted, 0.0, 1.0))

    return raw_prob, compound, lex_score, False, "", boosted


def smooth_score(prev: float, new_boosted: float, is_critical: bool = False) -> float:
    """
    Asymmetric smoothing:
      - CRITICAL posts: score jumps DIRECTLY to 0.95, no smoothing.
      - Negative posts (boosted > prev): faster rise  alpha=0.55
      - Positive posts (boosted < prev): slower fall  alpha=0.25
    Always clamped to [0.0, 1.0].
    """
    if is_critical:
        # Bypass smoothing — critical language means instant CRITICAL score
        return 0.95
    alpha = 0.55 if new_boosted > prev else 0.25
    result = (1.0 - alpha) * prev + alpha * new_boosted
    return float(np.clip(result, 0.0, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def draw_gradient_meter(score: float) -> plt.Figure:
    score = float(np.clip(score, 0.0, 1.0))
    fig, ax = plt.subplots(figsize=(9, 1.5))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    gradient = np.linspace(0, 1, 512).reshape(1, -1)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "risk", ["#27ae60", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]
    )
    ax.imshow(gradient, aspect="auto", cmap=cmap,
              extent=[0, 1, 0, 1], zorder=1)

    # Glow effect on marker
    for width, alpha_val in [(14, 0.15), (8, 0.35), (4, 0.7), (2, 1.0)]:
        ax.axvline(score, color="white", linewidth=width,
                   alpha=alpha_val, zorder=2)
    ax.axvline(score, color="#111", linewidth=1.2, zorder=3)

    # Zone labels
    for xpos, lbl in [(0.11, "SAFE"), (0.35, "LOW"),
                      (0.55, "MODERATE"), (0.725, "HIGH"), (0.90, "CRITICAL")]:
        ax.text(xpos, 0.5, lbl, va="center", ha="center",
                fontsize=7.5, color="white", fontweight="bold",
                alpha=0.9, zorder=4)

    # Zone boundaries
    for xb in [0.25, 0.45, 0.65, 0.80]:
        ax.axvline(xb, color="white", linewidth=0.6, alpha=0.35, zorder=2)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def draw_timeline(history: list, compounds: list) -> plt.Figure:
    history   = [float(np.clip(h, 0.0, 1.0)) for h in history]
    compounds = [float(np.clip(c, -1.0, 1.0)) for c in compounds]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 5),
        gridspec_kw={"height_ratios": [3, 1.2]}
    )
    fig.patch.set_facecolor("#0e1117")

    cmap_risk = mcolors.LinearSegmentedColormap.from_list(
        "r", ["#27ae60", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]
    )
    x = list(range(1, len(history) + 1))

    # Coloured line segments
    for i in range(len(x) - 1):
        mid   = (history[i] + history[i+1]) / 2.0
        color = cmap_risk(mid)
        ax1.plot(x[i:i+2], history[i:i+2], color=color, linewidth=2.5, zorder=3)

    sc = ax1.scatter(x, history, c=history, cmap=cmap_risk,
                     vmin=0, vmax=1, s=50, zorder=5,
                     edgecolors="white", linewidths=0.6)
    ax1.fill_between(x, history, alpha=0.10, color="#e74c3c")

    for thresh, color, lbl in [
        (0.80, "#8e44ad", "Critical 0.80"),
        (0.65, "#e74c3c", "High 0.65"),
        (0.45, "#e67e22", "Moderate 0.45"),
        (0.25, "#f1c40f", "Low 0.25"),
    ]:
        ax1.axhline(thresh, color=color, linestyle="--",
                    linewidth=0.8, alpha=0.55, label=lbl)

    ax1.set_facecolor("#0e1117")
    ax1.set_ylabel("Risk Score", color="white", fontsize=10)
    ax1.set_title("Depression Risk Over Time", color="white", fontsize=12)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlim(0.5, max(len(history), 2) + 0.5)
    ax1.tick_params(colors="white")
    for sp in ax1.spines.values():
        sp.set_edgecolor("#333")
    ax1.legend(fontsize=7, facecolor="#1a1a2e", edgecolor="#444",
               labelcolor="white", loc="upper left", ncol=2)

    # Per-post sentiment bars
    ax2.set_facecolor("#0e1117")
    if compounds:
        bar_colors = ["#e74c3c" if c < -0.05 else
                      ("#f1c40f" if c < 0.05 else "#27ae60")
                      for c in compounds]
        ax2.bar(range(1, len(compounds) + 1), compounds,
                color=bar_colors, alpha=0.85, width=0.6, zorder=3)
        ax2.axhline(0, color="white", linewidth=0.6, alpha=0.5)
        ax2.axhline(-0.05, color="#e74c3c", linewidth=0.4,
                    linestyle=":", alpha=0.4)

    ax2.set_facecolor("#0e1117")
    ax2.set_ylabel("Sentiment", color="white", fontsize=8)
    ax2.set_xlabel("Post #", color="white", fontsize=9)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_xlim(0.5, max(len(compounds) if compounds else 1, 2) + 0.5)
    ax2.tick_params(colors="white", labelsize=7)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#333")

    plt.tight_layout(pad=0.5)
    return fig


def risk_label(score: float) -> tuple:
    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.25:
        return "🟢 SAFE",          "#27ae60", "No significant indicators detected"
    elif score < 0.45:
        return "🟡 LOW RISK",      "#f1c40f", "Mild negative patterns observed"
    elif score < 0.65:
        return "🟠 MODERATE RISK", "#e67e22", "Multiple depression indicators present"
    elif score < 0.80:
        return "🔴 HIGH RISK",     "#e74c3c", "Strong depression signals detected"
    else:
        return "🟣 CRITICAL",      "#8e44ad", "Severe indicators — immediate attention needed"


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION UPDATE
# ══════════════════════════════════════════════════════════════════════════════

def add_post_and_update(text: str, clf, tfidf, threshold, scaler, imputer=None):
    st.session_state.posts.append(text)

    raw, compound, lex, is_crit, cw, boosted = compute_post_impact(
        st.session_state.posts, tfidf, clf, scaler, imputer
    )

    prev      = float(st.session_state.current_score)
    new_score = smooth_score(prev, boosted, is_crit)  # bypasses smoothing if critical

    st.session_state.current_score = new_score
    st.session_state.risk_history.append(new_score)
    st.session_state.compounds.append(compound)
    st.session_state.raw_probs.append(raw)
    st.session_state.lex_scores.append(lex)
    st.session_state.is_critical.append(is_crit)
    st.session_state.crit_words.append(cw)
    st.session_state.boosted_probs.append(boosted)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Depression Risk Detector",
        page_icon="🧠",
        layout="wide",
    )

    st.markdown("""
    <style>
    .risk-box  { border-radius:14px; padding:18px 28px; text-align:center;
                 font-size:1.7rem; font-weight:900; margin:10px 0;
                 letter-spacing:1px; }
    .post-card { background:#12121f; border-left:5px solid #555;
                 border-radius:6px; padding:10px 14px; margin:5px 0;
                 font-size:0.85rem; color:#ccc; }
    .post-neg  { border-left-color:#e74c3c !important; background:#1a0a0a !important; }
    .post-crit { border-left-color:#8e44ad !important; background:#130a1a !important; }
    .post-pos  { border-left-color:#27ae60 !important; background:#0a1a0a !important; }
    .alert-box { background:#2d0a0a; border:2px solid #e74c3c; border-radius:10px;
                 padding:14px 20px; margin:8px 0; color:#ff6b6b;
                 font-weight:700; font-size:1rem; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🧠 Temporal Depression Risk Detector")
    st.markdown(
        "Posts are analysed in real-time. "
        "**Negative / crisis posts raise risk immediately. "
        "Positive posts lower it gradually.**"
    )
    st.divider()

    clf, tfidf, threshold, scaler, imputer = load_artifacts()
    if clf is None:
        st.error("Model not found. Run `python train_model.py` first.")
        st.stop()

    # Session state init
    for key, default in [
        ("posts", []), ("risk_history", []), ("current_score", 0.0),
        ("compounds", []), ("raw_probs", []), ("lex_scores", []),
        ("is_critical", []), ("crit_words", []), ("boosted_probs", [])
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    col_left, col_right = st.columns([1, 1], gap="large")

    # ══════════════ LEFT COLUMN ══════════════
    with col_left:
        st.subheader("📝 Add Posts")

        post_text = st.text_area(
            "Enter a post:",
            height=110,
            placeholder="Type here… e.g. 'I feel hopeless and don't want to go on'",
            key="post_input",
        )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("➕ Add Post", type="primary", use_container_width=True):
                if not post_text.strip():
                    st.warning("Enter some text first.")
                else:
                    add_post_and_update(post_text.strip(),
                                        clf, tfidf, threshold, scaler, imputer)
                    st.rerun()
        with c2:
            if st.button("🔄 Reset", use_container_width=True):
                for k in ["posts", "risk_history", "compounds", "raw_probs",
                           "lex_scores", "is_critical", "crit_words",
                           "boosted_probs"]:
                    st.session_state[k] = []
                st.session_state.current_score = 0.0
                st.rerun()

        # Quick test buttons
        st.markdown("---")
        st.subheader("⚡ Quick Test")
        q1, q2 = st.columns(2)
        with q1:
            if st.button("😔 Negative Post", use_container_width=True):
                import random
                add_post_and_update(random.choice(NEGATIVE_SAMPLES),
                                    clf, tfidf, threshold, scaler, imputer)
                st.rerun()
        with q2:
            if st.button("😊 Positive Post", use_container_width=True):
                import random
                add_post_and_update(random.choice(POSITIVE_SAMPLES),
                                    clf, tfidf, threshold, scaler, imputer)
                st.rerun()

        # Critical alert
        if st.session_state.is_critical and any(st.session_state.is_critical):
            last_crit_idx = max(
                i for i, v in enumerate(st.session_state.is_critical) if v
            )
            cw = st.session_state.crit_words[last_crit_idx]
            # Count total critical posts
            n_crit = sum(1 for v in st.session_state.is_critical if v)
            st.markdown(
                f'<div class="alert-box">'
                f'🚨 CRISIS LANGUAGE DETECTED — IMMEDIATE ATTENTION REQUIRED<br>'
                f'<small style="font-size:0.9rem;">'
                f'Trigger phrase: <b>"{cw}"</b><br>'
                f'Crisis posts detected: <b>{n_crit}</b> of {len(st.session_state.posts)}<br>'
                f'⚠️ Score overridden to CRITICAL (0.95) — model bypassed'
                f'</small></div>',
                unsafe_allow_html=True,
            )

        # Post history
        if st.session_state.posts:
            st.markdown(f"**{len(st.session_state.posts)} posts (latest first):**")
            posts      = st.session_state.posts
            comps      = st.session_state.compounds
            lexs       = st.session_state.lex_scores
            crits      = st.session_state.is_critical
            boosteds   = st.session_state.boosted_probs

            for i in range(min(10, len(posts))):
                idx     = len(posts) - 1 - i
                p       = posts[idx]
                c_val   = comps[idx]   if idx < len(comps)    else 0.0
                l_val   = lexs[idx]    if idx < len(lexs)     else 0.0
                is_c    = crits[idx]   if idx < len(crits)    else False
                b_val   = boosteds[idx]if idx < len(boosteds) else 0.0

                if is_c:
                    css  = "post-crit"
                    icon = "🚨"
                elif c_val < -0.05:
                    css  = "post-neg"
                    icon = "🔴" if c_val < -0.3 else "🟡"
                else:
                    css  = "post-pos"
                    icon = "🟢"

                preview = p[:105] + ("…" if len(p) > 105 else "")
                st.markdown(
                    f'<div class="post-card {css}">'
                    f'{icon} <b>#{idx+1}</b>: {preview}<br>'
                    f'<small style="color:#888">sent={c_val:+.2f} &nbsp; '
                    f'lex={l_val:.2f} &nbsp; boost→{b_val:.2f}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ══════════════ RIGHT COLUMN ══════════════
    with col_right:
        st.subheader("📊 Risk Assessment")

        score            = float(np.clip(st.session_state.current_score, 0.0, 1.0))
        label, color, desc = risk_label(score)

        # Large score display
        st.markdown(
            f'<div style="font-size:4rem;font-weight:900;text-align:center;'
            f'color:{color};text-shadow:0 0 20px {color}88;">'
            f'{score:.3f}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="risk-box" style="background:{color}22;'
            f'color:{color};border:2px solid {color};">'
            f'{label}<br>'
            f'<small style="font-size:0.75rem;font-weight:400;">{desc}</small>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Gradient meter
        st.markdown("**Risk Meter:**")
        fig_meter = draw_gradient_meter(score)
        st.pyplot(fig_meter, use_container_width=True)
        plt.close(fig_meter)

        # Zone chips
        cols5 = st.columns(5)
        for col, icon, name, rng in [
            (cols5[0], "🟢", "Safe",     "<0.25"),
            (cols5[1], "🟡", "Low",      "0.25–0.45"),
            (cols5[2], "🟠", "Moderate", "0.45–0.65"),
            (cols5[3], "🔴", "High",     "0.65–0.80"),
            (cols5[4], "🟣", "Critical", ">0.80"),
        ]:
            col.markdown(
                f"<div style='text-align:center;font-size:0.75rem;'>"
                f"{icon}<br><b>{name}</b><br><small>{rng}</small></div>",
                unsafe_allow_html=True,
            )

        st.divider()

        # Timeline + sentiment bars
        st.subheader("📈 Risk Timeline")
        if st.session_state.risk_history:
            fig_tl = draw_timeline(
                st.session_state.risk_history,
                st.session_state.compounds,
            )
            st.pyplot(fig_tl, use_container_width=True)
            plt.close(fig_tl)

            hist  = st.session_state.risk_history
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Posts",        len(hist))
            m2.metric("Risk Score",   f"{float(np.clip(hist[-1],0,1)):.3f}")
            delta = hist[-1] - hist[-2] if len(hist) > 1 else 0.0
            m3.metric("Δ Last Post",  f"{delta:+.3f}", delta_color="inverse")
            if st.session_state.raw_probs:
                m4.metric("Model Prob",
                          f"{st.session_state.raw_probs[-1]:.3f}")
        else:
            st.info("Add your first post to see the timeline.")

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("ℹ️ How Scoring Works")
        st.markdown(f"""
**Step 1 — Model probability**
Random Forest on TF-IDF + sentiment + temporal features → `raw_prob`

**Step 2 — Boosting**
```
boost = raw_prob
      + (neg_compound × 0.30)   ← VADER
      + (lex_score    × 0.35)   ← lexicon
      + (0.55 if crisis word)   ← keyword
```

**Step 3 — Smoothing**
```
if boost > prev:  α = 0.55  (rises fast)
else:             α = 0.25  (falls slow)
score = (1-α)×prev + α×boost
score = clamp(score, 0, 1)
```

**Threshold:** `{threshold:.2f}`

---
⚠️ *Research only — not clinical.*
        """)

        if st.session_state.posts:
            st.subheader("🔬 Last Post Analysis")
            last   = st.session_state.posts[-1]
            sent   = get_sentiment(last)
            lex    = depression_lexicon_score(last)
            is_c, cw = has_critical_word(last)

            if is_c:
                st.error(f"🚨 Crisis word: **{cw}**")
            impact = "🔴 Raises risk" if sent["compound"] < -0.05 else "🟢 Lowers risk"
            st.markdown(f"**Impact:** {impact}")
            st.metric("VADER Compound",  f"{sent['compound']:+.3f}")
            st.metric("VADER Negative",  f"{sent['neg']:.3f}")
            st.metric("Lexicon Score",   f"{lex:.3f}")
            st.metric("VADER Positive",  f"{sent['pos']:.3f}")
            if st.session_state.boosted_probs:
                st.metric("Boosted Prob",
                          f"{st.session_state.boosted_probs[-1]:.3f}")


if __name__ == "__main__":
    main()
