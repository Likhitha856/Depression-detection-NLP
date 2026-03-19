"""
generate_paper_results.py
==========================
Generates ALL figures, tables, and statistics needed for the research paper.

Run AFTER train_model.py completes.

Outputs saved to:  paper_results/
  fig1_roc_comparison.png        ← All 4 models ROC on one plot
  fig2_confusion_ensemble.png    ← Ensemble confusion matrix
  fig3_confusion_rf.png          ← Random Forest confusion matrix
  fig4_precision_recall.png      ← PR curves all models
  fig5_feature_importance.png    ← Top 20 XGBoost features
  fig6_sentiment_distribution.png← Depressed vs Control VADER scores
  fig7_model_comparison_bar.png  ← Bar chart accuracy/recall/F1
  table1_dataset_stats.png       ← Dataset statistics table
  table2_model_comparison.png    ← Full metrics table (publication ready)
  paper_stats.txt                ← All numbers in one text file
"""

import os, re, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from tqdm import tqdm
from scipy import stats as scipy_stats

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score,
                             roc_curve, precision_recall_curve,
                             average_precision_score, classification_report)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import textstat
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

for r in ["stopwords","wordnet","omw-1.4"]:
    try: nltk.data.find(f"corpora/{r}")
    except LookupError: nltk.download(r, quiet=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV   = os.path.join(BASE_DIR, "prepared_dataset.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUT_DIR     = os.path.join(BASE_DIR, "paper_results")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH     = os.path.join(MODELS_DIR, "depression_model.pkl")
TFIDF_PATH     = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
THRESHOLD_PATH = os.path.join(MODELS_DIR, "threshold.pkl")
SCALER_PATH    = os.path.join(MODELS_DIR, "scaler.pkl")
IMPUTER_PATH   = os.path.join(MODELS_DIR, "imputer.pkl")

# ── Style ──────────────────────────────────────────────────────────────────────
BG      = "#0d1117"
BG2     = "#161b22"
GRID    = "#21262d"
WHITE   = "#e6edf3"
MUTED   = "#8b949e"
BLUE    = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#d29922"
RED     = "#f85149"
PURPLE  = "#bc8cff"
TEAL    = "#39d353"

MODEL_COLORS = {
    "Random Forest": ORANGE,
    "XGBoost":       BLUE,
    "LightGBM":      GREEN,
    "Ensemble":      PURPLE,
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   BG2,
    "axes.edgecolor":   GRID,
    "axes.labelcolor":  WHITE,
    "text.color":       WHITE,
    "xtick.color":      MUTED,
    "ytick.color":      MUTED,
    "grid.color":       GRID,
    "grid.linewidth":   0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})

# ── NLP helpers (identical to train_model.py) ─────────────────────────────────
NEGATION_WORDS = {"not","no","never","nor","neither","without","hardly",
    "barely","scarcely","nobody","nothing","nowhere","none","cannot",
    "won't","wouldn't","shouldn't","couldn't","doesn't","didn't",
    "isn't","aren't","wasn't","weren't","haven't","hasn't","hadn't"}
EMPTY_MARKERS  = {"[deleted]","[removed]"}
STOP_WORDS     = set(stopwords.words("english")) - NEGATION_WORDS
lemmatizer     = WordNetLemmatizer()
sid            = SentimentIntensityAnalyzer()

ABSOLUTIST_WORDS     = {"always","never","nothing","everything","everyone","nobody","completely","absolutely","totally","entirely","forever","impossible","certain","definitely","must","all","every","none","no one","constant","constantly"}
FIRST_PERSON_SING    = {"i","me","my","mine","myself"}
FIRST_PERSON_PLURAL  = {"we","us","our","ours","ourselves"}
COGNITIVE_DISTORTION = {"worthless","useless","hopeless","helpless","stupid","idiot","pathetic","failure","loser","burden","weak","broken","damaged","ruined","destroyed","empty","hollow","numb","pointless","meaningless","exhausted","drained","overwhelmed"}
DEPRESSION_PHRASES   = ["want to die","wanna die","kill myself","end my life","no reason to live","don't want to live","tired of living","sick of life","give up","no hope","nobody cares","feel empty","hate myself","hate my life","can't sleep","better off dead","better off without me"]
POSITIVE_EMOTION     = {"happy","happiness","joy","joyful","excited","love","loved","wonderful","amazing","great","good","grateful","thankful","blessed","proud","motivated","hopeful","optimistic","positive","better","improve","succeed","laugh","smile","fun","enjoy"}
ISOLATION_WORDS      = {"alone","lonely","isolated","isolating","isolation","nobody","no one","friendless","abandoned","rejected","unwanted","invisible","ignored","excluded","withdrawn"}
SOMATIC_WORDS        = {"insomnia","sleep","tired","fatigue","exhausted","weak","appetite","eating","weight","pain","ache","headache","nausea","sick","ill","unwell","body","physical"}

def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = text.strip()
    if text in EMPTY_MARKERS or not text: return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(lemmatizer.lemmatize(w) for w in text.split()
                    if w not in STOP_WORDS or w in NEGATION_WORDS)

def get_sentiment(text):
    if not isinstance(text, str) or not text.strip():
        return {"pos":0.0,"neg":0.0,"neu":1.0,"compound":0.0}
    try:
        s = sid.polarity_scores(text)
        return {"pos":s["pos"],"neg":s["neg"],"neu":s["neu"],"compound":s["compound"]}
    except: return {"pos":0.0,"neg":0.0,"neu":1.0,"compound":0.0}

def extract_linguistic_features(text):
    zero = {k:0.0 for k in ["absolutist_ratio","first_person_singular_ratio","first_person_plural_ratio","cognitive_distortion_ratio","positive_emotion_ratio","isolation_ratio","somatic_ratio","depression_phrase_count","avg_word_length","type_token_ratio","caps_ratio","punct_density","exclamation_ratio","question_ratio","text_length","sentence_count","avg_sentence_length","readability_score","neg_pos_ratio","lexical_density"]}
    if not isinstance(text, str) or not text.strip(): return zero
    raw   = text.strip(); lower = raw.lower()
    clean = re.sub(r"[^a-z\s]"," ",lower); words = clean.split(); n = max(len(words),1)
    try:
        rd = textstat.flesch_reading_ease(raw)
        rd = 50.0 if (rd is None or np.isnan(rd) or np.isinf(rd)) else float(np.clip(rd,-100,100))
    except: rd = 50.0
    neg_c = sum(1 for w in words if w in COGNITIVE_DISTORTION or w in ISOLATION_WORDS)
    pos_c = sum(1 for w in words if w in POSITIVE_EMOTION)
    sents = [s.strip() for s in re.split(r'[.!?]+',raw) if s.strip()]
    result = {
        "absolutist_ratio":            sum(1 for w in words if w in ABSOLUTIST_WORDS)/n,
        "first_person_singular_ratio": sum(1 for w in words if w in FIRST_PERSON_SING)/n,
        "first_person_plural_ratio":   sum(1 for w in words if w in FIRST_PERSON_PLURAL)/n,
        "cognitive_distortion_ratio":  sum(1 for w in words if w in COGNITIVE_DISTORTION)/n,
        "positive_emotion_ratio":      sum(1 for w in words if w in POSITIVE_EMOTION)/n,
        "isolation_ratio":             sum(1 for w in words if w in ISOLATION_WORDS)/n,
        "somatic_ratio":               sum(1 for w in words if w in SOMATIC_WORDS)/n,
        "depression_phrase_count":     float(sum(1 for p in DEPRESSION_PHRASES if p in lower)),
        "avg_word_length":             float(np.mean([len(w) for w in words])) if words else 0.0,
        "type_token_ratio":            len(set(words))/n,
        "caps_ratio":                  sum(1 for c in raw if c.isupper())/max(len(raw),1),
        "punct_density":               sum(1 for c in raw if c in ".,!?;:")/max(len(raw),1),
        "exclamation_ratio":           raw.count("!")/max(len(raw),1),
        "question_ratio":              raw.count("?")/max(len(raw),1),
        "text_length":                 float(len(words)),
        "sentence_count":              float(max(len(sents),1)),
        "avg_sentence_length":         n/max(len(sents),1),
        "readability_score":           rd,
        "neg_pos_ratio":               neg_c/max(pos_c,1),
        "lexical_density":             len([w for w in words if w not in STOP_WORDS])/n,
    }
    return {k:(0.0 if (v is None or np.isnan(v) or np.isinf(v)) else v) for k,v in result.items()}

def compute_temporal_features(compounds, ling_df):
    arr = compounds.astype(float)
    if len(arr) > 1:
        x = np.arange(len(arr),dtype=float)
        slope,_,r,*_ = scipy_stats.linregress(x,arr)
        trend = float(slope); conf = float(abs(r))
    else: trend = conf = 0.0
    worsening = 0.0
    if len(arr) > 2:
        h = len(arr)//2; worsening = float(np.mean(arr[:h]) - np.mean(arr[h:]))
    neg_runs = cur = 0
    for v in arr:
        if v < -0.05: cur+=1; neg_runs=max(neg_runs,cur)
        else: cur=0
    return np.array([
        float(np.mean(arr)), float(np.var(arr)) if len(arr)>1 else 0,
        float(np.std(arr))  if len(arr)>1 else 0,
        float(np.mean(arr<-0.05)), float(np.mean(arr<-0.3)), float(np.mean(arr<-0.6)),
        float(np.mean(arr>0.05)), float(len(arr)), trend, conf, worsening, float(neg_runs),
        float(ling_df["absolutist_ratio"].mean()),
        float(ling_df["first_person_singular_ratio"].mean()),
        float(ling_df["cognitive_distortion_ratio"].mean()),
        float(ling_df["positive_emotion_ratio"].mean()),
        float(ling_df["isolation_ratio"].mean()),
        float(ling_df["somatic_ratio"].mean()),
        float(ling_df["depression_phrase_count"].sum()),
        float(ling_df["readability_score"].mean()),
        float(ling_df["neg_pos_ratio"].mean()),
        float(ling_df["text_length"].mean()),
        float(ling_df["type_token_ratio"].mean()),
        float(ling_df["caps_ratio"].mean()),
    ], dtype=np.float32)



# ══════════════════════════════════════════════════════════════════════════════
#  ENSEMBLE MODEL CLASS — must match train_model.py exactly for pickle to load
# ══════════════════════════════════════════════════════════════════════════════

class EnsembleModel:
    """Wraps XGBoost + LightGBM + RandomForest with weighted soft voting."""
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
#  BUILD FEATURES
# ══════════════════════════════════════════════════════════════════════════════
def build_features(df, tfidf, clf, imputer, scaler):
    tqdm.pandas(desc="  clean_text"); df["clean_text"] = df["text"].progress_apply(preprocess_text)
    tqdm.pandas(desc="  sentiment");  sent_df = df["text"].progress_apply(lambda t: pd.Series(get_sentiment(t))); df = pd.concat([df,sent_df],axis=1)
    tqdm.pandas(desc="  linguistic"); ling_df = df["text"].progress_apply(lambda t: pd.Series(extract_linguistic_features(t))); df = pd.concat([df,ling_df],axis=1)
    LING_COLS = list(ling_df.columns)
    print("  Transforming TF-IDF …")
    tfidf_sparse = tfidf.transform(df["clean_text"]); n_tfidf = tfidf_sparse.shape[1]
    sent_arr = df[["pos","neg","neu","compound"]].values.astype(np.float32)
    ling_arr = df[LING_COLS].values.astype(np.float32)
    df["_row"] = np.arange(len(df))
    user_row_map = df.groupby("user_id")["_row"].apply(list).to_dict()
    user_labels  = df.groupby("user_id")["label"].first().to_dict()
    X_rows, y_rows, compounds_list, labels_list = [], [], [], []
    for uid, idx_list in tqdm(user_row_map.items(), desc="  aggregating"):
        idx   = np.array(idx_list,dtype=int); label = int(user_labels[uid])
        mean_tfidf = np.asarray(tfidf_sparse[idx].mean(axis=0)).flatten().astype(np.float32)
        mean_sent  = sent_arr[idx].mean(axis=0)
        std_sent   = sent_arr[idx].std(axis=0) if len(idx)>1 else np.zeros(4)
        mean_ling  = ling_arr[idx].mean(axis=0); max_ling = ling_arr[idx].max(axis=0)
        temporal   = compute_temporal_features(sent_arr[idx,3], pd.DataFrame(ling_arr[idx],columns=LING_COLS))
        X_rows.append(np.concatenate([mean_tfidf,mean_sent,std_sent,mean_ling,max_ling,temporal]))
        y_rows.append(label)
        compounds_list.append(float(np.mean(sent_arr[idx,3])))
        labels_list.append(label)
    X = np.vstack(X_rows).astype(np.float32); y = np.array(y_rows,dtype=int)
    X = np.nan_to_num(X,nan=0.0,posinf=1e6,neginf=-1e6)
    if imputer: X[:,n_tfidf:] = imputer.transform(X[:,n_tfidf:])
    X = np.nan_to_num(X,nan=0.0,posinf=1e6,neginf=-1e6)
    if scaler:  X[:,n_tfidf:] = scaler.transform(X[:,n_tfidf:])
    expected = len(clf.feature_names_) if hasattr(clf,"feature_names_") else X.shape[1]
    if X.shape[1]<expected: X=np.pad(X,((0,0),(0,expected-X.shape[1])))
    elif X.shape[1]>expected: X=X[:,:expected]
    return X, y, np.array(compounds_list), np.array(labels_list)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓ Saved: {name}")
    return path

def styled_ax(ax):
    ax.set_facecolor(BG2); ax.grid(True, alpha=0.3)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)

def draw_confusion_matrix(cm, title, ax):
    cmap = mcolors.LinearSegmentedColormap.from_list("cm",[BG2,"#1f4e79",BLUE])
    im = ax.imshow(cm, cmap=cmap, vmin=0)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Control","Depressed"], fontsize=11, color=WHITE)
    ax.set_yticklabels(["Control","Depressed"], fontsize=11, color=WHITE)
    ax.set_xlabel("Predicted", fontsize=12, color=WHITE)
    ax.set_ylabel("Actual",    fontsize=12, color=WHITE)
    ax.set_title(title, fontsize=13, color=WHITE, pad=12, fontweight="bold")
    labels = [["TN","FP"],["FN","TP"]]
    for i in range(2):
        for j in range(2):
            col = BG if cm[i,j] > cm.max()*0.5 else WHITE
            ax.text(j, i, f"{cm[i,j]}\n{labels[i][j]}", ha="center", va="center",
                    fontsize=20, fontweight="bold", color=col)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.tick_params(colors=MUTED)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("="*60)
    print("Generating paper results …")
    print("="*60)

    # ── Load artefacts ─────────────────────────────────────────────────────────
    ensemble  = joblib.load(MODEL_PATH)
    tfidf     = joblib.load(TFIDF_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH)) if os.path.isfile(THRESHOLD_PATH) else 0.16
    scaler    = joblib.load(SCALER_PATH)  if os.path.isfile(SCALER_PATH)  else None
    imputer   = joblib.load(IMPUTER_PATH) if os.path.isfile(IMPUTER_PATH) else None
    n_tfidf   = ensemble.n_tfidf_feats_

    # ── Load data ──────────────────────────────────────────────────────────────
    df = pd.read_csv(INPUT_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].str.strip().isin({"","[deleted]","[removed]"})]
    df.reset_index(drop=True, inplace=True)
    print(f"\nLoaded {len(df)} posts from {df['user_id'].nunique()} users.")

    n_users       = df["user_id"].nunique()
    n_posts       = len(df)
    n_depressed   = int((df.groupby("user_id")["label"].first()==1).sum())
    n_control     = n_users - n_depressed
    avg_posts     = n_posts / n_users

    # ── Build features ─────────────────────────────────────────────────────────
    print("\nBuilding features …")
    X, y, compounds, labels = build_features(df, tfidf, ensemble, imputer, scaler)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # ── Retrain RF baseline (untuned, same split) ──────────────────────────────
    print("\nRetraining RF baseline for comparison …")
    rf_base = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=42, n_jobs=-1)
    rf_base.fit(X_train, y_train)
    rf_proba = rf_base.predict_proba(X_test)[:,1]
    rf_pred  = (rf_proba >= 0.5).astype(int)   # default threshold

    # Ensemble predictions
    ens_proba = ensemble.predict_proba(X_test)[:,1]
    ens_pred  = (ens_proba >= threshold).astype(int)

    # Individual XGB/LGB from ensemble
    xgb_proba = ensemble.xgb_model.predict_proba(X_test)[:,1]
    lgb_proba = ensemble.lgb_model.predict_proba(X_test)[:,1]
    xgb_pred  = (xgb_proba >= threshold).astype(int)
    lgb_pred  = (lgb_proba >= threshold).astype(int)

    # ── Collect metrics ────────────────────────────────────────────────────────
    results = {}
    for name, proba, pred in [
        ("Random Forest", rf_proba,  rf_pred),
        ("XGBoost",       xgb_proba, xgb_pred),
        ("LightGBM",      lgb_proba, lgb_pred),
        ("Ensemble",      ens_proba, ens_pred),
    ]:
        cm  = confusion_matrix(y_test, pred)
        tn,fp,fn,tp = cm.ravel()
        results[name] = {
            "accuracy":  accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall":    recall_score(y_test, pred, zero_division=0),
            "f1":        f1_score(y_test, pred, zero_division=0),
            "auc":       roc_auc_score(y_test, proba),
            "ap":        average_precision_score(y_test, proba),
            "cm":        cm,
            "tn":tn,"fp":fp,"fn":fn,"tp":tp,
            "proba":     proba,
            "pred":      pred,
        }
        fpr,tpr,_ = roc_curve(y_test, proba)
        results[name]["fpr"] = fpr
        results[name]["tpr"] = tpr
        prec_vals,rec_vals,_ = precision_recall_curve(y_test, proba)
        results[name]["prec_vals"] = prec_vals
        results[name]["rec_vals"]  = rec_vals

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 1 — ROC curves all 4 models
    # ══════════════════════════════════════════════════════════════════════════
    print("\nGenerating figures …")
    fig, ax = plt.subplots(figsize=(8,6.5)); styled_ax(ax)
    ax.plot([0,1],[0,1],"--",color=MUTED,lw=1,alpha=0.6)
    for name,col in MODEL_COLORS.items():
        r = results[name]
        lw = 3 if name=="Ensemble" else 1.8
        ax.plot(r["fpr"],r["tpr"],color=col,lw=lw,
                label=f"{name}  (AUC={r['auc']:.4f})")
    ax.fill_between(results["Ensemble"]["fpr"],
                    results["Ensemble"]["tpr"], alpha=0.06, color=PURPLE)
    ax.set_xlabel("False Positive Rate",fontsize=13); ax.set_ylabel("True Positive Rate",fontsize=13)
    ax.set_title("ROC Curves — All Models",fontsize=15,fontweight="bold",color=WHITE,pad=14)
    ax.legend(facecolor=BG2,edgecolor=GRID,labelcolor=WHITE,fontsize=11,loc="lower right")
    ax.set_xlim(-0.01,1.01); ax.set_ylim(-0.01,1.05)
    ax.text(0.55,0.08,
            f"Best: Ensemble  AUC = {results['Ensemble']['auc']:.4f}",
            transform=ax.transAxes,fontsize=10,color=WHITE,
            bbox=dict(facecolor=BG2,edgecolor=PURPLE,boxstyle="round,pad=0.4"))
    save(fig,"fig1_roc_comparison.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 2 — Confusion matrices 2×2 grid
    # ══════════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(2,2,figsize=(10,9))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Confusion Matrices — All Models",fontsize=15,fontweight="bold",
                 color=WHITE,y=1.01)
    for ax,(name,col) in zip(axes.flat, MODEL_COLORS.items()):
        draw_confusion_matrix(results[name]["cm"], name, ax)
    plt.tight_layout(pad=2.0)
    save(fig,"fig2_all_confusion_matrices.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 3 — Individual CM: Ensemble (high-res, publication ready)
    # ══════════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(5.5,5)); fig.patch.set_facecolor(BG)
    draw_confusion_matrix(results["Ensemble"]["cm"],
                          "Confusion Matrix — Ensemble Model", ax)
    r = results["Ensemble"]
    fig.text(0.5,-0.04,
             f"Accuracy={r['accuracy']:.3f}  Precision={r['precision']:.3f}"
             f"  Recall={r['recall']:.3f}  F1={r['f1']:.3f}",
             ha="center",fontsize=11,color=MUTED)
    save(fig,"fig3_confusion_ensemble.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 4 — Individual CM: Random Forest baseline
    # ══════════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(5.5,5)); fig.patch.set_facecolor(BG)
    draw_confusion_matrix(results["Random Forest"]["cm"],
                          "Confusion Matrix — Random Forest (Baseline)", ax)
    r = results["Random Forest"]
    fig.text(0.5,-0.04,
             f"Accuracy={r['accuracy']:.3f}  Precision={r['precision']:.3f}"
             f"  Recall={r['recall']:.3f}  F1={r['f1']:.3f}",
             ha="center",fontsize=11,color=MUTED)
    save(fig,"fig4_confusion_rf.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 5 — Precision-Recall curves all models
    # ══════════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(8,6)); styled_ax(ax)
    baseline = y_test.mean()
    ax.axhline(baseline,color=MUTED,lw=1,linestyle="--",
               label=f"Baseline (random) = {baseline:.2f}")
    for name,col in MODEL_COLORS.items():
        r = results[name]; lw = 3 if name=="Ensemble" else 1.8
        ax.plot(r["rec_vals"],r["prec_vals"],color=col,lw=lw,
                label=f"{name}  (AP={r['ap']:.4f})")
    ax.fill_between(results["Ensemble"]["rec_vals"],
                    results["Ensemble"]["prec_vals"],alpha=0.07,color=PURPLE)
    ax.set_xlabel("Recall",fontsize=13); ax.set_ylabel("Precision",fontsize=13)
    ax.set_title("Precision-Recall Curves — All Models",fontsize=15,
                 fontweight="bold",color=WHITE,pad=14)
    ax.legend(facecolor=BG2,edgecolor=GRID,labelcolor=WHITE,fontsize=11)
    ax.set_xlim(0,1.01); ax.set_ylim(0,1.05)
    save(fig,"fig5_precision_recall.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 6 — Feature importance (XGBoost top 20)
    # ══════════════════════════════════════════════════════════════════════════
    xgb_clf     = ensemble.xgb_model
    feat_names  = ensemble.feature_names_ if hasattr(ensemble,"feature_names_") else [f"f{i}" for i in range(X.shape[1])]
    importances = xgb_clf.feature_importances_

    # Group TF-IDF features together
    tfidf_mask  = np.array(["tfidf_" in str(f) for f in feat_names])
    other_idx   = np.where(~tfidf_mask)[0]
    other_names = [feat_names[i] for i in other_idx]
    other_imp   = importances[other_idx]
    tfidf_total = importances[tfidf_mask].sum()

    # Map to readable names
    rename = {
        "avg_sentiment":"avg sentiment","sentiment_variance":"sentiment variance",
        "negative_ratio":"negative ratio","strong_neg_ratio":"strong neg ratio",
        "very_strong_neg":"very strong neg","sentiment_trend":"sentiment trend",
        "worsening":"worsening trend","longest_neg_run":"longest neg run",
        "avg_absolutist":"absolutist words","avg_first_person":"1st person pronouns",
        "avg_cogdist":"cognitive distortions","avg_positive_emo":"positive emotion",
        "avg_isolation":"isolation words","avg_somatic":"somatic words",
        "total_phrases":"depression phrases","avg_readability":"readability",
        "avg_neg_pos_ratio":"neg/pos ratio","avg_text_length":"text length",
        "avg_type_token":"type-token ratio","avg_caps":"capitalisation",
        "posting_frequency":"posting frequency","trend_confidence":"trend confidence",
    }
    display_names = [rename.get(n.replace("mean_ling_","").replace("max_ling_","").replace("mean_sent_","sent_").replace("std_sent_","std_sent_"), n) for n in other_names]

    # Sort and take top 20 (non-TFIDF) + add TF-IDF aggregate
    sort_idx  = np.argsort(other_imp)[::-1][:19]
    top_names = [display_names[i] for i in sort_idx] + ["TF-IDF (5000 features)"]
    top_imp   = list(other_imp[sort_idx]) + [tfidf_total]
    sort_final = np.argsort(top_imp)
    top_names  = [top_names[i] for i in sort_final]
    top_imp    = [top_imp[i] for i in sort_final]

    colors = [TEAL if "TF-IDF" in n else BLUE for n in top_names]
    fig, ax = plt.subplots(figsize=(9,8)); styled_ax(ax)
    bars = ax.barh(range(len(top_names)), top_imp, color=colors, alpha=0.85, height=0.7)
    ax.set_yticks(range(len(top_names))); ax.set_yticklabels(top_names,fontsize=10)
    ax.set_xlabel("Feature Importance (XGBoost gain)",fontsize=12)
    ax.set_title("Top Feature Importances — XGBoost",fontsize=14,
                 fontweight="bold",color=WHITE,pad=12)
    legend_patches = [mpatches.Patch(color=TEAL,label="TF-IDF (aggregate)"),
                      mpatches.Patch(color=BLUE,label="Linguistic / temporal")]
    ax.legend(handles=legend_patches,facecolor=BG2,edgecolor=GRID,
              labelcolor=WHITE,fontsize=10,loc="lower right")
    for bar in bars:
        ax.text(bar.get_width()+0.0003, bar.get_y()+bar.get_height()/2,
                f"{bar.get_width():.4f}", va="center", ha="left",
                fontsize=8, color=MUTED)
    save(fig,"fig6_feature_importance.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 7 — Sentiment distribution: Depressed vs Control
    # ══════════════════════════════════════════════════════════════════════════
    dep_comp  = compounds[labels==1]
    ctrl_comp = compounds[labels==0]

    fig, axes = plt.subplots(1,2,figsize=(12,5)); fig.patch.set_facecolor(BG)
    # Histogram
    ax = axes[0]; styled_ax(ax)
    bins = np.linspace(-1,1,40)
    ax.hist(ctrl_comp,bins=bins,alpha=0.65,color=GREEN, label=f"Control  (n={len(ctrl_comp)})")
    ax.hist(dep_comp, bins=bins,alpha=0.65,color=RED,   label=f"Depressed (n={len(dep_comp)})")
    ax.axvline(ctrl_comp.mean(),color=GREEN,lw=2,linestyle="--",
               label=f"Control mean={ctrl_comp.mean():.3f}")
    ax.axvline(dep_comp.mean(), color=RED,  lw=2,linestyle="--",
               label=f"Depressed mean={dep_comp.mean():.3f}")
    ax.set_xlabel("Mean VADER compound score",fontsize=12)
    ax.set_ylabel("Number of users",fontsize=12)
    ax.set_title("Sentiment Distribution",fontsize=13,fontweight="bold",color=WHITE)
    ax.legend(facecolor=BG2,edgecolor=GRID,labelcolor=WHITE,fontsize=9)
    # Box plot
    ax = axes[1]; styled_ax(ax)
    bp = ax.boxplot([ctrl_comp,dep_comp], patch_artist=True,
                    labels=["Control","Depressed"],
                    medianprops=dict(color=WHITE,lw=2),
                    whiskerprops=dict(color=MUTED),
                    capprops=dict(color=MUTED),
                    flierprops=dict(marker="o",markerfacecolor=MUTED,markersize=3,alpha=0.5))
    bp["boxes"][0].set_facecolor(GREEN+"55")
    bp["boxes"][1].set_facecolor(RED+"55")
    bp["boxes"][0].set_edgecolor(GREEN)
    bp["boxes"][1].set_edgecolor(RED)
    ax.set_ylabel("VADER compound score",fontsize=12)
    ax.set_title("Sentiment Boxplot",fontsize=13,fontweight="bold",color=WHITE)
    ax.tick_params(colors=MUTED)
    plt.suptitle("VADER Sentiment — Depressed vs Control Users",
                 fontsize=14,fontweight="bold",color=WHITE,y=1.02)
    plt.tight_layout()
    save(fig,"fig7_sentiment_distribution.png")

    # ══════════════════════════════════════════════════════════════════════════
    # FIG 8 — Model comparison bar chart (publication ready)
    # ══════════════════════════════════════════════════════════════════════════
    metrics = ["accuracy","precision","recall","f1","auc"]
    labels_m = ["Accuracy","Precision","Recall","F1","ROC-AUC"]
    model_order = ["Random Forest","XGBoost","LightGBM","Ensemble"]
    x = np.arange(len(metrics)); width = 0.2

    fig, ax = plt.subplots(figsize=(11,6)); styled_ax(ax)
    for i,(name,col) in enumerate(MODEL_COLORS.items()):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i*width, vals, width, label=name, color=col, alpha=0.85)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8, color=WHITE, rotation=90)
    ax.set_xticks(x + width*1.5); ax.set_xticklabels(labels_m,fontsize=12)
    ax.set_ylabel("Score",fontsize=13); ax.set_ylim(0,1.15)
    ax.set_title("Model Performance Comparison",fontsize=15,fontweight="bold",
                 color=WHITE,pad=14)
    ax.legend(facecolor=BG2,edgecolor=GRID,labelcolor=WHITE,fontsize=11)
    ax.axhline(0.95,color=MUTED,lw=0.8,linestyle=":",alpha=0.5)
    ax.text(3.8,0.955,"0.95",fontsize=8,color=MUTED)
    save(fig,"fig8_model_comparison_bar.png")

    # ══════════════════════════════════════════════════════════════════════════
    # TABLE 1 — Dataset statistics (publication quality)
    # ══════════════════════════════════════════════════════════════════════════
    posts_per_user = df.groupby("user_id").size()
    dep_users      = df[df["label"]==1]["user_id"].unique()
    ctrl_users     = df[df["label"]==0]["user_id"].unique()
    dep_posts_avg  = df[df["user_id"].isin(dep_users)].groupby("user_id").size().mean()
    ctrl_posts_avg = df[df["user_id"].isin(ctrl_users)].groupby("user_id").size().mean()

    table_data = [
        ["Total users",              f"{n_users:,}"],
        ["Total posts",              f"{n_posts:,}"],
        ["Depressed users",          f"{n_depressed} ({n_depressed/n_users*100:.1f}%)"],
        ["Control users",            f"{n_control} ({n_control/n_users*100:.1f}%)"],
        ["Avg posts / user",         f"{avg_posts:.1f}"],
        ["Avg posts / depressed",    f"{dep_posts_avg:.1f}"],
        ["Avg posts / control",      f"{ctrl_posts_avg:.1f}"],
        ["Min posts (any user)",     f"{posts_per_user.min()}"],
        ["Max posts (any user)",     f"{posts_per_user.max():,}"],
        ["Training users (80%)",     f"{len(y_train)} ({y_train.sum()} depressed)"],
        ["Test users (20%)",         f"{len(y_test)} ({y_test.sum()} depressed)"],
        ["TF-IDF vocabulary size",   "5,000"],
        ["Total features per user",  "5,072"],
    ]

    fig, ax = plt.subplots(figsize=(8,5.5)); fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG); ax.axis("off")
    ax.set_title("Table 1: Dataset Statistics — eRisk Reddit Dataset",
                 fontsize=14,fontweight="bold",color=WHITE,pad=16,loc="left")
    col_widths = [0.55, 0.45]
    headers = ["Property","Value"]
    all_rows = [headers] + table_data
    for row_i, row in enumerate(all_rows):
        for col_i, cell in enumerate(row):
            x_pos = sum(col_widths[:col_i])
            bg_color = BG if row_i % 2 == 0 else BG2
            if row_i == 0: bg_color = "#1f4e79"
            rect = mpatches.FancyBboxPatch((x_pos, 1-(row_i+1)*0.075),
                                            col_widths[col_i], 0.07,
                                            boxstyle="square,pad=0",
                                            facecolor=bg_color, edgecolor=GRID,
                                            linewidth=0.5, transform=ax.transAxes)
            ax.add_patch(rect)
            fw = "bold" if row_i==0 else "normal"
            fc = WHITE if row_i==0 else (WHITE if col_i==0 else GREEN)
            ax.text(x_pos+col_widths[col_i]/2, 1-(row_i+0.5)*0.075,
                    cell, ha="center", va="center",
                    fontsize=10, fontweight=fw, color=fc,
                    transform=ax.transAxes)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    save(fig,"table1_dataset_stats.png")

    # ══════════════════════════════════════════════════════════════════════════
    # TABLE 2 — Full model metrics (publication quality)
    # ══════════════════════════════════════════════════════════════════════════
    headers2 = ["Model","Accuracy","Precision","Recall","F1","ROC-AUC","AP","TP/Total"]
    rows2 = []
    for name in model_order:
        r = results[name]
        tp_str = f"{r['tp']}/{r['tp']+r['fn']}"
        rows2.append([name,
                      f"{r['accuracy']:.4f}",
                      f"{r['precision']:.4f}",
                      f"{r['recall']:.4f}",
                      f"{r['f1']:.4f}",
                      f"{r['auc']:.4f}",
                      f"{r['ap']:.4f}",
                      tp_str])

    fig, ax = plt.subplots(figsize=(13,3.5)); fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG); ax.axis("off")
    ax.set_title("Table 2: Model Performance Comparison on Test Set (n=182 users)",
                 fontsize=13,fontweight="bold",color=WHITE,pad=16,loc="left")
    col_w = [0.16,0.10,0.10,0.10,0.10,0.10,0.10,0.12]
    all_rows2 = [headers2] + rows2
    for row_i,row in enumerate(all_rows2):
        for col_i,cell in enumerate(row):
            x_pos = sum(col_w[:col_i])
            is_ensemble = (row_i > 0 and row[0]=="Ensemble")
            bg = "#1f4e79" if row_i==0 else ("#1a2a1a" if is_ensemble else (BG if row_i%2==0 else BG2))
            rect = mpatches.FancyBboxPatch((x_pos, 1-(row_i+1)*0.19),
                                            col_w[col_i], 0.18,
                                            boxstyle="square,pad=0",
                                            facecolor=bg, edgecolor=GRID,
                                            linewidth=0.5, transform=ax.transAxes)
            ax.add_patch(rect)
            fw = "bold" if (row_i==0 or is_ensemble) else "normal"
            fc = WHITE if row_i==0 else (GREEN if is_ensemble else MUTED if col_i==0 else WHITE)
            # Highlight best values in each column
            if row_i > 0 and col_i > 0:
                col_vals = [float(rows2[r][col_i].split("/")[0]) if "/" not in rows2[r][col_i] else float(rows2[r][col_i].split("/")[0]) for r in range(len(rows2)) if col_i < len(rows2[r])]
                try:
                    this_val = float(cell.split("/")[0])
                    if this_val == max(col_vals): fc = GREEN
                except: pass
            ax.text(x_pos+col_w[col_i]/2, 1-(row_i+0.5)*0.19,
                    cell, ha="center", va="center",
                    fontsize=9.5, fontweight=fw, color=fc,
                    transform=ax.transAxes)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    save(fig,"table2_model_comparison.png")

    # ══════════════════════════════════════════════════════════════════════════
    # TEXT REPORT — All numbers for copy-paste into paper
    # ══════════════════════════════════════════════════════════════════════════
    report_path = os.path.join(OUT_DIR,"paper_stats.txt")
    with open(report_path,"w") as f:
        f.write("PAPER STATISTICS — Copy these numbers into your paper\n")
        f.write("="*60+"\n\n")
        f.write("DATASET\n-------\n")
        f.write(f"Total users         : {n_users}\n")
        f.write(f"Total posts         : {n_posts:,}\n")
        f.write(f"Depressed users     : {n_depressed} ({n_depressed/n_users*100:.1f}%)\n")
        f.write(f"Control users       : {n_control} ({n_control/n_users*100:.1f}%)\n")
        f.write(f"Avg posts/user      : {avg_posts:.1f}\n")
        f.write(f"Avg posts/depressed : {dep_posts_avg:.1f}\n")
        f.write(f"Avg posts/control   : {ctrl_posts_avg:.1f}\n")
        f.write(f"Train/test split    : 80/20 stratified\n")
        f.write(f"Training users      : {len(y_train)} ({y_train.sum()} depressed)\n")
        f.write(f"Test users          : {len(y_test)} ({y_test.sum()} depressed)\n\n")
        f.write("MODEL RESULTS\n-------------\n")
        for name in model_order:
            r = results[name]
            f.write(f"\n{name}:\n")
            f.write(f"  Accuracy  : {r['accuracy']:.4f}\n")
            f.write(f"  Precision : {r['precision']:.4f}\n")
            f.write(f"  Recall    : {r['recall']:.4f}\n")
            f.write(f"  F1        : {r['f1']:.4f}\n")
            f.write(f"  ROC-AUC   : {r['auc']:.4f}\n")
            f.write(f"  Avg Prec  : {r['ap']:.4f}\n")
            f.write(f"  CM: TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}\n")
            f.write(f"  Depressed found: {r['tp']}/{r['tp']+r['fn']}\n")
        f.write("\n\nCLASSIFICATION REPORTS\n----------------------\n")
        for name in model_order:
            f.write(f"\n--- {name} ---\n")
            f.write(classification_report(y_test, results[name]["pred"],
                                          target_names=["Control","Depressed"],
                                          zero_division=0))
        f.write("\n\nSENTIMENT STATISTICS\n--------------------\n")
        f.write(f"Control   mean compound : {ctrl_comp.mean():.4f} ± {ctrl_comp.std():.4f}\n")
        f.write(f"Depressed mean compound : {dep_comp.mean():.4f} ± {dep_comp.std():.4f}\n")
    print(f"\n  ✓ Saved: paper_stats.txt")

    print("\n" + "="*60)
    print("ALL RESULTS GENERATED")
    print(f"Output folder: {OUT_DIR}")
    print("="*60)
    print("\nFiles to use in your paper:")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f}")


if __name__ == "__main__":
    main()
