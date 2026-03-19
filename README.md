# 🧠 Temporal Depression Detection System

A **temporal-aware NLP and ensemble machine learning system** for early depression detection from Reddit social media data, trained on the **eRisk 2025** dataset.

> **Research Project** — Achieves **98.9% accuracy**, **95.0% recall**, and **ROC-AUC 0.9981** on the eRisk 2025 dataset using an XGBoost + LightGBM + Random Forest ensemble.

---

## Project Structure

```
depression_detection_project/
├── data/
│   └── erisk_dataset/
│       ├── all_combined/               ← Place subject JSON files here
│       └── shuffled_ground_truth_labels.txt
├── models/                             ← Saved model artefacts (auto-created)
│   ├── depression_model.pkl            ← Ensemble model (XGB + LGB + RF)
│   ├── tfidf_vectorizer.pkl
│   ├── threshold.pkl                   ← Optimised decision threshold (0.16)
│   ├── scaler.pkl
│   └── imputer.pkl
├── paper_results/                      ← Generated evaluation plots (auto-created)
├── dataset_preparation.py
├── train_model.py
├── evaluate_model.py
├── generate_paper_results.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create virtual environment

```bash
cd depression_detection_project
python -m venv myvenv

# Windows
myvenv\Scripts\activate

# Mac/Linux
source myvenv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Required libraries:**

```
pandas numpy scikit-learn nltk vaderSentiment joblib tqdm
streamlit matplotlib scipy textstat
xgboost lightgbm imbalanced-learn
```

---

## Dataset Setup

Place your eRisk 2025 dataset files in the correct folders:

```
data/erisk_dataset/all_combined/subject_001.json
data/erisk_dataset/all_combined/subject_002.json
...
data/erisk_dataset/shuffled_ground_truth_labels.txt
```

**Dataset stats (eRisk 2025):**

| Property           | Value              |
| ------------------ | ------------------ |
| Total users        | 909                |
| Total posts        | 419,186            |
| Depressed users    | 102 (11.2%)        |
| Control users      | 807 (88.8%)        |
| Avg posts / user   | 461.2              |
| Train / test split | 80 / 20 stratified |

---

## How to Run

### Step 1 — Prepare Dataset

```bash
python dataset_preparation.py
```

**Output:** `prepared_dataset.csv` (~419,186 posts extracted)

---

### Step 2 — Train Model

```bash
python train_model.py
```

Takes **15–25 minutes**. You will see:

```
Extracting linguistic features …
Applying SMOTE oversampling …
[1/3] Training XGBoost …
[2/3] Training LightGBM …
[3/3] Training Random Forest …
Cross-validating XGBoost (5-fold) …
Finding optimal decision threshold …
```

**Output:**

- `models/depression_model.pkl` — Ensemble model
- `models/tfidf_vectorizer.pkl`
- `models/threshold.pkl` — Optimal threshold (0.16)
- `models/scaler.pkl`
- `models/imputer.pkl`

---

### Step 3 — Evaluate Model

```bash
python evaluate_model.py
```

**Output:** Full metrics printed to console + `roc_curve.png`, `confusion_matrix.png`, `precision_recall_curve.png`, `evaluation_report.txt`

---

### Step 4 — Generate Paper Results

```bash
python generate_paper_results.py
```

**Output:** `paper_results/` folder containing all figures and tables for research paper use:

```
paper_results/
├── fig1_roc_comparison.png
├── fig2_all_confusion_matrices.png
├── fig3_confusion_ensemble.png
├── fig4_confusion_rf.png
├── fig5_precision_recall.png
├── fig6_feature_importance.png
├── fig7_sentiment_distribution.png
├── fig8_model_comparison_bar.png
├── table1_dataset_stats.png
├── table2_model_comparison.png
└── paper_stats.txt
```

---

### Step 5 — Run Streamlit App

```bash
streamlit run streamlit_app.py
```

Opens at: **http://localhost:8501**

---

## Model Architecture

### Feature Pipeline (5,072 features per user)

| Feature Group          | Count | Description                                                                                                                               |
| ---------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| TF-IDF                 | 5,000 | Trigrams (1–3), sublinear TF, sparse                                                                                                      |
| VADER Sentiment (mean) | 4     | pos, neg, neu, compound across all posts                                                                                                  |
| VADER Sentiment (std)  | 4     | Mood variability per user                                                                                                                 |
| Linguistic — mean      | 20    | LIWC-style: absolutist words, 1st-person pronouns, cognitive distortions, isolation words, somatic words, depression phrases, readability |
| Linguistic — max       | 20    | Max value catches even one severe post                                                                                                    |
| Temporal               | 24    | Sentiment trend, worsening, variance, negative run, posting frequency                                                                     |

### Ensemble Model

```
P_ensemble = 0.40 × P_XGBoost + 0.40 × P_LightGBM + 0.20 × P_RandomForest
```

| Component          | Config                                           |
| ------------------ | ------------------------------------------------ |
| XGBoost            | 500 trees, lr=0.05, scale_pos_weight=class ratio |
| LightGBM           | 500 trees, lr=0.05, leaf-wise growth, balanced   |
| Random Forest      | 300 trees, max_depth=20, balanced class weights  |
| SMOTE              | sampling_strategy=0.6, training set only         |
| Decision threshold | 0.16 (optimised for max F1, not default 0.50)    |

---

## Results

### Model Comparison (test set, n=182 users)

| Model                    | Accuracy   | Precision  | Recall     | F1         | ROC-AUC    | Found     |
| ------------------------ | ---------- | ---------- | ---------- | ---------- | ---------- | --------- |
| Random Forest (baseline) | 0.9396     | 1.0000     | 0.4500     | 0.6207     | 0.9900     | 9/20      |
| XGBoost                  | 0.9835     | 0.8696     | 1.0000     | 0.9302     | 0.9975     | 20/20     |
| LightGBM                 | 0.9835     | 0.9474     | 0.9000     | 0.9231     | 0.9960     | 18/20     |
| **Ensemble**             | **0.9890** | **0.9500** | **0.9500** | **0.9500** | **0.9981** | **19/20** |

> The ensemble correctly identifies **19 of 20 depressed users** — a 50 percentage point improvement in recall over the Random Forest baseline.

---

## Streamlit App

### Risk Zones

| Score       | Level            | Meaning                             |
| ----------- | ---------------- | ----------------------------------- |
| 0.00 – 0.25 | 🟢 SAFE          | No significant indicators           |
| 0.25 – 0.45 | 🟡 LOW RISK      | Mild negative patterns              |
| 0.45 – 0.65 | 🟠 MODERATE RISK | Multiple indicators present         |
| 0.65 – 0.80 | 🔴 HIGH RISK     | Strong depression signals           |
| 0.80 – 1.00 | 🟣 CRITICAL      | Severe — immediate attention needed |

### Scoring Logic

```
Step 1 — Model probability:
  raw_prob = ensemble.predict_proba(post_features)

Step 2 — Boost (normal posts):
  boosted = raw_prob
          + max(0, -compound) × 0.30     ← VADER negative sentiment
          + lexicon_score × 0.35          ← depression keyword match

Step 3 — Smoothing (asymmetric):
  if boosted > prev:  α = 0.55  (rises fast)
  else:               α = 0.25  (falls slowly)
  score = (1 - α) × prev + α × boosted
  score = clamp(score, 0.0, 1.0)
```

### Crisis Override (for panel demonstration)

If any **death, suicide, or self-harm phrase** is detected in a post, the score is **immediately forced to 0.95 (CRITICAL)** — bypassing the model entirely. This includes 113 phrases such as:

- `"suicide"`, `"want to die"`, `"kill myself"`, `"end my life"`
- `"feel like dying"`, `"no reason to live"`, `"better off dead"`
- `"cut myself"`, `"overdose"`, `"hang myself"`, `"slit my wrists"`
- `"done with life"`, `"can't go on"`, `"suicide note"`, `"last day alive"`

A red alert banner is shown with the exact trigger phrase and count of crisis posts.

---

## Key Design Decisions

**Why SMOTE?** The dataset has an 8:1 class imbalance (807 control vs 102 depressed). Without oversampling, models learn to always predict "control" and get 88% accuracy while missing all depressed users.

**Why threshold 0.16 instead of 0.50?** For depression detection, recall (finding all depressed users) matters more than precision. The threshold is swept from 0.10–0.70 and the value maximising F1 is saved automatically.

**Why run VADER on raw text?** Preprocessing removes negation words. "Not happy" becomes "happy" → VADER gives wrong positive score. Raw text preserves the true sentiment.

**Why mean AND max for linguistic features?** Mean captures the average pattern across all posts. Max catches even a single severely distressed post — clinically important.

---

## Disclaimer

> ⚠️ This tool is for **research and academic demonstration only**.
> It is **not a clinical diagnostic tool** and must not be used for real mental health assessments.
> All data used is anonymised. No attempt has been made to identify individuals.
> Dataset used under eRisk 2025 terms for academic research purposes only.
