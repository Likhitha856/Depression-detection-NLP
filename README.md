# Depression Detection Project

A **temporal-aware depression detection system** trained on the eRisk Reddit dataset.

---

## Project Structure

```
depression_detection_project/
├── data/
│   └── erisk_dataset/
│       ├── all_combined/          ← Place JSON files here
│       └── shuffled_ground_truth_labels.txt
├── models/                        ← Saved model artefacts (auto-created)
├── scripts/
├── dataset_preparation.py
├── train_model.py
├── evaluate_model.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create virtual environment (recommended)

```bash
cd depression_detection_project
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset Setup

Place your eRisk dataset files:

```
data/erisk_dataset/all_combined/subject_001.json
data/erisk_dataset/all_combined/subject_002.json
...
data/erisk_dataset/shuffled_ground_truth_labels.txt
```

---

## How to Run

### Step 1 — Prepare Dataset

```bash
python dataset_preparation.py
```

**Output:** `prepared_dataset.csv`

### Step 2 — Train Model

```bash
python train_model.py
```

**Output:**
- `models/depression_model.pkl`
- `models/tfidf_vectorizer.pkl`

### Step 3 — Evaluate Model (optional)

```bash
python evaluate_model.py
```

**Output:** Metrics printed + `roc_curve.png`

### Step 4 — Run Streamlit App

```bash
streamlit run streamlit_app.py
```

Open browser at: **http://localhost:8501**

---

## Features

| Feature | Description |
|---|---|
| TF-IDF | 5000 features, unigrams + bigrams |
| VADER Sentiment | pos, neg, neu, compound per post |
| Temporal Features | avg sentiment, variance, negative ratio, posting freq, trend |
| Model | Random Forest, 200 trees, balanced classes |
| Smoothing | `new = 0.7 × prev + 0.3 × raw` |
| Visualisation | Gradient meter + timeline graph |

---

## Risk Levels

| Score | Level |
|---|---|
| 0.00 – 0.25 | 🟢 SAFE |
| 0.25 – 0.50 | 🟡 LOW RISK |
| 0.50 – 0.75 | 🟠 MODERATE RISK |
| 0.75 – 1.00 | 🔴 HIGH RISK |

---

## Disclaimer

This tool is for **research and demonstration only**. It is not a clinical diagnostic tool.
