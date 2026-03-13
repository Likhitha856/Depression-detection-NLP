"""
dataset_preparation.py  — updated for actual eRisk JSON structure

Each JSON file is a LIST of conversation objects:
  [
    {
      "submission": { "user_id": "subject_0BFIcEh", "target": true,
                      "title": "...", "body": "...", "created_utc": "..." },
      "comments":   [
          { "user_id": "subject_xpUvUT4", "target": false, "body": "..." },
          { "user_id": "subject_0BFIcEh", "target": true,  "body": "..." },
      ]
    },
    ...
  ]

Only posts/comments where  target == True  are extracted.
"""

import os
import json
import pandas as pd
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data", "erisk_dataset", "all_combined")
LABELS_FILE = os.path.join(BASE_DIR, "data", "erisk_dataset",
                           "shuffled_ground_truth_labels.txt")
OUTPUT_CSV  = os.path.join(BASE_DIR, "prepared_dataset.csv")


# ══════════════════════════════════════════════════════════════════════════════
def load_labels(labels_path: str) -> dict:
    """Return {user_id_str -> int_label}. Supports comma and space separators."""
    labels = {}
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",") if "," in line else line.split()
            if len(parts) < 2:
                continue
            uid, lbl = parts[0].strip(), parts[1].strip()
            if uid.lower() in ("user_id", "subject", "id"):
                continue
            try:
                labels[uid] = int(lbl)
            except ValueError:
                pass
    return labels


def _post_to_record(post: dict) -> dict | None:
    """
    Convert a single submission or comment dict to a record dict.
    Returns None if target != True or text is empty.
    """
    # ── target filter ──────────────────────────────────────────────────────
    target_val = post.get("target", post.get("TARGET", None))
    if target_val is None:
        return None
    if isinstance(target_val, str):
        target_val = target_val.strip().lower() == "true"
    if not bool(target_val):
        return None

    # ── user id ────────────────────────────────────────────────────────────
    user_id = post.get("user_id", "unknown")

    # ── text  (title + body for submissions; body for comments) ────────────
    title = post.get("title", "") or ""
    body  = (post.get("body", "")
             or post.get("selftext", "")
             or post.get("text", "")) or ""
    text  = f"{title} {body}".strip()
    if not text:
        return None

    # ── timestamp ──────────────────────────────────────────────────────────
    ts = (post.get("created_utc")
          or post.get("date")
          or post.get("timestamp")
          or 0)

    return {"user_id": user_id, "timestamp": ts, "text": text}


def extract_posts_from_json(filepath: str) -> list[dict]:
    """
    Open one subject JSON and return all target=True post records.
    Handles the real eRisk structure: a list of conversation objects,
    each with a 'submission' dict and a 'comments' list.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"  [WARN] Could not read {os.path.basename(filepath)}: {e}")
        return []

    # Normalise to a list of conversation objects
    if isinstance(data, dict):
        # Maybe it's a single conversation, or has a wrapper key
        for key in ("posts", "WRITING", "data", "conversations"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            data = [data]   # treat whole dict as one conversation
    elif not isinstance(data, list):
        return []

    records = []
    for conversation in data:
        if not isinstance(conversation, dict):
            continue

        # submission
        submission = conversation.get("submission")
        if isinstance(submission, dict):
            rec = _post_to_record(submission)
            if rec:
                records.append(rec)

        # comments
        for comment in conversation.get("comments", []):
            if isinstance(comment, dict):
                rec = _post_to_record(comment)
                if rec:
                    records.append(rec)

    return records


# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("eRisk Dataset Preparation")
    print("=" * 60)

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Dataset folder not found:\n  {DATA_DIR}\n"
            "Place your eRisk JSON files inside  data/erisk_dataset/all_combined/"
        )
    if not os.path.isfile(LABELS_FILE):
        raise FileNotFoundError(
            f"Labels file not found:\n  {LABELS_FILE}"
        )

    # ── Load labels ────────────────────────────────────────────────────────────
    print(f"\nLoading labels from:\n  {LABELS_FILE}")
    labels = load_labels(LABELS_FILE)
    print(f"  → {len(labels)} labelled users found.")

    # ── Process JSON files ─────────────────────────────────────────────────────
    json_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".json"))
    print(f"\nProcessing {len(json_files)} JSON files …")

    all_records  = []
    empty_files  = []

    for fname in tqdm(json_files, unit="file"):
        fpath   = os.path.join(DATA_DIR, fname)
        records = extract_posts_from_json(fpath)
        if not records:
            empty_files.append(fname)
        all_records.extend(records)

    if empty_files:
        print(f"\n  [INFO] {len(empty_files)} files had no target=True posts "
              f"(first 3: {empty_files[:3]})")

    if not all_records:
        # Diagnostic peek
        if json_files:
            first = os.path.join(DATA_DIR, json_files[0])
            try:
                with open(first, "r", encoding="utf-8") as f:
                    sample = json.load(f)
                hint = f"Top-level type: {type(sample).__name__}"
                if isinstance(sample, list) and sample:
                    hint += f" | First item keys: {list(sample[0].keys()) if isinstance(sample[0], dict) else type(sample[0]).__name__}"
                elif isinstance(sample, dict):
                    hint += f" | Keys: {list(sample.keys())}"
            except Exception as e:
                hint = str(e)
            print(f"\nDiagnostic ({json_files[0]}): {hint}")

        raise ValueError(
            "No posts were extracted.\n"
            "Check that your JSON files contain 'submission'/'comments' keys\n"
            "and that at least some entries have  target: true."
        )

    df = pd.DataFrame(all_records)
    print(f"\n  → {len(df)} posts extracted from {df['user_id'].nunique()} unique users.")

    # ── Merge labels ───────────────────────────────────────────────────────────
    df["label"] = df["user_id"].map(labels)
    before = len(df)
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)
    after = len(df)
    print(f"  → {before - after} posts dropped (user_id not in labels file).")
    print(f"  → {after} posts kept for {df['user_id'].nunique()} labelled users.")

    if after == 0:
        sample_ids      = df["user_id"].unique()[:5].tolist() if len(df) else all_records[:3]
        sample_label_ids = list(labels.keys())[:5]
        raise ValueError(
            "All posts dropped — user_ids in JSON don't match labels file.\n"
            f"  JSON user_ids  (sample): {sample_ids}\n"
            f"  Labels user_ids (sample): {sample_label_ids}\n"
            "Make sure the user_id field format is identical in both."
        )

    # ── Sort and save ──────────────────────────────────────────────────────────
    df.sort_values(["user_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df[["user_id", "timestamp", "text", "label"]].to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Saved  →  {OUTPUT_CSV}")

    dist = df.drop_duplicates("user_id")["label"].value_counts().to_dict()
    print(f"\nClass distribution (users):")
    print(f"  Control (0)   : {dist.get(0, 0)}")
    print(f"  Depressed (1) : {dist.get(1, 0)}")
    print(f"  Avg posts/user: {len(df)/df['user_id'].nunique():.1f}")
    print("\nDataset preparation complete ✓")


if __name__ == "__main__":
    main()
