"""
dataset_preparation.py
======================
eRisk Reddit Depression Dataset — Preparation Script

JSON structure per user file:
[
  {
    "submissionId": "abc123",
    "author": "subject_0BFIcEh",          ← the poster
    "date": "2024-10-17T08:52:17",
    "body": "...",
    "title": "...",
    "number": 0,
    "targetSubject": "subject_0BFIcEh",   ← who we are classifying
    "comments": [
      {
        "commentId": "...",
        "author": "subject_xpUvUT4",
        "date": "...",
        "body": "...",
        "parent": "abc123"
      },
      ...
    ]
  },
  ...
]

Rules:
  • Extract submission text if  author == targetSubject
  • Extract comment text      if  author == targetSubject
  • Skip [deleted] and [removed] text
  • Combine title + body for submissions; body only for comments
  • user_id  =  targetSubject of the file  (from labels filename or inside JSON)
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

# Texts that mean "no content" in Reddit exports
EMPTY_MARKERS = {"[deleted]", "[removed]", ""}


def load_labels(path: str) -> dict:
    """
    Parse the labels file. Handles:
      subject_001 0
      subject_001,0
    Returns {user_id -> int_label}
    """
    labels = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",") if "," in line else line.split()
            if len(parts) < 2:
                continue
            uid, lbl = parts[0].strip(), parts[1].strip()
            if uid.lower() in ("user_id", "subject", "id", "author"):
                continue
            try:
                labels[uid] = int(lbl)
            except ValueError:
                pass
    return labels


def clean_text(text) -> str:
    """Return stripped text, or '' if it is a deletion marker or not a string."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if text in EMPTY_MARKERS:
        return ""
    return text


def extract_posts_from_json(filepath: str) -> list[dict]:
    """
    Parse one user JSON file and return a list of records:
      { user_id, timestamp, text }
    Only posts where  author == targetSubject  are kept.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"  [WARN] Cannot read {os.path.basename(filepath)}: {e}")
        return []

    # Top level must be a list of submission objects
    if not isinstance(data, list):
        data = [data]

    records = []

    for submission in data:
        if not isinstance(submission, dict):
            continue

        # ── Identify the target subject for this file ──────────────────────
        target_subject = (submission.get("targetSubject")
                          or submission.get("target_subject")
                          or submission.get("author")      # fallback
                          or "")
        target_subject = target_subject.strip()

        # ── Process the submission itself ──────────────────────────────────
        sub_author = clean_text(submission.get("author", ""))
        if sub_author == target_subject:
            title   = clean_text(submission.get("title", ""))
            body    = clean_text(submission.get("body", ""))
            text    = f"{title} {body}".strip()
            ts      = submission.get("date", submission.get("created_utc", 0))

            if text:
                records.append({
                    "user_id":   target_subject,
                    "timestamp": ts,
                    "text":      text,
                })

        # ── Process comments inside this submission ────────────────────────
        comments = submission.get("comments", [])
        if not isinstance(comments, list):
            continue

        for comment in comments:
            if not isinstance(comment, dict):
                continue

            com_author = clean_text(comment.get("author", ""))
            if com_author != target_subject:
                continue          # not our user

            body = clean_text(comment.get("body", ""))
            if not body:
                continue

            ts = comment.get("date", comment.get("created_utc", 0))
            records.append({
                "user_id":   target_subject,
                "timestamp": ts,
                "text":      body,
            })

    return records


def main():
    print("=" * 60)
    print("eRisk Dataset Preparation")
    print("=" * 60)

    # ── Validate paths ─────────────────────────────────────────────────────────
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"JSON folder not found:\n  {DATA_DIR}\n"
            "Place all subject JSON files inside  data/erisk_dataset/all_combined/"
        )
    if not os.path.isfile(LABELS_FILE):
        raise FileNotFoundError(
            f"Labels file not found:\n  {LABELS_FILE}"
        )

    # ── Load labels ────────────────────────────────────────────────────────────
    print(f"\nLoading labels …")
    labels = load_labels(LABELS_FILE)
    print(f"  → {len(labels)} labelled users.")

    # ── Process JSON files ─────────────────────────────────────────────────────
    json_files  = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".json"))
    print(f"\nProcessing {len(json_files)} JSON files …")

    all_records = []
    empty_files = []

    for fname in tqdm(json_files, unit="file"):
        fpath   = os.path.join(DATA_DIR, fname)
        records = extract_posts_from_json(fpath)
        if not records:
            empty_files.append(fname)
        all_records.extend(records)

    if empty_files:
        print(f"\n  [INFO] {len(empty_files)} files had no extractable posts "
              f"(first 3: {empty_files[:3]})")

    # ── Diagnostics if nothing extracted ──────────────────────────────────────
    if not all_records:
        if json_files:
            first = os.path.join(DATA_DIR, json_files[0])
            try:
                with open(first, "r", encoding="utf-8") as f:
                    sample = json.load(f)
                if isinstance(sample, list) and sample:
                    s0 = sample[0]
                    print(f"\nDiagnostic — first submission keys: {list(s0.keys())}")
                    print(f"  author       : {s0.get('author')}")
                    print(f"  targetSubject: {s0.get('targetSubject')}")
                    coms = s0.get("comments", [])
                    if coms:
                        print(f"  comment[0] keys: {list(coms[0].keys())}")
            except Exception as e:
                print(f"  Could not inspect: {e}")
        raise ValueError(
            "No posts extracted. The JSON field names may differ from expected.\n"
            "See the diagnostic output above and adjust extract_posts_from_json()."
        )

    df = pd.DataFrame(all_records)
    print(f"\n  → {len(df)} posts from {df['user_id'].nunique()} unique users.")

    # ── Merge with labels ──────────────────────────────────────────────────────
    df["label"] = df["user_id"].map(labels)
    before = len(df)
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)
    after  = len(df)
    dropped_users = df["user_id"].nunique()

    print(f"  → {before - after} posts dropped (user_id not in labels).")
    print(f"  → {after} posts kept for {dropped_users} labelled users.")

    # If nothing matched, show sample IDs from both sides
    if after == 0:
        extracted_ids  = list({r["user_id"] for r in all_records})[:5]
        label_ids      = list(labels.keys())[:5]
        raise ValueError(
            "All posts dropped — user_ids don't match the labels file.\n"
            f"  Extracted IDs (sample) : {extracted_ids}\n"
            f"  Labels file IDs (sample): {label_ids}\n"
            "Check that 'targetSubject' in JSON matches the user_id in the labels file."
        )

    # ── Clean text column (remove NaN) ────────────────────────────────────────
    df["text"] = df["text"].fillna("").astype(str)

    # ── Sort and save ──────────────────────────────────────────────────────────
    df.sort_values(["user_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df[["user_id", "timestamp", "text", "label"]].to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Saved  →  {OUTPUT_CSV}")

    # ── Summary ────────────────────────────────────────────────────────────────
    dist = df.drop_duplicates("user_id")["label"].value_counts().to_dict()
    print(f"\nClass distribution (users):")
    print(f"  Control (0)   : {dist.get(0, 0)}")
    print(f"  Depressed (1) : {dist.get(1, 0)}")
    print(f"  Avg posts/user: {len(df) / df['user_id'].nunique():.1f}")
    print("\nDataset preparation complete ✓")


if __name__ == "__main__":
    main()
