"""
scripts/train_combined_model.py

Combines all datasets in datasets_zip/ (processed train/val splits + raw Formspring
cyberbullying Q&A + disjoint Jigsaw threat examples) with zero test-set leakage,
applies slang/obfuscation feature enrichment, and trains a fast calibrated
word + subword-char TF-IDF ensemble (LogisticRegression + LinearSVC).

Saves the trained bundle to models/combined_classifier.joblib and metrics to
models/combined_classifier_meta.json for immediate local use by ClassificationAgent.
"""

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.config import (
    COMBINED_MODEL_META_PATH,
    COMBINED_MODEL_PATH,
    DATASETS_ZIP_DIR,
    PROCESSED_DIR,
    SHARED_LABELS,
)
from agents.preprocessing import enrich_slang_for_features


def _norm_key(text: str) -> str:
    """Alphanumeric prefix key for strict deduplication against held-out test rows."""
    return re.sub(r"\W+", "", str(text).lower())[:80]


def _clean_html_text(text: str) -> str:
    cleaned = html.unescape(str(text)).replace("<br>", " ").replace("<br/>", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _resolve_split_path(filename: str) -> Path:
    zip_path = DATASETS_ZIP_DIR / "processed" / filename
    if zip_path.exists():
        return zip_path
    return PROCESSED_DIR / filename


def _load_extra_jigsaw_threats(excluded_keys: set) -> pd.DataFrame:
    """Loads disjoint Threat==1 rows from full raw Jigsaw CSV to bolster rare Threat class."""
    jigsaw_path = (
        ROOT
        / "data"
        / "raw"
        / "jigsaw-toxic-comment-classification-challenge"
        / "train.csv"
        / "train.csv"
    )
    if not jigsaw_path.exists():
        return pd.DataFrame(columns=["cleaned_text", "label_id"])

    jg = pd.read_csv(jigsaw_path, usecols=["comment_text", "threat"])
    jg_t = jg[jg["threat"] == 1].copy()
    jg_t["cleaned_text"] = jg_t["comment_text"].fillna("").astype(str).str.strip()
    jg_t = jg_t[jg_t["cleaned_text"].str.len() >= 3]
    jg_t = jg_t[~jg_t["cleaned_text"].map(_norm_key).isin(excluded_keys)]
    return pd.DataFrame({"cleaned_text": jg_t["cleaned_text"], "label_id": 2})


def _load_formspring_positives(excluded_keys: set) -> pd.DataFrame:
    """Extracts majority-voted cyberbullying examples from datasets_zip raw Formspring."""
    fs_path = DATASETS_ZIP_DIR / "raw" / "formspring_cyberbullying.csv"
    if not fs_path.exists():
        return pd.DataFrame(columns=["cleaned_text", "label_id"])

    fs = pd.read_csv(fs_path)
    yes_count = (
        (fs["ans1"] == "Yes").astype(int)
        + (fs["ans2"] == "Yes").astype(int)
        + (fs["ans3"] == "Yes").astype(int)
    )
    fs_pos = fs[yes_count >= 2].copy()

    def _pick_text(row) -> str:
        bully = str(row.get("bully1", ""))
        if bully and bully.lower() not in ("nan", "na", "n/a", "n/a.", "no", "#name?", "none"):
            text = _clean_html_text(bully).strip("\"' ")
            if len(text) >= 3:
                return text
        return _clean_html_text(row.get("ques", ""))

    def _map_label(text: str) -> int:
        low = text.lower()
        if any(k in low for k in ["kill", "die", "murder", "shoot", "stab", "burn down", "beat your ass"]):
            return 2  # Threat
        if any(k in low for k in ["nigger", "faggot", "fag", "chink", "beaner", "porch monkey"]):
            return 3  # Hate Speech
        return 1  # Insult

    fs_pos["cleaned_text"] = fs_pos.apply(_pick_text, axis=1)
    fs_pos = fs_pos[fs_pos["cleaned_text"].str.len() >= 3]
    fs_pos = fs_pos[~fs_pos["cleaned_text"].map(_norm_key).isin(excluded_keys)]
    fs_pos["label_id"] = fs_pos["cleaned_text"].map(_map_label)
    return fs_pos[["cleaned_text", "label_id"]]


def build_combined_training_df(include_val: bool = True) -> tuple:
    train_df = pd.read_csv(_resolve_split_path("train.csv"))
    val_df = pd.read_csv(_resolve_split_path("val.csv"))
    test_df = pd.read_csv(_resolve_split_path("test.csv"))

    parts = [train_df[["cleaned_text", "label_id"]].copy()]
    sources = {"train_csv": len(train_df)}

    if include_val:
        parts.append(val_df[["cleaned_text", "label_id"]].copy())
        sources["val_csv"] = len(val_df)

    # Guard against any leakage into test_df (and val_df if not included in train)
    excluded_df = test_df if include_val else pd.concat([val_df, test_df], ignore_index=True)
    existing_keys = set(
        pd.concat([pd.concat(parts)["cleaned_text"], excluded_df["cleaned_text"]])
        .dropna()
        .map(_norm_key)
    )

    jg_extra = _load_extra_jigsaw_threats(existing_keys)
    if len(jg_extra) > 0:
        parts.append(jg_extra)
        existing_keys.update(jg_extra["cleaned_text"].map(_norm_key))
    sources["extra_jigsaw_threats"] = len(jg_extra)

    fs_extra = _load_formspring_positives(existing_keys)
    if len(fs_extra) > 0:
        parts.append(fs_extra)
    sources["formspring_cyberbullying"] = len(fs_extra)

    combined_df = pd.concat(parts, ignore_index=True)
    combined_df["cleaned_text"] = combined_df["cleaned_text"].fillna("").astype(str).str.strip()
    combined_df = combined_df[combined_df["cleaned_text"] != ""].reset_index(drop=True)
    return combined_df, test_df, sources


def train(include_val: bool = True):
    t_start = time.time()
    print("=" * 70)
    print("TRAINING COMBINED DATASETS_ZIP MODEL (WORD + SUBWORD CHAR ENSEMBLE)")
    print("=" * 70)

    train_df, test_df, sources = build_combined_training_df(include_val=include_val)
    print("Training sources combined:", sources)
    print(f"Total training samples: {len(train_df)} | Held-out test samples: {len(test_df)}")

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)

    # sqrt-inverse-frequency weights (matching bert_training.ipynb)
    counts = np.bincount(y_train, minlength=len(SHARED_LABELS))
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    weights = weights / weights.sum() * len(counts)
    class_weight = {i: float(weights[i]) for i in range(len(weights))}
    print("Class distribution:", {SHARED_LABELS[i]: int(counts[i]) for i in range(len(counts))})
    print("Sqrt class weights:", {SHARED_LABELS[i]: round(class_weight[i], 3) for i in range(len(counts))})

    print("\nEnriching slang/obfuscations and vectorizing (word 1-2 + char_wb 3-4)...")
    t_vec = time.time()
    X_train_text = train_df["cleaned_text"].map(enrich_slang_for_features)
    X_test_text = test_df["cleaned_text"].fillna("").astype(str).map(enrich_slang_for_features)

    vectorizer = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=220000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 4),
                min_df=5,
                max_features=120000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
    ])

    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)
    print(f"Vectorized in {time.time() - t_vec:.1f}s -> shape={X_train_vec.shape}")

    print("\nTraining LogisticRegression...")
    t_lr = time.time()
    lr = LogisticRegression(
        C=2.0,
        max_iter=150,
        solver="liblinear",
        class_weight=class_weight,
    )
    lr.fit(X_train_vec, y_train)
    print(f"LogisticRegression trained in {time.time() - t_lr:.1f}s")

    print("\nTraining Calibrated LinearSVC...")
    t_svc = time.time()
    svc = CalibratedClassifierCV(
        LinearSVC(C=0.6, class_weight=class_weight, dual="auto"),
        cv=3,
        method="sigmoid",
    )
    svc.fit(X_train_vec, y_train)
    print(f"Calibrated LinearSVC trained in {time.time() - t_svc:.1f}s")

    p_lr = lr.predict_proba(X_test_vec)
    p_svc = svc.predict_proba(X_test_vec)
    p_ens = 0.55 * p_lr + 0.45 * p_svc

    preds = p_ens.argmax(axis=1)
    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)

    print("\n" + "=" * 70)
    print(f"HELD-OUT TEST ACCURACY: {acc:.4f} ({acc * 100:.2f}%) | MACRO F1: {macro_f1:.4f}")
    print("=" * 70)
    print(classification_report(y_test, preds, target_names=SHARED_LABELS, digits=3, zero_division=0))

    print("Slang & Edge-Case Sanity Checks:")
    sample_inputs = [
        "stfu",
        "stfu bitch",
        "gtfo",
        "kys",
        "kill yourself",
        "smd",
        "you are so stupid",
        "have a great day",
        "i will kill you",
        "you ugly loser",
        "nobody likes you",
        "shut the fuck up",
    ]
    for sample in sample_inputs:
        vec_sample = vectorizer.transform([enrich_slang_for_features(sample)])
        probs = 0.55 * lr.predict_proba(vec_sample)[0] + 0.45 * svc.predict_proba(vec_sample)[0]
        idx = int(probs.argmax())
        print(f"  {sample!r:20s} -> {SHARED_LABELS[idx]:18s} ({probs[idx]:.3f})")

    COMBINED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vectorizer,
        "lr": lr,
        "svc": svc,
        "weights": {"lr": 0.55, "svc": 0.45},
        "labels": SHARED_LABELS,
    }
    joblib.dump(bundle, COMBINED_MODEL_PATH, compress=3)

    meta = {
        "sources": sources,
        "total_train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "labels": SHARED_LABELS,
        "training_seconds": round(time.time() - t_start, 1),
    }
    COMBINED_MODEL_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved combined model to: {COMBINED_MODEL_PATH}")
    print(f"[DONE] Saved model metadata to: {COMBINED_MODEL_META_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train combined datasets_zip classifier")
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Train only on train.csv (+ extra raw datasets) without merging val.csv",
    )
    args = parser.parse_args()
    train(include_val=not args.no_val)
