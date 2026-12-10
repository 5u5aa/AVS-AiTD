import os
import json
import random
import gc
import time
import warnings

import numpy as np
import joblib

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    classification_report,
    accuracy_score,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "prepared", "sr_bh_features.jsonl")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

SAMPLE_SIZE = 250_000
RANDOM_STATE = 42

EXCLUDED_LABELS = {"248 - Command Injection"}

RESULTS_PATH = os.path.join(
    MODEL_DIR, "sr_bh_comparison_results.json"
)

# ==========================================================
# LOAD THE SAME RESERVOIR SAMPLE
# ==========================================================

print("=" * 75)
print("AVS-AiTD CONTROLLED MODEL COMPARISON")
print("=" * 75)

random.seed(RANDOM_STATE)
sample = []

print(f"\nReading dataset; target sample = {SAMPLE_SIZE:,}")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)

        item = {
            "request_text": record.get("request_text") or "",
            "user_agent_text": record.get("user_agent_text") or "",
            "features": record.get("features") or {},
            "labels": [
                label
                for label in record.get("labels", [])
                if label not in EXCLUDED_LABELS
                and label != "000 - Normal"
            ],
        }

        item["group"] = (
            item["request_text"]
            + "\x1f"
            + item["user_agent_text"]
        )

        if len(sample) < SAMPLE_SIZE:
            sample.append(item)
        else:
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 200_000 == 0:
            print(f"Read {line_number:,} records...")

if not sample:
    raise RuntimeError("No records loaded. Check the dataset path.")

print(f"Sample loaded: {len(sample):,}")

# ==========================================================
# PREPARE INPUTS AND LABELS
# ==========================================================

print("\nPreparing inputs...")

texts = []
feature_dicts = []
labels_per_row = []
groups = []

categorical_fields = {
    "http_method",
    "http_protocol",
    "response_protocol",
    "response_status_code",
}

for item in sample:
    texts.append(
        item["request_text"] + " " + item["user_agent_text"]
    )

    converted = {}

    for name, value in item["features"].items():
        if value is None:
            continue

        if name in categorical_fields:
            converted[f"{name}={value}"] = 1.0
        else:
            try:
                converted[name] = float(value)
            except (ValueError, TypeError):
                converted[f"{name}={value}"] = 1.0

    feature_dicts.append(converted)
    labels_per_row.append(item["labels"])
    groups.append(item["group"])

del sample
gc.collect()

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(labels_per_row).astype(np.uint8)

classes = list(mlb.classes_)

print(f"Records: {len(texts):,}")
print(f"Attack categories: {len(classes)}")

# ==========================================================
# REPRODUCIBLE GROUP SPLITS
# ==========================================================

print("\nCreating group-based splits...")

groups_array = np.asarray(groups, dtype=object)

outer = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

trainval_idx, test_idx = next(
    outer.split(np.zeros(len(texts)), y, groups=groups_array)
)

inner = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=43,
)

train_relative, val_relative = next(
    inner.split(
        np.zeros(len(trainval_idx)),
        y[trainval_idx],
        groups=groups_array[trainval_idx],
    )
)

train_idx = trainval_idx[train_relative]
val_idx = trainval_idx[val_relative]

del groups_array, groups, trainval_idx
gc.collect()

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print(f"Training:   {len(train_idx):,}")
print(f"Validation: {len(val_idx):,}")
print(f"Test:       {len(test_idx):,}")

missing = [
    classes[i]
    for i in range(len(classes))
    if y_train[:, i].sum() == 0
]

if missing:
    raise RuntimeError(
        "Training split missing categories: " + ", ".join(missing)
    )

# ==========================================================
# BUILD TEXT FEATURES
# ==========================================================

print("\nBuilding text features...")

text_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=3,
    max_features=15000,
    dtype=np.float32,
    sublinear_tf=True,
    lowercase=True,
)

X_train_text = text_vectorizer.fit_transform(
    [texts[i] for i in train_idx]
)

X_val_text = text_vectorizer.transform(
    [texts[i] for i in val_idx]
)

X_test_text = text_vectorizer.transform(
    [texts[i] for i in test_idx]
)

print("Text feature matrix:", X_train_text.shape)

# ==========================================================
# BUILD STRUCTURED FEATURES
# ==========================================================

print("\nBuilding structured features...")

dict_vectorizer = DictVectorizer(
    sparse=True,
    dtype=np.float32,
)

X_train_struct = dict_vectorizer.fit_transform(
    [feature_dicts[i] for i in train_idx]
)

X_val_struct = dict_vectorizer.transform(
    [feature_dicts[i] for i in val_idx]
)

X_test_struct = dict_vectorizer.transform(
    [feature_dicts[i] for i in test_idx]
)

scaler = StandardScaler(with_mean=False)

X_train_struct = scaler.fit_transform(X_train_struct)
X_val_struct = scaler.transform(X_val_struct)
X_test_struct = scaler.transform(X_test_struct)

print("Structured feature matrix:", X_train_struct.shape)

# ==========================================================
# PREPARE THE TWO FEATURE CONFIGURATIONS
# ==========================================================

print("\nCombining hybrid features...")

X_train_hybrid = hstack(
    [X_train_text, X_train_struct],
    format="csr",
    dtype=np.float32,
)

X_val_hybrid = hstack(
    [X_val_text, X_val_struct],
    format="csr",
    dtype=np.float32,
)

X_test_hybrid = hstack(
    [X_test_text, X_test_struct],
    format="csr",
    dtype=np.float32,
)

# Text-only matrices are retained for Experiment A.
X_train_text_only = X_train_text
X_val_text_only = X_val_text
X_test_text_only = X_test_text

del X_train_struct, X_val_struct, X_test_struct
gc.collect()

# Release raw data that is no longer needed.
del texts, feature_dicts, labels_per_row
gc.collect()

# ==========================================================
# EVALUATION HELPER
# ==========================================================

threshold_grid = np.arange(0.10, 0.901, 0.05)

def evaluate_configuration(name, X_train, X_val, X_test, balanced):
    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {name}")
    print("=" * 75)

    start = time.time()

    classifier = OneVsRestClassifier(
        SGDClassifier(
            loss="log_loss",
            class_weight="balanced" if balanced else None,
            max_iter=20,
            tol=1e-3,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
        n_jobs=1,
    )

    classifier.fit(X_train, y_train)

    print(
        f"Training time: {(time.time() - start) / 60:.2f} minutes"
    )

    # Tune thresholds using validation data only.
    print("\nTuning validation thresholds...")

    val_probabilities = classifier.predict_proba(X_val)
    thresholds = np.full(len(classes), 0.50, dtype=float)

    for i, label in enumerate(classes):
        positive_count = int(y_val[:, i].sum())

        if positive_count < 10:
            print(
                f"{label}: only {positive_count} validation positives; "
                "using 0.50"
            )
            continue

        best_score = -1.0

        for threshold in threshold_grid:
            pred = (
                val_probabilities[:, i] >= threshold
            ).astype(np.uint8)

            score = f1_score(
                y_val[:, i],
                pred,
                zero_division=0,
            )

            if score > best_score:
                best_score = score
                thresholds[i] = threshold

        print(
            f"{label}: threshold={thresholds[i]:.2f}, "
            f"validation F1={best_score:.4f}"
        )

    del val_probabilities
    gc.collect()

    # Evaluate only after thresholds have been selected.
    print("\nEvaluating held-out test set...")

    probabilities = classifier.predict_proba(X_test)

    predictions = (
        probabilities >= thresholds.reshape(1, -1)
    ).astype(np.uint8)

    micro = f1_score(
        y_test, predictions, average="micro", zero_division=0
    )
    macro = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )
    weighted = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    h_loss = hamming_loss(y_test, predictions)

    true_attack = (y_test.sum(axis=1) > 0).astype(np.uint8)
    pred_attack = (predictions.sum(axis=1) > 0).astype(np.uint8)

    binary_accuracy = accuracy_score(true_attack, pred_attack)

    print("\nMulti-label classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=classes,
            zero_division=0,
            digits=4,
        )
    )

    print("Normal vs Attack report:")
    print(
        classification_report(
            true_attack,
            pred_attack,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
            digits=4,
        )
    )

    print(f"Micro F1:    {micro:.4f}")
    print(f"Macro F1:    {macro:.4f}")
    print(f"Weighted F1: {weighted:.4f}")
    print(f"Hamming loss:{h_loss:.4f}")
    print(f"Binary accuracy: {binary_accuracy:.4f}")

    result = {
        "experiment": name,
        "class_weight": "balanced" if balanced else None,
        "early_stopping": False,
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "weighted_f1": float(weighted),
        "hamming_loss": float(h_loss),
        "normal_vs_attack_accuracy": float(binary_accuracy),
        "thresholds": {
            label: float(thresholds[i])
            for i, label in enumerate(classes)
        },
        "per_category": {},
    }

    precision, recall, f1, support = (
        __import__("sklearn.metrics", fromlist=["precision_recall_fscore_support"])
        .precision_recall_fscore_support(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    for i, label in enumerate(classes):
        result["per_category"][label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    del probabilities, predictions, classifier
    gc.collect()

    return result

# ==========================================================
# RUN CONTROLLED EXPERIMENTS SEQUENTIALLY
# ==========================================================

results = {
    "sample_size": SAMPLE_SIZE,
    "train_size": len(train_idx),
    "validation_size": len(val_idx),
    "test_size": len(test_idx),
    "classes": classes,
    "experiments": [],
}

# A: Original text-only approach, without early stopping.
results["experiments"].append(
    evaluate_configuration(
        "A_text_only_balanced",
        X_train_text_only,
        X_val_text_only,
        X_test_text_only,
        balanced=True,
    )
)

# B: Hybrid features, balanced class weights, without early stopping.
results["experiments"].append(
    evaluate_configuration(
        "B_hybrid_balanced",
        X_train_hybrid,
        X_val_hybrid,
        X_test_hybrid,
        balanced=True,
    )
)

# C: Hybrid features, no class weighting, without early stopping.
results["experiments"].append(
    evaluate_configuration(
        "C_hybrid_unbalanced",
        X_train_hybrid,
        X_val_hybrid,
        X_test_hybrid,
        balanced=False,
    )
)

# ==========================================================
# SAVE COMPARISON RESULTS
# ==========================================================

with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 75)
print("FINAL COMPARISON")
print("=" * 75)

print(
    f"{'Experiment':<30}"
    f"{'Micro F1':>12}"
    f"{'Macro F1':>12}"
    f"{'Weighted F1':>14}"
    f"{'Hamming':>12}"
)

for result in results["experiments"]:
    print(
        f"{result['experiment']:<30}"
        f"{result['micro_f1']:>12.4f}"
        f"{result['macro_f1']:>12.4f}"
        f"{result['weighted_f1']:>14.4f}"
        f"{result['hamming_loss']:>12.4f}"
    )

print(f"\nResults saved to:\n{RESULTS_PATH}")
print("Comparison completed.")