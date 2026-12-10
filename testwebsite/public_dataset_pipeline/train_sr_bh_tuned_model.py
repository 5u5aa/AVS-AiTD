import os
import json
import random
import gc

import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
)

# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "prepared", "sr_bh_features.jsonl"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SAMPLE_SIZE = 250_000
RANDOM_STATE = 42

EXCLUDED_LABELS = {"248 - Command Injection"}

# ==================================================
# REPRODUCIBLE RANDOM SAMPLE
# ==================================================

print("Reading dataset and selecting the same random sample...")

random.seed(RANDOM_STATE)
sample = []

with open(DATA_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)

        request_text = record.get("request_text") or ""
        user_agent = record.get("user_agent_text") or ""

        item = {
            "text": request_text + " " + user_agent,
            "labels": [
                label
                for label in record.get("labels", [])
                if label not in EXCLUDED_LABELS
            ],
            "group": request_text + "\x1f" + user_agent,
        }

        if len(sample) < SAMPLE_SIZE:
            sample.append(item)
        else:
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 200_000 == 0:
            print(f"Read {line_number:,} records...")

print(f"Selected {len(sample):,} records.")

texts = [item["text"] for item in sample]
labels_per_row = [item["labels"] for item in sample]
groups = np.asarray(
    [item["group"] for item in sample],
    dtype=object,
)

del sample
gc.collect()

# ==================================================
# MULTI-LABEL TARGETS
# ==================================================

print("\nPreparing attack labels...")

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(labels_per_row).astype(np.uint8)

classes = list(mlb.classes_)

print(f"Attack categories: {len(classes)}")

for i, label in enumerate(classes):
    print(f"{label}: {int(y[:, i].sum()):,}")

# ==================================================
# TRAIN / VALIDATION / TEST SPLIT
# ==================================================

print("\nCreating group-aware train/validation/test splits...")

# First, set aside 20% for the final test set.
outer_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

trainval_idx, test_idx = next(
    outer_split.split(
        np.zeros(len(texts)),
        y,
        groups=groups,
    )
)

# Split the remaining 80% into training and validation.
# 25% of 80% = 20% of the full dataset.
inner_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=RANDOM_STATE + 1,
)

inner_train_idx, inner_val_idx = next(
    inner_split.split(
        np.zeros(len(trainval_idx)),
        y[trainval_idx],
        groups=groups[trainval_idx],
    )
)

train_idx = trainval_idx[inner_train_idx]
val_idx = trainval_idx[inner_val_idx]

del outer_split, inner_split, trainval_idx, inner_train_idx, groups
gc.collect()

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print(f"Training records:   {len(train_idx):,}")
print(f"Validation records: {len(val_idx):,}")
print(f"Test records:       {len(test_idx):,}")

print("\nChecking training label coverage...")

train_counts = y_train.sum(axis=0)
val_counts = y_val.sum(axis=0)
test_counts = y_test.sum(axis=0)

for i, label in enumerate(classes):
    print(
        f"{label}: train={int(train_counts[i]):,}, "
        f"validation={int(val_counts[i]):,}, "
        f"test={int(test_counts[i]):,}"
    )

if np.any(train_counts == 0):
    missing = [
        classes[i]
        for i, count in enumerate(train_counts)
        if count == 0
    ]
    raise RuntimeError(
        "Some classes are missing from training: "
        + ", ".join(missing)
    )

# ==================================================
# TEXT FEATURES
# ==================================================

print("\nFitting TF-IDF using training text only...")

train_texts = [texts[i] for i in train_idx]
val_texts = [texts[i] for i in val_idx]
test_texts = [texts[i] for i in test_idx]

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=3,
    max_features=15000,
    dtype=np.float32,
    sublinear_tf=True,
    lowercase=True,
)

X_train = vectorizer.fit_transform(train_texts)

print(f"Training matrix: {X_train.shape}")
print(
    f"Training matrix data: "
    f"{X_train.data.nbytes / (1024 ** 2):.1f} MB"
)

del train_texts
gc.collect()

print("Transforming validation data...")
X_val = vectorizer.transform(val_texts)

print("Transforming test data...")
X_test = vectorizer.transform(test_texts)

del val_texts, test_texts, texts, labels_per_row, y
gc.collect()

# ==================================================
# TRAIN MODEL
# ==================================================

print("\nTraining the multi-label classifier...")

base_classifier = SGDClassifier(
    loss="log_loss",
    class_weight="balanced",
    max_iter=20,
    tol=1e-3,
    random_state=RANDOM_STATE,
)

model = OneVsRestClassifier(
    base_classifier,
    n_jobs=1,
)

model.fit(X_train, y_train)

print("Training complete.")

# ==================================================
# VALIDATION PROBABILITIES
# ==================================================

print("\nCalculating validation probabilities...")

val_probabilities = model.predict_proba(X_val)

# ==================================================
# TUNE EACH CLASS THRESHOLD
# ==================================================

print("\nTuning thresholds using validation data only...")

# Search a modest threshold grid.
# Choose the threshold that maximizes F1 on validation data.
threshold_grid = np.arange(0.10, 0.91, 0.05)

thresholds = []

for i, label in enumerate(classes):
    best_threshold = 0.50
    best_f1 = -1.0

    true_column = y_val[:, i]
    probabilities = val_probabilities[:, i]

    if true_column.sum() == 0:
        print(
            f"WARNING: {label} has no positive validation examples. "
            "Using threshold 0.50."
        )
        thresholds.append(best_threshold)
        continue

    for threshold in threshold_grid:
        predicted_column = (
            probabilities >= threshold
        ).astype(np.uint8)

        score = f1_score(
            true_column,
            predicted_column,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    thresholds.append(best_threshold)

    print(
        f"{label}: threshold={best_threshold:.2f}, "
        f"validation F1={best_f1:.4f}"
    )

thresholds = np.asarray(thresholds, dtype=np.float32)

del val_probabilities
gc.collect()

# ==================================================
# EVALUATE ON UNTOUCHED TEST DATA
# ==================================================

print("\nCalculating test probabilities...")

test_probabilities = model.predict_proba(X_test)

default_predictions = (
    test_probabilities >= 0.50
).astype(np.uint8)

tuned_predictions = (
    test_probabilities >= thresholds.reshape(1, -1)
).astype(np.uint8)

print("\n" + "=" * 70)
print("DEFAULT THRESHOLD: 0.50")
print("=" * 70)

print(
    classification_report(
        y_test,
        default_predictions,
        target_names=classes,
        zero_division=0,
        digits=4,
    )
)

print("\n" + "=" * 70)
print("VALIDATION-TUNED THRESHOLDS")
print("=" * 70)

print(
    classification_report(
        y_test,
        tuned_predictions,
        target_names=classes,
        zero_division=0,
        digits=4,
    )
)

for name, predictions in [
    ("Default", default_predictions),
    ("Tuned", tuned_predictions),
]:
    print(f"\n{name} threshold summary:")
    print(
        "Micro F1:",
        round(
            f1_score(
                y_test,
                predictions,
                average="micro",
                zero_division=0,
            ),
            4,
        ),
    )
    print(
        "Macro F1:",
        round(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),
            4,
        ),
    )
    print(
        "Micro precision:",
        round(
            precision_score(
                y_test,
                predictions,
                average="micro",
                zero_division=0,
            ),
            4,
        ),
    )
    print(
        "Micro recall:",
        round(
            recall_score(
                y_test,
                predictions,
                average="micro",
                zero_division=0,
            ),
            4,
        ),
    )
    print(
        "Hamming loss:",
        round(hamming_loss(y_test, predictions), 4),
    )

# ==================================================
# NORMAL VS ATTACK EVALUATION
# ==================================================

print("\n" + "=" * 70)
print("NORMAL VS ATTACK: TUNED THRESHOLDS")
print("=" * 70)

true_attack = (y_test.sum(axis=1) > 0).astype(np.uint8)
predicted_attack = (
    tuned_predictions.sum(axis=1) > 0
).astype(np.uint8)

print(
    classification_report(
        true_attack,
        predicted_attack,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0,
        digits=4,
    )
)

# ==================================================
# SAVE THE EXPERIMENT
# ==================================================

print("\nSaving tuned experiment...")

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "sr_bh_tuned_model.joblib"),
)

joblib.dump(
    mlb,
    os.path.join(MODEL_DIR, "sr_bh_tuned_label_binarizer.joblib"),
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "sr_bh_tuned_tfidf_vectorizer.joblib"),
)

joblib.dump(
    thresholds,
    os.path.join(MODEL_DIR, "sr_bh_tuned_thresholds.joblib"),
)

results = {
    "sample_size": SAMPLE_SIZE,
    "train_size": len(train_idx),
    "validation_size": len(val_idx),
    "test_size": len(test_idx),
    "classes": classes,
    "thresholds": {
        label: float(thresholds[i])
        for i, label in enumerate(classes)
    },
    "test_micro_f1_default": float(
        f1_score(
            y_test,
            default_predictions,
            average="micro",
            zero_division=0,
        )
    ),
    "test_macro_f1_default": float(
        f1_score(
            y_test,
            default_predictions,
            average="macro",
            zero_division=0,
        )
    ),
    "test_micro_f1_tuned": float(
        f1_score(
            y_test,
            tuned_predictions,
            average="micro",
            zero_division=0,
        )
    ),
    "test_macro_f1_tuned": float(
        f1_score(
            y_test,
            tuned_predictions,
            average="macro",
            zero_division=0,
        )
    ),
}

with open(
    os.path.join(MODEL_DIR, "sr_bh_tuned_results.json"),
    "w",
    encoding="utf-8",
) as file:
    json.dump(results, file, indent=2)

print(f"\nSaved experiment to:\n{MODEL_DIR}")
print("Threshold-tuning experiment completed.")