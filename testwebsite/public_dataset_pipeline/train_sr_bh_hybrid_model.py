import os
import json
import random
import gc
import time

import numpy as np
import joblib

from scipy.sparse import csr_matrix, hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "prepared", "sr_bh_features.jsonl"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SAMPLE_SIZE = 250_000
RANDOM_STATE = 42

EXCLUDED_LABELS = {"248 - Command Injection"}

# ==========================================================
# LOAD DATA USING RESERVOIR SAMPLING
# ==========================================================

print("=" * 70)
print("AVS-AiTD HYBRID THREAT DETECTION MODEL")
print("=" * 70)

random.seed(RANDOM_STATE)

sample = []

print(f"\nReading dataset. Target sample: {SAMPLE_SIZE:,} records.")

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

        # Match the grouping used by the previous experiment.
        item["group"] = (
            item["request_text"]
            + "\x1f"
            + item["user_agent_text"]
        )

        # Match the sampling approach used by the tuned model.
        if len(sample) < SAMPLE_SIZE:
            sample.append(item)
        else:
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 200_000 == 0:
            print(f"Read {line_number:,} records...")

if not sample:
    raise RuntimeError("No records were loaded. Check DATA_PATH.")

print(f"\nSample loaded: {len(sample):,} records.")

# ==========================================================
# PREPARE TEXT, STRUCTURED FEATURES, LABELS, AND GROUPS
# ==========================================================

print("\nPreparing model inputs...")

texts = []
feature_dicts = []
labels_per_row = []
groups = []

for item in sample:
    texts.append(
        item["request_text"]
        + " "
        + item["user_agent_text"]
    )

    feature_dict = {}

    for name, value in item["features"].items():
        if value is None:
            continue

        # Preserve categorical features as categories.
        if name in {
            "http_method",
            "http_protocol",
            "response_protocol",
            "response_status_code",
        }:
            feature_dict[f"{name}={value}"] = 1.0
            continue

        # Convert numeric features safely.
        try:
            feature_dict[name] = float(value)
        except (ValueError, TypeError):
            feature_dict[f"{name}={value}"] = 1.0

    feature_dicts.append(feature_dict)
    labels_per_row.append(item["labels"])
    groups.append(item["group"])

del sample
gc.collect()

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(labels_per_row).astype(np.uint8)

classes = list(mlb.classes_)

print(f"Records: {len(texts):,}")
print(f"Attack categories: {len(classes)}")

for index, label in enumerate(classes):
    print(f"  {label}: {int(y[:, index].sum()):,} records")

if len(classes) < 2:
    raise RuntimeError("Too few attack categories were found.")

# ==========================================================
# GROUP-AWARE TRAIN / VALIDATION / TEST SPLIT
# ==========================================================

print("\nCreating train, validation, and test splits...")

groups_array = np.asarray(groups, dtype=object)

outer_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

trainval_idx, test_idx = next(
    outer_split.split(
        np.zeros(len(texts)),
        y,
        groups=groups_array,
    )
)

inner_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=43,
)

train_relative, val_relative = next(
    inner_split.split(
        np.zeros(len(trainval_idx)),
        y[trainval_idx],
        groups=groups_array[trainval_idx],
    )
)

train_idx = trainval_idx[train_relative]
val_idx = trainval_idx[val_relative]

del groups_array, groups, trainval_idx
gc.collect()

print(f"Training records:   {len(train_idx):,}")
print(f"Validation records: {len(val_idx):,}")
print(f"Test records:       {len(test_idx):,}")

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

train_counts = y_train.sum(axis=0)
val_counts = y_val.sum(axis=0)
test_counts = y_test.sum(axis=0)

print("\nLabel coverage:")
for i, label in enumerate(classes):
    print(
        f"{label}: "
        f"train={int(train_counts[i])}, "
        f"validation={int(val_counts[i])}, "
        f"test={int(test_counts[i])}"
    )

if np.any(train_counts == 0):
    missing = [
        classes[i]
        for i, count in enumerate(train_counts)
        if count == 0
    ]
    raise RuntimeError(
        "The training split is missing categories: "
        + ", ".join(missing)
        + ". We must correct the split before training."
    )

# ==========================================================
# TEXT FEATURES
# ==========================================================

print("\nBuilding text features...")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=3,
    max_features=15000,
    dtype=np.float32,
    sublinear_tf=True,
    lowercase=True,
)

X_train_text = vectorizer.fit_transform(
    [texts[i] for i in train_idx]
)

X_val_text = vectorizer.transform(
    [texts[i] for i in val_idx]
)

X_test_text = vectorizer.transform(
    [texts[i] for i in test_idx]
)

print(f"Text training matrix: {X_train_text.shape}")

# ==========================================================
# STRUCTURED FEATURES
# ==========================================================

print("\nBuilding structured HTTP features...")

# DictVectorizer handles numeric fields and the categorical
# one-hot fields created above.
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

# Scale numeric feature magnitudes without densifying the
# sparse matrix. with_mean=False is essential for sparse data.
scaler = StandardScaler(with_mean=False)

X_train_struct = scaler.fit_transform(X_train_struct)
X_val_struct = scaler.transform(X_val_struct)
X_test_struct = scaler.transform(X_test_struct)

print(f"Structured training matrix: {X_train_struct.shape}")

# ==========================================================
# COMBINE TEXT + STRUCTURED FEATURES
# ==========================================================

print("\nCombining both feature sets...")

X_train = hstack(
    [X_train_text, X_train_struct],
    format="csr",
    dtype=np.float32,
)

X_val = hstack(
    [X_val_text, X_val_struct],
    format="csr",
    dtype=np.float32,
)

X_test = hstack(
    [X_test_text, X_test_struct],
    format="csr",
    dtype=np.float32,
)

print(f"Combined training matrix: {X_train.shape}")
print(f"Combined validation matrix: {X_val.shape}")
print(f"Combined test matrix: {X_test.shape}")

# Free memory used by separate matrices and raw inputs.
del (
    X_train_text,
    X_val_text,
    X_test_text,
    X_train_struct,
    X_val_struct,
    X_test_struct,
    feature_dicts,
    texts,
    labels_per_row,
)
gc.collect()

# ==========================================================
# TRAIN MULTI-LABEL CLASSIFIER
# ==========================================================

print("\nTraining hybrid classifier...")
start_time = time.time()

base_classifier = SGDClassifier(
    loss="log_loss",
    class_weight="balanced",
    max_iter=50,
    tol=1e-3,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=RANDOM_STATE,
)

model = OneVsRestClassifier(
    base_classifier,
    n_jobs=1,
)

model.fit(X_train, y_train)

print(f"Training finished in {(time.time() - start_time) / 60:.2f} minutes.")

# ==========================================================
# VALIDATION: TUNE PER-LABEL THRESHOLDS
# ==========================================================

print("\nTuning thresholds on validation data only...")

val_probabilities = model.predict_proba(X_val)

threshold_grid = np.arange(0.10, 0.951, 0.05)
thresholds = {}

for i, label in enumerate(classes):
    best_threshold = 0.50
    best_f1 = -1.0

    # Avoid tuning from an extremely small validation class.
    # The default is retained when validation support is too low.
    positive_count = int(y_val[:, i].sum())

    if positive_count < 10:
        thresholds[label] = best_threshold
        print(
            f"{label}: validation positives={positive_count}; "
            "using threshold 0.50"
        )
        continue

    for threshold in threshold_grid:
        predicted = (
            val_probabilities[:, i] >= threshold
        ).astype(np.uint8)

        score = f1_score(
            y_val[:, i],
            predicted,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    thresholds[label] = best_threshold

    print(
        f"{label}: threshold={best_threshold:.2f}, "
        f"validation F1={best_f1:.4f}"
    )

del val_probabilities, X_val
gc.collect()

# ==========================================================
# FINAL TEST EVALUATION
# ==========================================================

print("\nEvaluating on the held-out test set...")

test_probabilities = model.predict_proba(X_test)

threshold_values = np.array(
    [thresholds[label] for label in classes],
    dtype=float,
)

y_pred = (
    test_probabilities
    >= threshold_values.reshape(1, -1)
).astype(np.uint8)

print("\n" + "=" * 75)
print("HYBRID MODEL: MULTI-LABEL RESULTS")
print("=" * 75)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=classes,
        zero_division=0,
        digits=4,
    )
)

micro_f1 = f1_score(
    y_test, y_pred, average="micro", zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

h_loss = hamming_loss(y_test, y_pred)

print(f"Micro F1:     {micro_f1:.4f}")
print(f"Macro F1:     {macro_f1:.4f}")
print(f"Weighted F1:  {weighted_f1:.4f}")
print(f"Hamming loss: {h_loss:.4f}")

# Normal means no attack labels are present.
true_attack = (y_test.sum(axis=1) > 0).astype(np.uint8)
predicted_attack = (y_pred.sum(axis=1) > 0).astype(np.uint8)

print("\n" + "=" * 75)
print("HYBRID MODEL: NORMAL VS ATTACK")
print("=" * 75)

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

# ==========================================================
# SAVE EXPERIMENTAL MODEL AND PREPROCESSORS
# ==========================================================

print("\nSaving the separate hybrid model...")

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_model.joblib"),
)

joblib.dump(
    mlb,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_label_binarizer.joblib"),
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_tfidf_vectorizer.joblib"),
)

joblib.dump(
    dict_vectorizer,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_dict_vectorizer.joblib"),
)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_scaler.joblib"),
)

joblib.dump(
    thresholds,
    os.path.join(MODEL_DIR, "sr_bh_hybrid_thresholds.joblib"),
)

results = {
    "sample_size": int(len(train_idx) + len(val_idx) + len(test_idx)),
    "training_records": int(len(train_idx)),
    "validation_records": int(len(val_idx)),
    "test_records": int(len(test_idx)),
    "attack_categories": classes,
    "thresholds": thresholds,
    "micro_f1": float(micro_f1),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "hamming_loss": float(h_loss),
}

with open(
    os.path.join(MODEL_DIR, "sr_bh_hybrid_results.json"),
    "w",
    encoding="utf-8",
) as file:
    json.dump(results, file, indent=4)

print(f"\nExperimental model saved in:\n{MODEL_DIR}")
print("Your existing models have not been overwritten.")
print("\nHybrid training and evaluation completed.")