import os
import json
import random
import gc
import csv
import warnings

import numpy as np

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "prepared", "sr_bh_features.jsonl")
OUTPUT_PATH = os.path.join(BASE_DIR, "models", "sr_bh_error_examples.csv")

SAMPLE_SIZE = 250_000
RANDOM_STATE = 42

EXCLUDED_LABELS = {"248 - Command Injection"}

CATEGORICAL_FIELDS = {
    "http_method",
    "http_protocol",
    "response_protocol",
    "response_status_code",
}

# Inspect these categories first.
TARGET_CATEGORIES = [
    "153 - Input Data Manipulation",
    "88 - OS Command Injection",
    "33 - HTTP Request Smuggling",
    "272 - Protocol Manipulation",
    "274 - HTTP Verb Tampering",
]

THRESHOLD_GRID = np.arange(0.10, 0.901, 0.05)

# ==========================================================
# LOAD THE SAME RESERVOIR SAMPLE
# ==========================================================

print("=" * 70)
print("AVS-AiTD: EXPERIMENT C ERROR INSPECTION")
print("=" * 70)

random.seed(RANDOM_STATE)
sample = []

print("\nLoading the same 250,000-record sample...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)

        request_text = record.get("request_text") or ""
        user_agent_text = record.get("user_agent_text") or ""

        item = {
            "request_text": request_text,
            "user_agent_text": user_agent_text,
            "features": record.get("features") or {},
            "labels": [
                label
                for label in record.get("labels", [])
                if label not in EXCLUDED_LABELS
                and label != "000 - Normal"
            ],
            "group": request_text + "\x1f" + user_agent_text,
        }

        if len(sample) < SAMPLE_SIZE:
            sample.append(item)
        else:
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 200_000 == 0:
            print(f"Read {line_number:,} records...")

if not sample:
    raise RuntimeError(f"No records loaded from: {DATA_PATH}")

print(f"Loaded {len(sample):,} records.")

# ==========================================================
# PREPARE TEXT, FEATURES, AND LABELS
# ==========================================================

print("\nPreparing inputs...")

texts = []
feature_dicts = []
labels_per_row = []
groups = []
requests = []
user_agents = []

for item in sample:
    request_text = item["request_text"]
    user_agent_text = item["user_agent_text"]

    texts.append(request_text + " " + user_agent_text)
    requests.append(request_text)
    user_agents.append(user_agent_text)
    labels_per_row.append(item["labels"])
    groups.append(item["group"])

    converted = {}

    for name, value in item["features"].items():
        if value is None:
            continue

        if name in CATEGORICAL_FIELDS:
            converted[f"{name}={value}"] = 1.0
        else:
            try:
                converted[name] = float(value)
            except (ValueError, TypeError):
                converted[f"{name}={value}"] = 1.0

    feature_dicts.append(converted)

del sample
gc.collect()

mlb = MultiLabelBinarizer()
y = mlb.fit_transform(labels_per_row).astype(np.uint8)
classes = list(mlb.classes_)

print(f"Records: {len(texts):,}")
print(f"Attack categories: {len(classes)}")

# ==========================================================
# REPRODUCE THE ORIGINAL DATA SPLIT
# ==========================================================

print("\nRecreating the original group-based split...")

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

# Combine text and structured features.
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

del (
    X_train_text,
    X_val_text,
    X_test_text,
    X_train_struct,
    X_val_struct,
    X_test_struct,
    feature_dicts,
)
gc.collect()

# ==========================================================
# TRAIN EXPERIMENT C
# ==========================================================

print("\nTraining Experiment C: hybrid, unbalanced...")

classifier = OneVsRestClassifier(
    SGDClassifier(
        loss="log_loss",
        class_weight=None,
        max_iter=20,
        tol=1e-3,
        early_stopping=False,
        random_state=RANDOM_STATE,
    ),
    n_jobs=1,
)

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        category=Warning,
        message="Maximum number of iteration reached before convergence.*",
    )
    classifier.fit(X_train, y_train)

print("Training completed.")

# ==========================================================
# TUNE THRESHOLDS USING VALIDATION ONLY
# ==========================================================

print("\nTuning thresholds on validation data...")

val_probabilities = classifier.predict_proba(X_val)
thresholds = np.full(len(classes), 0.50, dtype=float)

for i, label in enumerate(classes):
    positive_count = int(y_val[:, i].sum())

    if positive_count < 10:
        print(f"{label}: too few validation positives; threshold=0.50")
        continue

    best_score = -1.0

    for threshold in THRESHOLD_GRID:
        predicted = (
            val_probabilities[:, i] >= threshold
        ).astype(np.uint8)

        score = f1_score(
            y_val[:, i],
            predicted,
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

# ==========================================================
# PREDICT HELD-OUT TEST SET
# ==========================================================

print("\nPredicting the held-out test set...")

probabilities = classifier.predict_proba(X_test)

predictions = (
    probabilities >= thresholds.reshape(1, -1)
).astype(np.uint8)

# ==========================================================
# INSPECT ERRORS
# ==========================================================

print("\n" + "=" * 70)
print("ERROR SUMMARY FOR SELECTED CATEGORIES")
print("=" * 70)

output_rows = []

for label in TARGET_CATEGORIES:
    if label not in classes:
        print(f"\nCategory not found: {label}")
        continue

    category_index = classes.index(label)

    actual = y_test[:, category_index]
    predicted = predictions[:, category_index]
    scores = probabilities[:, category_index]

    false_positive_indices = np.where(
        (actual == 0) & (predicted == 1)
    )[0]

    false_negative_indices = np.where(
        (actual == 1) & (predicted == 0)
    )[0]

    true_positive_indices = np.where(
        (actual == 1) & (predicted == 1)
    )[0]

    print(f"\n{label}")
    print(f"  Threshold:      {thresholds[category_index]:.2f}")
    print(f"  False positives: {len(false_positive_indices):,}")
    print(f"  False negatives: {len(false_negative_indices):,}")
    print(f"  True positives:  {len(true_positive_indices):,}")

    # Save up to 30 examples of each error type per category.
    for error_type, indices in [
        ("False Positive", false_positive_indices[:30]),
        ("False Negative", false_negative_indices[:30]),
        ("True Positive", true_positive_indices[:10]),
    ]:
        for index in indices:
            output_rows.append({
                "category": label,
                "error_type": error_type,
                "predicted_probability": round(
                    float(scores[index]), 6
                ),
                "threshold": round(
                    float(thresholds[category_index]), 4
                ),
                "actual_labels": " | ".join(
                    labels_per_row[test_idx[index]]
                ),
                "request_text": requests[test_idx[index]],
                "user_agent_text": user_agents[test_idx[index]],
            })

# ==========================================================
# SAVE ERROR EXAMPLES
# ==========================================================

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

fieldnames = [
    "category",
    "error_type",
    "predicted_probability",
    "threshold",
    "actual_labels",
    "request_text",
    "user_agent_text",
]

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(output_rows)

print("\n" + "=" * 70)
print(f"Saved {len(output_rows):,} examples.")
print(f"Output file:\n{OUTPUT_PATH}")
print("=" * 70)

# Release large objects.
del classifier, X_train, X_val, X_test, probabilities, predictions
gc.collect()

print("\nError inspection completed.")