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
    hamming_loss,
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "prepared", "sr_bh_features.jsonl"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SAMPLE_SIZE = 250_000
TEST_SIZE = 0.20
RANDOM_STATE = 42

# This class has only one example, so it cannot be
# learned or evaluated reliably.
EXCLUDED_LABELS = {"248 - Command Injection"}

random.seed(RANDOM_STATE)

# ==========================================
# LOAD A RANDOM SAMPLE
# ==========================================

print("Reading dataset and selecting a random sample...")
print(f"Target sample size: {SAMPLE_SIZE:,}")

sample = []

with open(DATA_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)

        item = {
            "text": (
                (record.get("request_text") or "")
                + " "
                + (record.get("user_agent_text") or "")
            ),
            "labels": [
                label
                for label in record.get("labels", [])
                if label not in EXCLUDED_LABELS
            ],
            "group": (
                (record.get("request_text") or "")
                + "\x1f"
                + (record.get("user_agent_text") or "")
            ),
        }

        if len(sample) < SAMPLE_SIZE:
            sample.append(item)
        else:
            # Reservoir sampling gives every dataset row
            # an equal chance of entering the sample.
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 100_000 == 0:
            print(f"Read {line_number:,} records...")

print(f"\nSample selected: {len(sample):,} records")

texts = [item["text"] for item in sample]
labels_per_row = [item["labels"] for item in sample]
groups = [item["group"] for item in sample]

del sample
gc.collect()

# ==========================================
# PREPARE MULTI-LABEL TARGETS
# ==========================================

print("\nPreparing attack categories...")

mlb = MultiLabelBinarizer()

y = mlb.fit_transform(labels_per_row).astype(np.uint8)

classes = list(mlb.classes_)

print(f"Attack categories: {len(classes)}")
for i, label in enumerate(classes):
    print(f"  {label}: {int(y[:, i].sum()):,} sampled records")

if len(classes) < 2:
    raise RuntimeError(
        "Too few attack categories were found. "
        "Check the prepared dataset."
    )

if np.any(y.sum(axis=0) < 2):
    rare = [
        classes[i]
        for i, count in enumerate(y.sum(axis=0))
        if count < 2
    ]
    raise RuntimeError(
        "Some categories have fewer than two sampled examples: "
        + ", ".join(rare)
        + ". We need to adjust the sampling."
    )

# ==========================================
# GROUP-AWARE TRAIN/TEST SPLIT
# ==========================================

print("\nSplitting related requests into groups...")

groups_array = np.asarray(groups, dtype=object)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(np.zeros(len(texts)), y, groups=groups_array)
)

del groups_array, groups
gc.collect()

y_train = y[train_idx]
y_test = y[test_idx]

print(f"Training records: {len(train_idx):,}")
print(f"Testing records: {len(test_idx):,}")

train_counts = y_train.sum(axis=0)
test_counts = y_test.sum(axis=0)

print("\nChecking label coverage...")

for i, label in enumerate(classes):
    print(
        f"{label}: "
        f"train={int(train_counts[i]):,}, "
        f"test={int(test_counts[i]):,}"
    )

if np.any(train_counts == 0):
    missing = [
        classes[i]
        for i, count in enumerate(train_counts)
        if count == 0
    ]
    raise RuntimeError(
        "Some categories are absent from training: "
        + ", ".join(missing)
        + ". We must adjust the split before training."
    )

# ==========================================
# TEXT VECTORIZATION
# ==========================================

print("\nLearning text features from TRAINING data only...")

train_texts = [texts[i] for i in train_idx]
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

print("\nTransforming test data...")

X_test = vectorizer.transform(test_texts)

print(f"Testing matrix: {X_test.shape}")
print(
    f"Testing matrix data: "
    f"{X_test.data.nbytes / (1024 ** 2):.1f} MB"
)

del test_texts, texts, labels_per_row, y
gc.collect()

# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining multi-label threat detection model...")
print("Please allow time for training to finish.")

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

print("\nTraining completed!")

# ==========================================
# EVALUATE MODEL
# ==========================================

print("\nPredicting unseen test records...")

predictions = model.predict(X_test)

print("\n" + "=" * 65)
print("MULTI-LABEL THREAT DETECTION RESULTS")
print("=" * 65)

print(
    classification_report(
        y_test,
        predictions,
        target_names=classes,
        zero_division=0,
        digits=4,
    )
)

print(
    "Micro F1:",
    round(
        f1_score(y_test, predictions, average="micro", zero_division=0),
        4,
    ),
)

print(
    "Macro F1:",
    round(
        f1_score(y_test, predictions, average="macro", zero_division=0),
        4,
    ),
)

print(
    "Weighted F1:",
    round(
        f1_score(y_test, predictions, average="weighted", zero_division=0),
        4,
    ),
)

print(
    "Hamming loss:",
    round(hamming_loss(y_test, predictions), 4),
)

# ==========================================
# NORMAL VS ATTACK EVALUATION
# ==========================================

print("\n" + "=" * 65)
print("NORMAL VS ATTACK RESULTS")
print("=" * 65)

true_attack = (y_test.sum(axis=1) > 0).astype(np.uint8)
predicted_attack = (
    predictions.sum(axis=1) > 0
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

# ==========================================
# SAVE MODEL
# ==========================================

print("\nSaving trained model...")

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "sr_bh_multilabel_model.joblib"),
)

joblib.dump(
    mlb,
    os.path.join(MODEL_DIR, "sr_bh_label_binarizer.joblib"),
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "sr_bh_tfidf_vectorizer.joblib"),
)

print(f"\nModel saved in:\n{MODEL_DIR}")
print("Evaluation and training finished successfully.")