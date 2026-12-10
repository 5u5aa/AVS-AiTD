import os
import json
import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(
    BASE_DIR, "prepared", "sr_bh_features.jsonl"
)
MODEL_DIR = os.path.join(BASE_DIR, "models")

SAMPLE_SIZE = 250_000
RANDOM_STATE = 42

import random
random.seed(RANDOM_STATE)

print("Recreating the same random sample...")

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
                label for label in record.get("labels", [])
                if label != "248 - Command Injection"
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
            j = random.randrange(line_number)
            if j < SAMPLE_SIZE:
                sample[j] = item

        if line_number % 200_000 == 0:
            print(f"Read {line_number:,} records...")

texts = [item["text"] for item in sample]
labels = [item["labels"] for item in sample]
groups = np.asarray([item["group"] for item in sample], dtype=object)

del sample

print("Recreating the original train/test split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(np.zeros(len(texts)), labels, groups=groups)
)

test_texts = [texts[i] for i in test_idx]
true_labels = [labels[i] for i in test_idx]

del texts, labels, groups

print("Loading saved model and vectorizer...")

model = joblib.load(
    os.path.join(MODEL_DIR, "sr_bh_multilabel_model.joblib")
)
vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "sr_bh_tfidf_vectorizer.joblib")
)
mlb = joblib.load(
    os.path.join(MODEL_DIR, "sr_bh_label_binarizer.joblib")
)

print("Transforming test data...")

X_test = vectorizer.transform(test_texts)

print("Predicting...")

predictions = model.predict(X_test)

true_matrix = mlb.transform(true_labels)

true_count = true_matrix.sum(axis=1)
predicted_count = predictions.sum(axis=1)

print("\nAverage true attack labels per record:",
      round(float(true_count.mean()), 3))
print("Average predicted attack labels per record:",
      round(float(predicted_count.mean()), 3))

print("\nPredicted label count distribution:")
for count in range(predictions.shape[1] + 1):
    number = int(np.sum(predicted_count == count))
    if number:
        print(f"{count} predicted labels: {number:,} records")

print("\nMost frequently predicted attack categories:")
predicted_totals = predictions.sum(axis=0)

for index in np.argsort(predicted_totals)[::-1]:
    print(
        f"{mlb.classes_[index]}: "
        f"{int(predicted_totals[index]):,}"
    )

print("\nChecking prediction probabilities...")

probabilities = model.predict_proba(X_test)

print("\nProbability statistics by attack category:")

for i, label in enumerate(mlb.classes_):
    class_probs = probabilities[:, i]

    print(
        f"{label}: "
        f"min={class_probs.min():.4f}, "
        f"median={np.median(class_probs):.4f}, "
        f"mean={class_probs.mean():.4f}, "
        f"max={class_probs.max():.4f}"
    )

print("\nInspection complete.")