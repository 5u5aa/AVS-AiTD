import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_fscore_support


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR
    / "prepared"
    / "sr_bh_features.jsonl"
)

MODEL_DIR = BASE_DIR / "models"

SAMPLE_SIZE = 250_000
RANDOM_SEED = 42

EXCLUDED_LABELS = {"248 - Command Injection"}

WEAK_LABELS = [
    "153 - Input Data Manipulation",
    "272 - Protocol Manipulation",
    "274 - HTTP Verb Tampering",
    "88 - OS Command Injection",
    "33 - HTTP Request Smuggling",
    "16 - Dictionary-based Password Attack",
]


# --------------------------------------------------
# Load the same reservoir sample used for training
# --------------------------------------------------

def load_sample():
    random.seed(RANDOM_SEED)

    sample = []

    print("Loading the dataset sample...")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = json.loads(line)

            if len(sample) < SAMPLE_SIZE:
                sample.append(row)
            else:
                replacement_index = random.randrange(line_number)

                if replacement_index < SAMPLE_SIZE:
                    sample[replacement_index] = row

            if line_number % 200_000 == 0:
                print(f"Read {line_number:,} rows...")

    print(f"Sample loaded: {len(sample):,} rows.")
    return sample


# --------------------------------------------------
# Prepare text, labels, and groups
# --------------------------------------------------

def prepare_data(sample):
    texts = []
    labels_per_row = []
    groups = []

    for row in sample:
        request_text = str(row.get("request_text", "") or "")
        user_agent = str(row.get("user_agent_text", "") or "")

        # Must match the text construction used in training.
        combined_text = request_text + " " + user_agent
        texts.append(combined_text)

        row_labels = set(row.get("labels", []))
        row_labels -= EXCLUDED_LABELS

        # Normal traffic is represented by an empty attack-label set.
        row_labels.discard("000 - Normal")
        labels_per_row.append(sorted(row_labels))

        # Must match the grouping used in training.
        groups.append(request_text + "\x1f" + user_agent)

    return (
        texts,
        labels_per_row,
        np.asarray(groups, dtype=object),
    )


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():
    sample = load_sample()
    texts, labels_per_row, groups = prepare_data(sample)

    model = joblib.load(
        MODEL_DIR / "sr_bh_tuned_model.joblib"
    )
    label_binarizer = joblib.load(
        MODEL_DIR / "sr_bh_tuned_label_binarizer.joblib"
    )
    vectorizer = joblib.load(
        MODEL_DIR / "sr_bh_tuned_tfidf_vectorizer.joblib"
    )
    thresholds = joblib.load(
        MODEL_DIR / "sr_bh_tuned_thresholds.joblib"
    )

    # Recreate the original held-out test split.
    outer_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    _, test_indices = next(
        outer_split.split(
            np.zeros(len(texts)),
            groups=groups,
        )
    )

    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels_per_row[i] for i in test_indices]

    y_true = label_binarizer.transform(test_labels)

    print("\nTransforming test data...")
    X_test = vectorizer.transform(test_texts)

    print("Generating model probabilities...")
    probabilities = model.predict_proba(X_test)

    class_names = list(label_binarizer.classes_)

    
    threshold_values = np.asarray(thresholds, dtype=float)

    if len(threshold_values) != len(class_names):
        raise ValueError(
            f"Threshold count ({len(threshold_values)}) does not match "
            f"the number of labels ({len(class_names)})."
            )

    y_pred = (
        probabilities >= threshold_values.reshape(1, -1)
    ).astype(np.uint8)

    # --------------------------------------------------
    # Overall metrics
    # --------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0,
        )
    )

    print("\n" + "=" * 90)
    print("PER-LABEL TEST RESULTS")
    print("=" * 90)

    print(
        f"{'Attack category':43} "
        f"{'Prec.':>8} {'Recall':>8} {'F1':>8} "
        f"{'True':>8} {'Pred.':>8} {'FP':>8} {'FN':>8}"
    )

    for index, label in enumerate(class_names):
        true_count = int(y_true[:, index].sum())
        predicted_count = int(y_pred[:, index].sum())

        false_positives = int(
            np.logical_and(
                y_pred[:, index] == 1,
                y_true[:, index] == 0,
            ).sum()
        )

        false_negatives = int(
            np.logical_and(
                y_pred[:, index] == 0,
                y_true[:, index] == 1,
            ).sum()
        )

        print(
            f"{label[:43]:43} "
            f"{precision[index]:8.3f} "
            f"{recall[index]:8.3f} "
            f"{f1[index]:8.3f} "
            f"{true_count:8d} "
            f"{predicted_count:8d} "
            f"{false_positives:8d} "
            f"{false_negatives:8d}"
        )

    # --------------------------------------------------
    # Inspect individual errors for weaker categories
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("EXAMPLES OF FALSE POSITIVES AND FALSE NEGATIVES")
    print("=" * 90)

    for label in WEAK_LABELS:
        if label not in class_names:
            print(f"\nSkipping unavailable label: {label}")
            continue

        label_index = class_names.index(label)

        false_positive_indices = np.flatnonzero(
            (y_pred[:, label_index] == 1)
            & (y_true[:, label_index] == 0)
        )

        false_negative_indices = np.flatnonzero(
            (y_pred[:, label_index] == 0)
            & (y_true[:, label_index] == 1)
        )

        print(f"\n\n### {label}")
        print(
            f"False positives: {len(false_positive_indices):,} | "
            f"False negatives: {len(false_negative_indices):,}"
        )

        for error_name, error_indices in [
            ("FALSE POSITIVES", false_positive_indices),
            ("FALSE NEGATIVES", false_negative_indices),
        ]:
            print(f"\n--- {error_name}: up to 3 examples ---")

            for test_index in error_indices[:3]:
                probability = probabilities[
                    test_index, label_index
                ]

                original_row_index = test_indices[test_index]
                original_row = sample[original_row_index]

                print(f"\nProbability: {probability:.4f}")
                print(
                    "True labels:",
                    test_labels[test_index] or ["Normal / no attack label"],
                )

                predicted_labels = [
                    class_names[j]
                    for j in range(len(class_names))
                    if y_pred[test_index, j] == 1
                ]

                print(
                    "Predicted labels:",
                    predicted_labels or ["Normal / no predicted attack"],
                )

                print(
                    "Request:",
                    str(original_row.get("request_text", ""))[:350],
                )

                print(
                    "User-Agent:",
                    str(original_row.get("user_agent_text", ""))[:180],
                )

    print("\nInspection complete.")


if __name__ == "__main__":
    main()