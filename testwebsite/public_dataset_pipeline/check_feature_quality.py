import json
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "prepared"
    / "sr_bh_features.jsonl"
)

MAX_RECORDS = 20_000

label_counts = Counter()
feature_types = defaultdict(Counter)
missing_features = Counter()
feature_examples = defaultdict(list)

records_checked = 0
records_without_labels = 0
records_without_features = 0

print("Checking feature quality and label distribution...\n")

with DATA_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        records_checked += 1

        labels = record.get("labels", [])

        if not labels:
            records_without_labels += 1

        for label in labels:
            label_counts[label] += 1

        features = record.get("features")

        if not isinstance(features, dict):
            records_without_features += 1
            continue

        for name, value in features.items():
            feature_types[name][type(value).__name__] += 1

            if value is None:
                missing_features[name] += 1

            if len(feature_examples[name]) < 5:
                feature_examples[name].append(repr(value))

        if records_checked >= MAX_RECORDS:
            break

print(f"Records checked: {records_checked:,}")
print(f"Records without labels: {records_without_labels:,}")
print(f"Records without feature dictionaries: {records_without_features:,}")

print("\nLABEL DISTRIBUTION")
print("=" * 60)

for label, count in label_counts.most_common():
    print(f"{label}: {count:,}")

print("\nFEATURE DATA TYPES")
print("=" * 60)

for name in sorted(feature_types):
    types = dict(feature_types[name])
    examples = ", ".join(feature_examples[name])

    print(f"{name}: {types}")
    print(f"  Examples: {examples}")

print("\nFEATURES WITH NULL VALUES")
print("=" * 60)

found_missing = False

for name, count in sorted(missing_features.items()):
    if count:
        found_missing = True
        print(f"{name}: {count:,}")

if not found_missing:
    print("No null feature values found.")

print("\nDiagnostic complete.")