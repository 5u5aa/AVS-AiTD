import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "prepared"
    / "sr_bh_features.jsonl"
)

print("Inspecting prepared dataset features...\n")

feature_names = set()
feature_value_counts = Counter()
label_counts = Counter()
records_checked = 0

with DATA_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        records_checked += 1

        features = record.get("features", {})

        if isinstance(features, dict):
            feature_names.update(features.keys())

            for name, value in features.items():
                feature_value_counts[name] += 1

        for label in record.get("labels", []):
            label_counts[label] += 1

        if records_checked >= 1000:
            break

print(f"Records inspected: {records_checked:,}")

print("\nAVAILABLE STRUCTURED FEATURES")
print("=" * 55)

for name in sorted(feature_names):
    print(f"- {name}")

print(f"\nTotal feature names: {len(feature_names)}")

print("\nFEATURE COMPLETENESS")
print("=" * 55)

for name in sorted(feature_names):
    count = feature_value_counts[name]
    print(
        f"{name}: present in {count:,}/{records_checked:,} records"
    )

print("\nLABELS IN THE INSPECTED RECORDS")
print("=" * 55)

for label, count in label_counts.most_common():
    print(f"{label}: {count}")

print("\nInspection complete.")