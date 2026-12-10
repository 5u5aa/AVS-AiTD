import csv
import hashlib
from pathlib import Path

DATASET = (
    Path(__file__).resolve().parent.parent.parent
    / "public_datasets"
    / "SR-BH-2020"
    / "data_capec_multilabel.csv"
)

NORMAL_LABEL = "000 - Normal"


def main():
    seen = {}
    duplicate_rows = 0
    conflicting_duplicates = 0
    total_rows = 0

    with DATASET.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        label_columns = [
            column for column in reader.fieldnames
            if " - " in column
        ]

        for row in reader:
            total_rows += 1

            # Identify a request using its method, request line,
            # and body. Exclude IP addresses and timestamps.
            request_key = (
                row.get("request_http_method", ""),
                row.get("request_http_request", ""),
                row.get("request_body", ""),
            )

            key_string = "\x1f".join(request_key)
            key = hashlib.sha256(
                key_string.encode("utf-8", errors="replace")
            ).hexdigest()

            labels = tuple(
                column
                for column in label_columns
                if row[column].strip() == "1"
            )

            if key in seen:
                duplicate_rows += 1

                if seen[key] != labels:
                    conflicting_duplicates += 1
            else:
                seen[key] = labels

            if total_rows % 100000 == 0:
                print(f"Checked {total_rows:,} rows...")

    print("\nDuplicate analysis complete.")
    print(f"Total rows: {total_rows:,}")
    print(f"Unique request signatures: {len(seen):,}")
    print(f"Repeated request rows: {duplicate_rows:,}")
    print(
        "Repeated requests with conflicting labels: "
        f"{conflicting_duplicates:,}"
    )


if __name__ == "__main__":
    main()