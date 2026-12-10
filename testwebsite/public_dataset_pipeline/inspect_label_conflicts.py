import csv
from collections import defaultdict
from pathlib import Path

DATASET = (
    Path(__file__).resolve().parent.parent.parent
    / "public_datasets"
    / "SR-BH-2020"
    / "data_capec_multilabel.csv"
)


def main():
    groups = defaultdict(list)

    with DATASET.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        label_columns = [
            column for column in reader.fieldnames
            if " - " in column
        ]

        for row in reader:
            signature = (
                row.get("request_http_method", ""),
                row.get("request_http_request", ""),
                row.get("request_body", ""),
            )

            labels = tuple(
                label for label in label_columns
                if row[label].strip() == "1"
            )

            groups[signature].append({
                "labels": labels,
                "status": row.get("response_http_status_code", ""),
                "response_protocol": row.get("response_http_protocol", ""),
                "response_length": row.get("response_content_length", ""),
                "host": row.get("request_host", ""),
                "user_agent": row.get("request_user_agent", ""),
            })

    conflicts = [
        (signature, records)
        for signature, records in groups.items()
        if len({record["labels"] for record in records}) > 1
    ]

    print("Conflicting signatures:", len(conflicts))

    for signature, records in conflicts[:5]:
        print("\n" + "=" * 65)
        print("Method:", signature[0])
        print("Request:", signature[1][:180])

        shown = set()

        for record in records:
            example = (
                record["labels"],
                record["status"],
                record["response_protocol"],
                record["response_length"],
                record["host"],
                record["user_agent"],
            )

            if example in shown:
                continue

            shown.add(example)

            print("\nLabels:", record["labels"])
            print("Status:", record["status"])
            print("Response protocol:", record["response_protocol"])
            print("Response length:", record["response_length"])
            print("Host:", record["host"])
            print("User agent:", record["user_agent"][:100])

            if len(shown) >= 4:
                break


if __name__ == "__main__":
    main()