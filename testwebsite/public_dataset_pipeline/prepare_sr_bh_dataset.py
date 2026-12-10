import csv
import json
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = (
    PROJECT_DIR.parent.parent
    / "public_datasets"
    / "SR-BH-2020"
    / "data_capec_multilabel.csv"
)

OUTPUT_DIR = PROJECT_DIR / "prepared"
OUTPUT_FILE = OUTPUT_DIR / "sr_bh_features.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "dataset_summary.json"

# --------------------------------------------------
# Label configuration
# --------------------------------------------------

NORMAL_LABEL = "000 - Normal"

# This category has only one record, so it cannot
# support reliable model training and evaluation.
RARE_LABEL = "248 - Command Injection"


def get_active_labels(row, label_columns):
    """Return all active attack labels for one request."""
    return [
        label
        for label in label_columns
        if label != NORMAL_LABEL and row[label].strip() == "1"
    ]


def extract_features(row):
    """Extract features from HTTP request and response fields."""

    method = (row.get("request_http_method") or "").strip().upper()
    request = row.get("request_http_request") or ""
    body = row.get("request_body") or ""
    user_agent = row.get("request_user_agent") or ""
    referer = row.get("request_referer") or ""
    content_type = row.get("request_content_type") or ""
    protocol = row.get("request_http_protocol") or ""
    response_protocol = row.get("response_http_protocol") or ""

    # Split the request line into its main components.
    parts = request.split()
    path = parts[0] if parts else request

    # Separate the path and query string.
    path_only = path.split("?", 1)[0]
    query = path.split("?", 1)[1] if "?" in path else ""

    # Basic character and structure features.
    features = {
        "http_method": method or "MISSING",
        "http_protocol": protocol or "MISSING",
        "response_protocol": response_protocol or "MISSING",
        "response_status_code": (
            row.get("response_http_status_code") or "MISSING"
        ),
        "response_content_length": (
            row.get("response_content_length") or "MISSING"
        ),

        "request_length": len(request),
        "path_length": len(path_only),
        "query_length": len(query),
        "body_length": len(body),
        "user_agent_length": len(user_agent),

        "has_query": int(bool(query)),
        "has_body": int(bool(body)),
        "has_user_agent": int(bool(user_agent)),
        "has_referer": int(bool(referer)),
        "has_content_type": int(bool(content_type)),

        "path_depth": path_only.count("/"),
        "query_parameter_count": query.count("&") + (1 if query else 0),

        # Potentially useful request-pattern indicators.
        "count_single_quote": request.count("'") + body.count("'"),
        "count_double_quote": request.count('"') + body.count('"'),
        "count_angle_brackets": (
            request.count("<") + request.count(">")
            + body.count("<") + body.count(">")
        ),
        "count_semicolon": request.count(";") + body.count(";"),
        "count_equals": request.count("=") + body.count("="),
        "count_pipe": request.count("|") + body.count("|"),
        "count_parentheses": (
            request.count("(") + request.count(")")
            + body.count("(") + body.count(")")
        ),
        "count_braces": (
            request.count("{") + request.count("}")
            + body.count("{") + body.count("}")
        ),
        "count_percent": request.count("%") + body.count("%"),
        "count_backslash": request.count("\\") + body.count("\\"),
        "count_dotdot": request.lower().count("..") + body.lower().count(".."),

        "contains_union": int("union" in request.lower() or "union" in body.lower()),
        "contains_select": int("select" in request.lower() or "select" in body.lower()),
        "contains_script": int("script" in request.lower() or "script" in body.lower()),
        "contains_eval": int("eval" in request.lower() or "eval" in body.lower()),
        "contains_exec": int("exec" in request.lower() or "exec" in body.lower()),
        "contains_sleep": int("sleep" in request.lower() or "sleep" in body.lower()),
        "contains_encoded_slash": int(
            "%2f" in request.lower() or "%2f" in body.lower()
        ),
        "contains_parent_directory": int(
            "../" in request or "..\\" in request
            or "../" in body or "..\\" in body
        ),
    }

    return features


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Check the dataset path before running this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    row_count = 0
    normal_count = 0
    attack_count = 0
    multi_label_count = 0
    rare_label_rows = 0
    label_counts = Counter()
    method_counts = Counter()

    with INPUT_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as source, OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as destination:

        reader = csv.DictReader(source)

        if not reader.fieldnames:
            raise ValueError("The input CSV has no header.")

        label_columns = [
            column for column in reader.fieldnames if " - " in column
        ]

        if NORMAL_LABEL not in label_columns:
            raise ValueError(
                f"Expected label column not found: {NORMAL_LABEL}"
            )

        for row in reader:
            row_count += 1

            active_labels = get_active_labels(row, label_columns)
            is_normal = row[NORMAL_LABEL].strip() == "1"

            if is_normal:
                normal_count += 1
                targets = []
            else:
                attack_count += 1
                targets = active_labels

                if len(targets) > 1:
                    multi_label_count += 1

                if RARE_LABEL in targets:
                    rare_label_rows += 1

                for label in targets:
                    label_counts[label] += 1

            method_counts[
                (row.get("request_http_method") or "MISSING").strip().upper()
            ] += 1

            record = {
                "features": extract_features(row),
                "request_text": row.get("request_http_request") or "",
                "user_agent_text": row.get("request_user_agent") or "",
                "is_normal": int(is_normal),
                "labels": targets,
                }

            destination.write(json.dumps(record) + "\n")

            if row_count % 100000 == 0:
                print(f"Processed {row_count:,} rows...")

    summary = {
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "total_rows": row_count,
        "normal_rows": normal_count,
        "attack_rows": attack_count,
        "rows_with_multiple_attack_labels": multi_label_count,
        "rare_label": RARE_LABEL,
        "rare_label_rows": rare_label_rows,
        "label_counts": dict(label_counts.most_common()),
        "http_method_counts": dict(method_counts.most_common()),
        "label_columns": label_columns,
        "note": (
            "The rare label is preserved in the prepared output for "
            "documentation. It must be excluded from model training "
            "because it has only one example."
        ),
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nPreparation completed.")
    print(f"Total rows: {row_count:,}")
    print(f"Normal rows: {normal_count:,}")
    print(f"Attack rows: {attack_count:,}")
    print(f"Multi-label attack rows: {multi_label_count:,}")
    print(f"Rare-label rows: {rare_label_rows:,}")
    print(f"\nPrepared data: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()