"""Train and evaluate a time-window web-log threat detector.

The generated test-site logs provide known normal/suspicious labels. Public
Organization X rules contribute weakly labelled attack windows for training;
Organization Y is kept out of training and used as an external known-attack
coverage check. Unmatched public log lines are treated as unlabeled, not normal.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


PROJECT_DIR = Path(__file__).resolve().parent.parent
GENERATED_CSV = Path(__file__).resolve().parent / "dataset" / "generated_web_activity_dataset.csv"
DEFAULT_X = Path("/Users/khukha/Downloads/organization-x")
DEFAULT_Y = Path("/Users/khukha/Downloads/organization-y")
WINDOW_SECONDS = 300
UNTRUSTED_PUBLIC_LABELS = {
    "bruteforce_login_web",
    "cyberpanel_login_attempt",
    "cyberpanel_login_success",
}
FEATURE_NAMES = [
    "requests", "get_requests", "post_requests", "head_requests",
    "other_method_requests", "client_errors_4xx", "server_errors_5xx",
    "status_401", "status_403", "status_404", "distinct_methods",
    "distinct_targets", "requests_with_query", "rate_4xx", "rate_5xx",
    "rate_post", "rate_404",
]

APACHE_RE = re.compile(
    r'^(?P<source>\S+) \S+ \S+ \[(?P<time>[^]]+)\] '
    r'"(?P<method>\S+) (?P<target>.*?) HTTP/[^\"]+" '
    r'(?P<status>\d{3}) \S+ "[^\"]*" "(?P<agent>[^\"]*)"'
)


def _new_window() -> dict[str, Any]:
    return {
        "n": 0,
        "methods": Counter(),
        "statuses": Counter(),
        "targets": set(),
        "query_requests": 0,
        "labels": set(),
        "contains_scan_probe": False,
        "contains_normal_typo_404": False,
    }


def _add_event(window: dict[str, Any], method: str, target: str, status: int,
               label: str | None = None, has_query: bool | None = None) -> None:
    window["n"] += 1
    window["methods"][method.upper()] += 1
    window["statuses"][status] += 1
    # Do not retain raw paths or client identifiers in a feature vector.
    window["targets"].add(target)
    if has_query if has_query is not None else "?" in target:
        window["query_requests"] += 1
    if label:
        window["labels"].add(label)


def _features(window: dict[str, Any]) -> list[float]:
    n = max(window["n"], 1)
    methods = window["methods"]
    statuses = window["statuses"]
    get_n, post_n, head_n = methods["GET"], methods["POST"], methods["HEAD"]
    other_n = sum(v for k, v in methods.items() if k not in {"GET", "POST", "HEAD"})
    errors_4xx = sum(v for status, v in statuses.items() if 400 <= status < 500)
    errors_5xx = sum(v for status, v in statuses.items() if 500 <= status < 600)
    count_401, count_403, count_404 = statuses[401], statuses[403], statuses[404]
    return [
        window["n"], get_n, post_n, head_n, other_n, errors_4xx, errors_5xx,
        count_401, count_403, count_404, len(methods), len(window["targets"]),
        window["query_requests"], errors_4xx / n, errors_5xx / n,
        post_n / n, count_404 / n,
    ]


def _parse_rule_file(path: Path) -> list[tuple[str, list[re.Pattern[str]], str]]:
    """Read the simple id/ground_truth_label/filter subset used by this YAML."""
    rules: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_filter = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- id:"):
            if current:
                rules.append(current)
            current = {"label": line.split(":", 1)[1].strip(), "filters": []}
            in_filter = False
        elif current and line.startswith("ground_truth_label:"):
            current["label"] = line.split(":", 1)[1].strip().strip("\"'")
            in_filter = False
        elif current and line == "filter:":
            in_filter = True
        elif current and in_filter and line.startswith("- "):
            value = line[2:].strip()
            if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
                value = value[1:-1]
            # The dataset's percent signs serve as wildcard separators.
            pattern = ".*".join(re.escape(piece.lower()) for piece in value.split("%"))
            current["filters"].append(re.compile(pattern))
        else:
            in_filter = False
    if current:
        rules.append(current)
    compiled = []
    for rule in rules:
        filters = rule.get("filters")
        if not filters:
            continue
        # A mandatory literal in the first condition lets the streaming
        # matcher skip most rules cheaply. Empty anchors remain candidates.
        first_raw = next((part for part in str(rule["_first"] if "_first" in rule else "").split("%") if part), "")
        if not first_raw:
            first_filter = filters[0].pattern
            first_raw = max(re.findall(r"[a-z0-9_./-]+", first_filter), key=len, default="")
        compiled.append((str(rule["label"]).strip("\"'"), filters, first_raw.lower()))
    return compiled


def _weak_labels(line: str, rules: list[tuple[str, list[re.Pattern[str]], str]]) -> set[str]:
    text = line.lower()
    return {
        label for label, patterns, anchor in rules
        if (not anchor or anchor in text)
        if all(pattern.search(text) for pattern in patterns)
    }


def _open_log(path: Path) -> TextIO:
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else path.open(
        "rt", encoding="utf-8", errors="replace"
    )


def _parse_apache_event(line: str) -> tuple[int, str, str, str, int] | None:
    match = APACHE_RE.match(line)
    if not match:
        return None
    try:
        stamp = datetime.strptime(match.group("time"), "%d/%b/%Y:%H:%M:%S %z")
        bucket = int(stamp.timestamp()) // WINDOW_SECONDS
        method = match.group("method").upper()
        target = match.group("target").split("?", 1)[0] or "/"
        status = int(match.group("status"))
        return bucket, match.group("source"), method, target, status
    except (ValueError, OverflowError):
        return None


def _read_public_windows(org_dir: Path) -> tuple[list[tuple[list[float], set[str]]], dict[str, Any]]:
    rule_path = org_dir / "ground-truth" / f"{org_dir.name}.yaml"
    if not rule_path.is_file():
        raise FileNotFoundError(f"Ground-truth rules not found: {rule_path}")
    rules = _parse_rule_file(rule_path)
    access_files = sorted(
        path for path in (org_dir / "log").rglob("*")
        if path.is_file() and "access" in path.name.lower()
    )
    windows: list[tuple[list[float], set[str]]] = []
    counts: Counter[str] = Counter()
    all_label_events: Counter[str] = Counter()
    for file_index, path in enumerate(access_files, start=1):
        per_file: dict[tuple[str, int], dict[str, Any]] = defaultdict(_new_window)
        with _open_log(path) as stream:
            for line in stream:
                counts["lines"] += 1
                parsed = _parse_apache_event(line)
                if parsed is None:
                    counts["parse_failures"] += 1
                    continue
                bucket, source, method, target, status = parsed
                raw_labels = _weak_labels(line, rules)
                all_label_events.update(raw_labels)
                labels = raw_labels - UNTRUSTED_PUBLIC_LABELS
                if raw_labels:
                    counts["matched_events"] += 1
                if labels:
                    counts["trusted_label_events"] += 1
                if raw_labels - labels:
                    counts["excluded_label_events"] += 1
                key = (source, bucket)
                window = per_file[key]
                _add_event(window, method, target, status, has_query="?" in line.split('"', 2)[1])
                window["labels"].update(labels)
        for window in per_file.values():
            windows.append((_features(window), set(window["labels"])))
        if file_index % 25 == 0:
            print(f"{org_dir.name}: read {file_index}/{len(access_files)} access logs", flush=True)
    counts["files"] = len(access_files)
    counts["windows"] = len(windows)
    counts["known_attack_windows"] = sum(bool(labels) for _, labels in windows)
    counts["unlabeled_windows"] = counts["windows"] - counts["known_attack_windows"]
    counts["matched_event_counts_by_label"] = dict(all_label_events)
    counts["excluded_labels"] = sorted(UNTRUSTED_PUBLIC_LABELS)
    return windows, dict(counts)


def _read_generated_windows(path: Path) -> list[tuple[int, list[float], int, bool, bool]]:
    buckets: dict[tuple[str, int], dict[str, Any]] = defaultdict(_new_window)
    times: dict[tuple[str, int], int] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row["timestamp"])
            epoch = int(stamp.timestamp())
            bucket = epoch // WINDOW_SECONDS
            key = (row["ip_address"], bucket)
            action = row["action"]
            action_type, separator, action_detail = action.partition(":")
            if separator and action_type in {"scan_probe", "normal_not_found"}:
                target = action_detail.split("?", 1)[0]
            else:
                target = action_type
            _add_event(
                buckets[key], row["method"], target, int(row["status_code"]),
                row["label"], has_query=action_type == "search",
            )
            buckets[key]["contains_scan_probe"] |= action_type == "scan_probe"
            buckets[key]["contains_normal_typo_404"] |= (
                action_type == "normal_not_found" and int(row["status_code"]) == 404
            )
            times[key] = epoch
    return [
        (
            times[key], _features(window), int("suspicious" in window["labels"]),
            bool(window["contains_scan_probe"]), bool(window["contains_normal_typo_404"]),
        )
        for key, window in buckets.items()
    ]


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_suspicious": float(precision),
        "recall_suspicious": float(recall),
        "f1_suspicious": float(f1),
        "confusion_matrix_true_normal_suspicious_predicted_normal_suspicious": matrix.tolist(),
        "false_positives": int(matrix[0][1]),
        "false_negatives": int(matrix[1][0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--organization-x", type=Path, default=DEFAULT_X)
    parser.add_argument("--organization-y", type=Path, default=DEFAULT_Y)
    parser.add_argument("--generated-data", type=Path, default=GENERATED_CSV)
    parser.add_argument("--output-suffix", default="", help="Optional suffix to preserve an earlier model/report run.")
    args = parser.parse_args()

    generated_csv = args.generated_data.resolve()
    if not generated_csv.is_file():
        raise FileNotFoundError(f"Generated labeled activity log not found: {generated_csv}")
    suffix = re.sub(r"[^A-Za-z0-9_-]", "", args.output_suffix).strip("_-")
    generated = sorted(_read_generated_windows(generated_csv), key=lambda row: row[0])
    split = int(len(generated) * 0.8)
    train_generated, test_generated = generated[:split], generated[split:]
    train_classes = {row[2] for row in train_generated}
    test_classes = {row[2] for row in test_generated}
    if train_classes != {0, 1} or test_classes != {0, 1}:
        raise ValueError("Chronological generated-data split must contain both classes in train and test.")

    print("Step 2/3: reading Organization X weakly-labelled attack windows...", flush=True)
    org_x, x_counts = _read_public_windows(args.organization_x)
    x_attack = [(features, labels) for features, labels in org_x if labels]
    if not x_attack:
        raise ValueError("No Organization X attack windows matched the supplied ground-truth rules.")

    # X contributes only known-rule attack windows. Unmatched X windows are not
    # treated as benign. Generated labeled windows supply both classes.
    X_train = [row[1] for row in train_generated]
    y_train = [row[2] for row in train_generated]
    X_train.extend(features for features, _ in x_attack)
    y_train.extend([1] * len(x_attack))

    model = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    X_test = [row[1] for row in test_generated]
    y_test = [row[2] for row in test_generated]
    test_predictions = model.predict(X_test).tolist()
    test_metrics = _metrics(y_test, test_predictions)
    scan_indices = [i for i, row in enumerate(test_generated) if row[3] and row[2] == 1]
    normal_typo_indices = [i for i, row in enumerate(test_generated) if row[4] and row[2] == 0]
    controlled_subgroups = {
        "suspicious_varied_scan_windows": {
            "windows": len(scan_indices),
            "detected": int(sum(test_predictions[i] for i in scan_indices)),
            "recall": (
                float(sum(test_predictions[i] for i in scan_indices) / len(scan_indices))
                if scan_indices else None
            ),
        },
        "normal_typo_404_windows": {
            "windows": len(normal_typo_indices),
            "false_positives": int(sum(test_predictions[i] for i in normal_typo_indices)),
            "false_positive_rate": (
                float(sum(test_predictions[i] for i in normal_typo_indices) / len(normal_typo_indices))
                if normal_typo_indices else None
            ),
        },
    }

    print("Step 3/3: checking Organization Y known-attack windows (external data)...", flush=True)
    org_y, y_counts = _read_public_windows(args.organization_y)
    y_attack = [(features, labels) for features, labels in org_y if labels]
    if y_attack:
        y_attack_pred = model.predict([features for features, _ in y_attack]).tolist()
        external_known_attack_recall = float(sum(y_attack_pred) / len(y_attack_pred))
        per_label = Counter()
        detected_per_label = Counter()
        for (_, labels), prediction in zip(y_attack, y_attack_pred):
            for label in labels:
                per_label[label] += 1
                detected_per_label[label] += int(prediction == 1)
        external_by_label = {
            label: {
                "known_attack_windows": int(total),
                "detected_windows": int(detected_per_label[label]),
                "recall": float(detected_per_label[label] / total),
            }
            for label, total in sorted(per_label.items())
        }
    else:
        external_known_attack_recall = None
        external_by_label = {}
    y_all_pred = model.predict([features for features, _ in org_y]).tolist() if org_y else []

    output_dir = PROJECT_DIR / "avs_platform" / "model_assets"
    report_dir = Path(__file__).resolve().parent / "public_dataset_pipeline" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = f"history_window_model_{suffix}.joblib" if suffix else "history_window_model.joblib"
    report_name = f"history_model_evaluation_{suffix}.json" if suffix else "history_model_evaluation.json"
    artifact_path = output_dir / artifact_name
    report_path = report_dir / report_name
    joblib.dump({
        "model": model,
        "feature_names": FEATURE_NAMES,
        "window_seconds": WINDOW_SECONDS,
        "target": "suspicious if any labeled suspicious event occurs in the window",
        "training_sources": ["generated controlled logs", "Organization X weak attack labels"],
    }, artifact_path)

    report = {
        "model": "RandomForestClassifier, five-minute per-source activity windows",
        "window_seconds": WINDOW_SECONDS,
        "severity_bands": {
            "Low": "model score below 65%",
            "Medium": "65% to below 85%",
            "High": "85% or above",
        },
        "severity_note": "Provisional application thresholds; the model score is not calibrated probability of compromise.",
        "feature_names": FEATURE_NAMES,
        "generated_data": {
            "input_file": str(generated_csv),
            "events": sum(1 for _ in generated_csv.open(encoding="utf-8-sig")) - 1,
            "windows": len(generated),
            "train_windows": len(train_generated),
            "test_windows": len(test_generated),
            "test_metrics": test_metrics,
        },
        "controlled_subgroups": {
            **controlled_subgroups,
            "note": "Subgroup checks use only held-out generated windows.",
        },
        "public_training": {
            "organization_x": x_counts,
            "weak_attack_windows_added": len(x_attack),
            "unmatched_windows_used_as_normal": 0,
        },
        "external_check": {
            "organization_y": y_counts,
            "known_attack_windows": len(y_attack),
            "known_attack_recall": external_known_attack_recall,
            "known_attack_recall_by_label": external_by_label,
            "all_windows_flagged": sum(y_all_pred),
            "all_windows_alert_rate": (sum(y_all_pred) / len(y_all_pred)) if y_all_pred else None,
            "limitation": (
                "Organization Y unmatched windows are unlabeled, not verified normal; "
                "external precision, accuracy, and false-positive rate cannot be calculated."
            ),
        },
        "artifact": str(artifact_path),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved model: {artifact_path}", flush=True)
    print(f"Saved evaluation: {report_path}", flush=True)


if __name__ == "__main__":
    main()
