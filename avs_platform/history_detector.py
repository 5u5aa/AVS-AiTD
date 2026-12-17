"""Inference for historical web-log windows produced by train_history_model.py."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

import joblib


MODEL_PATH = Path(__file__).resolve().parent / "model_assets" / "history_window_model_v2.joblib"
WINDOW_SECONDS = 300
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
    return {"n": 0, "methods": Counter(), "statuses": Counter(), "targets": set(), "query_requests": 0}


def _add_event(window: dict[str, Any], method: str, target: str, status: int, has_query: bool) -> None:
    window["n"] += 1
    window["methods"][method.upper()] += 1
    window["statuses"][status] += 1
    window["targets"].add(target)
    window["query_requests"] += int(has_query)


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


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _parse_event(line: str) -> tuple[str, int, str, str, int, bool] | None:
    """Support Apache combined access logs and the project's pipe log format."""
    match = APACHE_RE.match(line)
    if match:
        try:
            stamp = datetime.strptime(match.group("time"), "%d/%b/%Y:%H:%M:%S %z")
            request = match.group("target")
            target = request.split("?", 1)[0] or "/"
            return (
                match.group("source"), int(stamp.timestamp()) // WINDOW_SECONDS,
                match.group("method").upper(), target,
                int(match.group("status")), "?" in request,
            )
        except (ValueError, OverflowError):
            return None

    parts = [part.strip() for part in line.split("|")]
    if len(parts) != 5:
        return None
    try:
        stamp = _parse_time(parts[0])
        method = parts[2].upper()
        action = parts[3]
        # Keep only a coarse action category, never a search term or email.
        action_type, separator, action_detail = action.partition(":")
        if separator and action_type in {"scan_probe", "normal_not_found"}:
            target = action_detail.split("?", 1)[0] or "other"
        else:
            target = action_type or "other"
        return (
            parts[1], int(stamp.timestamp()) // WINDOW_SECONDS,
            method, target, int(parts[4]), action_type == "search",
        )
    except (ValueError, OverflowError):
        return None


def _severity(score: float) -> str:
    # Provisional mapping: this score is not calibrated risk.
    if score >= 0.85:
        return "High"
    if score >= 0.65:
        return "Medium"
    return "Low"


def _recommendations(window: dict[str, Any]) -> list[str]:
    statuses = window["statuses"]
    recommendations = []
    if statuses[401] >= 3:
        recommendations.append("Apply login rate limits and multi-factor authentication; review failed sign-ins.")
    if statuses[404] >= 8:
        recommendations.append("Review the requested paths and apply rate limiting or web-application firewall rules for scanning.")
    if statuses[403] >= 3:
        recommendations.append("Review access-control rules and confirm restricted administrative paths are protected.")
    if sum(v for code, v in statuses.items() if code >= 500) >= 3:
        recommendations.append("Correlate these events with application and server error logs to identify the cause of server failures.")
    if not recommendations:
        recommendations.append("Compare this time window with related authentication or application logs, if available, to check whether the activity was expected.")
    return recommendations


def analyze_uploaded_history_file(file: BinaryIO, filename: str = "") -> dict[str, Any]:
    """Analyze uploaded Apache or pipe-separated history logs in five-minute windows."""
    if not MODEL_PATH.is_file():
        raise RuntimeError("The historical log model has not been trained yet.")
    bundle = joblib.load(MODEL_PATH)
    if bundle.get("feature_names") != FEATURE_NAMES or bundle.get("window_seconds") != WINDOW_SECONDS:
        raise RuntimeError("The saved historical model does not match the current feature format.")
    model = bundle["model"]
    windows: dict[tuple[str, int], dict[str, Any]] = defaultdict(_new_window)
    source_ids: dict[str, str] = {}
    parsed_events = malformed_lines = 0

    for raw_line in file:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if not line:
            continue
        event = _parse_event(line)
        if event is None:
            malformed_lines += 1
            continue
        source, bucket, method, target, status, has_query = event
        source_ids.setdefault(source, f"source_{len(source_ids) + 1}")
        _add_event(windows[(source, bucket)], method, target, status, has_query)
        parsed_events += 1

    if not parsed_events:
        raise ValueError("No supported log records found. Upload Apache combined access logs or the project's pipe-separated activity logs.")

    keys = sorted(windows, key=lambda key: (key[1], key[0]))
    matrix = [_features(windows[key]) for key in keys]
    predictions = model.predict(matrix).tolist()
    probabilities = model.predict_proba(matrix)
    suspicious_index = list(model.classes_).index(1)

    normal_count = suspicious_count = 0
    findings = []
    severity_counts = {"High": 0, "Medium": 0, "Low": 0}
    timeline_start = min(bucket for _, bucket in keys) * WINDOW_SECONDS
    timeline_end = max(bucket for _, bucket in keys) * WINDOW_SECONDS
    timeline_step = max(WINDOW_SECONDS, ((timeline_end - timeline_start + 499 * WINDOW_SECONDS - 1) // (499 * WINDOW_SECONDS)) * WINDOW_SECONDS)
    timeline_length = (timeline_end - timeline_start) // timeline_step + 1
    timeline_counts = [0] * timeline_length
    for key, prediction, probabilities_row in zip(keys, predictions, probabilities):
        window = windows[key]
        if int(prediction) != 1:
            normal_count += 1
            continue
        suspicious_count += 1
        timeline_index = ((key[1] * WINDOW_SECONDS) - timeline_start) // timeline_step
        timeline_counts[timeline_index] += 1
        score = float(probabilities_row[suspicious_index])
        severity = _severity(score)
        severity_counts[severity] += 1
        start = datetime.fromtimestamp(key[1] * WINDOW_SECONDS, timezone.utc).isoformat()
        status_counts = window["statuses"]
        findings.append({
            "source_id": source_ids[key[0]],
            "window_start_utc": start,
            "severity": severity,
            "model_score_percent": round(score * 100, 1),
            "evidence": {
                "requests": int(window["n"]),
                "post_requests": int(window["methods"]["POST"]),
                "responses_4xx": int(sum(v for code, v in status_counts.items() if 400 <= code < 500)),
                "responses_5xx": int(sum(v for code, v in status_counts.items() if 500 <= code < 600)),
                "responses_401": int(status_counts[401]),
                "responses_403": int(status_counts[403]),
                "responses_404": int(status_counts[404]),
            },
            "recommendations": _recommendations(window),
        })

    findings.sort(key=lambda item: (item["window_start_utc"], item["source_id"]))
    return {
        "model": "Historical web-log window classifier v2",
        "window_seconds": WINDOW_SECONDS,
        "events_analyzed": parsed_events,
        "malformed_lines_skipped": malformed_lines,
        "windows_analyzed": len(windows),
        "normal_windows": normal_count,
        "suspicious_windows": suspicious_count,
        "severity_distribution": severity_counts,
        "activity_timeline_interval_seconds": timeline_step,
        "activity_timeline": [
            {"timestamp": datetime.fromtimestamp(timeline_start + index * timeline_step, timezone.utc).isoformat(), "suspicious_windows": count}
            for index, count in enumerate(timeline_counts)
        ],
        "severity_bands": {"Low": "score below 65%", "Medium": "65% to below 85%", "High": "85% or above"},
        "severity_note": "The model score is not a calibrated probability of compromise; severity thresholds are provisional.",
        "findings_returned": len(findings),
        "findings": findings[:1000],
        "findings_truncated": len(findings) > 1000,
    }
