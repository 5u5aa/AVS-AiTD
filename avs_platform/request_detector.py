"""SR-BH HTTP request classifier using the saved, validation-tuned model."""

import csv
import json
from pathlib import Path
from typing import BinaryIO

import joblib


_ASSET_DIR = Path(__file__).resolve().parent / "model_assets"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
_MODEL = joblib.load(_ASSET_DIR / "sr_bh_tuned_model.joblib")
_LABELS = joblib.load(_ASSET_DIR / "sr_bh_tuned_label_binarizer.joblib")
_VECTORIZER = joblib.load(_ASSET_DIR / "sr_bh_tuned_tfidf_vectorizer.joblib")
_THRESHOLDS = joblib.load(_ASSET_DIR / "sr_bh_tuned_thresholds.joblib")
_MAX_RECORDS = 2_000
_MAX_REQUEST_CHARS = 10_000
_MAX_USER_AGENT_CHARS = 2_000


def analyze_request_records(records: list[dict]) -> dict:
    """Classify HTTP request records and return a JSON-ready result.

    Each record needs ``request_text`` and may include ``user_agent_text``.
    The output reports predicted CAPEC labels. No input text is echoed back.
    """
    if not records:
        raise ValueError("The uploaded file contains no request records.")
    if len(records) > _MAX_RECORDS:
        raise ValueError(f"The file exceeds the {_MAX_RECORDS} request limit.")

    texts = []
    for index, record in enumerate(records, start=1):
        request_text = record.get("request_text")
        user_agent = record.get("user_agent_text", "")
        if not isinstance(request_text, str) or not request_text.strip():
            raise ValueError(f"Record {index} needs non-empty request_text.")
        if not isinstance(user_agent, str):
            raise ValueError(f"Record {index} user_agent_text must be text.")
        if len(request_text) > _MAX_REQUEST_CHARS:
            raise ValueError(f"Record {index} request_text is too long.")
        if len(user_agent) > _MAX_USER_AGENT_CHARS:
            raise ValueError(f"Record {index} user_agent_text is too long.")
        texts.append(f"{request_text} {user_agent}")

    probabilities = _MODEL.predict_proba(_VECTORIZER.transform(texts))
    thresholds = [float(value) for value in _THRESHOLDS]
    results = []
    for index, row in enumerate(probabilities, start=1):
        findings = [
            {"category": str(label), "score": round(float(score), 4), "threshold": round(threshold, 4)}
            for label, score, threshold in zip(_LABELS.classes_, row, thresholds)
            if score >= threshold
        ]
        results.append({
            "record_number": index,
            "status": "suspicious" if findings else "normal",
            "findings": findings,
        })

    suspicious_count = sum(result["status"] == "suspicious" for result in results)
    return {
        "model": "SR-BH tuned multi-label HTTP request classifier",
        "records_analyzed": len(results),
        "normal_count": len(results) - suspicious_count,
        "suspicious_count": suspicious_count,
        "results": results,
    }


def analyze_uploaded_request_file(stream: BinaryIO, filename: str) -> dict:
    """Read CSV, JSONL, or JSON array records with request and user-agent text."""
    try:
        content = stream.read(MAX_UPLOAD_BYTES + 1)
    except Exception as exc:
        raise ValueError("The uploaded file could not be read.") from exc
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded file is larger than 4 MB.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Upload a UTF-8 encoded CSV or JSONL file.") from exc

    suffix = Path(filename or "").suffix.lower()
    if suffix == ".csv":
        records = list(csv.DictReader(decoded.splitlines()))
    elif suffix == ".json":
        try:
            records = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ValueError("The file is not valid JSON.") from exc
        if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
            raise ValueError("A JSON file must contain an array of request objects.")
    elif suffix in {".jsonl", ".ndjson"}:
        records = []
        for line_number, line in enumerate(decoded.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number} is not valid JSON.") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")
            records.append(item)
    else:
        raise ValueError("Use a CSV or JSONL file with request_text and optional user_agent_text columns.")
    return analyze_request_records(records)
