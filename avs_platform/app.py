import hmac
import os
import sys
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

PLATFORM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PLATFORM_DIR.parent
for import_path in (str(PLATFORM_DIR), str(PROJECT_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from ai_detector import analyze_log_file, predict_threat
from history_detector import analyze_uploaded_history_file
from request_detector import analyze_uploaded_request_file
from vulnerability_scanner import scan_missing_headers, scan_sqli, scan_xss

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["ALLOW_LOCAL_SCANNER_TEST"] = os.environ.get("AVS_ALLOW_LOCAL_SCANNER_TEST") == "1"
app.config["REQUIRE_DEMO_AUTH"] = os.environ.get("AVS_REQUIRE_DEMO_AUTH") == "1"
app.config["DEMO_PASSWORD"] = os.environ.get("AVS_DEMO_PASSWORD", "")


@app.before_request
def require_demo_password():
    """Protect a public demo when enabled by the hosting environment."""
    if not app.config["REQUIRE_DEMO_AUTH"] or request.path == "/healthz":
        return None
    password = app.config["DEMO_PASSWORD"]
    if not password:
        return jsonify({"error": "Demo access has not been configured."}), 503
    credentials = request.authorization
    if (
        credentials
        and credentials.username == "supervisor"
        and hmac.compare_digest(credentials.password or "", password)
    ):
        return None
    return Response(
        "Enter the demo username and password to continue.",
        401,
        {"WWW-Authenticate": 'Basic realm="AVS-AiTD demo"'},
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/healthz")
def health_check():
    return jsonify({"status": "ok"})


@app.route("/test-ai")
def test_ai():
    prediction = predict_threat(
        method="POST",
        action="login_attempt:unknown",
        status_code=401,
        failed_login_count=12,
        request_count=20
    )

    return f"Threat Prediction: {prediction}"

@app.route("/analyze", methods=["POST"])
def analyze():
    log_file = request.files.get("log_file")

    if not log_file:
        return "No log file uploaded.", 400

    results = analyze_log_file(log_file)

    suspicious_count = results.count("suspicious")
    normal_count = results.count("normal")

    return (
        f"Analysis complete.<br>"
        f"Normal requests: {normal_count}<br>"
        f"Suspicious requests: {suspicious_count}"
    )


@app.route("/api/scan", methods=["POST"])
def scan_target():
    payload = request.get_json(silent=True) or request.form
    target_url = payload.get("url", "")
    if not isinstance(target_url, str) or not target_url.strip():
        return jsonify({"error": "Enter a website URL to scan."}), 400
    if len(target_url) > 8192:
        return jsonify({"error": "The submitted URL is too long."}), 400

    local_test = app.config["ALLOW_LOCAL_SCANNER_TEST"]
    results = [
        scan_missing_headers(target_url, allow_local_test=local_test).to_dict(),
        scan_sqli(target_url, allow_local_test=local_test).to_dict(),
        scan_xss(target_url, allow_local_test=local_test).to_dict(),
    ]
    findings = [
        {**finding, "scanner": result["scanner"], "target_url": result["target_url"]}
        for result in results
        for finding in result["findings"]
    ]
    return jsonify({
        "target_url": results[0]["target_url"],
        "scanners": results,
        "finding_count": len(findings),
        "findings": findings,
    })

@app.route("/api/analyze-requests", methods=["POST"])
def analyze_http_requests():
    uploaded = request.files.get("log_file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Upload a CSV or JSONL request log."}), 400
    try:
        result = analyze_uploaded_request_file(uploaded.stream, uploaded.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.route("/api/analyze-history", methods=["POST"])
def analyze_history_log():
    uploaded = request.files.get("log_file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Upload an Apache access log or pipe-separated activity log."}), 400
    try:
        result = analyze_uploaded_history_file(uploaded.stream, uploaded.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError:
        return jsonify({"error": "The historical-log model is unavailable or incompatible."}), 503
    return jsonify(result)


@app.errorhandler(413)
def upload_too_large(error):
    message = "Uploaded file exceeds the 8 MB limit."
    if request.path in {"/api/analyze-requests", "/api/analyze-history"}:
        return jsonify({"error": message}), 413
    return message, 413

if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("AVS_PLATFORM_PORT", "5001")))
