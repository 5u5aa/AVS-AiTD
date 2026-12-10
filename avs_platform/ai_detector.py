import csv #delete this line
import io #delete this line
import joblib
from pathlib import Path


_MODEL_DIR = Path(__file__).resolve().parent
model = joblib.load(_MODEL_DIR / "model.pkl")
method_encoder = joblib.load(_MODEL_DIR / "method_encoder.pkl")
action_encoder = joblib.load(_MODEL_DIR / "action_encoder.pkl")


def get_action_type(action):
    if action.startswith("login_attempt:"):
        return "login_attempt"
    elif action.startswith("search:"):
        return "search"
    elif action == "home_page":
        return "home_page"
    elif action == "page_not_found":
        return "page_not_found"
    elif action == "logout":
        return "logout"
    elif action == "file_download":
        return "file_download"
    elif action == "unauthorized_admin_access":
        return "unauthorized_admin"
    elif action == "unauthorized_file_access":
        return "unauthorized_file"
    else:
        return "other"


def predict_threat(method, action, status_code,
                   failed_login_count, request_count):

    action_type = get_action_type(action)

    features = [[
        method_encoder.transform([method])[0],
        action_encoder.transform([action_type])[0],
        int(status_code),
        int(failed_login_count),
        int(request_count)
    ]]

    prediction = model.predict(features)

    return prediction[0]


def analyze_log_file(file):
    content = file.read().decode("utf-8")

    lines = content.strip().splitlines()

    failed_login_counts = {}
    request_counts = {}

    results = []

    for line in lines:
        parts = [part.strip() for part in line.split("|")]

        if len(parts) != 5:
            continue

        timestamp, ip_address, method, action, status_code = parts

        request_counts[ip_address] = request_counts.get(ip_address, 0) + 1

        if action.startswith("login_attempt:"):
            failed_login_counts[ip_address] = (
                failed_login_counts.get(ip_address, 0) + 1
            )

        failed_login_count = failed_login_counts.get(ip_address, 0)
        request_count = request_counts[ip_address]

        prediction = predict_threat(
            method,
            action,
            status_code,
            failed_login_count,
            request_count
        )

        results.append(prediction)


    return results