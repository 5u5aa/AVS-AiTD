import joblib

model = joblib.load("model.pkl")
method_encoder = joblib.load("method_encoder.pkl")
action_encoder = joblib.load("action_encoder.pkl")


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


method = "POST"
action = "home_page"
status_code = 401
failed_login_count = 0
request_count = 3

not_found_count = 0
unauthorized_count = 0

features = [[
    method_encoder.transform([method])[0],
    action_encoder.transform([get_action_type(action)])[0],
    status_code,
    failed_login_count,
    request_count,
    not_found_count,
    unauthorized_count
]]

prediction = model.predict(features)

print("Prediction:", prediction[0])