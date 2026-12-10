import csv
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


input_file = "dataset/training_dataset.csv"


# Load dataset
with open(input_file, "r") as file:
    reader = csv.DictReader(file)
    data = list(reader)


# Convert detailed actions into general action types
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


# Encode categorical features
method_encoder = LabelEncoder()
action_encoder = LabelEncoder()

methods = [row["method"] for row in data]
actions = [get_action_type(row["action"]) for row in data]

method_encoder.fit(methods)
action_encoder.fit(actions)


# Prepare features
X = []
y = []

for row in data:

    features = [
        method_encoder.transform([row["method"]])[0],
        action_encoder.transform([get_action_type(row["action"])])[0],
        int(row["status_code"]),
        int(row["failed_login_count"]),
        int(row["request_count"]),
        int(row["not_found_count"]),
        int(row["unauthorized_count"])
    ]

    X.append(features)
    y.append(row["label"])


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# Evaluate model
predictions = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# Feature importance
feature_names = [
    "method",
    "action",
    "status_code",
    "failed_login_count",
    "request_count",
    "not_found_count",
    "unauthorized_count"
]

print("Feature Importance:")

for name, importance in zip(
    feature_names,
    model.feature_importances_
):
    print(f"{name}: {importance:.3f}")


# Save model and encoders
joblib.dump(model, "model.pkl")
joblib.dump(method_encoder, "method_encoder.pkl")
joblib.dump(action_encoder, "action_encoder.pkl")


print("Model saved successfully.")