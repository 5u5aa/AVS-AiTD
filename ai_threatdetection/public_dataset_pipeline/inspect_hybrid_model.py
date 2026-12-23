import os
import json
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

FILES = {
    "model": "sr_bh_hybrid_model.joblib",
    "labels": "sr_bh_hybrid_label_binarizer.joblib",
    "thresholds": "sr_bh_hybrid_thresholds.joblib",
    "text_vectorizer": "sr_bh_hybrid_tfidf_vectorizer.joblib",
    "structured_vectorizer": "sr_bh_hybrid_dict_vectorizer.joblib",
    "scaler": "sr_bh_hybrid_scaler.joblib",
    "results": "sr_bh_hybrid_results.json",
}

print("=" * 65)
print("HYBRID MODEL INSPECTION")
print("=" * 65)

objects = {}

for name, filename in FILES.items():
    path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    objects[name] = (
        joblib.load(path)
        if name != "results"
        else json.load(open(path, encoding="utf-8"))
    )

    print(f"Loaded: {filename}")

model = objects["model"]
mlb = objects["labels"]
thresholds = objects["thresholds"]
text_vectorizer = objects["text_vectorizer"]
structured_vectorizer = objects["structured_vectorizer"]

print("\n1. MODEL CONFIGURATION")
print("-" * 65)
print(f"Classifier: {type(model).__name__}")
print(f"Number of classifiers: {len(model.estimators_)}")
print(f"Text vocabulary size: {len(text_vectorizer.vocabulary_)}")
print(
    "Structured feature count: "
    f"{len(structured_vectorizer.get_feature_names_out())}"
)

print("\n2. PER-CATEGORY TRAINING DETAILS")
print("-" * 65)

for label, estimator in zip(mlb.classes_, model.estimators_):
    print(f"\n{label}")
    print(f"  Maximum iterations: {estimator.max_iter}")
    print(f"  Actual iterations: {estimator.n_iter_}")
    print(f"  Converged before maximum: {estimator.n_iter_ < estimator.max_iter}")
    print(f"  Training samples seen: {estimator.t_:.0f}")

print("\n3. SAVED THRESHOLDS")
print("-" * 65)

for label, threshold in thresholds.items():
    print(f"{label}: {threshold:.2f}")

print("\n4. SAVED EVALUATION METRICS")
print("-" * 65)

results = objects["results"]

for key, value in results.items():
    if key == "thresholds":
        continue
    print(f"{key}: {value}")

print("\n5. MODEL COEFFICIENT INFORMATION")
print("-" * 65)

for label, estimator in zip(mlb.classes_, model.estimators_):
    coefficients = estimator.coef_.ravel()

    print(
        f"{label}: "
        f"features={len(coefficients):,}, "
        f"nonzero={np.count_nonzero(coefficients):,}, "
        f"coefficient_range=({coefficients.min():.4f}, "
        f"{coefficients.max():.4f})"
    )

print("\nInspection complete.")