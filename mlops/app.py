# app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.pkl")

app = Flask(__name__)

# Load model at startup (properly indented try/except)
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded from", MODEL_PATH)
except Exception as e:
    model = None
    print("Failed to load model:", e)


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "project": "pi-shaped-mlops-rishika",
        "description": "Iris classifier served with Flask",
        "endpoints": {
            "GET /": "API info",
            "GET /health": "health check",
            "POST /predict": "predict JSON -> {features: [ [..], [..] ] }"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    status = "ok" if model is not None else "model_not_loaded"
    return jsonify({"status": status})


def validate_input(data):
    """
    Validate input JSON.
    Accepts either:
      - single instance: {"features": [5.1, 3.5, 1.4, 0.2]}
      - batch: {"features": [[...], [...]]}
    Returns numpy array of shape (n_rows, 4)
    """
    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object.")
    if "features" not in data:
        raise ValueError("Missing key: 'features'")

    features = data["features"]
    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("'features' must be a non-empty list or list of lists")

    # Detect batch vs single instance
    if isinstance(features[0], list):
        arr = np.array(features)
    else:
        arr = np.array([features])

    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("Each feature vector must contain 4 values (sepal/petal lengths and widths).")
    return arr

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        X = validate_input(data)

        # Convert to DataFrame with correct column names
        feature_names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
        X_df = pd.DataFrame(X, columns=feature_names)

        preds = model.predict(X_df)
        species = ["setosa", "versicolor", "virginica"]
        pred_labels = [species[p] for p in preds]

        return jsonify({"prediction": pred_labels})

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    # Only run the dev server when executed directly
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)