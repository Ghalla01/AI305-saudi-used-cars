# Task 4 - Flask app with two routes
import logging
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify
from utils import fix_negotiable

# show INFO messages in the terminal / "docker logs"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = Flask(__name__)
app.logger.setLevel(logging.INFO)
reg_model = joblib.load("models/best_regression.pkl")
clf_model = joblib.load("models/best_classification_Gear_Type.pkl")

REG_FIELDS = ["Year", "Engine_Size", "Mileage", "Type", "Region", "Make", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]
CLF_FIELDS = ["Year", "Engine_Size", "Mileage", "Price", "Type", "Region", "Make", "Origin", "Options", "Color", "Fuel_Type", "Negotiable"]
NUMBERS = ["Year", "Engine_Size", "Mileage", "Price"]
# these columns have missing values in the data, so the client may send null for them
OPTIONAL = ["Engine_Size", "Origin", "Options", "Gear_Type", "Price"]


def get_input(fields):
    """read the JSON body -> (DataFrame, error message)"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, "body must be a JSON object"
    missing = [f for f in fields if f not in data]
    if missing:
        return None, f"missing fields: {missing}"
    row = {f: data[f] for f in fields}
    try:
        for f in fields:
            if row[f] is None and f in OPTIONAL:
                row[f] = np.nan                     # unknown value: filled by the pipeline (like in training)
            elif f in NUMBERS:
                row[f] = float(row[f])
            elif f == "Negotiable":
                row[f] = fix_negotiable(row[f])     # same text format as in training
            else:
                row[f] = str(row[f])
    except (TypeError, ValueError):
        return None, "Year, Engine_Size, Mileage and Price must be numbers"
    return pd.DataFrame([row])[fields], None


@app.route("/")
def home():
    return jsonify({"status": "Saudi used cars API is running",
                    "routes": ["POST /predict_price", "POST /predict_gear_type"]})


@app.route("/predict_price", methods=["POST"])
def predict_price():
    X, error = get_input(REG_FIELDS)
    if error:
        app.logger.warning("bad price request: %s", error)
        return jsonify({"error": error}), 400
    price = float(np.expm1(reg_model.predict(X)[0]))      # model predicts log(price)
    app.logger.info("price request %s %s %d -> %.0f SAR", X.Make[0], X.Type[0], int(X.Year[0]), price)
    return jsonify({"predicted_price_SAR": round(price)})


@app.route("/predict_gear_type", methods=["POST"])
def predict_gear():
    X, error = get_input(CLF_FIELDS)
    if error:
        app.logger.warning("bad gear request: %s", error)
        return jsonify({"error": error}), 400
    result = str(clf_model.predict(X)[0])
    app.logger.info("gear request %s %s %d -> %s", X.Make[0], X.Type[0], int(X.Year[0]), result)
    return jsonify({"predicted_gear_type": result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
