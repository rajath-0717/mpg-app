# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import os
import numpy as np
import pandas as pd

app = Flask(__name__, template_folder="templates", static_folder="static")

MODEL_PATH = os.path.join("model", "mpg_model.pkl")
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
num_features = artifact["num_features"]
cat_features = artifact["cat_features"]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Extract fields from form
        cylinders = float(request.form.get("cylinders"))
        displacement = float(request.form.get("displacement"))
        horsepower = float(request.form.get("horsepower"))
        weight = float(request.form.get("weight"))
        acceleration = float(request.form.get("acceleration"))
        model_year = float(request.form.get("model_year"))
        origin = request.form.get("origin", "").strip().lower()

        # Build single-row DataFrame in the trained feature order
        data = {**{
            "cylinders": cylinders,
            "displacement": displacement,
            "horsepower": horsepower,
            "weight": weight,
            "acceleration": acceleration,
            "model_year": model_year,
        }, **{"origin": origin}}

        X = pd.DataFrame([data], columns=num_features + cat_features)
        pred = float(pipeline.predict(X)[0])

        return jsonify({"mpg": round(pred, 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # Run: python app.py, then open http://127.0.0.1:5000
    app.run(debug=True)
