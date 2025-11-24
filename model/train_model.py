# model/train_model.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

DATA_URL = "https://raw.githubusercontent.com/YBI-Foundation/Dataset/refs/heads/main/MPG.csv"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "mpg_model.pkl")

def load_data():
    df = pd.read_csv(DATA_URL)
    # Basic cleaning: coerce numeric columns and drop rows missing target
    numeric_cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["mpg"])
    # Impute simple numeric missing with median
    for col in ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]:
        df[col] = df[col].fillna(df[col].median())
    # Clean 'origin' text (lowercase, strip)
    df["origin"] = df["origin"].astype(str).str.strip().str.lower()
    return df

def build_pipeline():
    # Features selected for a good balance of simplicity and performance
    num_features = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    cat_features = ["origin"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    # Ridge is robust and simple; good default for tabular regression
    model = Ridge(alpha=1.0, random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipeline, num_features, cat_features

def train_and_save():
    df = load_data()
    pipeline, num_features, cat_features = build_pipeline()

    X = df[num_features + cat_features]
    y = df["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"R2: {r2:.3f} | MAE: {mae:.2f}")

    # Save model + metadata (feature names)
    artifact = {
        "pipeline": pipeline,
        "num_features": num_features,
        "cat_features": cat_features,
        "metrics": {"r2": r2, "mae": mae},
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save()
