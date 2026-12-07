"""FastAPI app for heart disease risk prediction.

Loads the model saved by train.py and exposes a single POST /predict
endpoint that takes the 13 patient features and returns the predicted
probability of heart disease plus a binary prediction at the 0.5 threshold.

IMPORTANT: This is an educational project. Predictions are not for
clinical use.
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Heart Disease Risk Predictor",
    description="Educational ML model trained on the UCI Heart Disease dataset.",
)

# The column order the model was trained on (target is not included).
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Load the trained pipeline once when the app starts.
model = joblib.load("model.joblib")


class PatientFeatures(BaseModel):
    """The 13 input features of the UCI Heart Disease dataset."""

    age: float = Field(..., description="Age in years")
    sex: float = Field(..., description="Sex (1 = male, 0 = female)")
    cp: float = Field(..., description="Chest pain type (1-4)")
    trestbps: float = Field(..., description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., description="Serum cholesterol (mg/dl)")
    fbs: float = Field(..., description="Fasting blood sugar > 120 mg/dl (1/0)")
    restecg: float = Field(..., description="Resting ECG results (0-2)")
    thalach: float = Field(..., description="Maximum heart rate achieved")
    exang: float = Field(..., description="Exercise-induced angina (1/0)")
    oldpeak: float = Field(..., description="ST depression induced by exercise")
    slope: float = Field(..., description="Peak exercise ST segment slope (1-3)")
    ca: float = Field(..., description="Number of major vessels (0-3)")
    thal: float = Field(..., description="Thalassemia (3, 6, 7)")


@app.post("/predict")
def predict(patient: PatientFeatures) -> dict:
    """Return the predicted heart disease risk for one patient."""
    # Build a single-row DataFrame in the same column order used in training.
    row = pd.DataFrame([patient.model_dump()], columns=FEATURE_COLUMNS)

    # Probability of the positive class (disease).
    risk_probability = float(model.predict_proba(row)[0, 1])

    # Binary prediction using a 0.5 threshold.
    prediction = int(risk_probability >= 0.5)

    return {
        "risk_probability": risk_probability,
        "prediction": prediction,
        "note": (
            "This prediction is produced by an educational machine learning "
            "project and is not for clinical use."
        ),
    }
