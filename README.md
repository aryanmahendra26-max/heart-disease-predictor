# Heart Disease Risk Predictor

An educational machine learning project that predicts heart disease risk from
patient features using the public UCI Heart Disease (Cleveland) dataset.

**This project is for educational purposes only. It is not for clinical use
and must not be used to make medical decisions.**

## Dataset

The data comes from the UCI Machine Learning Repository, Heart Disease Data
Set (dataset ID 45), specifically the file `processed.cleveland.data`
(~303 rows, no header, `?` marks missing values). The raw file is stored at
`data/processed.cleveland.data`.

- Source: https://archive.ics.uci.edu/dataset/45/heart+disease
- Citation: Detrano, R., Janosi, A., Steinbrunn, W., et al. (1989).
  "International application of a new probability algorithm for the
  diagnosis of coronary artery disease." *American Journal of Cardiology*,
  64, 304–310.

The 14 columns are `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`,
`thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `target`. The `target`
column is binarized: `0` = no disease, `1` = disease (any original value > 0).

No private patient data is used — only this public dataset.

## Project structure

- `train.py` — loads data, compares two sklearn Pipelines (median imputer +
  StandardScaler + LogisticRegression, and median imputer +
  RandomForestClassifier) with 5-fold stratified cross-validation on the
  training set only, evaluates the best-recall model once on the test set,
  saves `model.joblib` and writes all output to `results/metrics.txt`.
- `app.py` — FastAPI app with `POST /predict` returning
  `risk_probability`, `prediction` (0/1 at threshold 0.5), and a note that
  the model is educational and not for clinical use.
- `test_app.py` — pytest tests using the FastAPI `TestClient`.
- `Dockerfile` — `python:3.11-slim` based image; installs requirements, runs
  training and tests at build time, and serves the API with uvicorn.
- `model.joblib` — trained pipeline (generated inside the Docker image).
- `results/metrics.txt` — full metrics report from the training run.

## How to use (Docker only)

### Build the image

```bash
docker build -t heart-disease-predictor .
```

The build runs `python train.py` (writes `model.joblib` and
`results/metrics.txt` inside the image) and `pytest test_app.py`.

### Train (re-run inside a container)

```bash
docker run --rm heart-disease-predictor python train.py
```

### Run the tests

```bash
docker run --rm heart-disease-predictor pytest test_app.py
```

### Run the API

```bash
docker run -p 8000:8000 heart-disease-predictor
```

The API starts on `http://localhost:8000` (docs at `/docs`).

### Example prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
  }'
```

Response:

```json
{
  "risk_probability": 0.3421708348682034,
  "prediction": 0,
  "note": "This prediction is produced by an educational machine learning project and is not for clinical use."
}
```

## Results

All numbers below come from the actual training run (see
`results/metrics.txt`).

### Data summary

- Shape: 303 rows x 14 columns
- Missing values: `ca` = 4, `thal` = 2, all other columns = 0
- Class counts after binarization: 0 (no disease) = 164, 1 (disease) = 139

### Cross-validation on the training set (5-fold stratified, train only)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.8264 ± 0.0172 | 0.8441 ± 0.0337 | 0.7652 ± 0.0547 | 0.8007 ± 0.0260 | 0.8960 ± 0.0148 |
| Random forest | 0.8139 ± 0.0143 | 0.8295 ± 0.0436 | 0.7557 ± 0.0756 | 0.7867 ± 0.0267 | 0.8841 ± 0.0305 |

The logistic regression pipeline had the best mean recall and was selected.

### Test set evaluation (held-out 20%, 61 samples)

```
              precision    recall  f1-score   support

  no_disease       0.93      0.82      0.87        33
     disease       0.81      0.93      0.87        28

    accuracy                           0.87        61
   macro avg       0.87      0.87      0.87        61
weighted avg       0.88      0.87      0.87        61

Confusion matrix:
  27  6
  2  26
ROC-AUC: 0.9513
```

## Limitations

- The dataset is small (303 rows from a single hospital), so the model can
  easily overfit and the metrics have high variance.
- This is an educational project, not a medical device. Predictions are not
  for clinical use and must never guide real health decisions.
- The dataset is from 1988 and may not reflect current populations or
  diagnostic practices.
- No private patient data is used — only the public UCI dataset.
