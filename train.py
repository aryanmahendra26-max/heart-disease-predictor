"""Train heart disease risk models on the UCI Cleveland dataset.

Loads processed.cleveland.data, prepares the data, compares a logistic
regression pipeline and a random forest pipeline using cross-validation on
the training set only, evaluates the winner once on the test set, and saves
the model plus a report of all metrics.
"""

import contextlib
import io
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Column names in the order they appear in processed.cleveland.data.
# The file has no header and uses "?" for missing values.
COLUMN_NAMES = [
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
    "target",
]

DATA_PATH = Path("data/processed.cleveland.data")
MODEL_PATH = Path("model.joblib")
METRICS_PATH = Path("results/metrics.txt")


def load_data():
    """Load the raw CSV, mark "?" as missing, and binarize the target."""
    df = pd.read_csv(DATA_PATH, names=COLUMN_NAMES, na_values=["?"], header=None)
    # Original target is 0-4; convert to binary: 0 = no disease, 1 = disease.
    df["target"] = (df["target"] > 0).astype(int)
    return df


def make_pipelines():
    """Build the two candidate pipelines: logistic regression and random forest."""
    logreg = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(random_state=42, n_estimators=200)),
        ]
    )
    return {"logistic_regression": logreg, "random_forest": random_forest}


def print_section(title, lines):
    """Print a titled block and record it for the metrics report."""
    text = "\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60 + "\n" + lines
    print(text)
    report.append(text)


def main():
    # Everything printed is also written to results/metrics.txt.
    df = load_data()
    X = df.drop(columns=["target"])
    y = df["target"]

    print_section(
        "DATA SUMMARY",
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        f"Missing values per column:\n{df.isna().sum().to_string()}\n"
        f"Class counts:\n{y.value_counts().sort_index().to_string()}",
    )

    # Stratified 80/20 split so both classes keep their proportion.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5-fold cross-validation on the training set only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_lines = []
    cv_results = {}
    for name, pipeline in make_pipelines().items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring
        )
        cv_results[name] = scores
        cv_lines.append(
            f"{name}:\n"
            + "\n".join(
                f"  {metric}: mean={scores[f'test_{metric}'].mean():.4f}, "
                f"std={scores[f'test_{metric}'].std():.4f}"
                for metric in scoring
            )
        )
    print_section("CROSS-VALIDATION RESULTS (train set only)", "\n\n".join(cv_lines))

    # Pick the model with the best mean recall.
    best_name = max(
        cv_results, key=lambda n: cv_results[n]["test_recall"].mean()
    )
    best_pipeline = make_pipelines()[best_name]
    best_pipeline.fit(X_train, y_train)

    # Evaluate once on the held-out test set.
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = best_pipeline.predict(X_test)

    test_lines = (
        f"Selected model: {best_name}\n"
        f"Train size: {len(X_train)}, Test size: {len(X_test)}\n\n"
        + "Classification report:\n"
        + classification_report(y_test, y_pred, target_names=["no_disease", "disease"])
        + "\nConfusion matrix:\n"
        + np_array_to_str(confusion_matrix(y_test, y_pred))
        + f"\nROC-AUC: {roc_auc_score(y_test, y_prob):.4f}"
    )
    print_section("TEST SET EVALUATION", test_lines)

    # Save the trained pipeline and the metrics report.
    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text("\n".join(report) + "\n")
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


def np_array_to_str(array):
    """Format a confusion matrix as a readable table."""
    return "\n".join("  " + "  ".join(str(cell) for cell in row) for row in array)


# Collect all printed report sections here so they can be written to a file.
report = []

if __name__ == "__main__":
    main()
