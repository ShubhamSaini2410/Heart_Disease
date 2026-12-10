"""Train and evaluate a reproducible educational classifier."""
import argparse
import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = "https://archive.ics.uci.edu/static/public/45/data.csv"
FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
)
CATEGORICAL = ("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal")
NUMERIC = tuple(name for name in FEATURES if name not in CATEGORICAL)


def load_data(source):
    data = pd.read_csv(source, na_values="?")
    missing = set((*FEATURES, "num")) - set(data)
    if missing:
        raise ValueError("Missing UCI columns: " + ", ".join(sorted(missing)))
    data = data.loc[:, [*FEATURES, "num"]].apply(pd.to_numeric, errors="raise")
    if not data["num"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Expected the UCI num column (codes 0–4).")
    x = data.drop(columns="num").astype(float)
    y = data["num"].gt(0).astype(int)
    if y.nunique() != 2:
        raise ValueError("Both target classes are required.")
    return x, y


def fit_demo(source):
    x, y = load_data(source)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y,
    )
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(NUMERIC)),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), list(CATEGORICAL)),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    labels = model.predict(x_test)
    report = {
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "baseline_balanced_accuracy": balanced_accuracy_score(y_test, baseline.predict(x_test)),
        "balanced_accuracy": balanced_accuracy_score(y_test, labels),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]),
        "confusion_matrix_0_then_1": confusion_matrix(y_test, labels, labels=[0, 1]).tolist(),
    }
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("HEART_DATA_PATH") or SOURCE)
    source = parser.parse_args().data
    try:
        _, report = fit_demo(source)
    except (OSError, ValueError) as exc:
        parser.error(f"Unable to load or train on the UCI data: {exc}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
