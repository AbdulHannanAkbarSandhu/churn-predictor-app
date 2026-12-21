"""Evaluate the checked-in churn model at a configurable decision threshold."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def load_evaluation_data(dataset_path: str, columns_path: str):
    data = pd.read_csv(dataset_path)
    data = data.drop(columns=["customerID"])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna()
    target = data.pop("Churn").map({"Yes": 1, "No": 0})
    features = pd.get_dummies(data)
    columns = joblib.load(columns_path)
    return features.reindex(columns=columns, fill_value=0), target


def evaluate(model_path: str, dataset_path: str, columns_path: str, threshold: float) -> dict:
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    model = joblib.load(model_path)
    features, target = load_evaluation_data(dataset_path, columns_path)
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {
        "samples": int(len(target)),
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(target, probabilities)), 4),
        "precision": round(float(precision_score(target, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(target, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(target, predictions, zero_division=0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="churn_model.pkl")
    parser.add_argument("--columns", default="columns.pkl")
    parser.add_argument("--dataset", default="WA_Fn-UseC_-Telco-Customer-Churn.csv.xls")
    args = parser.parse_args()
    metrics = evaluate(args.model, args.dataset, args.columns, args.threshold)
    rendered = json.dumps(metrics, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
