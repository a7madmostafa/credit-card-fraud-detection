"""
predict.py - use the best model on new transactions.

What it does:
1. Load the @champion model and its threshold from the MLflow Model Registry
2. Read a CSV file of transactions
3. Add 2 columns: fraud_probability and is_fraud
4. Save the result to a new CSV file

How to run it (after evaluate.py):
    uv run src/predict.py                                   # uses data/cleaned/test.csv
    uv run src/predict.py --input my_file.csv --output my_predictions.csv
"""

import argparse

import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from config import (
    TEST_PATH, REPORTS_DIR, TARGET, DROP_COLUMNS,
    MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME, CHAMPION_ALIAS,
)


def get_champion_version():
    """Which version is @champion now? -> e.g. "1". Fast: only asks the database, loads no model.
    Returns None if there is no champion yet (run evaluate.py first)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        return MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version
    except MlflowException:
        return None


def load_model_version(version):
    """Load one registered version + its tags -> {"model_name", "threshold", "version", "model"}."""
    tags = MlflowClient().get_model_version(REGISTERED_MODEL_NAME, version).tags
    return {
        "model_name": tags["model_name"],
        "threshold": float(tags["threshold"]),   # tags are saved as text
        "version": version,
        "model": mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}"),
    }


def load_best_model():
    """The @champion model (or None if there is no champion yet)."""
    version = get_champion_version()
    if version is None:
        return None
    return load_model_version(version)


def predict_fraud(best, transactions):
    """Return the transactions with 2 new columns: fraud_probability and is_fraud."""
    # The model needs the same columns it was trained on -> drop Class and DROP_COLUMNS.
    # Not load_data(): new data has no Class -> errors="ignore" skips a missing column
    X = transactions.drop(columns=[TARGET] + DROP_COLUMNS, errors="ignore")

    result = transactions.copy()
    result["fraud_probability"] = best["model"].predict_proba(X)[:, 1]
    result["is_fraud"] = (result["fraud_probability"] >= best["threshold"]).astype(int)
    return result


if __name__ == "__main__":
    # argparse -> choose the input and output files from the terminal
    parser = argparse.ArgumentParser(description="Predict fraud for a CSV of transactions")
    parser.add_argument("--input", default=TEST_PATH, help="CSV file with the transactions")
    parser.add_argument("--output", default=REPORTS_DIR / "predictions.csv", help="where to save the result")
    args = parser.parse_args()

    print(f"Loading {REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS} from the Model Registry...")
    best = load_best_model()
    if best is None:
        raise SystemExit("No champion model yet -> run evaluate.py first")
    print("Model:", best["model_name"], "| version:", best["version"], "| threshold:", round(best["threshold"], 3))

    print("\nReading:", args.input)
    transactions = pd.read_csv(args.input)
    print("Transactions:", len(transactions))

    print("\nLet's predict...")
    result = predict_fraud(best, transactions)
    print("Flagged as fraud:", result["is_fraud"].sum())

    # If the file has the real answer (Class), let's check how good we are
    if TARGET in result.columns:
        caught = ((result["is_fraud"] == 1) & (result[TARGET] == 1)).sum()
        print("Real frauds in the file:", result[TARGET].sum(), "| caught:", caught)

    print("\nTop 5 most suspicious transactions:")
    columns = ["Amount", "fraud_probability", "is_fraud"]
    print(result.sort_values("fraud_probability", ascending=False)[columns].head().round(3).to_string())

    result.to_csv(args.output, index=False)
    print("\nSaved:", args.output)
