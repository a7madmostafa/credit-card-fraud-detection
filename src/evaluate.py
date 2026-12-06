"""
evaluate.py - load the best trained model, choose its threshold, and test it.

Run it (after train.py):  uv run src/evaluate.py
Only see the trained models:  uv run src/evaluate.py --list
"""

import argparse
import json
import shutil
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_recall_curve, precision_score, recall_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay,
)

from config import (
    TRAIN_PATH, TEST_PATH, CV_FOLDS, RANDOM_STATE, MIN_PRECISION,
    REPORTS_DIR, TARGET, CHAMPION_DIR, CHAMPION_INFO_PATH, SAMPLE_PATH, SAMPLE_SIZE,
    MLFLOW_TRACKING_URI, EXPERIMENT_NAME, REGISTERED_MODEL_NAME, CHAMPION_ALIAS,
)
from data import load_data


def show_trained_models(top=10):
    """Print the top train runs in MLflow (best CV PR-AUC first) and return all of them."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="metrics.cv_pr_auc > 0",   # train runs only
        order_by=["metrics.cv_pr_auc DESC"],
    )
    if runs.empty:
        raise SystemExit("No trained models in MLflow -> run train.py first")

    # MLflow saves the time in UTC -> convert it to our local time
    local_time = runs["start_time"].dt.tz_convert(datetime.now().astimezone().tzinfo)
    runs["trained"] = local_time.dt.strftime("%Y-%m-%d %H:%M")

    table = runs[["params.model_name", "metrics.cv_pr_auc", "trained", "run_id"]].head(top)
    table.columns = ["model", "cv_pr_auc", "trained", "run_id"]
    print(table.round(4).to_string(index=False))
    return runs


def pick_best_model(runs):
    """The first run is the best (runs are sorted) -> load its model."""
    best = runs.iloc[0]
    # MLflow 3: each logged model has its own ID (m-...) -> load it by ID, whatever name train.py gave it
    model_id = mlflow.get_run(best["run_id"]).outputs.model_outputs[0].model_id
    model = mlflow.sklearn.load_model(f"models:/{model_id}")
    return best["params.model_name"], best["run_id"], model


def choose_threshold(model, X_train, y_train):
    """Return the threshold with the highest recall where precision >= MIN_PRECISION."""
    # Out-of-fold probabilities: each train row is scored by a model that did NOT see it
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, proba)
    curve = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],   # one extra value at the end -> drop it
        "recall": recall[:-1],
    })

    good = curve[curve["precision"] >= MIN_PRECISION]
    best = good.sort_values(["recall", "precision"], ascending=False).iloc[0]
    print(f"Threshold: {best['threshold']:.3f} -> precision {best['precision']:.3f}, recall {best['recall']:.3f}")
    return float(best["threshold"])


def evaluate_on_test(model, model_name, run_id, threshold, X_test, y_test):
    """Score the model on the test set and track it as an evaluate run in MLflow."""
    with mlflow.start_run(run_name=f"evaluate_{model_name}"):
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)

        metrics = {
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_pr_auc": average_precision_score(y_test, proba),
        }
        print(pd.Series(metrics).round(3).to_string())

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        print(f"Frauds caught: {tp} | Frauds missed: {fn} | False alarms: {fp}")

        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Normal", "Fraud"])
        plt.savefig(REPORTS_DIR / "confusion_matrix.png", bbox_inches="tight")
        PrecisionRecallDisplay.from_predictions(y_test, proba)
        plt.savefig(REPORTS_DIR / "pr_curve.png", bbox_inches="tight")
        plt.close("all")

        mlflow.log_params({
            "best_model": model_name,
            "train_run_id": run_id,   # the run with the model and its hyperparameters
            "threshold": round(threshold, 4),
            "min_precision": MIN_PRECISION,
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(REPORTS_DIR / "confusion_matrix.png")
        mlflow.log_artifact(REPORTS_DIR / "pr_curve.png")

    return metrics


def save_results(runs, model_name, run_id, threshold, metrics):
    """Save the reports for the app, and register the model as @champion."""
    best_runs = runs.drop_duplicates("params.model_name")   # runs are sorted -> first = best
    comparison = best_runs[["params.model_name", "metrics.cv_pr_auc", "trained"]]
    comparison.columns = ["model", "cv_pr_auc", "trained"]
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "test_metrics.csv", index=False)

    # Model Registry -> our official model (points to the model of its train run)
    # MLflow 3 keeps a logged model apart from its run, with its own ID (m-...)
    model_id = mlflow.get_run(run_id).outputs.model_outputs[0].model_id
    version = mlflow.register_model(
        f"models:/{model_id}", REGISTERED_MODEL_NAME,
        tags={"model_name": model_name, "threshold": threshold},   # they travel with the model
    )

    # @champion -> the version predict.py and the app load
    # (real world: a person checks the new version first, then moves the alias)
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version.version)
    print(f"Registered: {REGISTERED_MODEL_NAME} version {version.version} -> @{CHAMPION_ALIAS}")
    return version.version


def export_for_app(model, model_name, threshold, version):
    """Save what the deployed app needs inside the project (small files, in Git).

    Why? mlflow.db saves the FULL path of each model (C:/Users/...).
    On another machine (e.g. Streamlit Cloud) that path does not exist -> the model can't load.
    So we save a copy of the @champion model in models/champion/ -> the app loads it with no MLflow database.
    """
    # 1) The model -> save_model needs a new folder -> delete the old champion first
    shutil.rmtree(CHAMPION_DIR, ignore_errors=True)
    mlflow.sklearn.save_model(model, CHAMPION_DIR, serialization_format="cloudpickle")

    # 2) Its info (model_name, threshold, version) -> a small JSON file next to it
    info = {"model_name": model_name, "threshold": threshold, "version": str(version)}
    CHAMPION_INFO_PATH.write_text(json.dumps(info, indent=2))
    print("Saved the champion model for the app:", CHAMPION_DIR)

    # 3) A small test sample -> test.csv is too big for Git (all the frauds + normal rows)
    test = pd.read_csv(TEST_PATH)
    frauds = test[test[TARGET] == 1]
    normal = test[test[TARGET] == 0].sample(SAMPLE_SIZE - len(frauds), random_state=RANDOM_STATE)
    sample = pd.concat([frauds, normal]).sample(frac=1, random_state=RANDOM_STATE)   # shuffle
    SAMPLE_PATH.parent.mkdir(exist_ok=True)
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Saved a test sample for the app: {SAMPLE_PATH} ({len(sample)} rows, {len(frauds)} frauds)")


if __name__ == "__main__":
    # --list -> only show the trained models and stop | --top 5 -> how many rows
    parser = argparse.ArgumentParser(description="Evaluate the best trained model")
    parser.add_argument("--list", action="store_true", help="only show the trained models")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    if args.list:
        show_trained_models(args.top)
        raise SystemExit

    REPORTS_DIR.mkdir(exist_ok=True)
    X_train, y_train = load_data(TRAIN_PATH)
    X_test, y_test = load_data(TEST_PATH)

    print(f"1) The trained models (top {args.top} by CV PR-AUC)")
    runs = show_trained_models(args.top)
    model_name, run_id, model = pick_best_model(runs)
    print("Best model:", model_name)

    print(f"\n2) Choose the threshold (precision >= {MIN_PRECISION})")
    threshold = choose_threshold(model, X_train, y_train)

    print("\n3) Test on the test set (the first and only time)")
    metrics = evaluate_on_test(model, model_name, run_id, threshold, X_test, y_test)

    print("\n4) Save the reports and register the model")
    version = save_results(runs, model_name, run_id, threshold, metrics)

    print("\n5) Export the champion for the app (models/champion/ + a test sample)")
    export_for_app(model, model_name, threshold, version)
