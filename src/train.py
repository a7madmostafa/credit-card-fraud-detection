"""
train.py - tune ONE model with GridSearchCV and track it with MLflow.

Run it:  uv run src/train.py --model xgboost
"""

import argparse
import os
import warnings

# MLflow prints many INFO / WARNING messages (uv, pip, pickle, schema) -> all OK, but they hide our results.
# Show only real errors. Must be set BEFORE "import mlflow".
os.environ["MLFLOW_LOGGING_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore", category=UserWarning)

import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import (
    TRAIN_PATH, CV_FOLDS, SCORING, RANDOM_STATE,
    MLFLOW_TRACKING_URI, EXPERIMENT_NAME,
)
from data import load_data
from models import MODELS


def train_model(model_name):
    """Tune one model with GridSearchCV and log everything in MLflow."""

    # 1) Load the train data
    X_train, y_train = load_data(TRAIN_PATH)
    print("Rows:", len(X_train), "| Features:", X_train.shape[1], "| Frauds:", y_train.sum())

    # 2) Connect to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)

        # 3) Try every combination in the grid -> keep the best PR-AUC
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)   # same folds as the notebooks
        search = GridSearchCV(
            MODELS[model_name]["model"],
            MODELS[model_name]["grid"],
            scoring=SCORING,
            cv=cv,
        )
        print(f"\nTraining {model_name}... (this can take some time)")
        search.fit(X_train, y_train)

        print("\nBest settings:", search.best_params_)
        print("Best CV PR-AUC:", round(search.best_score_, 4))

        # 4) Save in MLflow
        mlflow.log_params(search.best_params_)
        mlflow.log_metric("cv_pr_auc", search.best_score_)
        mlflow.sklearn.log_model(
            search.best_estimator_,
            name=model_name,   # e.g. "xgboost" -> easy to spot in the MLflow UI
            input_example=X_train.head(1),
            serialization_format="cloudpickle",  # our own model -> we trust it
        )


if __name__ == "__main__":
    # read the model name from the terminal: --model xgboost -> args.model = "xgboost"
    parser = argparse.ArgumentParser(description="Train one model")
    parser.add_argument("--model", choices=list(MODELS), default="logistic_regression")
    args = parser.parse_args()

    train_model(args.model)
