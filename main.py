"""
main.py - the training pipeline: run it with one command.

Without main.py we type 6 commands:
    uv run src/data.py
    uv run src/train.py --model logistic_regression
    ... (one per model)
    uv run src/evaluate.py

main.py runs the same commands for us, in the right order.
It ends at the Model Registry (@champion). Using the model is a separate job:
predict.py or the app.

How to run it:
    uv run main.py                                # train all the models
    uv run main.py --models xgboost               # train only xgboost, then evaluate
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# The folder of main.py = the project root -> the paths work from any folder
SRC = Path(__file__).resolve().parent / "src"

# The model names come from src/models.py -> one list, no copy to keep in sync
sys.path.append(str(SRC))
from models import MODELS


def run_step(title, script, *args):
    """Print a title, run one script, and show how long it took."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60, flush=True)   # flush=True -> print the title now, before the script's output

    start = time.time()
    # subprocess.run -> run a command, exactly like typing it in the terminal
    # sys.executable -> the Python of our .venv
    # check=True     -> if the script fails, stop here (don't run the next steps)
    subprocess.run([sys.executable, SRC / script, *args], check=True)
    print(f"-> done in {time.time() - start:.0f}s", flush=True)


def main(models):
    run_step("1) Prepare the data", "data.py")

    for model_name in models:
        run_step(f"2) Train: {model_name}", "train.py", "--model", model_name)

    # evaluate compares ALL the train runs in MLflow -> old runs of other models count too
    run_step("3) Evaluate the best model (-> Registry @champion)", "evaluate.py")

    print("\nAll done! Now use the model:")
    print("  uv run src/predict.py                                      # predictions for a CSV")
    print("  uv run streamlit run app.py                                # the app")
    print("  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # the runs + the Registry")


if __name__ == "__main__":
    # --models xgboost random_forest -> train only these (default: all of them)
    parser = argparse.ArgumentParser(description="Run the training pipeline")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()

    main(args.models)
