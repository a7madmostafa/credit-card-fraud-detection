# 💳 Credit Card Fraud Detection — Build an ML Project Step by Step

> 📚 **This is an educational project.**
> The goal is not only the final model — it's to show **how** a machine learning project is built, one step at a time.

## What you will learn

- 📦 **uv** — create the project and manage packages
- 🌿 **Git** — save a snapshot (commit) after every important step
- 🔍 **Notebooks** — EDA, experiments, and MLflow
- 🧱 **Scripts** — turn the notebook work into clean `src/` files
- 📈 **MLflow** — track every experiment (params, metrics, models)
- 🖥️ **Streamlit** — build a small web app for the model

## How to follow along

- Every step below = **one commit** in this repo
- Every step has a **tag** (`step-01`, `step-02`, ...)
- `main` = the final project → you only need the tags to **learn** step by step

**1. See the project at a certain step** → fewer files, the README stops at that step:

```bash
git checkout step-11   # go to step 11
git checkout main      # come back to the latest version
```

- After `git checkout step-11` → Git says **"detached HEAD"** → OK for looking, but don't write code there

**2. See what one step changed:**

```bash
git show step-11              # only what step 11 added
git diff step-12 step-13      # everything step 13 changed
```

**3. Do a step yourself, then compare** (the best way to learn):

```bash
git switch -c my-work step-10   # a new branch from step 10 -> step 11 is not written yet
# ... write src/train.py yourself (read Step 11 below) ...
git diff step-11 -- src/train.py   # compare your code with ours
```

- Fell behind or broke your code? → start again from the last step: `git switch -c my-work step-NN`

## 🚀 Quick start

```bash
git clone https://github.com/a7madmostafa/credit-card-fraud-detection.git
cd credit-card-fraud-detection
uv sync                                   # install the packages
# download creditcard.csv from Kaggle → put it in data/raw/
uv run main.py                            # data → train → evaluate (~7 min)
uv run streamlit run app.py               # open the app
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # open MLflow
uv run src/evaluate.py --list             # the trained models in the terminal
```

## 🏆 Final results

**Best model: XGBoost** (threshold 0.029, chosen so that precision ≥ 0.7) → `fraud-detector@champion` in the MLflow Model Registry

| On the test set (56,746 transactions) | |
|---|---|
| Frauds caught | **77 of 95** (recall 81%) |
| False alarms | **24** (out of 56,651 normal) |
| Precision | **76%** of alerts are real frauds |
| PR-AUC | 0.828 |

| Model | CV PR-AUC (5 folds) |
|---|---|
| XGBoost | **0.853** |
| Random Forest | 0.834 |
| Decision Tree | 0.787 |
| Logistic Regression | 0.752 |

- From `reports/test_metrics.csv` and `reports/model_comparison.csv` (created by `evaluate.py`)

## 📁 Project structure

```
credit-card-fraud-detection/
├── data/
│   ├── raw/creditcard.csv         # original data (download, git-ignored)
│   ├── cleaned/                   # train.csv, test.csv (created by src/data.py)
│   └── sample/test_sample.csv     # 2,000 test rows for the app (created by src/evaluate.py, in Git)
├── models/champion/               # a copy of the @champion model for the app (created by src/evaluate.py, in Git)
├── notebooks/
│   ├── 01_eda.ipynb               # explore the data + save train/test
│   ├── 02_experiments.ipynb       # try models quickly
│   └── 03_mlflow.ipynb            # learn MLflow on the experiments
├── src/
│   ├── config.py                  # all paths and settings
│   ├── data.py                    # clean + split
│   ├── models.py                  # the models + their grids
│   ├── train.py                   # GridSearchCV + MLflow (one model)
│   ├── evaluate.py                # best model, threshold, test, registry, export for the app
│   └── predict.py                 # predictions for a CSV
├── app_pages/
│   ├── champion.py                # get_model(): the @champion model (cached per version)
│   ├── home.py                    # app page: project + results
│   ├── eda.py                     # app page: charts
│   └── prediction.py              # app page: try the model
├── reports/                       # model comparison, test metrics, charts
├── app.py                         # Streamlit entry point
├── main.py                        # the training pipeline (data → train → evaluate)
├── pyproject.toml / uv.lock       # packages (uv)
└── README.md
```

## ☁️ Deploy on Streamlit Community Cloud

The app does **not** need the MLflow database (`mlflow.db` saves full paths like `C:/Users/...`, so it breaks on another machine).
It only needs files that are already in Git:

- `models/champion/` → the @champion model + `info.json` (name, threshold, version)
- `data/sample/test_sample.csv` → 2,000 test rows (all 95 frauds) for the Predict page
- `reports/` → the numbers and charts of the Home page

Deploy:

1. Push the repo to GitHub
2. On [share.streamlit.io](https://share.streamlit.io) → **Create app** → choose the repo, branch `main`, file `app.py`
3. **Advanced settings** → Python **3.13** (our `pyproject.toml` needs ≥ 3.13; you can't change it after deploying)
4. Deploy → the packages are installed from `uv.lock`

> 💡 The **Explore the data** page needs `creditcard.csv` (150 MB, not in Git) → online it shows a message instead of the charts.

## 🗺️ The steps

| # | Step | Tag |
|---|---|---|
| 0 | Install `uv` (once, no commit) | — |
| 1 | Create the project with `uv init` | `step-01` |
| 2 | Add packages with `uv add` | `step-02` |
| 3 | Add the dataset (out of Git) | `step-03` |
| 4 | EDA notebook | `step-04` |
| 5 | Clean and save train / test | `step-05` |
| 6 | Experiments notebook | `step-06` |
| 7 | MLflow notebook | `step-07` |
| 8 | `config.py` | `step-08` |
| 9 | `data.py` | `step-09` |
| 10 | `models.py` | `step-10` |
| 11 | `train.py` + MLflow + argparse | `step-11` |
| 12 | Train all 4 models | `step-12` |
| 13 | `evaluate.py` + Model Registry | `step-13` |
| 14 | `predict.py` | `step-14` |
| 15 | `main.py` (training pipeline) | `step-15` |
| 16 | Add Streamlit | `step-16` |
| 17 | App + Home page | `step-17` |
| 18 | EDA page | `step-18` |
| 19 | Prediction page | `step-19` |
| 20 | Test from a fresh clone | `step-20` |
| 21 | Final README | `step-21` |

---

# 🛠️ Build Log

## Step 0 — Install `uv`

**Goal:** have `uv` on your computer (only once).

- `uv` → a tool that manages Python projects: creates the environment, installs packages, and can even install Python itself
- Very fast ⚡ (written in Rust) → replaces `pip` + `venv` in one tool
- Install it from the official page → choose the command for your OS (Windows / macOS / Linux):
  👉 https://docs.astral.sh/uv/getting-started/installation/
- Check it works (open a **new** terminal first):

```bash
uv --version
```

- No files and no commit here → Step 1 starts the project

---

## Step 1 — Create the project with `uv`

**Goal:** start an empty Python project with its own environment and Git repo.

```bash
uv init credit-card-fraud-detection --app --no-package --python 3.13
cd credit-card-fraud-detection
uv run main.py
```

- `uv init` creates the project files:
  - `pyproject.toml` → project name, Python version, and (later) our packages
  - `.python-version` → tells uv to use Python 3.13
  - `main.py` → a "Hello" script (we will use it later to run the full pipeline)
  - `README.md` → this file 🙂
  - `.gitignore` → files Git should ignore (like `.venv`)
- `--app --no-package` → a simple project (not a library to publish)
- `uv init` also runs `git init` for us → we already have a Git repo
- `uv run main.py` → creates the virtual environment `.venv` and runs the script
  - Output: `Hello from credit-card-fraud-detection!` ✅

**Save the step with Git:**

```bash
git add .
git commit -m "Step 1: Create the project with uv init"
git tag step-01
```

- `git add .` → choose all changed files for the snapshot
- `git commit -m "..."` → save the snapshot with a clear message
- `git tag step-01` → put a name on this snapshot so we can come back to it

---

## Step 2 — Add the packages with `uv add`

**Goal:** install the libraries we need and save their versions in the project.

```bash
uv add pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost mlflow
uv add --dev ipykernel
```

- `uv add` does 3 things:
  - installs the package into `.venv`
  - writes it in `pyproject.toml` → `dependencies`
  - locks the exact versions in `uv.lock` → anyone gets the **same** versions
- `--dev` → a package we need only while developing (not to run the project)
  - `ipykernel` → lets Jupyter / VS Code run notebooks with our `.venv`

**What each package is for:**

| Package | Used for |
|---|---|
| `pandas`, `numpy` | load and work with the data |
| `matplotlib`, `seaborn` | charts in the EDA |
| `scikit-learn` | models, splitting, metrics |
| `imbalanced-learn` | SMOTE (fraud is very rare → imbalanced data) |
| `xgboost` | a strong boosting model |
| `mlflow` | track experiments (params, metrics, models) + save / load the models |

> 💡 Streamlit is **not** added now — we add it later when we build the app.
> We add packages only when we need them.

**Let's check the versions:**

```bash
uv tree --depth 1
```

```
credit-card-fraud-detection v0.1.0
├── imbalanced-learn v0.14.2
├── matplotlib v3.11.2
├── mlflow v3.18.0
├── numpy v2.5.5
├── pandas v3.1.1
├── scikit-learn v1.9.1
├── seaborn v0.13.2
├── xgboost v3.4.1
└── ipykernel v7.4.0 (group: dev)
```

**Let's check that the imports work:**

```bash
uv run python -c "import pandas, sklearn, xgboost, mlflow, imblearn; print('All imports OK')"
```

- Output: `All imports OK` ✅

**Save the step:**

```bash
git add pyproject.toml uv.lock README.md
git commit -m "Step 2: Add project dependencies with uv add"
git tag step-02
```

- We add only the files we changed (not `.venv` → it's in `.gitignore`)
- Someone who clones the repo runs `uv sync` → gets the same `.venv` from `uv.lock`

---

## Step 3 — Add the dataset

**Goal:** put the raw data inside the project, but keep it **out of Git**.

**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions by European cardholders (2 days, September 2013)
- Only **492 are fraud** (~0.17%) → very imbalanced data
- Columns:
  - `Time` → seconds since the first transaction
  - `V1` ... `V28` → hidden features (PCA, for privacy)
  - `Amount` → transaction amount
  - `Class` → target: `1` = fraud, `0` = normal

**Create the folder and put the file in it:**

```bash
mkdir -p data/raw
# download creditcard.csv from Kaggle and move it to data/raw/
```

> `-p` = **parents**: creates `data` too if it doesn't exist, and gives no error if the folder is already there.

```
data/
└── raw/
    ├── .gitkeep
    └── creditcard.csv
```

- `data/raw/` → the original data, **we never edit it**
- Later we add `data/cleaned/` → the data after cleaning

**Keep the data out of Git** → add to `.gitignore`:

```
# Data (too big for Git -> download it from Kaggle)
data/**/*.csv
```

- The file is ~150 MB → too big for Git / GitHub
- `data/**/*.csv` → ignore any CSV inside `data/` (and its sub-folders)
- Git does not save empty folders → we add an empty file `.gitkeep` so `data/raw/` stays in the repo

**Create the empty `.gitkeep` file:**

```powershell
New-Item data/raw/.gitkeep        # PowerShell
# touch data/raw/.gitkeep         # Git Bash / Mac / Linux
```

**Let's check that Git ignores the CSV:**

```bash
git check-ignore -v data/raw/creditcard.csv
```

- Output: `.gitignore:13:data/**/*.csv  data/raw/creditcard.csv` ✅ → ignored

**Save the step:**

```bash
git add .gitignore data/raw/.gitkeep README.md
git commit -m "Step 3: Add data folder and ignore the raw CSV"
git tag step-03
```

---

## Step 4 — EDA notebook

**Goal:** understand the data before training any model.

```bash
mkdir notebooks
# create notebooks/01_eda.ipynb and choose the .venv kernel
```

- 💡 In VS Code / Jupyter → choose the kernel from `.venv` (that's why we added `ipykernel`)
- One cell = one small step

**What we checked in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb):**

| Check | Result |
|---|---|
| Shape | 284,807 rows × 31 columns |
| Missing values | 0 ✅ |
| Duplicates | 1,081 rows (0.38%) → drop them |
| Fraud | 492 = **0.17%** → very imbalanced |
| Amount | frauds are usually small (median 9.25 vs 22.00) |
| Time (KDE per class) | normal transactions drop in hours 1-7, frauds don't |
| V features | V3, V14, V17, V12, V10 are very different for fraud |
| Correlation | top: V17, V14, V12, V10 — but it sees **linear** relations only |
| Mutual Information | same top 4 + catches non-linear ones (V11, V27 rank higher) |

**Correlation vs Mutual Information:**

- `Class` is 0 / 1 → Pearson correlation can miss a useful feature
- **Mutual Information** (`mutual_info_classif`) → how much a feature lowers our uncertainty about `Class`
  - $MI(X, Y) = H(Y) - H(Y \mid X)$ → `0` = no information
  - Not a statistical test (like ANOVA / Chi-square) → it comes from information theory
  - Our features are all continuous → default `discrete_features="auto"` works
  - Categorical features → encode them first, then list them in `discrete_features=[...]`

**Key takeaways:**

- Very imbalanced (0.17% fraud) → a model that always says "normal" gets 99.8% accuracy
- 1,081 duplicated rows in the data
- `Amount` is very skewed (most values small, a few huge)
- `Time` has a day / night pattern, but almost no correlation or MI with `Class`
- V17, V14, V12, V10 are strong in every check / V13, V15, V22–V26 are weak

**Save the step:**

```bash
git add notebooks/01_eda.ipynb README.md
git commit -m "Step 4: Add EDA notebook"
git tag step-04
```

---

## Step 5 — Clean and save the data

**Goal:** save a clean train / test split → every next step uses the **same** data.

**New cells at the end of [`01_eda.ipynb`](notebooks/01_eda.ipynb):**

1. Drop duplicates → 284,807 → **283,726** rows
2. Split with `train_test_split(test_size=0.2, stratify=y, random_state=42)`
3. Save to `data/cleaned/`

```
data/
├── raw/creditcard.csv      # original (never edited)
└── cleaned/
    ├── train.csv           # 226,980 rows (80%)
    └── test.csv            #  56,746 rows (20%)
```

- `stratify=y` → both sets have the same fraud percent: **0.167%** ✅
- `random_state=42` → the same split every time we run
- The **test set is locked** 🔒 → we use it only at the very end to evaluate the best model
- The CSVs are ignored by Git (`data/**/*.csv`) → we add `.gitkeep` to keep the folder

```powershell
New-Item data/cleaned/.gitkeep    # PowerShell
# touch data/cleaned/.gitkeep     # Git Bash / Mac / Linux
```

**Save the step:**

```bash
git add notebooks/01_eda.ipynb data/cleaned/.gitkeep README.md
git commit -m "Step 5: Drop duplicates and save train/test split"
git tag step-05
```

---

## Step 6 — Experiments notebook

**Goal:** try different models quickly and find what works for fraud.

**In [`notebooks/02_experiments.ipynb`](notebooks/02_experiments.ipynb):**

- Use `train.csv` only (the test stays locked 🔒)
- **5-fold Stratified cross-validation** → every fold keeps the same fraud percent
- Metrics: **precision, recall, PR-AUC** (main metric) → accuracy hides the frauds
- One small function `evaluate_model()` → mean scores + std of PR-AUC
- Scaling and SMOTE are **inside the pipeline** → they learn from the train folds only
- `imblearn.pipeline.make_pipeline` → like the sklearn one, but accepts SMOTE

**1. Scaling (LR only, trees don't need it):**

| Scaling | PR-AUC |
|---|---|
| `StandardScaler` on `Time` + `Amount` | 0.755 |
| `StandardScaler` on all columns | 0.753 |
| `log1p(Amount)` + `StandardScaler` on all | 0.754 |

- Same score → keep the simplest: `StandardScaler` on all columns

**2. Models (no imbalance handling):**

| Model | Precision | Recall | PR-AUC | std |
|---|---|---|---|---|
| XGBoost | 0.942 | 0.778 | **0.842** | 0.028 |
| Random Forest | 0.943 | 0.775 | 0.834 | 0.031 |
| Logistic Regression | 0.863 | 0.606 | 0.753 | 0.033 |
| Decision Tree | 0.758 | 0.743 | 0.564 | 0.044 |

- XGBoost and Random Forest → the best, a tie (the gap is smaller than the std)

> 💡 Precision > recall here because `predict()` uses a **0.5** threshold.
> We choose the model by PR-AUC (threshold-free), then in Step 13 we lower the threshold to raise recall.

**3. Imbalance (on LR, Random Forest, XGBoost):**

| Model | Precision | Recall | PR-AUC |
|---|---|---|---|
| XGBoost SMOTE | 0.847 | 0.836 | 0.859 |
| XGBoost `scale_pos_weight` | 0.903 | 0.825 | 0.849 |
| Random Forest `class_weight` | 0.921 | 0.788 | 0.835 |
| Random Forest SMOTE | 0.879 | 0.828 | 0.832 |
| LR `class_weight` | 0.061 | 0.918 | 0.754 |
| LR SMOTE | 0.055 | 0.907 | 0.752 |

- More recall, less precision → PR-AUC not clearly better → keep the models **without** them

**4. Features (on XGBoost):**

| Features | PR-AUC |
|---|---|
| with `Time` | 0.842 |
| `Hour` instead of `Time` | 0.842 |
| no time feature | 0.840 |
| no time + no V13, V15, V22-V26 | **0.845** |

- Rule: if PR-AUC drops less than the std → keep the simpler one
- `Hour` is relative to the first transaction, not the real clock
- Drop `Time` and V13, V15, V22-V26 → **22 features** instead of 30

**What we learned:**

- 🌳 **XGBoost and Random Forest** are the best
- 📏 Scaling matters only for LR, and the way we scale did not change the score
- ⚖️ `class_weight` / SMOTE → move the balance between precision and recall, the model is not better
- ✂️ 30 → 22 features with no loss
- ⚠️ std ≈ 0.03 → a smaller difference is noise, not a real win

**Next:** tune all 4 models with GridSearchCV (Decision Tree: can a depth limit fix the overfit?) and track every run with **MLflow**.

**Save the step:**

```bash
git add notebooks/02_experiments.ipynb README.md
git commit -m "Step 6: Add experiments notebook"
git tag step-06
```

---

## Step 7 — MLflow notebook

**Goal:** learn MLflow on the experiments **before** we write the scripts.

**What is MLflow?**
- An open-source tool to manage the ML life cycle: track experiments, save models, and manage model versions (Model Registry)
- Works with any library (scikit-learn, XGBoost, ...) → a few lines of code + a web UI to see the results
- Learn more → 📖 https://mlflow.org/docs/latest/ml/

**Why MLflow?**
- In notebook 02 the results live in a Python list → close the notebook = they are gone
- MLflow saves every run → params, metrics, and the model itself

**MLflow words:**

| Word | Meaning |
|---|---|
| Experiment | a folder of related runs (`fraud-notebook`) |
| Run | one training of one model |
| Params | model settings (`n_estimators=100`) |
| Metrics | scores (precision, recall, PR-AUC) |
| Model | the trained model, saved so we can load it later |

**In [`notebooks/03_mlflow.ipynb`](notebooks/03_mlflow.ipynb):**

- Same setup as notebook 02 → `train.csv` only + the same **5-fold CV** (`random_state=42`)
- Decisions from notebook 02 → drop `Time` and V13, V15, V22-V26 (22 features)
- Scaling only inside the LR pipeline, no imbalance handling

```python
mlflow.set_tracking_uri("sqlite:///../mlflow.db")   # where to save
mlflow.set_experiment("fraud-notebook")             # experiment name

with mlflow.start_run(run_name="LR"):               # one run
    mlflow.log_params(model.get_params())           # settings
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING)
    mlflow.log_metrics(metrics)                     # mean CV scores + std of PR-AUC
    model.fit(X_train, y_train)                     # CV gives scores only → train once on all the train data
    mlflow.sklearn.log_model(model, name="model",   # the model
                             serialization_format="cloudpickle")
```

- First run → written step by step
- Then → one function `train_and_log()` → each new model = one line
- `mlflow.search_runs()` → read all runs back as a DataFrame
- `mlflow.sklearn.load_model("runs:/<run_id>/model")` → load the best model back

> 💡 `serialization_format="cloudpickle"` → MLflow 3 uses the "safe" `skops` format by default,
> and it refuses Random Forest and XGBoost. These are our own models → we trust them → `cloudpickle`.

**Results (5-fold CV):**

| Run | Precision | Recall | PR-AUC | std |
|---|---|---|---|---|
| XGBoost | 0.940 | 0.791 | **0.845** | 0.030 |
| Random Forest | 0.936 | 0.778 | 0.829 | 0.036 |
| LR | 0.855 | 0.590 | 0.752 | 0.028 |

- XGBoost 0.845 = the same as notebook 02 → MLflow only **records**, it does not change the training

**Open the MLflow UI** (from the project root):

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- Go to http://127.0.0.1:5000 → experiment `fraud-notebook`
- Select runs → **Compare** → params and metrics side by side

**Keep MLflow files out of Git** → add to `.gitignore`:

```
# MLflow (runs and models are created on every run)
mlflow.db
mlruns/
```

- `mlflow.db` → the runs (params, metrics)
- `mlruns/` → the saved model files (created in the folder we run from → `notebooks/mlruns/` here)

**Save the step:**

```bash
git add notebooks/03_mlflow.ipynb .gitignore README.md
git commit -m "Step 7: Add MLflow notebook"
git tag step-07
```

---

## Step 8 — `src/config.py`: all settings in one place

**Goal:** before writing the scripts, put every path and setting in **one** file.

**Why?**
- Every script needs the same paths (data, models, reports) and settings (target, random state)
- Written inside each script → change one value = fix every script ❌
- In `config.py` → change it once, all scripts get it ✅

```bash
mkdir src
# create src/config.py
```

**What's inside [`src/config.py`](src/config.py):**

| Group | Settings |
|---|---|
| Paths | `RAW_DATA_PATH`, `TRAIN_PATH`, `TEST_PATH`, `REPORTS_DIR` |
| Data | `TARGET = "Class"`, `DROP_COLUMNS` (`Time` + V13, V15, V22-V26 → from notebook 02), `TEST_SIZE`, `RANDOM_STATE` |
| MLflow | `MLFLOW_TRACKING_URI` (→ `mlflow.db` in the root), `EXPERIMENT_NAME` |

**Two new ideas:**

- `Path(__file__).resolve().parent.parent` → the project root
  - `__file__` = this file → `.parent` = `src/` → `.parent` again = the root
  - → the paths work from **any** folder
- `if __name__ == "__main__":` → code that runs **only** when we run the file directly
  - `uv run src/config.py` → runs the checks ✅
  - `from config import TRAIN_PATH` (in another script) → does **not** run them

**Let's check it:**

```bash
uv run src/config.py
```

```
Project root: C:\...\credit-card-fraud-detection
Raw data: ...\data\raw\creditcard.csv -> exists: True
Train data: ...\data\cleaned\train.csv -> exists: True
Test data: ...\data\cleaned\test.csv -> exists: True
MLflow: sqlite:///C:/.../credit-card-fraud-detection/mlflow.db
```

**Save the step:**

```bash
git add src/config.py README.md
git commit -m "Step 8: Add config.py with paths and settings"
git tag step-08
```

---

## Step 9 — `src/data.py`: prepare the data

**Goal:** turn the cleaning cells of the EDA notebook into a script we can run any time.

**What [`src/data.py`](src/data.py) does:**

1. Load `data/raw/creditcard.csv`
2. Drop duplicates
3. Split train / test (`stratify`, `random_state=42`)
4. Save `data/cleaned/train.csv` and `test.csv`

- All paths and settings come from `config.py` → `from config import TRAIN_PATH, ...`
- One function `prepare_data()` → the 4 steps in order
- `if __name__ == "__main__": prepare_data()` → runs when we call the script

> 💡 We keep **all** the columns in the saved files → notebooks 02 and 03 still work.
> The model drops `Time` and the weak features later (`DROP_COLUMNS` in `config.py`).

**Let's run it:**

```bash
uv run src/data.py
```

```
Loading the raw data...
Rows: 284807

Let's drop the duplicates...
Rows after dropping duplicates: 283726

Let's split into train and test...
Train rows: 226980 | fraud %: 0.167
Test rows: 56746 | fraud %: 0.167

Saved:
 - ...\data\cleaned\train.csv
 - ...\data\cleaned\test.csv
```

**Let's check it gives the same files as the notebook:**

```bash
md5sum data/cleaned/*.csv   # same hash before and after → identical files ✅
```

**Save the step:**

```bash
git add src/data.py README.md
git commit -m "Step 9: Add data.py to clean and split the data"
git tag step-09
```

---

## Step 10 — `src/models.py`: the models and their settings

**Goal:** one place for the models we keep from the experiments + the settings to tune.

**What's inside [`src/models.py`](src/models.py):** one dictionary `MODELS` → for each name: the model + its grid

| Name | Model | Why keep it (notebook 02) |
|---|---|---|
| `logistic_regression` | `StandardScaler` + LogisticRegression | simple baseline |
| `decision_tree` | DecisionTreeClassifier | overfit with **no depth limit** → can tuning `max_depth` fix it? |
| `random_forest` | RandomForestClassifier | one of the 2 best |
| `xgboost` | XGBClassifier | one of the 2 best |

- No `class_weight` / SMOTE → notebook 02: they did not make the models better

```python
MODELS = {
    "logistic_regression": {
        # LR needs scaling -> scaler + model in one pipeline
        "model": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "grid": {"logisticregression__C": [0.01, 0.1, 1]},  # "step name__setting"
    },
    "random_forest": {
        # trees don't need scaling -> the model alone
        "model": RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        "grid": {"n_estimators": [100], "max_depth": [None, 10], "min_samples_leaf": [1, 5]},
    },
    ...
}
```

- `"model"` → the model **GridSearchCV** will tune
- `"grid"` → the settings it will try (small grids on purpose → training stays fast)
- One dictionary → a new model = **one** new entry

**Scaling only for LR:**
- `make_pipeline` (from sklearn, as in the notebooks) → scaler + LR in **one** object
  - saved together in one file, and the scaler learns only from the train folds → no data leak
- Trees don't need scaling → the model alone
- Grid names: in a pipeline → `"step name__setting"` (`logisticregression__C`), for a model alone → just the setting (`max_depth`)

**Save the step:**

```bash
git add src/models.py README.md
git commit -m "Step 10: Add models.py with models and grids"
git tag step-10
```

---

## Step 11 — `src/train.py`: train with GridSearchCV + MLflow

**Goal:** train one model, find its best settings, and **track it with MLflow from the start**.

**Add to `config.py`:**

```python
CV_FOLDS = 5
SCORING = "average_precision"   # = PR-AUC
```

**Add to [`src/data.py`](src/data.py)** → `train.py` and `evaluate.py` both load the data in the same way:

```python
def load_data(path):
    """Load train.csv or test.csv -> X (the features we keep) and y (the target)."""
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET] + DROP_COLUMNS)
    y = df[TARGET]
    return X, y
```

- The CSV files keep **all** the columns → `DROP_COLUMNS` is applied when we load them
- Change the features → change `DROP_COLUMNS` in `config.py`, no need to save the data again

**What [`src/train.py`](src/train.py) does:**

1. Read the model name from the terminal (`argparse`)
2. `X_train, y_train = load_data(TRAIN_PATH)` → 22 features
3. `GridSearchCV` → try every combination in the model's `"grid"` (`models.py`)
4. Save in MLflow: model name, best settings, CV PR-AUC, and the model

**New idea 1 — `argparse`: options from the terminal**

- Without it → to train another model we must **edit the code** ❌
- With it → we choose from the terminal ✅

```python
parser = argparse.ArgumentParser(description="Train one model")
parser.add_argument("--model", choices=list(MODELS), default="logistic_regression")
args = parser.parse_args()       # read what the user typed
train_model(args.model)          # args.model = "xgboost", ...
```

- `--model` → the option name
- `choices` → only the model names in `MODELS` are allowed (a typo → clear error)
- `default` → used if we don't write `--model`
- `--help` comes for free 👇

```bash
uv run src/train.py --help
```

```
usage: train.py [-h] [--model {logistic_regression,decision_tree,random_forest,xgboost}]
```

**New idea 2 — GridSearchCV + cross-validation**

- For each combination → train on 4 parts, check on the 5th → repeat 5 times → average
- `cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)` → the **same folds** as notebooks 02 and 03
  - ⚠️ `cv=5` (a number) → no shuffle → different folds
- Keeps the combination with the best PR-AUC → `best_params_`, `best_score_`, `best_estimator_`

**MLflow inside the script** (same as `train_and_log()` in notebook 03):

```python
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)          # "fraud-detection"

with mlflow.start_run(run_name=model_name):
    mlflow.log_param("model_name", model_name)
    search.fit(X_train, y_train)
    mlflow.log_params(search.best_params_)
    mlflow.log_metric("cv_pr_auc", search.best_score_)
    mlflow.sklearn.log_model(search.best_estimator_, name=model_name, ...)
```

- `name=model_name` → the saved model is called `xgboost`, `random_forest`, ... → easy to spot in the MLflow UI

**Let's run it:**

```bash
uv run src/train.py --model logistic_regression
```

```
Rows: 226980 | Features: 22 | Frauds: 378

Training logistic_regression... (this can take some time)

Best settings: {'logisticregression__C': 0.1}
Best CV PR-AUC: 0.7525
```

- 22 features → 30 columns minus `DROP_COLUMNS` ✅
- PR-AUC 0.7525 ≈ LR in notebook 03 (0.752) → same folds, same features
- Open the MLflow UI → experiment `fraud-detection` → the new run is there
- No MLflow messages in the output? → we hid them at the top of `train.py`:

```python
os.environ["MLFLOW_LOGGING_LEVEL"] = "ERROR"               # before "import mlflow"
warnings.filterwarnings("ignore", category=UserWarning)
```

- Without it → ~10 lines per run (`uv` export, `pip` version, `cloudpickle`, integer columns) → all OK (the same as in notebook 03), but they hide our results
- Real errors still show ✅

**Save the step:**

```bash
git add src/config.py src/data.py src/train.py README.md
git commit -m "Step 11: Add train.py with GridSearchCV, argparse and MLflow"
git tag step-11
```

---

## Step 12 — Train all 4 models

**Goal:** run `train.py` for every model → all the runs are saved in MLflow.

```bash
uv run src/train.py --model logistic_regression
uv run src/train.py --model decision_tree
uv run src/train.py --model random_forest
uv run src/train.py --model xgboost
```

**Where are the models?** → in MLflow
- `log_model` saves the best model of every run → one place for all our trained models
- Run `train.py` again → a **new** run, the earlier runs stay → we can go back to any of them

**Compare the runs in the MLflow UI:**

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

- Experiment `fraud-detection` → select the 4 runs → **Compare** → `cv_pr_auc` side by side

**Get a model back from MLflow:**

1. Find its run id
   - UI → experiment `fraud-detection` → click the run → copy the **Run ID**
   - or in code, best first (as in notebook 03):

     ```python
     runs = mlflow.search_runs(experiment_names=["fraud-detection"], order_by=["metrics.cv_pr_auc DESC"])
     run_id = runs.iloc[0]["run_id"]
     ```

2. Load it

   ```python
   mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)   # first! where our runs are saved
   model_id = mlflow.get_run(run_id).outputs.model_outputs[0].model_id   # MLflow 3: the model has its own ID (m-...)
   model = mlflow.sklearn.load_model(f"models:/{model_id}")
   model.predict_proba(X)
   ```

- ⚠️ No `set_tracking_uri` → MLflow makes a new **empty** `mlflow.db` in the current folder → `Run with id=... not found`
- `models:/<model_id>` → works whatever `name` train.py gave the model (`runs:/<run_id>/model` needs the exact name, and MLflow 3 calls it deprecated)
- From Step 13 → the best model is in the **Model Registry** → load it by name: `models:/fraud-detector/1`

- The full comparison of the 4 models → `evaluate.py` in the next step

**Save the step:**

```bash
git add README.md
git commit -m "Step 12: Train all 4 models"
git tag step-12
```

---

## Step 13 — `src/evaluate.py`: pick the best model and test it

**Goal:** choose the final model, choose its threshold, and test it **once** on the locked test set 🔓.

**Add to `config.py`:**

```python
# Business decision: a missed fraud costs more than a false alarm
MIN_PRECISION = 0.7   # at least 70% of the alerts must be real frauds

REGISTERED_MODEL_NAME = "fraud-detector"   # name in the MLflow Model Registry
CHAMPION_ALIAS = "champion"   # the registered version that predict.py and the app use
```

**What [`src/evaluate.py`](src/evaluate.py) does — 5 small functions:**

| Function | What it does |
|---|---|
| `show_trained_models(top=10)` | print the top train runs from MLflow (best CV PR-AUC first) → no need to open the UI |
| `pick_best_model(runs)` | the first run is the best → load its model |
| `choose_threshold()` | highest recall where precision ≥ 0.7 (train data only) |
| `evaluate_on_test()` | precision, recall, PR-AUC, confusion matrix, PR curve on the test set → all in an `evaluate_<model>` run in MLflow |
| `save_results()` | `model_comparison.csv` (best run of each model + when it was trained) + `test_metrics.csv` for the app, register the model as `@champion` |

**Load the best model from MLflow** (same idea as notebook 03):

```python
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="metrics.cv_pr_auc > 0",   # train runs only
    order_by=["metrics.cv_pr_auc DESC"],
)
best = runs.iloc[0]
model_id = mlflow.get_run(best["run_id"]).outputs.model_outputs[0].model_id
model = mlflow.sklearn.load_model(f"models:/{model_id}")
```

- `filter_string` → only the runs that have `cv_pr_auc` (the train runs, not the evaluate runs)
- `order_by` → the best first → `iloc[0]` is the winner

**Where are the trained models?** → 3 ways:

| Way | Command | Shows |
|---|---|---|
| MLflow UI | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` | everything: compare, filter, charts |
| MLflow CLI | `uv run mlflow runs list --experiment-id <id>` | date, name, run ID only (no metrics, no sorting) |
| Our script | `uv run src/evaluate.py --list` | the top 10 runs sorted by CV PR-AUC, then stops |

- The CLI needs the database → set it first: `$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"` (PowerShell) or `export MLFLOW_TRACKING_URI=sqlite:///mlflow.db` (Git Bash / Mac / Linux)
- The experiment ID → `uv run mlflow experiments search`
- The CLI can't sort by a metric → that's why `show_trained_models()` uses `search_runs`
- More or fewer rows → `uv run src/evaluate.py --list --top 5`

**Track the test in MLflow** → `evaluate_on_test()` opens its own run, like `train_model()` in train.py:

```python
with mlflow.start_run(run_name=f"evaluate_{model_name}"):
    ...   # score the test set + draw the 2 charts
    mlflow.log_params({"best_model": model_name, "train_run_id": run_id, "threshold": ..., "min_precision": ...})
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(REPORTS_DIR / "confusion_matrix.png")
    mlflow.log_artifact(REPORTS_DIR / "pr_curve.png")
```

- `train_run_id` → links this run to the train run (the model + its hyperparameters)
- The model comparison is not logged here → MLflow already has it (the train runs)

**Why a threshold?**
- `model.predict()` says "fraud" when the probability ≥ **0.5** → not always the best choice
- We pick our own: catch as many frauds as possible, but keep **≥ 70%** of alerts real
- 0.7 is a **business** decision, made before we see any result → a lower value always gives the same or more recall, so "more recall" alone can't choose it
- ⚠️ Chosen on the **train** data with `cross_val_predict` (out-of-fold, the same 5 folds) → the test set stays unseen

**Let's run it:**

```bash
uv run src/evaluate.py
```

```
1) The trained models (top 10 by CV PR-AUC)
              model  cv_pr_auc          trained                           run_id
            xgboost     0.8528 2026-12-03 20:07 6dcdac5354ac44009612c1889aac8ef7
      random_forest     0.8341 2026-12-03 20:02 10c004f02c7e473d9dad2331a93dcb2c
      decision_tree     0.7871 2026-12-03 20:00 738cd06ff4b04531a0034e0f8cbc32d8
logistic_regression     0.7525 2026-12-03 20:00 c4e6de6eaf414171bf6c31bb9422a81e
Best model: xgboost

2) Choose the threshold (precision >= 0.7)
Threshold: 0.029 -> precision 0.756, recall 0.852

3) Test on the test set (the first and only time)
test_precision    0.762
test_recall       0.811
test_pr_auc       0.828
Frauds caught: 77 | Frauds missed: 18 | False alarms: 24

4) Save the reports and register the model
Registered: fraud-detector version 1 -> @champion
```

**The 4 models (from Step 12):**

| Model | Best settings | CV PR-AUC | Train time |
|---|---|---|---|
| XGBoost | `learning_rate=0.05, max_depth=6, n_estimators=300` | **0.853** | 39s |
| Random Forest | `max_depth=10, min_samples_leaf=1, n_estimators=100` | 0.834 | 307s |
| Decision Tree | `max_depth=6, min_samples_leaf=10` | 0.787 | 108s |
| Logistic Regression | `C=0.1` | 0.753 | 17s |

- XGBoost is the best, but the gap with Random Forest (0.019) is smaller than the std (~0.03) → both are strong
- XGBoost is also **8× faster** than Random Forest
- Decision Tree: 0.564 with no depth limit (notebook 02) → **0.787** with `max_depth=6` → tuning matters, but it stays behind the forests

**Results on the test set (XGBoost, threshold 0.029):**
- Caught **77 of 95** frauds (recall 81%)
- **24 false alarms** out of 56,651 normal transactions
- **76%** of the alerts are real frauds (precision 0.76) ✅ above our 0.7 goal
- Test PR-AUC 0.828 ≈ CV PR-AUC 0.853 → the model works on data it never saw

![Confusion matrix](reports/confusion_matrix.png)

**What gets saved:**

| Where | What |
|---|---|
| `reports/model_comparison.csv` | the best run of each model: CV PR-AUC + when it was trained (the app shows it) |
| `reports/test_metrics.csv` | test precision, recall, PR-AUC |
| `reports/confusion_matrix.png`, `pr_curve.png` | charts |
| MLflow run `evaluate_<model>` | params (`train_run_id`, threshold), test metrics, charts |
| MLflow **Model Registry** | `fraud-detector` → version 1 = `@champion`, with tags `model_name` + `threshold` |

**New idea — MLflow Model Registry:**
- `log_model` → saves a model inside a run (every train run → all our candidates)
- Registry → a list of our **official** models: a name + versions (v1, v2, ...)
- In real projects, everyone who uses the model (scripts, apps, APIs) loads it **from the Registry**, not from a file on a laptop

```python
model_id = mlflow.get_run(run_id).outputs.model_outputs[0].model_id
version = mlflow.register_model(
    f"models:/{model_id}", REGISTERED_MODEL_NAME,
    tags={"model_name": model_name, "threshold": threshold},
)
MlflowClient().set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version.version)
```

- Registers the model of the winning **train** run → no new copy, and each version points to its train run
- MLflow 3 keeps a logged model apart from its run, with its own ID (`m-...`) → we read it from the run, then load and register `models:/<model_id>`
- `tags` → the threshold travels **with** the model → the model and its threshold can't get separated
- **Alias** `@champion` → a name that points to one version → `predict.py` and the app ask it which version, then load that one
  - A better model later → move the alias → they use it, no code change
  - The new model is bad → move the alias back (rollback in one line)
  - ⚠️ We move it automatically to keep things simple → in real projects a person checks the new version first
- Run evaluate again → **version 2** → `@champion` moves to it
- In the UI → **Models** tab → the versions, their tags, and the alias

- `reports/` is small → we keep it in Git ✅ (the app reads it)

**Save the step:**

```bash
git add src/config.py src/evaluate.py reports/ README.md
git commit -m "Step 13: Add evaluate.py to pick, threshold and test the best model"
git tag step-13
```

---

## Step 14 — `src/predict.py`: use the model on new transactions

**Goal:** the model is ready → use it on any CSV of transactions.

**What [`src/predict.py`](src/predict.py) does:**

1. Load `fraud-detector@champion` from the MLflow Model Registry → the model **and** its threshold (a tag)
2. Read a CSV file
3. Add 2 columns:
   - `fraud_probability` → from 0 to 1
   - `is_fraud` → `1` if the probability ≥ threshold (0.029)
4. Save to a new CSV

**Small functions** (the Streamlit app will reuse them 👀):

| Function | What it does |
|---|---|
| `get_champion_version()` | which version is `@champion` now? → `"1"` (`None` if there is no champion yet) |
| `load_model_version(version)` | load that version + its tags → `{"model_name", "threshold", "version", "model"}` |
| `load_best_model()` | the 2 above together → the `@champion` model (or `None`) |
| `predict_fraud(best, transactions)` | returns the transactions + the 2 new columns |

**Load from the Registry:**

```python
version = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version
tags = MlflowClient().get_model_version(REGISTERED_MODEL_NAME, version).tags
threshold = float(tags["threshold"])   # tags are saved as text
model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}")
```

- Step 1: ask the alias → the version number (fast, no model loading)
- Step 2: load **that** version → `models:/fraud-detector/1` → no run IDs, no file paths
- Why 2 steps? → the app needs to know the version **before** loading (Step 19) 👀
- No champion yet (a fresh clone) → MLflow raises an error → we catch it and return `None`

- Not `load_data()` (Step 11) → it needs `Class`, but new data has none
- `drop(columns=[TARGET] + DROP_COLUMNS, errors="ignore")` → the same columns as in training, and no error when `Class` is missing

**argparse again** → choose the files from the terminal:

```bash
uv run src/predict.py                                          # default: test.csv
uv run src/predict.py --input my_file.csv --output my_predictions.csv
```

**Let's run it:**

```
Loading fraud-detector@champion from the Model Registry...
Model: xgboost | version: 1 | threshold: 0.029

Reading: ...\data\cleaned\test.csv
Transactions: 56746

Let's predict...
Flagged as fraud: 101
Real frauds in the file: 95 | caught: 77

Top 5 most suspicious transactions:
       Amount  fraud_probability  is_fraud
52638  273.01              0.999         1
5638   112.33              0.999         1
18427  118.30              0.999         1
7011    33.59              0.999         1
17342    1.00              0.999         1

Saved: ...\reports\predictions.csv
```

- 101 flagged = 77 real frauds + 24 false alarms → same as `evaluate.py` ✅
- Also tested on a file **without** `Class` → works ✅

**`predictions.csv` is big (~30 MB)** → add to `.gitignore`:

```
# Predictions (big file, created by: uv run src/predict.py)
reports/predictions.csv
```

**Save the step:**

```bash
git add src/predict.py .gitignore README.md
git commit -m "Step 14: Add predict.py for batch predictions"
git tag step-14
```

---

## Step 15 — `main.py`: the training pipeline in one command

**Goal:** instead of typing 6 commands → type **one**.

**Before (by hand):**

```bash
uv run src/data.py
uv run src/train.py --model logistic_regression
uv run src/train.py --model decision_tree
uv run src/train.py --model random_forest
uv run src/train.py --model xgboost
uv run src/evaluate.py
```

**After:**

```bash
uv run main.py                          # all the models
uv run main.py --models xgboost         # only xgboost, then evaluate
```

**Training ≠ using the model** (like real projects):
- `main.py` = the **training pipeline** → data → train → evaluate → it ends at the Registry (`@champion`)
- Using the model is a **separate job** → `predict.py` or the app, any time, on new data
- That's why `predict.py` is not in `main.py`

**`--models`** → no need to train everything again:
- You changed the grid of xgboost → `uv run main.py --models xgboost`
- `evaluate.py` still compares **all** the train runs in MLflow → the old runs of the other models count too
- No questions (`input()`) → a pipeline runs alone (on a schedule, on a server) → choices come from arguments

**How [`main.py`](main.py) joins the scripts:**

- It runs the **same commands** for us, in the right order
- One small function `run_step(title, script, *args)`:
  - prints a title
  - runs one script with `subprocess.run`
  - prints how long it took

```python
subprocess.run([sys.executable, SRC / "train.py", "--model", "xgboost"], check=True)
```

- `subprocess.run` → run a command, exactly like typing it in the terminal
- `sys.executable` → the Python of our `.venv`
- `check=True` → if a script fails → **stop** (no evaluate with missing models)
- `*args` → any extra words (like `"--model", "xgboost"`) are passed to the script as they are
- Each script still works alone → `main.py` only calls them

**2 small details:**

```python
SRC = Path(__file__).resolve().parent / "src"   # the folder of main.py -> works from any folder

sys.path.append(str(SRC))
from models import MODELS                       # the model names: one list, in models.py
```

- `Path(__file__)` → the path of `main.py` itself → not the folder we run it from (like `PROJECT_ROOT` in `config.py`)
- `from models import MODELS` → add a model to `models.py` → `main.py` and `--models` know it too
  - The cost: loads sklearn + xgboost (~2 s) → fine for a pipeline that runs for minutes

**Let's run it:**

```bash
uv run main.py
```

```
============================================================
1) Prepare the data
============================================================
...
-> done in 11s

============================================================
2) Train: logistic_regression
============================================================
...
Best CV PR-AUC: 0.7525
-> done in 12s
...   (decision_tree, random_forest, xgboost)

============================================================
3) Evaluate the best model (-> Registry @champion)
============================================================
Created version '2' of model 'fraud-detector'.
1) The trained models (top 10 by CV PR-AUC)
              model  cv_pr_auc          trained                           run_id
            xgboost     0.8528 2026-12-03 20:15 7c191d0301a94c238af00d39fef3e4ac
            xgboost     0.8528 2026-12-03 20:07 6dcdac5354ac44009612c1889aac8ef7
      random_forest     0.8341 2026-12-03 20:11 9443bbaf6dc04ca79e442abbb8a1d013
      random_forest     0.8341 2026-12-03 20:02 10c004f02c7e473d9dad2331a93dcb2c
...
Best model: xgboost
...
Frauds caught: 77 | Frauds missed: 18 | False alarms: 24
Registered: fraud-detector version 2 -> @champion
-> done in 17s

All done! Now use the model:
  uv run src/predict.py                                      # predictions for a CSV
  uv run streamlit run app.py                                # the app
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # the runs + the Registry
```

| Step | Time |
|---|---|
| Data | 11s |
| Train ×4 (LR, DT, RF, XGB) | 12s + 100s + 263s + 39s |
| Evaluate | 17s |
| **Total** | **~7 min** |

- Every model shows **twice** → the runs of Step 12 + the runs of `main.py` → the same CV PR-AUC to the last decimal
- Same results as running the scripts one by one ✅
- `git status` → only the `trained` column of `model_comparison.csv` changed → the scores, the threshold, the charts are the **same** → the project is **reproducible** (`random_state=42`)
- MLflow Model Registry → `fraud-detector` **version 2** (every evaluate = a new version, and `@champion` moves to it)
- Then `predict.py` and the app load `@champion` → they always use the model that `evaluate.py` just chose

> 💡 Bigger projects use pipeline tools: **DVC** (re-runs only the steps whose inputs changed),
> **Airflow / Prefect** (schedules, retries, monitoring). Same idea as `main.py`, with more power.

**Save the step:**

```bash
git add main.py README.md
git commit -m "Step 15: Add main.py to run the training pipeline"
git tag step-15
```

---

# 🖥️ Part 2 — The Streamlit app

The model works from the terminal. Now let's build a small **web app** so anyone can use it (no code needed).

## Step 16 — Add Streamlit

**Goal:** install Streamlit → build web apps with Python only (no HTML / JavaScript).

```bash
uv add streamlit
uv run streamlit version
```

```
Streamlit, version 1.67.0
```

- We add it **now**, not at Step 2 → add packages only when we need them
- `pyproject.toml` → `"streamlit>=1.67.0"` is added to `dependencies`
- Charts → we keep **matplotlib** (we already know it) → no new chart library

**How Streamlit works (in 3 points):**
- A normal Python script + `st.` commands → `st.title()`, `st.write()`, `st.button()`...
- Run it with `uv run streamlit run app.py` → opens in the browser
- Every click → the script runs again from the top

**Save the step:**

```bash
git add pyproject.toml uv.lock README.md
git commit -m "Step 16: Add streamlit dependency"
git tag step-16
```

---

## Step 17 — `app.py` + the Home page

**Goal:** start the app with one page: what the project is and how good the model is.

**The app structure:**

```
app.py              # entry point: page settings + the menu
app_pages/
├── champion.py     # get_model(): the @champion model (not a page)
└── home.py         # page 1: Home
```

- `app_pages/` (not `pages/`) → `pages/` is an old Streamlit name with automatic behavior → we avoid it

**[`app_pages/champion.py`](app_pages/champion.py) — get the model (Home and Predict both use it):**

```python
@st.cache_resource              # load each version only ONCE (the key is the version number)
def load_cached(version):
    return load_model_version(version)

def get_model():
    version = get_champion_version()    # fast: which version is @champion now?
    if version is None:
        return None
    return load_cached(version)
```

- `@st.cache_resource` → for **objects** like a model → load once, share between pages and users
- The cache key = the version → `main.py` moves `@champion` to a new version → a new key → the new model is loaded, **no restart** ✅
- A cache with no key (`get_model()` with no arguments) → keeps the **old** model until we restart the app ❌

**[`app.py`](app.py) — the entry point:**

```python
sys.path.append("src")      # the pages can now do: from config import ...

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

page = st.navigation([
    st.Page("app_pages/home.py", title="Home", icon="🏠"),
])
page.run()
```

- `sys.path.append("src")` → tells Python to also look in `src/` for imports → we **reuse** `config.py` and (later) `predict.py`
- `st.navigation([...])` → the menu of pages → the first one is the default
- `page.run()` → show the page the user chose

**[`app_pages/home.py`](app_pages/home.py) — what it shows:**

| Section | From where |
|---|---|
| The data (4 bullets) | written by hand |
| Best model name, version + threshold | MLflow Model Registry → `fraud-detector@champion` |
| Precision / Recall / PR-AUC cards | `reports/test_metrics.csv` |
| All models table (model, CV PR-AUC, when trained) | `reports/model_comparison.csv` |
| Confusion matrix | `reports/confusion_matrix.png` |

- **No numbers typed by hand** → train again → the page updates by itself
- New Streamlit commands:
  - `st.title`, `st.header`, `st.markdown` → text
  - `st.columns(3)` → put things side by side
  - `st.metric` → a big number card
  - `st.dataframe`, `st.image` → a table, an image

**Let's run it:**

```bash
uv run streamlit run app.py
```

- Opens http://localhost:8501 → Home page ✅
- Shows: Model **xgboost** (version 2, from `main.py` in Step 15) | threshold **0.029**
- Cards show: Precision **76.2%**, Recall **81.1%**, PR-AUC **0.828** → the same numbers as Step 13 ✅

**Save the step:**

```bash
git add app.py app_pages/champion.py app_pages/home.py README.md
git commit -m "Step 17: Add Streamlit app with Home page"
git tag step-17
```

---

## Step 18 — The EDA page

**Goal:** show the main charts of the EDA notebook in the app.

**New file [`app_pages/eda.py`](app_pages/eda.py) + one new line in `app.py`:**

```python
st.Page("app_pages/eda.py", title="Explore the data", icon="📊"),
```

**What the page shows:**

| Section | Chart |
|---|---|
| Overview | 4 cards: transactions, frauds, fraud %, duplicates |
| Normal vs Fraud | bar chart |
| Amount | boxplot (log scale) + table by class |
| Transactions per hour | histogram for normal and for fraud |
| V features | **choose a feature** → its histogram for normal vs fraud |

**New Streamlit ideas:**

- `@st.cache_data` → load the data only **once**
  - Streamlit runs the whole page again on every click
  - Without cache → reads the 150 MB file again every time (slow) ❌
  - With cache → the first time reads it, then reuses it ✅
- `st.pyplot(fig)` → show a matplotlib chart (same charts as the notebook)
- `st.selectbox` → a drop-down list → choose a feature → the page runs again → new chart
- `density=True` in the histogram → compare the **shapes** (492 frauds vs 284,315 normal)

**Let's check it:**
- Open **Explore the data** in the side menu → 4 charts, no errors ✅
- Choose `V3` → the chart changes → frauds are far to the left ✅

**Save the step:**

```bash
git add app.py app_pages/eda.py app_pages/home.py README.md
git commit -m "Step 18: Add EDA page to the Streamlit app"
git tag step-18
```

---

## Step 19 — The Prediction page

**Goal:** let anyone use the model from the browser.

**New file [`app_pages/prediction.py`](app_pages/prediction.py) + one new line in `app.py`:**

```python
st.Page("app_pages/prediction.py", title="Predict fraud", icon="🔎"),
```

**We reuse `predict.py` → no new prediction code:**

```python
from predict import predict_fraud
from app_pages.champion import get_model      # the same model as Home (Step 17)
```

- Same model, same threshold, same result as the terminal ✅
- That's why we wrote small functions in Step 14 👍

**The page has 2 tabs (`st.tabs`):**

| Tab | What it does |
|---|---|
| 🎲 Random transaction | pick one from the test set → probability, model's answer, real answer |
| 📁 Upload a CSV | upload a file → table of results (most suspicious first) → download |

**New Streamlit ideas:**

- `st.tabs([...])` → tabs on one page
- `st.checkbox` → "Pick only from real frauds"
- `st.button` → `True` only when clicked → pick a new transaction
- `st.success` / `st.error` → green / red message → "The model is right ✅ / wrong ❌"
- `st.file_uploader` → upload a CSV → read it with `pd.read_csv`
- `st.download_button` → download the predictions (and a sample file to try)

**Simple safety check:** if the uploaded file misses columns → show which ones (no crash)

```python
# The columns the model needs: V1...V28 + Amount, without DROP_COLUMNS (V13, V15, ...) -> 22 columns
FEATURES = [col for col in [f"V{i}" for i in range(1, 29)] + ["Amount"] if col not in DROP_COLUMNS]

missing = [col for col in FEATURES if col not in transactions.columns]
if missing:
    st.error(f"These columns are missing: {missing}")
```

- `FEATURES` comes from `DROP_COLUMNS` in `config.py` → one place → the app never asks for a column the model doesn't use
- Extra columns (like `Time`, `V13`) are OK → `predict_fraud()` drops them

**Let's check it:**
- Random fraud ×5 → we got 5 caught → random: with 81% recall, about 1 in 5 frauds is missed → try more clicks ✅
  - A missed fraud shows a **low** probability → a good example: the model is not perfect
- Upload 4 transactions (2 frauds) → **2 flagged** ✅
- Upload a file with only `Amount, V1` → clear error message, no crash ✅

**Save the step:**

```bash
git add app.py app_pages/prediction.py app_pages/home.py README.md
git commit -m "Step 19: Add prediction page to the Streamlit app"
git tag step-19
```

---

## Step 20 — Test everything from a fresh clone

**Goal:** be sure that **anyone** can clone the repo and run the project → no missing file, no missing step.

**What we did (like a new student):**

```bash
git clone https://github.com/a7madmostafa/credit-card-fraud-detection.git clone-test
cd clone-test
uv sync                                   # same packages, same versions (from uv.lock)
# put creditcard.csv in data/raw/
uv run main.py                            # training pipeline
uv run streamlit run app.py               # the app
```

**Results:**

| Check | Result |
|---|---|
| All files are in the repo | ✅ (data, mlflow.db, mlruns/ are ignored → created by the pipeline) |
| `uv sync` | ✅ ~12s, same versions as `uv.lock` |
| `uv run main.py` | ✅ ~8 min → XGBoost, 77 caught, 24 false alarms (**same as before**) |
| `train.csv`, `test.csv` | ✅ same `md5sum` as ours → the same split |
| `test_metrics.csv`, the 2 charts | ✅ identical files → only `model_comparison.csv` changed (the `trained` time) |
| MLflow | ✅ 5 runs (4 train + 1 evaluate) + `fraud-detector` version 1 `@champion` |
| App: Home / Explore / Predict | ✅ same numbers, no errors |

**🐛 Problem we found → fixed:**
- A student opens the app **before** running `main.py` → no `@champion` model → the page crashes ❌
- Fix → `get_model()` returns `None` → check it, show a clear message, and stop the page:

```python
best = get_model()
if best is None:
    st.warning("No trained model yet. Run `uv run main.py` first, then refresh this page.")
    st.stop()   # stop the page here
```

- `None` is never cached → `get_model()` asks for the version on every page run → after `main.py`, a refresh shows the model ✅

- Added to **Home** and **Predict fraud** (no model) and **Explore the data** (no CSV)
- Tested with an empty MLflow database → the message shows instead of an error ✅

> 💡 This is why we test from a fresh clone: on our own machine everything already exists,
> so we never see these problems.

**Save the step:**

```bash
git add app_pages/ README.md
git commit -m "Step 20: Test from a fresh clone and handle missing model/data in the app"
git tag step-20
```

---

## Step 21 — The final README

**Goal:** someone opens the repo → understands it in 1 minute.

**Added at the top of this README:**
- 🚀 **Quick start** → clone, install, train, open the app (a few commands)
- 🏆 **Final results** → the best model and its scores
- 📁 **Project structure** → what every file does
- 🗺️ **The steps** → all 21 steps with their tags

**The Git history = the steps of this README:**

```bash
git log --oneline --reverse
```

```
22b2f6a Step 1: Create the project with uv init
e773101 Step 2: Add project dependencies with uv add
010d16c Step 3: Add data folder and ignore the raw CSV
6122fa2 Step 4: Add EDA notebook
93876c2 Step 5: Drop duplicates and save train/test split
0461a34 Step 6: Add experiments notebook
d0ec585 Step 7: Add MLflow notebook
1aa2ab0 Step 8: Add config.py with paths and settings
687e2f4 Step 9: Add data.py to clean and split the data
09129dd Step 10: Add models.py with models and grids
715b9a3 Step 11: Add train.py with GridSearchCV, argparse and MLflow
332b2ec Step 12: Train all 4 models
145def4 Step 13: Add evaluate.py to pick, threshold and test the best model
a208d11 Step 14: Add predict.py for batch predictions
aa5ea59 Step 15: Add main.py to run the training pipeline
ff1724e Step 16: Add streamlit dependency
276c29c Step 17: Add Streamlit app with Home page
ab16f88 Step 18: Add EDA page to the Streamlit app
e69fd92 Step 19: Add prediction page to the Streamlit app
f7a2beb Step 20: Test from a fresh clone and handle missing model/data in the app
```

- One commit per step → small, clear messages: `Step N: <what we did>`
- `git show step-11` → see exactly what changed in step 11
- `git diff step-13 step-14` → see what changed between two steps

**Ideas to try next (exercises):**
- Add `LightGBM` → `uv add lightgbm` + one entry in `models.py` → `uv run main.py --models lightgbm` → does it beat XGBoost?
- Change `MIN_PRECISION` in `config.py` to `0.9` → `uv run src/evaluate.py` (no training) → how many frauds do we miss now?
- Add a threshold **slider** to the Prediction page → see the trade-off live

**Next steps in the real world (not in this project):**

| Tool | Why |
|---|---|
| **FastAPI** | the model as an API → other apps (a bank system, a mobile app) send a transaction and get the answer |
| **Docker** | the project + its environment in one box → runs the same on any machine or server |
| **Tests + GitHub Actions** | `pytest` checks the code → runs by itself on every `git push` |
| **Monitoring** | new transactions start to look different from the training data → the model gets worse → train again |

- Same idea as this project, one more step each → the model leaves our laptop and serves real users

**Save the step:**

```bash
git add README.md
git commit -m "Step 21: Final README with quick start, results and structure"
git tag step-21
```
