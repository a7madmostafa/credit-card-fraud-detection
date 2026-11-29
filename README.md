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

---

# 🛠️ Build Log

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
