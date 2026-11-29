"""
data.py - prepare the data for training.

What it does (the same steps as the end of notebooks/01_eda.ipynb):
1. Load the raw data
2. Drop the duplicated rows
3. Split into train / test (stratified)
4. Save train.csv and test.csv in data/cleaned/

How to run it:
    uv run src/data.py

Other scripts use load_data():  X_train, y_train = load_data(TRAIN_PATH)
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATA_PATH, CLEANED_DIR, TRAIN_PATH, TEST_PATH, TARGET, DROP_COLUMNS, TEST_SIZE, RANDOM_STATE,
)


def prepare_data():
    """Load the raw data, clean it, split it, and save train / test."""

    # 1) Load
    print("Loading the raw data...")
    df = pd.read_csv(RAW_DATA_PATH)
    print("Rows:", len(df))

    # 2) Drop duplicates
    print("\nLet's drop the duplicates...")
    df = df.drop_duplicates()
    print("Rows after dropping duplicates:", len(df))

    # 3) Split (stratify -> the same fraud percent in train and test)
    print("\nLet's split into train and test...")
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    print("Train rows:", len(train), "| fraud %:", round(train[TARGET].mean() * 100, 3))
    print("Test rows:", len(test), "| fraud %:", round(test[TARGET].mean() * 100, 3))

    # 4) Save
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print("\nSaved:")
    print(" -", TRAIN_PATH)
    print(" -", TEST_PATH)


def load_data(path):
    """Load train.csv or test.csv -> X (the features we keep) and y (the target)."""
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET] + DROP_COLUMNS)
    y = df[TARGET]
    return X, y


if __name__ == "__main__":
    prepare_data()
