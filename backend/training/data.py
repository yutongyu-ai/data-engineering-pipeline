"""Shared train/val/test split for the review rating dataset.

test_df is reserved for evaluate.py - training scripts must only use
train_df/val_df.
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))  # backend/training/
BACKEND_DIR = os.path.dirname(TRAINING_DIR)                # backend/
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)                # project1/

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "cleaned_reviews.csv")

SAMPLES_PER_CLASS = 20000
RANDOM_STATE = 42
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1


def load_splits(
    samples_per_class=SAMPLES_PER_CLASS,
    random_state=RANDOM_STATE,
    val_fraction=VAL_FRACTION,
    test_fraction=TEST_FRACTION,
):
    """Return (train_df, val_df, test_df), stratified by label.

    Callers must use the default arguments to see the same split.
    """
    df = pd.read_csv(DATA_PATH)

    if samples_per_class is not None:
        df = (
            df.groupby("label", group_keys=False)
            .sample(n=samples_per_class, random_state=random_state)
            .reset_index(drop=True)
        )

    train_val_df, test_df = train_test_split(
        df, test_size=test_fraction, stratify=df["label"], random_state=random_state
    )

    relative_val_fraction = val_fraction / (1 - test_fraction)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_fraction,
        stratify=train_val_df["label"],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
