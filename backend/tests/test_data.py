"""Regression tests for backend/training/data.py: labels stay in [0, 4]
(app/generation.py relies on predicted_class + 1 == rating), and
train/val/test splits never overlap and stay balanced.
"""
import pandas as pd

from backend.training.data import load_splits

SAMPLES_PER_CLASS = 200


def _row_ids(df):
    return set(zip(df["text"], df["label"]))


def test_label_encoding_matches_rating_minus_one():
    train_df, val_df, test_df = load_splits(samples_per_class=SAMPLES_PER_CLASS)
    all_labels = pd.concat([train_df["label"], val_df["label"], test_df["label"]])

    assert set(all_labels.unique()) == {0, 1, 2, 3, 4}
    assert all_labels.between(0, 4).all()


def test_splits_have_no_overlap_and_are_balanced():
    train_df, val_df, test_df = load_splits(samples_per_class=SAMPLES_PER_CLASS)

    train_ids = _row_ids(train_df)
    val_ids = _row_ids(val_df)
    test_ids = _row_ids(test_df)

    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    for df in (train_df, val_df, test_df):
        counts = df["label"].value_counts()
        assert len(counts) == 5
        assert counts.min() > 0
        # stratified split, so class counts should be close to even
        assert counts.max() / counts.min() < 1.2
