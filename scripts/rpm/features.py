"""Feature cleaning shared by training and scoring.

Both code paths call ``prepare_features`` so they cannot drift. ``snap_to_vocab``
guards scoring against the numeric-as-string skew (e.g. "12.0" vs "12") that
appears when categoricals round-trip through CSV/Sheets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_features(
    frame: pd.DataFrame,
    id_cols: list[str],
    feature_drops: list[str],
    label_col: str,
    cat_cols_all: list[str],
) -> pd.DataFrame:
    """Drop ids/label/excluded columns and fill categorical NaNs with "missing".

    ``channel_type`` is deliberately retained so the router can select rows; each
    per-channel model drops it from its own feature set at train/score time.
    """
    f = frame.copy()
    f = f.drop(columns=[c for c in id_cols + feature_drops + [label_col] if c in f.columns])
    for c in [c for c in cat_cols_all if c in f.columns]:
        f[c] = np.where(f[c].isna(), "missing", f[c].astype(str))
    return f


def snap_to_vocab(series: pd.Series, vocab: set[str]) -> pd.Series:
    """Snap trailing-".0" strings back to the integer form the model learned.

    A value already in the training vocabulary is left untouched; "12.0" becomes
    "12" only when "12" is a known category. Genuinely unseen values pass through
    and CatBoost treats them as a new category.
    """
    def fix(v: str) -> str:
        if v in vocab:
            return v
        if v.endswith(".0") and v[:-2] in vocab:
            return v[:-2]
        return v

    return series.map(fix)
