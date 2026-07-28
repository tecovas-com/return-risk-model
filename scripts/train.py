#!/usr/bin/env python3
"""Monthly retrain for the Return Propensity Model.

Pulls a labeled feature sample from BigQuery (sql/train_features.sql), trains one
calibrated CatBoost model per channel, tunes risk-tier thresholds, and writes the
joblib artifact that build.py serves.

Usage
-----
    python scripts/train.py                       # pull from BigQuery, train, export
    python scripts/train.py --csv data.csv        # train from a local CSV export
    python scripts/train.py --out /path/art.joblib

Environment overrides are documented in rpm/config.py (project, sample size,
artifact path/URI, model version, ...).
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from rpm import config
from rpm.artifact import save_artifact
from rpm.bigquery import run_sql_file
from rpm.features import prepare_features
from rpm.model import build_artifact, train_channel_model


def load_training_data(csv_path: str | None) -> pd.DataFrame:
    """Load the labeled training extract from a CSV or straight from BigQuery."""
    if csv_path:
        print(f"Loading training data from CSV: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print(
            f"Running {config.TRAIN_SQL.name} against {config.BQ_PROJECT} "
            f"(sample_rows={config.TRAIN_SAMPLE_ROWS:,})"
        )
        df = run_sql_file(
            config.TRAIN_SQL,
            params={"sample_rows": config.TRAIN_SAMPLE_ROWS},
            project=config.BQ_PROJECT,
            location=config.BQ_LOCATION,
        )
    return df.dropna(how="all").dropna(axis=1, how="all")


def report_channels(df: pd.DataFrame) -> None:
    """Print label balance and per-channel volume — the pre-train sanity check."""
    print(f"\nLoaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("Label distribution:\n", df[config.LABEL_COL].value_counts(dropna=False).to_string())
    print("\nReturn rate & volume by channel group:")
    for name, values in config.CHANNEL_GROUPS.items():
        m = df["channel_type"].isin(values)
        n, pos = int(m.sum()), int(df.loc[m, config.LABEL_COL].sum())
        rate = (pos / n) if n else float("nan")
        print(f"  {name:<7} n={n:>8,}  returns={pos:>7,}  rate={rate:.1%}")
    mapped = {v for vs in config.CHANNEL_GROUPS.values() for v in vs}
    unmapped = sorted(set(df["channel_type"].dropna().unique()) - mapped)
    if unmapped:
        print(f"  [warn] unmapped channel_type (will be UNSCORED at serve time): {unmapped}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrain the Return Propensity Model.")
    ap.add_argument("--csv", help="Train from this CSV instead of BigQuery.")
    ap.add_argument("--out", help="Artifact output path (default from config).")
    args = ap.parse_args()

    df = load_training_data(args.csv)
    assert config.LABEL_COL in df.columns, (
        f"'{config.LABEL_COL}' not found. Columns: {list(df.columns)}"
    )
    report_channels(df)

    data = df.dropna(subset=[config.LABEL_COL]).copy()
    y_all = data[config.LABEL_COL].astype(int)
    X_all = prepare_features(
        data,
        id_cols=config.ID_COLS,
        feature_drops=config.FEATURE_DROPS,
        label_col=config.LABEL_COL,
        cat_cols_all=config.CAT_COLS_ALL,
    )  # retains channel_type for routing

    print("\nTraining per-channel models...")
    bundles = {
        name: train_channel_model(name, vals, X_all, y_all)
        for name, vals in config.CHANNEL_GROUPS.items()
    }
    for b in bundles.values():
        print(
            f"  [{b['channel']:<7}] n_test={b['n_test']:>6,}  AUC={b['auc']:.3f}  "
            f"PR-AUC={b['pr_auc']:.3f}  high_thr={b['high_thr']:.3f}  low_thr={b['low_thr']:.3f}"
        )

    artifact = build_artifact(bundles, X_all)
    out_path = args.out or config.ARTIFACT_PATH
    saved = save_artifact(artifact, out_path, gcs_uri=config.ARTIFACT_URI)
    print(f"\nSaved artifact {config.MODEL_VERSION} -> {saved}")
    if config.ARTIFACT_URI:
        print(f"Mirrored to {config.ARTIFACT_URI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
