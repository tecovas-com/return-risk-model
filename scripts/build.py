#!/usr/bin/env python3
"""Live scoring for the Return Propensity Model.

Pulls the recent order-line window from BigQuery (sql/score_features.sql), scores
each line with the channel model in the artifact, and loads the results back into
the warehouse as the live return-propensity table.

Output columns: the ID/reference keys, channel_type, predicted_return_proba,
risk_tier, top_return_feature, model_version, and scored_at.

Usage
-----
    python scripts/build.py                      # score recent window -> warehouse
    python scripts/build.py --lookback-days 14
    python scripts/build.py --dry-run            # score but do not write; print summary
    python scripts/build.py --out scored.csv     # also dump results to CSV

Environment overrides are documented in rpm/config.py (project, destination table,
lookback, artifact path/URI, ...).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import pandas as pd

from rpm import config
from rpm.artifact import load_artifact
from rpm.bigquery import load_dataframe, run_sql_file
from rpm.model import score_frame

# Keys carried from the extract into the scored output (channel_type included).
OUTPUT_KEYS = config.ID_COLS + ["channel_type"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Score recent order lines for return propensity.")
    ap.add_argument("--lookback-days", type=int, default=config.SCORE_LOOKBACK_DAYS)
    ap.add_argument("--row-limit", type=int, default=config.SCORE_ROW_LIMIT)
    ap.add_argument("--no-top-feature", action="store_true", help="Skip the SHAP top-feature column.")
    ap.add_argument("--dry-run", action="store_true", help="Score but do not write to BigQuery.")
    ap.add_argument("--out", help="Also write the scored rows to this CSV.")
    args = ap.parse_args()

    print(f"Loading artifact from {config.ARTIFACT_PATH}"
          + (f" (via {config.ARTIFACT_URI})" if config.ARTIFACT_URI else ""))
    artifact = load_artifact(config.ARTIFACT_PATH, gcs_uri=config.ARTIFACT_URI)
    print(f"  model_version={artifact.get('model_version', '?')} channels={list(artifact['bundles'])}")

    print(
        f"Running {config.SCORE_SQL.name} against {config.BQ_PROJECT} "
        f"(lookback_days={args.lookback_days}, row_limit={args.row_limit:,})"
    )
    raw = run_sql_file(
        config.SCORE_SQL,
        params={"lookback_days": args.lookback_days, "row_limit": args.row_limit},
        project=config.BQ_PROJECT,
        location=config.BQ_LOCATION,
    )
    print(f"  pulled {len(raw):,} order lines")
    if raw.empty:
        print("No rows to score; exiting.")
        return 0

    scores = score_frame(artifact, raw, compute_top_feature=not args.no_top_feature)

    out = pd.concat([raw[OUTPUT_KEYS].reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    out["model_version"] = artifact.get("model_version", "unknown")
    out["scored_at"] = pd.Timestamp(dt.datetime.now(dt.timezone.utc))

    n_scored = int(out["predicted_return_proba"].notna().sum())
    print(f"\nScored {n_scored:,} lines; {len(out) - n_scored:,} unscored (channel not routed).")
    print("Tier breakdown:\n", out["risk_tier"].value_counts(dropna=False).to_string())

    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Wrote CSV -> {args.out}")

    if args.dry_run:
        print("\n[dry-run] Not writing to BigQuery.")
        return 0

    n = load_dataframe(
        out,
        config.SCORE_DESTINATION_TABLE,
        project=config.BQ_PROJECT,
        location=config.BQ_LOCATION,
        write_disposition="WRITE_APPEND",
    )
    print(f"\nLoaded {n:,} rows -> {config.SCORE_DESTINATION_TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
