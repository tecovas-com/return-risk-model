"""Central configuration for the Return Propensity Model (RPM).

Everything that a data scientist or operator might need to tune lives here:
paths, BigQuery locations, column roles, channel routing, and model settings.
Values can be overridden with environment variables so the same code runs in
local dev, a scheduled job, or CI without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Repo layout ------------------------------------------------------------
# scripts/rpm/config.py -> parents[2] is the project root ("RPM Model").
ROOT_DIR = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT_DIR / "sql"
ARTIFACT_DIR = ROOT_DIR / "artifact"

TRAIN_SQL = SQL_DIR / "train_features.sql"
SCORE_SQL = SQL_DIR / "score_features.sql"

# Local path the training job writes and the scoring job reads. When
# RPM_ARTIFACT_URI points at gs://, the artifact is mirrored to/from GCS too.
ARTIFACT_PATH = Path(os.environ.get("RPM_ARTIFACT_PATH", ARTIFACT_DIR / "RPM_model_artifact.joblib"))
ARTIFACT_URI = os.environ.get("RPM_ARTIFACT_URI")  # optional gs://bucket/path.joblib

# --- BigQuery ---------------------------------------------------------------
# Billing/compute project for the jobs. The source table is fully qualified in
# the SQL files (tecovas-prod-edw.core.orders).
BQ_PROJECT = os.environ.get("RPM_BQ_PROJECT", "tecovas-prod-edw")
BQ_LOCATION = os.environ.get("RPM_BQ_LOCATION", "US")

# Destination table for scored order lines (the "live artifact" in the warehouse).
# Fully qualified: project.dataset.table.
SCORE_DESTINATION_TABLE = os.environ.get(
    "RPM_SCORE_TABLE", "tecovas-prod-edw.analytics.return_propensity_scores"
)

# --- Extract parameters -----------------------------------------------------
TRAIN_SAMPLE_ROWS = int(os.environ.get("RPM_TRAIN_SAMPLE_ROWS", 100_000))
SCORE_LOOKBACK_DAYS = int(os.environ.get("RPM_SCORE_LOOKBACK_DAYS", 7))
SCORE_ROW_LIMIT = int(os.environ.get("RPM_SCORE_ROW_LIMIT", 500_000))

# --- Column roles -----------------------------------------------------------
LABEL_COL = "returned_within_90d"

# Reference/identifier columns: carried through scoring output, never features.
ID_COLS = [
    "shopify_order_line_id",
    "shopify_order_id",
    "shopify_customer_id",
    "order_created_date",
]

# Features intentionally excluded (kept empty; documents the extension point).
FEATURE_DROPS: list[str] = []

# All categorical columns. `channel_type` is kept through cleaning so the router
# can use it, but it is dropped from each per-channel model's feature set.
CAT_COLS_ALL = [
    "channel_type",
    "merchandise_department",
    "style",
    "color",
    "material",
    "store_name",
    "toe_shape",
    "size",
    "width",
    "order_month",
    "order_dow",
]
# Categoricals each per-channel model actually trains on (router excluded).
MODEL_CAT_COLS = [c for c in CAT_COLS_ALL if c != "channel_type"]

# --- Channel routing --------------------------------------------------------
# One model per channel. Maps a model name to the channel_type value(s) it owns.
# Any channel_type not listed here is left UNSCORED.
CHANNEL_GROUPS = {
    "ecomm": ["eComm"],
    "retail": ["Retail"],
}

# --- Risk-tier targets (per-channel thresholds are tuned to these) ----------
TIER_TARGETS = {
    "high_precision": 0.55,       # high tier must be at least this precise
    "low_recall": 0.80,           # high + low tiers together catch at least this share of returns
    "low_precision_floor": 0.20,  # low tier precision floor
}

# --- Model hyperparameters --------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2          # train/test holdout (thresholds tuned on test)
CALIBRATION_SIZE = 0.2   # fraction of the train split reserved for calibration

CATBOOST_PARAMS = dict(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    scale_pos_weight=1,
    eval_metric="AUC",
    verbose=False,
)

# --- Versioning -------------------------------------------------------------
MODEL_VERSION = os.environ.get("RPM_MODEL_VERSION", "v5.0.4")
