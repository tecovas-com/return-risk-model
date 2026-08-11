# Return Propensity Model (RPM)

Predicts whether an order line will be **returned or exchanged within 90 days** of
purchase. The model is now packaged as a **live artifact** that scores fresh order
lines and writes them back into the data warehouse, with a **monthly retrain** to
keep it current.

Two `CatBoostClassifier` models run behind a router — one for **eComm**, one for
**Retail** — because return behavior and feature importance differ by channel.
Each model outputs a calibrated probability and a two-tier risk label
(`high` / `low` / `none`).

---

## Repository layout

```
RPM Model/
├── README.md
├── sql/
│   ├── train_features.sql      # labeled, sampled extract for the monthly retrain
│   └── score_features.sql      # recent unlabeled window for live scoring
├── scripts/
│   ├── train.py                # ENTRYPOINT: monthly retrain -> writes the artifact
│   ├── build.py                # ENTRYPOINT: live scoring -> writes the warehouse table
│   ├── requirements.txt
│   └── rpm/                     # shared library
│       ├── config.py            # all tunables (paths, BQ, columns, channels, hyperparams)
│       ├── features.py          # prepare_features + snap_to_vocab (shared cleaning)
│       ├── bigquery.py          # run a .sql file -> DataFrame; DataFrame -> table
│       ├── artifact.py          # save/load the joblib artifact (+ optional GCS)
│       └── model.py             # threshold tuning, training, artifact build, scoring
├── artifact/
│   └── RPM_model_artifact.joblib   # current model bundle (v5.0.4)
└── archive/                     # reference only -- NOT part of run/score/retrain
    ├── Load_Run_CatBoostClassifier.ipynb            # original notebooks
    ├── Train_Export_V504_CatBoostClassifier.ipynb
    ├── return_propensity_feature_extract_v504.sql   # pre-consolidation training SQL
    ├── RPM_extract_week.sql                         # pre-consolidation scoring SQL
    ├── return-propensity-performance-dashboard.html
    └── RPM_model_artifact.2026-06-22.joblib         # previous artifact
```

> The two archived `.sql` files still contain the `gross_product_quantity > 0`
> predicate that zeroed the return label. They are kept for reference only —
> do not copy filters out of them. `sql/` is the source of truth.

---

## How it works

### 1. Feature extraction (`sql/`)
Both queries read `tecovas-prod-edw.core.orders` at **order-line grain** and build
an identical feature set. The only differences:

| | `train_features.sql` | `score_features.sql` |
|---|---|---|
| Label | `returned_within_90d` | none (outcome unknown yet) |
| Window | last 3y, matured 90d only | last `@lookback_days` days |
| Sampling | reproducible hash sample of `@sample_rows` | most recent, capped at `@row_limit` |

Feature parity between the two is required — any change to one must be mirrored in
the other or scores will drift from what the model learned.

Features: order context (cart size, order value, discount, unit price, month,
day-of-week), product/fit categoricals (style, color, material, department, size,
width, toe shape, store), and point-in-time customer history (prior orders,
returns, exchanges, return rate, tenure, new-customer flag) plus size/color
bracketing. Categoricals are emitted **raw** — CatBoost handles them natively.

### 2. Training (`scripts/train.py`)
1. Pulls the labeled sample from BigQuery (or `--csv` for offline dev).
2. `prepare_features` drops ids/label, fills categorical NaNs with `"missing"`,
   keeps `channel_type` for routing.
3. For each channel: split → train CatBoost → **calibrate** on a holdout
   (`FrozenEstimator`, no refit) → **tune** `high`/`low` thresholds on the test
   split against `TIER_TARGETS`.
4. Assembles the artifact (both models + cleaning config + training vocabulary)
   and writes it to `artifact/`.

### 3. Scoring (`scripts/build.py`)
1. Loads the artifact.
2. Pulls the recent window from BigQuery.
3. `score_frame` cleans + snaps categoricals to the training vocabulary, routes
   each row to its channel model, and produces `predicted_return_proba`,
   `risk_tier`, and `top_return_feature` (the feature that most pushed the score
   up, via CatBoost SHAP).
4. Appends keys + scores + `model_version` + `scored_at` and loads the result to
   the warehouse table.

---

## Setup

```bash
cd "RPM Model/scripts"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# BigQuery auth (local dev):
gcloud auth application-default login
```

> **Version pinning matters.** The artifact is a pickle of fitted CatBoost +
> scikit-learn objects. Loading it under mismatched library versions can fail or
> misbehave. `train.py` prints the versions it used — pin them in
> `requirements.txt` after each retrain.

---

## Running

Run from the `scripts/` directory so the `rpm` package is importable.

```bash
# Monthly retrain (BigQuery -> artifact)
python train.py

# Retrain from a local CSV export instead
python train.py --csv /path/to/V504LargeSample.csv

# Live scoring (BigQuery -> warehouse)
python build.py                      # default lookback window
python build.py --lookback-days 14   # widen the window (e.g. a catch-up run)
python build.py --dry-run --out preview.csv   # score, inspect, don't write
```

---

## Configuration

Everything tunable lives in `scripts/rpm/config.py` and can be overridden by
environment variable — no code edits needed for a scheduled job.

| Env var | Default | Purpose |
|---|---|---|
| `RPM_BQ_PROJECT` | `tecovas-prod-edw` | billing/compute project |
| `RPM_BQ_LOCATION` | `US` | BigQuery location |
| `RPM_SCORE_TABLE` | `tecovas-prod-edw.analytics.return_propensity_scores` | scored output table |
| `RPM_ARTIFACT_PATH` | `artifact/RPM_model_artifact.joblib` | local artifact path |
| `RPM_ARTIFACT_URI` | _(unset)_ | optional `gs://…` to mirror the artifact to/from GCS |
| `RPM_TRAIN_SAMPLE_ROWS` | `100000` | training sample size |
| `RPM_SCORE_LOOKBACK_DAYS` | `7` | scoring window |
| `RPM_SCORE_ROW_LIMIT` | `500000` | scoring row cap |
| `RPM_MODEL_VERSION` | `v5.0.4` | version stamped into the artifact/output |

> **Before the first production run**, confirm `RPM_SCORE_TABLE` points at the
> intended warehouse dataset. The default (`analytics.return_propensity_scores`)
> is a placeholder — `build.py` appends to it and creates it if missing.

Other knobs in `config.py`: `CHANNEL_GROUPS` (routing), `TIER_TARGETS` (precision/
recall targets the thresholds are tuned to), `CATBOOST_PARAMS`, and the column
role lists.

---

## Scheduling

- **`train.py`** — monthly. Retrains and overwrites the artifact (mirror to GCS
  via `RPM_ARTIFACT_URI` so the scoring job can pull the latest).
- **`build.py`** — on your scoring cadence (e.g. daily/weekly). Set
  `--lookback-days` to comfortably cover the gap between runs.

The scored table appends over time (`WRITE_APPEND`) with a `scored_at` timestamp
and `model_version`, so downstream models can pick the latest score per order line
and you retain a scoring history. For a latest-snapshot table instead, switch the
`write_disposition` in `build.py` to `WRITE_TRUNCATE`.

---

## Output schema (`return_propensity_scores`)

| column | type | notes |
|---|---|---|
| `shopify_order_line_id` | INT | grain |
| `shopify_order_id`, `shopify_customer_id` | INT | keys |
| `order_created_date` | DATE | |
| `channel_type` | STRING | routing key |
| `predicted_return_proba` | FLOAT | calibrated P(return/exchange within 90d) |
| `risk_tier` | STRING | `high` / `low` / `none` / `unscored` |
| `top_return_feature` | STRING | top positive SHAP driver (blank for non-risky rows) |
| `model_version` | STRING | e.g. `v5.0.4` |
| `scored_at` | TIMESTAMP | UTC run time |

---

## Model versioning

`config.MODEL_VERSION` is stamped into both the artifact and every scored row.
The feature-engineering changelog (v4.0.0 → v5.0.4) lives in the archived SQL
(`archive/return_propensity_feature_extract_v504.sql`). Bump the version whenever
features or the training setup change materially.
