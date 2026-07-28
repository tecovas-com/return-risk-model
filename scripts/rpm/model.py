"""Model logic: threshold tuning, per-channel training, artifact assembly, and
scoring. No plotting or notebook-only validation lives here — that stays in the
archived notebooks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from . import config
from .features import prepare_features, snap_to_vocab


# --- Threshold tuning -------------------------------------------------------
def tune_thresholds(y_true, probs, high_precision, low_recall, low_precision_floor):
    """Derive two-tier (high / low) thresholds from one channel's PR curve.

    High tier: max-coverage threshold that still holds precision >= high_precision.
    Low tier:  best-precision threshold reaching recall >= low_recall, never
               dropping below low_precision_floor, and always sitting under high.
    """
    prec, rec, thr = precision_recall_curve(y_true, probs)
    prec, rec = prec[:-1], rec[:-1]  # drop the trailing point (has no threshold)

    def thr_for_precision(t):
        ok = prec >= t
        return float(thr[np.argmax(np.where(ok, rec, -1))]) if ok.any() else None

    def thr_for_recall(t):
        ok = rec >= t
        return float(thr[np.argmax(np.where(ok, prec, -1))]) if ok.any() else None

    high = thr_for_precision(high_precision) or float(thr[np.argmax(prec)])
    low = thr_for_recall(low_recall) or high
    floor = thr_for_precision(low_precision_floor)
    if floor is not None:
        low = max(low, floor)
    low = min(low, high)  # the low band must sit under the high band
    return high, low


# --- Training ---------------------------------------------------------------
def train_channel_model(name, values, X_all, y_all):
    """Train + calibrate one channel's model and tune its thresholds.

    ``channel_type`` is constant within a channel, so it is dropped from the
    features and used only to select the channel's rows.
    """
    mask = X_all["channel_type"].isin(values)
    Xc = X_all[mask].drop(columns=["channel_type"])
    yc = y_all[mask]
    if Xc.empty:
        raise ValueError(
            f"No rows for channel '{name}' with values {values}. Check CHANNEL_GROUPS."
        )
    cats = [c for c in config.MODEL_CAT_COLS if c in Xc.columns]

    # train/test, then carve a calibration holdout out of train.
    X_train, X_test, y_train, y_test = train_test_split(
        Xc, yc, test_size=config.TEST_SIZE, stratify=yc, random_state=config.RANDOM_STATE
    )
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train,
        y_train,
        test_size=config.CALIBRATION_SIZE,
        stratify=y_train,
        random_state=config.RANDOM_STATE,
    )

    base = CatBoostClassifier(
        random_seed=config.RANDOM_STATE, cat_features=cats, **config.CATBOOST_PARAMS
    )
    base.fit(X_fit, y_fit)

    # FrozenEstimator => calibration does not refit the CatBoost model.
    model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    model.fit(X_cal, y_cal)

    probs = model.predict_proba(X_test)[:, 1]
    high_thr, low_thr = tune_thresholds(y_test, probs, **config.TIER_TARGETS)

    return {
        "channel": name,
        "base": base,
        "model": model,
        "feature_cols": list(X_fit.columns),
        "cat_features": cats,
        "high_thr": high_thr,
        "low_thr": low_thr,
        "n_test": int(len(y_test)),
        "auc": float(roc_auc_score(y_test, probs)),
        "pr_auc": float(average_precision_score(y_test, probs)),
    }


def build_artifact(bundles: dict, X_all: pd.DataFrame) -> dict:
    """Assemble the joblib artifact: models + all config the scorer needs.

    Ships the training categorical vocabulary so scoring can snap e.g. "12.0" back
    to "12" (see ``snap_to_vocab``).
    """
    return {
        "bundles": {
            n: {k: b[k] for k in ("model", "feature_cols", "cat_features", "high_thr", "low_thr")}
            for n, b in bundles.items()
        },
        "channel_groups": config.CHANNEL_GROUPS,
        "cat_cols_all": config.CAT_COLS_ALL,
        "model_cat_cols": config.MODEL_CAT_COLS,
        "id_cols": config.ID_COLS,
        "feature_drops": config.FEATURE_DROPS,
        "label_col": config.LABEL_COL,
        "train_vocab": {
            c: sorted(set(map(str, X_all[c].unique())))
            for c in config.MODEL_CAT_COLS
            if c in X_all.columns
        },
        "model_version": config.MODEL_VERSION,
    }


# --- Scoring ----------------------------------------------------------------
def score_frame(artifact: dict, raw: pd.DataFrame, compute_top_feature: bool = True) -> pd.DataFrame:
    """Score a raw feature extract with the artifact's channel models.

    Returns a DataFrame indexed like ``raw`` with:
      predicted_return_proba, risk_tier ("high"/"low"/"none"/"unscored"),
      and (optionally) top_return_feature — the feature that most pushed the
      score up for that row, via CatBoost SHAP values.
    """
    bundles = artifact["bundles"]
    channel_groups = artifact["channel_groups"]
    train_vocab = {c: set(v) for c, v in artifact["train_vocab"].items()}

    feats = prepare_features(
        raw,
        id_cols=artifact["id_cols"],
        feature_drops=artifact.get("feature_drops", []),
        label_col=artifact["label_col"],
        cat_cols_all=artifact["cat_cols_all"],
    )
    for c in artifact["model_cat_cols"]:
        if c in feats.columns:
            feats[c] = snap_to_vocab(feats[c], train_vocab.get(c, set()))

    proba = pd.Series(np.nan, index=feats.index, dtype="float64")
    tier = pd.Series("unscored", index=feats.index, dtype="object")
    top_feat = pd.Series("", index=feats.index, dtype="object")

    for name, values in channel_groups.items():
        b = bundles[name]
        mask = feats["channel_type"].isin(values)
        if not mask.any():
            continue
        missing = [c for c in b["feature_cols"] if c not in feats.columns]
        if missing:
            raise KeyError(f"[{name}] scoring extract missing model features: {missing}")

        Xc = feats.loc[mask, b["feature_cols"]]  # ordered by feature_cols
        p = b["model"].predict_proba(Xc)[:, 1]
        proba.loc[mask] = p
        tier.loc[mask] = np.where(
            p >= b["high_thr"], "high", np.where(p >= b["low_thr"], "low", "none")
        )

        if compute_top_feature:
            base = b["model"].estimator.estimator  # raw CatBoost inside the calibrated wrapper
            pool = Pool(Xc, cat_features=b["cat_features"])
            shap = base.get_feature_importance(pool, type="ShapValues")  # (n, n_feats + 1)
            contribs = shap[:, :-1]  # drop the trailing base-value column
            names = np.array(b["feature_cols"], dtype=object)[contribs.argmax(axis=1)]
            top_feat.loc[mask] = np.where(contribs.max(axis=1) > 0, names, "")

    # a row with no positive push and any "none"/unscored row has no risk driver.
    top_feat[tier.isin(["none", "unscored"])] = ""

    return pd.DataFrame(
        {
            "predicted_return_proba": proba.round(4),
            "risk_tier": tier,
            "top_return_feature": top_feat,
        }
    )
