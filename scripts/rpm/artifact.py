"""Save and load the model artifact, with optional GCS mirroring.

The artifact is a single joblib dict holding both channel models plus all the
config the scoring job needs to reproduce training-time cleaning:

    {
      "bundles": {channel: {model, feature_cols, cat_features, high_thr, low_thr}},
      "channel_groups", "cat_cols_all", "model_cat_cols", "id_cols",
      "feature_drops", "label_col", "train_vocab", "model_version",
    }
"""

from __future__ import annotations

from pathlib import Path

import joblib


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    bucket, _, blob = uri[len("gs://"):].partition("/")
    return bucket, blob


def save_artifact(artifact: dict, path: str | Path, gcs_uri: str | None = None) -> Path:
    """Write the artifact locally and, if ``gcs_uri`` is given, upload it too."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    if gcs_uri:
        from google.cloud import storage

        bucket_name, blob_name = _split_gcs_uri(gcs_uri)
        storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(str(path))
    return path


def load_artifact(path: str | Path, gcs_uri: str | None = None) -> dict:
    """Load the artifact, fetching from GCS first when ``gcs_uri`` is given."""
    path = Path(path)
    if gcs_uri:
        from google.cloud import storage

        bucket_name, blob_name = _split_gcs_uri(gcs_uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(str(path))
    return joblib.load(path)
