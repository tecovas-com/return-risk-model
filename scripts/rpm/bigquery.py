"""BigQuery I/O: run a parameterized ``.sql`` file into a DataFrame and load a
DataFrame back into a warehouse table.

Uses Application Default Credentials. Locally: ``gcloud auth application-default
login``. In a scheduled job: the service account attached to the runner.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from google.cloud import bigquery


def _scalar_params(params: dict | None) -> list[bigquery.ScalarQueryParameter]:
    """Turn a plain {name: value} dict into typed BigQuery scalar parameters."""
    out: list[bigquery.ScalarQueryParameter] = []
    for name, value in (params or {}).items():
        if isinstance(value, bool):
            bq_type = "BOOL"
        elif isinstance(value, int):
            bq_type = "INT64"
        elif isinstance(value, float):
            bq_type = "FLOAT64"
        else:
            bq_type = "STRING"
            value = str(value)
        out.append(bigquery.ScalarQueryParameter(name, bq_type, value))
    return out


def run_sql_file(
    sql_path: str | Path,
    params: dict | None = None,
    project: str | None = None,
    location: str | None = None,
) -> pd.DataFrame:
    """Execute the SQL in ``sql_path`` and return the result as a DataFrame.

    ``params`` are bound as named query parameters (e.g. ``@sample_rows``).
    """
    sql = Path(sql_path).read_text()
    client = bigquery.Client(project=project, location=location)
    job_config = bigquery.QueryJobConfig(query_parameters=_scalar_params(params))
    return client.query(sql, job_config=job_config).result().to_dataframe(
        create_bqstorage_client=True
    )


def load_dataframe(
    df: pd.DataFrame,
    destination_table: str,
    project: str | None = None,
    location: str | None = None,
    write_disposition: str = "WRITE_APPEND",
) -> int:
    """Load ``df`` into ``destination_table`` (project.dataset.table).

    Defaults to append so a scoring history accumulates; pass
    ``WRITE_TRUNCATE`` for a latest-snapshot table. Returns the row count loaded.
    """
    client = bigquery.Client(project=project, location=location)
    job_config = bigquery.LoadJobConfig(
        write_disposition=write_disposition,
        create_disposition="CREATE_IF_NEEDED",
    )
    job = client.load_table_from_dataframe(df, destination_table, job_config=job_config)
    job.result()
    return len(df)
