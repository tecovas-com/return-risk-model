"""Return Propensity Model (RPM) library.

Channel-split CatBoost models predicting whether an order line will be returned
or exchanged within 90 days. See the project README for the full workflow.
"""

__all__ = ["config", "features", "bigquery", "artifact", "model"]
