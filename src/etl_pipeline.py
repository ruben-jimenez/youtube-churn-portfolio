# src/etl_pipeline.py
"""
ETL / feature engineering helpers for the YouTube churn pipeline.

Functions:
- load_raw: carga CSV raw (simple helper)
- basic_feature_engineering: limpia y crea features a partir del raw
- get_feature_columns: lista las features por defecto para el modelo
- save_processed: guarda el CSV procesado
"""

from typing import List
import os
import pandas as pd
import numpy as np


def load_raw(path: str) -> pd.DataFrame:
    """
    Load a raw CSV into a DataFrame. Returns empty DF if file not found.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw file not found: {path}")
    df = pd.read_csv(path)
    return df


def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning and feature engineering.

    Expected input columns (at least one of):
    - 'date' (YYYY-MM-DD) OR 'retrieved_at'
    - numeric columns like: views, likes, comments, averageViewDuration,
      estimatedMinutesWatched, subscribersGained, subscribersLost, impressions, impressionClickThroughRate

    Outputs:
    - normalized date column ('date' as datetime)
    - derived numeric features and rolling windows
    - target column 'churn_flag' as a proxy (1 if net subscribers < 0)
    """
    df = df.copy()

    # Ensure date column
    if "date" not in df.columns and "retrieved_at" in df.columns:
        df["date"] = pd.to_datetime(df["retrieved_at"], errors="coerce")
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        # fallback: create index-based dates if none present
        df["date"] = pd.to_datetime(df.index, unit="D", origin="1970-01-01")

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure numeric columns exist
    numeric_cols = {
        "views": 0,
        "likes": 0,
        "comments": 0,
        "averageViewDuration": 0,
        "estimatedMinutesWatched": 0,
        "subscribersGained": 0,
        "subscribersLost": 0,
        "impressions": 0,
        "impressionClickThroughRate": 0,
    }
    for col, default in numeric_cols.items():
        if col not in df.columns:
            df[col] = default
        # coerce to numeric safely
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Derived columns
    df["subscribers_net"] = df["subscribersGained"] - df["subscribersLost"]

    # Avoid division by zero for averageViewDuration
    df["views_per_minute"] = df["views"] / df["averageViewDuration"].replace({0: np.nan})
    df["views_per_minute"] = df["views_per_minute"].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Engagement = (likes + comments) / views
    df["engagement"] = (df["likes"] + df["comments"]) / df["views"].replace({0: np.nan})
    df["engagement"] = df["engagement"].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Rolling features (7-day window)
    df["views_7d_mean"] = df["views"].rolling(window=7, min_periods=1).mean()
    df["subs_net_7d_sum"] = df["subscribers_net"].rolling(window=7, min_periods=1).sum()
    df["impressions_7d_mean"] = df["impressions"].rolling(window=7, min_periods=1).mean()

    # Lag features
    df["views_lag_1"] = df["views"].shift(1).fillna(0)
    df["subs_net_lag_1"] = df["subscribers_net"].shift(1).fillna(0)

    # Temporal features
    df["day_of_week"] = df["date"].dt.dayofweek  # 0 = Monday
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # Target: proxy churn flag (1 if net subscribers that day is negative)
    df["churn_flag"] = (df["subscribers_net"] < 0).astype(int)

    # Fill any remaining NaNs with 0 (safe for modeling)
    df = df.fillna(0)

    return df


def get_feature_columns() -> List[str]:
    """
    Returns a sensible default list of feature column names to use for modeling.
    You can modify this list later if you experiment with different features.
    """
    return [
        "views",
        "likes",
        "comments",
        "averageViewDuration",
        "estimatedMinutesWatched",
        "impressions",
        "impressionClickThroughRate",
        "views_7d_mean",
        "subs_net_7d_sum",
        "impressions_7d_mean",
        "views_lag_1",
        "subs_net_lag_1",
        "day_of_week",
        "day_of_month",
        "is_weekend",
        "engagement",
        "views_per_minute",
    ]


def save_processed(df: pd.DataFrame, out_dir: str, filename: str) -> str:
    """
    Save processed DataFrame to CSV. Returns the written path.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    return path
