# src/ingestion.py
"""
YouTube ingestion helpers.
Supports:
 - public snapshot via API KEY (YouTube Data API v3)
 - per-day timeseries via OAuth + YouTube Analytics API
Saves/returns pandas.DataFrame objects.
"""

import os
import json
import logging
from datetime import datetime
import pandas as pd

from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials

# Scopes required for YouTube Analytics + Data read
SCOPES = [
    "https://www.googleapis.com/auth/yt-analytics.readonly",
    "https://www.googleapis.com/auth/youtube.readonly",
]

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def fetch_channel_stats_public(api_key: str, channel_id: str) -> pd.DataFrame:
    """
    Fetch a public snapshot for a channel using YouTube Data API v3 and an API key.
    Returns a 1-row DataFrame with basic stats.
    """
    if not api_key:
        raise ValueError("api_key is required for fetch_channel_stats_public()")

    yt = build("youtube", "v3", developerKey=api_key)
    res = yt.channels().list(part="statistics,snippet", id=channel_id).execute()

    items = res.get("items", [])
    if not items:
        raise RuntimeError("Channel not found or API response empty.")

    item = items[0]
    stats = item.get("statistics", {})
    snippet = item.get("snippet", {})

    row = {
        "retrieved_at": datetime.utcnow().isoformat(),
        "channel_id": channel_id,
        "title": snippet.get("title"),
        "subscribers": int(stats.get("subscriberCount", 0)),
        "views_total": int(stats.get("viewCount", 0)),
        "video_count": int(stats.get("videoCount", 0)),
    }
    return pd.DataFrame([row])


def get_oauth_credentials(oauth_json_path: str, token_path: str = "configs/token.json") -> Credentials:
    """
    Obtain credentials for YouTube Analytics via OAuth.
    - oauth_json_path: path to client_secrets.json (OAuth client)
    - token_path: where to store the cached token (created after first consent)
    Returns google.oauth2.credentials.Credentials
    """
    creds = None
    if os.path.exists(token_path):
        try:
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        except Exception:
            creds = None

    if not creds or not creds.valid:
        if not os.path.exists(oauth_json_path):
            raise FileNotFoundError(f"OAuth client file not found at {oauth_json_path}")
        flow = InstalledAppFlow.from_client_secrets_file(oauth_json_path, SCOPES)
        # This will open a browser or ask to follow a link in console
        creds = flow.run_console()
        # persist token
        with open(token_path, "w") as f:
            f.write(creds.to_json())
        logger.info("Saved OAuth token to %s", token_path)

    return creds


def fetch_youtube_analytics(creds: Credentials, channel_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Query YouTube Analytics API for daily metrics between start_date and end_date (YYYY-MM-DD).
    Returns a DataFrame with a 'date' column and metric columns.
    """
    if not creds:
        raise ValueError("Valid credentials are required (use get_oauth_credentials).")

    yt_analytics = build("youtubeAnalytics", "v2", credentials=creds)

    # example metrics - adjust if needed
    metrics = "views,likes,comments,averageViewDuration,estimatedMinutesWatched,subscribersGained,subscribersLost,impressions,impressionClickThroughRate"
    dimensions = "day"

    request = yt_analytics.reports().query(
        ids=f"channel=={channel_id}",
        startDate=start_date,
        endDate=end_date,
        metrics=metrics,
        dimensions=dimensions,
        sort="day",
    )

    res = request.execute()
    headers = [h["name"] for h in res.get("columnHeaders", [])] if res.get("columnHeaders") else []
    rows = res.get("rows", []) or []

    if not headers:
        # return empty DF with date column as fallback
        return pd.DataFrame(columns=["date"])

    df = pd.DataFrame(rows, columns=headers)
    # rename 'day' -> 'date'
    if "day" in df.columns:
        df = df.rename(columns={"day": "date"})
    # convert numeric columns
    for col in df.columns:
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    # ensure date dtype
    df["date"] = pd.to_datetime(df["date"])
    return df


def save_raw(df: pd.DataFrame, out_dir: str, filename: str) -> str:
    """
    Save DataFrame as CSV under out_dir/filename. Returns the written path.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    logger.info("Saved raw data to %s (rows=%d)", path, len(df))
    return path
