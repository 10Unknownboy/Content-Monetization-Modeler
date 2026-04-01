"""
Feature Engineering module for Content Monetization Modeler.

Creates derived features that capture engagement patterns and viewing
behaviour.  These features help models learn non-linear relationships
that raw columns alone cannot express (e.g. how engagement quality
relative to total views affects ad revenue).

All new features use "+1" denominators to avoid division-by-zero errors
on rows where views, comments, or subscribers are zero.
"""

import pandas as pd
import numpy as np

from src.utils import get_logger

# Module-level logger — all messages prefixed with "feature_engineering"
logger = get_logger("feature_engineering")


# ── Individual Feature Creators ─────────────────────────────────────────────

def create_engagement_rate(df):
    """
    Engagement rate = (likes + comments) / (views + 1).

    Measures overall audience interaction intensity per view.
    Higher values indicate content that provokes reactions.

    Args:
        df: DataFrame with 'likes', 'comments', and 'views' columns.

    Returns:
        DataFrame with the new 'engagement_rate' column.
    """
    df["engagement_rate"] = (df["likes"] + df["comments"]) / (df["views"] + 1)
    logger.info("Created: engagement_rate = (likes + comments) / views")
    return df


def create_like_comment_ratio(df):
    """
    Like-to-comment ratio = likes / (comments + 1).

    Captures the balance between passive appreciation (likes) and active
    discussion (comments).  A very high ratio suggests "crowd-pleasers";
    a low ratio indicates polarising or discussion-heavy content.

    Args:
        df: DataFrame with 'likes' and 'comments' columns.

    Returns:
        DataFrame with the new 'like_comment_ratio' column.
    """
    df["like_comment_ratio"] = df["likes"] / (df["comments"] + 1)
    logger.info("Created: like_comment_ratio = likes / (comments + 1)")
    return df


def create_watch_ratio(df):
    """
    Watch ratio = watch_time_minutes / (video_length_minutes * views + 1).

    Estimates average view completion across all viewers.  Values close to
    1.0 suggest most viewers watch the entire video; values << 1 indicate
    early drop-off.

    Args:
        df: DataFrame with 'watch_time_minutes', 'video_length_minutes',
            and 'views' columns.

    Returns:
        DataFrame with the new 'watch_ratio' column.
    """
    df["watch_ratio"] = df["watch_time_minutes"] / (
        df["video_length_minutes"] * df["views"] + 1
    )
    logger.info(
        "Created: watch_ratio = watch_time_minutes / (video_length_minutes * views + 1)"
    )
    return df


def create_views_per_subscriber(df):
    """
    Views per subscriber = views / (subscribers + 1).

    Indicates how much reach a video achieves beyond the existing
    subscriber base.  Values > 1 suggest the video attracted external
    traffic (e.g. search, recommendations).

    Args:
        df: DataFrame with 'views' and 'subscribers' columns.

    Returns:
        DataFrame with the new 'views_per_subscriber' column.
    """
    df["views_per_subscriber"] = df["views"] / (df["subscribers"] + 1)
    logger.info("Created: views_per_subscriber = views / (subscribers + 1)")
    return df


def create_avg_watch_per_view(df):
    """
    Average watch time per view = watch_time_minutes / (views + 1).

    Gives a per-viewer retention metric.  Longer average watch times
    lead to more mid-roll ad impressions and thus higher revenue.

    Args:
        df: DataFrame with 'watch_time_minutes' and 'views' columns.

    Returns:
        DataFrame with the new 'avg_watch_per_view' column.
    """
    df["avg_watch_per_view"] = df["watch_time_minutes"] / (df["views"] + 1)
    logger.info("Created: avg_watch_per_view = watch_time_minutes / (views + 1)")
    return df


# ── Full Pipeline ───────────────────────────────────────────────────────────

def run_feature_engineering(df):
    """
    Execute the full feature engineering pipeline.

    Steps:
      1. Create all five derived features.
      2. Replace any infinite values (from edge-case divisions) with 0.
      3. Log a summary of the new feature set.

    Args:
        df: Cleaned DataFrame from the preprocessing stage.

    Returns:
        DataFrame augmented with the five new feature columns.
    """
    logger.info("=" * 60)
    logger.info("STARTING FEATURE ENGINEERING")
    logger.info("=" * 60)

    # Apply each feature transformation in sequence
    df = create_engagement_rate(df)
    df = create_like_comment_ratio(df)
    df = create_watch_ratio(df)
    df = create_views_per_subscriber(df)
    df = create_avg_watch_per_view(df)

    # Safety check: replace any inf/-inf values that may have slipped
    # through despite the "+1" denominators (e.g. due to upstream NaN).
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        logger.info(f"Replacing {inf_count} infinite values with 0")
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Summary of what was created
    new_features = [
        "engagement_rate",
        "like_comment_ratio",
        "watch_ratio",
        "views_per_subscriber",
        "avg_watch_per_view",
    ]
    logger.info(f"Feature engineering complete — {len(new_features)} new features added")
    logger.info(f"Total features: {df.shape[1]}")
    logger.info("=" * 60)

    return df






