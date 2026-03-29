"""
Feature Engineering module for Content Monetization Modeler.
Creates derived features that capture engagement patterns and viewing behavior.
"""

import pandas as pd
import numpy as np
from src.utils import get_logger

logger = get_logger("feature_engineering")


def create_engagement_rate(df):
    """Engagement rate = (likes + comments) / views."""
    df["engagement_rate"] = (df["likes"] + df["comments"]) / (df["views"] + 1)
    logger.info("Created: engagement_rate = (likes + comments) / views")
    return df


def create_like_comment_ratio(df):
    """Like-to-comment ratio = likes / (comments + 1)."""
    df["like_comment_ratio"] = df["likes"] / (df["comments"] + 1)
    logger.info("Created: like_comment_ratio = likes / (comments + 1)")
    return df


def create_watch_ratio(df):
    """Watch ratio = watch_time_minutes / (video_length_minutes * views + 1)."""
    df["watch_ratio"] = df["watch_time_minutes"] / (
        df["video_length_minutes"] * df["views"] + 1
    )
    logger.info(
        "Created: watch_ratio = watch_time_minutes / (video_length_minutes * views + 1)"
    )
    return df


def create_views_per_subscriber(df):
    """Views per subscriber = views / (subscribers + 1)."""
    df["views_per_subscriber"] = df["views"] / (df["subscribers"] + 1)
    logger.info("Created: views_per_subscriber = views / (subscribers + 1)")
    return df


def create_avg_watch_per_view(df):
    """Average watch time per view = watch_time_minutes / (views + 1)."""
    df["avg_watch_per_view"] = df["watch_time_minutes"] / (df["views"] + 1)
    logger.info("Created: avg_watch_per_view = watch_time_minutes / (views + 1)")
    return df


def run_feature_engineering(df):
    """
    Execute the full feature engineering pipeline.
    Applies all derived feature transformations.
    """
    logger.info("=" * 60)
    logger.info("STARTING FEATURE ENGINEERING")
    logger.info("=" * 60)

    df = create_engagement_rate(df)
    df = create_like_comment_ratio(df)
    df = create_watch_ratio(df)
    df = create_views_per_subscriber(df)
    df = create_avg_watch_per_view(df)

    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        logger.info(f"Replacing {inf_count} infinite values with 0")
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    new_features = [
        "engagement_rate", "like_comment_ratio", "watch_ratio",
        "views_per_subscriber", "avg_watch_per_view",
    ]
    logger.info(f"Feature engineering complete — {len(new_features)} new features added")
    logger.info(f"Total features: {df.shape[1]}")
    logger.info("=" * 60)

    return df
