"""
Data Preprocessing module for Content Monetization Modeler.
Handles: loading, duplicate removal, missing value imputation,
date parsing, categorical encoding, and outlier detection.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.utils import DATA_PATH, CLEANED_DATA_PATH, get_logger, save_artifact

logger = get_logger("preprocessing")


def load_data(filepath=None):
    """Load the raw YouTube ad revenue dataset."""
    path = filepath or DATA_PATH
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def remove_duplicates(df):
    """Remove duplicate rows and log the count removed."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"Removed {removed:,} duplicate rows ({removed/before*100:.1f}%)")
    return df


def handle_missing_values(df):
    """
    Impute missing values using median for numeric columns.
    Columns with missing data: likes, comments, watch_time_minutes.
    """
    missing_cols = df.columns[df.isnull().any()].tolist()
    if not missing_cols:
        logger.info("No missing values found")
        return df

    logger.info(f"Missing values in: {missing_cols}")
    for col in missing_cols:
        if df[col].dtype in ["float64", "int64"]:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  {col}: imputed with median = {median_val:.2f}")
        else:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"  {col}: imputed with mode = {mode_val}")

    logger.info("All missing values handled")
    return df


def parse_dates(df):
    """Extract temporal features from the date column."""
    if "date" not in df.columns:
        logger.warning("No 'date' column found, skipping date parsing")
        return df

    logger.info("Parsing date column into temporal features")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["hour"] = df["date"].dt.hour
    df = df.drop(columns=["date"])
    logger.info("Added: year, month, day_of_week, hour")
    return df


def encode_categoricals(df):
    """
    Label-encode categorical columns: category, device, country.
    Returns the transformed DataFrame and a dict of fitted encoders.
    """
    categorical_cols = ["category", "device", "country"]
    encoders = {}

    logger.info(f"Encoding categorical columns: {categorical_cols}")
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            logger.info(f"  {col}: {len(le.classes_)} classes -> {list(le.classes_)}")

    save_artifact(encoders, "label_encoders.pkl")
    logger.info("Encoders saved to models/label_encoders.pkl")
    return df, encoders


def detect_outliers_iqr(df, columns=None):
    """
    Detect outliers using the IQR method.
    Adds an 'is_outlier' column flagging rows with any outlier.
    Outliers are flagged but NOT removed (to preserve data).
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = ["category", "device", "country", "year", "month",
                    "day_of_week", "hour", "is_outlier"]
        columns = [c for c in columns if c not in exclude]

    logger.info(f"Detecting IQR outliers in: {columns}")
    outlier_mask = pd.Series(False, index=df.index)

    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        col_outliers = (df[col] < lower) | (df[col] > upper)
        count = col_outliers.sum()
        if count > 0:
            logger.info(f"  {col}: {count:,} outliers ({count/len(df)*100:.2f}%)")
        outlier_mask = outlier_mask | col_outliers

    df["is_outlier"] = outlier_mask
    total_outliers = outlier_mask.sum()
    logger.info(
        f"Total rows flagged as outliers: {total_outliers:,} ({total_outliers/len(df)*100:.2f}%)"
    )
    return df


def run_preprocessing(filepath=None):
    """
    Execute the full preprocessing pipeline:
    Load -> Deduplicate -> Impute -> Parse dates -> Encode -> Outlier detection -> Save.
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA PREPROCESSING PIPELINE")
    logger.info("=" * 60)

    df = load_data(filepath)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = parse_dates(df)
    df, encoders = encode_categoricals(df)
    df = detect_outliers_iqr(df)

    if "video_id" in df.columns:
        df = df.drop(columns=["video_id"])
        logger.info("Dropped 'video_id' column (non-predictive)")

    df.to_csv(CLEANED_DATA_PATH, index=False)
    logger.info(f"Cleaned dataset saved: {CLEANED_DATA_PATH}")
    logger.info(f"Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 60)

    return df, encoders
