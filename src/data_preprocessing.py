"""
Data Preprocessing module for Content Monetization Modeler.

Handles the first stage of the ML pipeline:
  1. Loading the raw YouTube ad-revenue CSV.
  2. Removing duplicate rows.
  3. Imputing missing values (median for numeric, mode for categorical).
  4. Parsing the date column into temporal features (year, month, etc.).
  5. Label-encoding categorical columns (category, device, country).
  6. Detecting outliers via the IQR method (flagged, not removed).

The cleaned DataFrame and fitted encoders are returned to the orchestrator
so downstream stages can use them without re-loading from disk.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

from src.utils import DATA_PATH, CLEANED_DATA_PATH, get_logger, save_artifact

# Module-level logger — all messages are prefixed with "preprocessing"
logger = get_logger("preprocessing")


# ── 1. Data Loading ─────────────────────────────────────────────────────────
def load_data(filepath=None):
    """
    Load the raw YouTube ad revenue dataset from CSV.

    Args:
        filepath: Optional override for the default DATA_PATH.

    Returns:
        A pandas DataFrame containing the raw data.
    """
    path = filepath or DATA_PATH
    logger.info(f"Loading data from {path}")

    df = pd.read_csv(path)
    logger.info(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# ── 2. Duplicate Removal ───────────────────────────────────────────────────
def remove_duplicates(df):
    """
    Remove exact-duplicate rows and reset the index.

    Duplicates can arise from data-collection glitches or merge operations.
    Logging the count helps surface potential upstream issues.

    Args:
        df: Input DataFrame.

    Returns:
        De-duplicated DataFrame with a contiguous integer index.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"Removed {removed:,} duplicate rows ({removed / before * 100:.1f}%)")
    return df


# ── 3. Missing Value Imputation ────────────────────────────────────────────
def handle_missing_values(df):
    """
    Impute missing values using median for numeric columns and mode for
    categorical columns.

    Median is chosen over mean because the dataset may contain outliers
    (e.g. viral videos) that skew the mean significantly.

    Args:
        df: Input DataFrame (may contain NaN values).

    Returns:
        DataFrame with all NaN values replaced.
    """
    # Identify columns that actually have missing values
    missing_cols = df.columns[df.isnull().any()].tolist()

    if not missing_cols:
        logger.info("No missing values found")
        return df

    logger.info(f"Missing values in: {missing_cols}")

    for col in missing_cols:
        if df[col].dtype in ["float64", "int64"]:
            # Numeric column — use median (robust to outliers)
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  {col}: imputed with median = {median_val:.2f}")
        else:
            # Categorical / object column — use mode (most frequent value)
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"  {col}: imputed with mode = {mode_val}")

    logger.info("All missing values handled")
    return df


# ── 4. Date Parsing ────────────────────────────────────────────────────────
def parse_dates(df):
    """
    Extract temporal features from the 'date' column, then drop it.

    Temporal features allow models to capture seasonality (month, day_of_week)
    and long-term trends (year).  The hour component captures upload-time
    effects on early engagement.

    Args:
        df: DataFrame expected to contain a 'date' column.

    Returns:
        DataFrame with new columns: year, month, day_of_week, hour.
        The original 'date' column is removed.
    """
    if "date" not in df.columns:
        logger.warning("No 'date' column found, skipping date parsing")
        return df

    logger.info("Parsing date column into temporal features")

    # Coerce unparseable dates to NaT rather than raising an exception
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Extract individual temporal components
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek   # 0 = Monday, 6 = Sunday
    df["hour"] = df["date"].dt.hour

    # Drop the original date column — the components carry all the info
    df = df.drop(columns=["date"])

    logger.info("Added: year, month, day_of_week, hour")
    return df


# ── 5. Categorical Encoding ────────────────────────────────────────────────
def encode_categoricals(df):
    """
    Label-encode categorical columns: category, device, country.

    Label encoding is used instead of one-hot encoding for two reasons:
      1. Tree-based models (Decision Tree, Random Forest) handle ordinal
         integers natively and don't need one-hot.
      2. Reduces feature dimensionality — especially important for SVR
         and KNN, which are distance-based.

    The fitted LabelEncoder objects are persisted so the Streamlit app
    can decode predictions back to human-readable labels.

    Args:
        df: DataFrame containing the categorical columns.

    Returns:
        A tuple of (encoded DataFrame, dict of fitted LabelEncoders).
    """
    categorical_cols = ["category", "device", "country"]
    encoders = {}

    logger.info(f"Encoding categorical columns: {categorical_cols}")

    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            # Cast to str first to handle any unexpected numeric values
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            logger.info(f"  {col}: {len(le.classes_)} classes -> {list(le.classes_)}")

    # Persist encoders for use by the prediction UI and EDA decoding
    save_artifact(encoders, "label_encoders.pkl")
    logger.info("Encoders saved to models/label_encoders.pkl")

    return df, encoders


# ── 6. Outlier Detection (IQR) ─────────────────────────────────────────────
def detect_outliers_iqr(df, columns=None):
    """
    Detect outliers using the Interquartile Range (IQR) method.

    A value is considered an outlier if it falls below Q1 - 1.5*IQR or
    above Q3 + 1.5*IQR.  An 'is_outlier' boolean column is added to the
    DataFrame.  Outliers are flagged but NOT removed — this preserves
    the full dataset for training while allowing downstream stages to
    filter or weight outliers as needed.

    Args:
        df     : Input DataFrame.
        columns: Optional list of column names to check.  If None,
                 all numeric columns are used (excluding encoded
                 categoricals and temporal features).

    Returns:
        DataFrame with an additional 'is_outlier' column.
    """
    if columns is None:
        # Auto-detect numeric columns, excluding those that are
        # inherently discrete identifiers or temporal features.
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = [
            "category", "device", "country",
            "year", "month", "day_of_week", "hour",
            "is_outlier",
        ]
        columns = [c for c in columns if c not in exclude]

    logger.info(f"Detecting IQR outliers in: {columns}")

    # Composite mask — True if ANY column flags the row as an outlier
    outlier_mask = pd.Series(False, index=df.index)

    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr   # Lower fence
        upper = q3 + 1.5 * iqr   # Upper fence

        col_outliers = (df[col] < lower) | (df[col] > upper)
        count = col_outliers.sum()

        if count > 0:
            logger.info(f"  {col}: {count:,} outliers ({count / len(df) * 100:.2f}%)")

        # Combine with the running mask using logical OR
        outlier_mask = outlier_mask | col_outliers

    df["is_outlier"] = outlier_mask
    total_outliers = outlier_mask.sum()
    logger.info(
        f"Total rows flagged as outliers: {total_outliers:,} "
        f"({total_outliers / len(df) * 100:.2f}%)"
    )
    return df


# ── Full Pipeline ───────────────────────────────────────────────────────────
def run_preprocessing(filepath=None):
    """
    Execute the full preprocessing pipeline in order:
      Load -> Deduplicate -> Impute -> Parse dates -> Encode -> Outlier detection -> Save.

    Args:
        filepath: Optional override for the raw data CSV path.

    Returns:
        A tuple of (cleaned DataFrame, dict of fitted LabelEncoders).
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA PREPROCESSING PIPELINE")
    logger.info("=" * 60)

    # Run each step sequentially — each function returns a DataFrame
    df = load_data(filepath)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = parse_dates(df)
    df, encoders = encode_categoricals(df)
    df = detect_outliers_iqr(df)

    # Drop the video_id column — it's a unique identifier with no
    # predictive value and would cause data leakage if left in.
    if "video_id" in df.columns:
        df = df.drop(columns=["video_id"])
        logger.info("Dropped 'video_id' column (non-predictive)")

    # Persist the cleaned dataset so the Streamlit app can load it
    # directly without re-running the pipeline.
    df.to_csv(CLEANED_DATA_PATH, index=False)
    logger.info(f"Cleaned dataset saved: {CLEANED_DATA_PATH}")
    logger.info(f"Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    logger.info("PREPROCESSING COMPLETE")
    logger.info("=" * 60)

    return df, encoders