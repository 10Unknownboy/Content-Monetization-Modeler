"""
_inspect.py — Quick Data Inspection Utility.

Reads the raw YouTube ad-revenue CSV and writes a summary text file
(_data_info.txt) with shape, dtypes, missing values, duplicates,
sample rows, unique categorical values, and descriptive statistics.

Usage:
    cd data_insights
    python _inspect.py
"""

import pandas as pd

# ── Load the raw dataset ────────────────────────────────────────────────────
df = pd.read_csv("data/youtube_ad_revenue_dataset.csv")

# ── Write a comprehensive summary to a text file ───────────────────────────
with open("_data_info.txt", "w") as f:
    # Basic shape information
    f.write(f"Shape: {df.shape}\n")
    f.write(f"Columns: {df.columns.tolist()}\n\n")

    # Data types for each column
    f.write("Dtypes:\n")
    f.write(df.dtypes.to_string() + "\n\n")

    # Count of missing values per column
    f.write("Missing:\n")
    f.write(df.isnull().sum().to_string() + "\n\n")

    # Total number of exact-duplicate rows
    f.write(f"Duplicates: {df.duplicated().sum()}\n\n")

    # Preview of the first 3 rows
    f.write("Head:\n")
    f.write(df.head(3).to_string() + "\n\n")

    # Unique values for each categorical column
    cat = df["category"].unique().tolist()
    dev = df["device"].unique().tolist()
    cty = df["country"].unique().tolist()
    f.write(f"Categories: {cat}\n")
    f.write(f"Devices: {dev}\n")
    f.write(f"Countries: {cty}\n\n")

    # Full descriptive statistics (count, mean, std, min, 25%, 50%, 75%, max)
    f.write("Describe:\n")
    f.write(df.describe().to_string() + "\n")