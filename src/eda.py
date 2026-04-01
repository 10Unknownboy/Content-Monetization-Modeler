"""
Exploratory Data Analysis module for Content Monetization Modeler.

Generates and saves 9 visualizations to outputs/eda_plots/ using a dark
theme with indigo/teal accents.

Charts: 01-Distributions, 02-Correlation, 03-Category, 04-Device,
05-Country, 06-Scatter, 07-Outliers, 08-Pairplot, 09-Revenue dist.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils import EDA_PLOT_DIR, COLORS, CHART_PALETTE, get_logger

logger = get_logger("eda")

# ── Global dark-theme styling for all matplotlib figures ────────────────────
plt.rcParams.update({
    "figure.facecolor": COLORS["bg_primary"],
    "axes.facecolor": COLORS["bg_secondary"],
    "axes.edgecolor": COLORS["border"],
    "axes.labelcolor": COLORS["text_primary"],
    "text.color": COLORS["text_primary"],
    "xtick.color": COLORS["text_secondary"],
    "ytick.color": COLORS["text_secondary"],
    "grid.color": COLORS["border"],
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": COLORS["bg_primary"],
    "font.size": 10,
})
sns.set_palette(CHART_PALETTE)


def _save_plot(fig, filename):
    """Save figure to EDA plots directory and close to free memory."""
    path = EDA_PLOT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {filename}")


# ── Chart 01: Feature Distributions ────────────────────────────────────────
def plot_distributions(df):
    """Histogram grid for all continuous numeric columns."""
    logger.info("Plotting distributions...")

    # Exclude discrete/flag columns that don't benefit from histograms
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ["is_outlier", "year", "month", "day_of_week", "hour"]
    numeric_cols = [c for c in numeric_cols if c not in exclude]

    # Layout: 3 columns, dynamic rows
    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        color = CHART_PALETTE[i % len(CHART_PALETTE)]
        axes[i].hist(df[col].dropna(), bins=40, color=color,
                     alpha=0.85, edgecolor=COLORS["bg_primary"])
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("")

    # Hide unused subplot slots
    for j in range(len(numeric_cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_plot(fig, "01_distributions.png")


# ── Chart 02: Correlation Heatmap ──────────────────────────────────────────
def plot_correlation_heatmap(df):
    """Lower-triangle Pearson correlation heatmap for numeric features."""
    logger.info("Plotting correlation heatmap...")

    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.drop(columns=[c for c in ["is_outlier"] if c in numeric_df.columns])

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(14, 10))

    # Mask upper triangle to avoid redundant information
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(260, 160, s=80, l=55, as_cmap=True)

    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, ax=ax,
                linewidths=0.5, linecolor=COLORS["bg_primary"],
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()
    _save_plot(fig, "02_correlation_heatmap.png")


# ── Chart 03: Revenue by Category ─────────────────────────────────────────
def plot_revenue_by_category(df, encoders=None):
    """Box plot of ad revenue grouped by video category."""
    logger.info("Plotting revenue by category...")
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = df.copy()

    # Decode integers back to human-readable labels if encoders available
    if encoders and "category" in encoders:
        plot_df["category"] = encoders["category"].inverse_transform(
            plot_df["category"].astype(int))

    sns.boxplot(data=plot_df, x="category", y="ad_revenue_usd", ax=ax,
                hue="category", palette=CHART_PALETTE, fliersize=2, legend=False)
    ax.set_title("Ad Revenue by Category", fontsize=14, fontweight="bold")
    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Ad Revenue (USD)", fontsize=11)
    plt.xticks(rotation=30)
    fig.tight_layout()
    _save_plot(fig, "03_revenue_by_category.png")


# ── Chart 04: Revenue by Device ───────────────────────────────────────────
def plot_revenue_by_device(df, encoders=None):
    """Box plot of ad revenue grouped by device type."""
    logger.info("Plotting revenue by device...")
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_df = df.copy()

    if encoders and "device" in encoders:
        plot_df["device"] = encoders["device"].inverse_transform(
            plot_df["device"].astype(int))

    sns.boxplot(data=plot_df, x="device", y="ad_revenue_usd", ax=ax,
                hue="device", palette=CHART_PALETTE, fliersize=2, legend=False)
    ax.set_title("Ad Revenue by Device", fontsize=14, fontweight="bold")
    ax.set_xlabel("Device", fontsize=11)
    ax.set_ylabel("Ad Revenue (USD)", fontsize=11)
    fig.tight_layout()
    _save_plot(fig, "04_revenue_by_device.png")


# ── Chart 05: Revenue by Country ──────────────────────────────────────────
def plot_revenue_by_country(df, encoders=None):
    """Box plot of ad revenue grouped by country."""
    logger.info("Plotting revenue by country...")
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_df = df.copy()

    if encoders and "country" in encoders:
        plot_df["country"] = encoders["country"].inverse_transform(
            plot_df["country"].astype(int))

    sns.boxplot(data=plot_df, x="country", y="ad_revenue_usd", ax=ax,
                hue="country", palette=CHART_PALETTE, fliersize=2, legend=False)
    ax.set_title("Ad Revenue by Country", fontsize=14, fontweight="bold")
    ax.set_xlabel("Country", fontsize=11)
    ax.set_ylabel("Ad Revenue (USD)", fontsize=11)
    fig.tight_layout()
    _save_plot(fig, "05_revenue_by_country.png")


# ── Chart 06: Scatter Relationships ────────────────────────────────────────
def plot_scatter_relationships(df):
    """Scatter plots: views, watch_time, engagement_rate vs revenue."""
    logger.info("Plotting scatter relationships...")

    scatter_pairs = [
        ("views", "ad_revenue_usd", "Views vs Revenue"),
        ("watch_time_minutes", "ad_revenue_usd", "Watch Time vs Revenue"),
        ("engagement_rate", "ad_revenue_usd", "Engagement Rate vs Revenue"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (x, y, title) in enumerate(scatter_pairs):
        if x in df.columns:
            # Subsample for visual clarity and file size
            sample = df.sample(min(5000, len(df)), random_state=42)
            color = CHART_PALETTE[i % len(CHART_PALETTE)]
            axes[i].scatter(sample[x], sample[y], alpha=0.3, s=8,
                           color=color, edgecolors="none")
            axes[i].set_title(title, fontsize=12, fontweight="bold")
            axes[i].set_xlabel(x, fontsize=10)
            axes[i].set_ylabel(y, fontsize=10)

    fig.suptitle("Key Feature vs Revenue Relationships",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_plot(fig, "06_scatter_relationships.png")


# ── Chart 07: Outlier Box Plots ────────────────────────────────────────────
def plot_outlier_boxplots(df):
    """Box plots for key numeric features to visualize outlier spread."""
    logger.info("Plotting outlier box plots...")

    cols = ["views", "likes", "comments", "watch_time_minutes",
            "subscribers", "ad_revenue_usd"]
    cols = [c for c in cols if c in df.columns]

    fig, axes = plt.subplots(1, len(cols), figsize=(3.5 * len(cols), 5))
    for i, col in enumerate(cols):
        color = CHART_PALETTE[i % len(CHART_PALETTE)]
        axes[i].boxplot(df[col].dropna(), patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.7),
                       medianprops=dict(color=COLORS["text_primary"], linewidth=2),
                       whiskerprops=dict(color=COLORS["text_secondary"]),
                       capprops=dict(color=COLORS["text_secondary"]),
                       flierprops=dict(marker="o", markersize=2,
                                      markerfacecolor=COLORS["text_secondary"]))
        axes[i].set_title(col, fontsize=10, fontweight="bold")

    fig.suptitle("Outlier Detection (Box Plots)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_plot(fig, "07_outlier_boxplots.png")


# ── Chart 08: Pair Plot ────────────────────────────────────────────────────
def plot_pairplot(df):
    """Pair plot of top 5 features most correlated with ad_revenue_usd."""
    logger.info("Plotting pair plot (top correlated features)...")

    numeric_df = df.select_dtypes(include=[np.number])
    exclude = ["is_outlier", "year", "month", "day_of_week", "hour"]
    numeric_df = numeric_df.drop(columns=[c for c in exclude if c in numeric_df.columns])

    # Select top-5 correlated features (excluding target itself at index 0)
    if "ad_revenue_usd" in numeric_df.columns:
        corr_with_target = numeric_df.corr()["ad_revenue_usd"].abs().sort_values(ascending=False)
        top_features = corr_with_target.index[1:6].tolist()
        plot_cols = top_features + ["ad_revenue_usd"]
    else:
        plot_cols = numeric_df.columns[:6].tolist()

    # Subsample — pair plots are expensive to render
    sample = df[plot_cols].sample(min(3000, len(df)), random_state=42)
    g = sns.pairplot(sample, diag_kind="hist",
                     plot_kws={"alpha": 0.3, "s": 8, "color": COLORS["accent_primary"]},
                     diag_kws={"color": COLORS["accent_primary"], "alpha": 0.7})
    g.figure.suptitle("Pair Plot — Top Correlated Features",
                      fontsize=14, fontweight="bold", y=1.02)
    _save_plot(g.figure, "08_pairplot.png")


# ── Chart 09: Revenue Distribution ─────────────────────────────────────────
def plot_revenue_distribution(df):
    """Detailed distribution of the target variable with statistics."""
    logger.info("Plotting target variable distribution...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Histogram + KDE overlay
    axes[0].hist(df["ad_revenue_usd"], bins=50, color=COLORS["accent_primary"],
                alpha=0.85, edgecolor=COLORS["bg_primary"], density=True)
    df["ad_revenue_usd"].plot.kde(ax=axes[0], color=COLORS["accent_secondary"], linewidth=2)
    axes[0].set_title("Ad Revenue Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Ad Revenue (USD)")

    # Overlay summary statistics text box
    stats_text = (
        f"Mean: ${df['ad_revenue_usd'].mean():.2f}\n"
        f"Median: ${df['ad_revenue_usd'].median():.2f}\n"
        f"Std: ${df['ad_revenue_usd'].std():.2f}\n"
        f"Skew: {df['ad_revenue_usd'].skew():.3f}"
    )
    axes[0].text(0.72, 0.95, stats_text, transform=axes[0].transAxes,
                fontsize=9, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor=COLORS["bg_card"], alpha=0.9))

    # Right: Sorted revenue curve
    sorted_vals = np.sort(df["ad_revenue_usd"].values)
    axes[1].plot(sorted_vals, color=COLORS["accent_secondary"], linewidth=1.5)
    axes[1].set_title("Sorted Revenue Values", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Index (sorted)")
    axes[1].set_ylabel("Ad Revenue (USD)")

    fig.tight_layout()
    _save_plot(fig, "09_revenue_distribution.png")


# ── Full Pipeline ───────────────────────────────────────────────────────────
def run_eda(df, encoders=None):
    """Execute the full EDA pipeline and save all 9 plots to disk."""
    logger.info("=" * 60)
    logger.info("STARTING EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 60)

    plot_distributions(df)
    plot_correlation_heatmap(df)
    plot_revenue_by_category(df, encoders)
    plot_revenue_by_device(df, encoders)
    plot_revenue_by_country(df, encoders)
    plot_scatter_relationships(df)
    plot_outlier_boxplots(df)
    plot_pairplot(df)
    plot_revenue_distribution(df)

    logger.info(f"All EDA plots saved to: {EDA_PLOT_DIR}")
    logger.info("EDA COMPLETE")
    logger.info("=" * 60)

