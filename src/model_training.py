"""
Model Training module for Content Monetization Modeler.

Trains 5 regression models, evaluates them on train/test splits, performs
5-fold cross-validation to check for overfitting, and persists the best
model along with diagnostic visualizations.

Models:
  1. Linear Regression      — Baseline linear model
  2. Decision Tree Regressor — Non-linear, interpretable, depth-capped
  3. Random Forest Regressor — Ensemble of trees, best generalization
  4. SVR (linear kernel)     — Margin-based regression
  5. KNeighbors Regressor    — Distance-based local regression
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless rendering
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.utils import (
    get_logger, save_model, save_artifact,
    MODEL_RESULTS_PATH, EDA_PLOT_DIR, COLORS, CHART_PALETTE,
)

logger = get_logger("model_training")

# ── Model definitions ───────────────────────────────────────────────────────
# Hyperparameters are intentionally moderate to avoid overfitting while
# still capturing the dominant signal in the data.
MODELS = {
    "Linear Regression": LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(
        random_state=42, max_depth=10,  # Cap depth to prevent memorization
    ),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=100, random_state=42,
        max_depth=12,   # Slightly deeper than single tree for ensemble averaging
        n_jobs=-1,      # Parallelize across all CPU cores
    ),
    "SVR": SVR(kernel="linear", C=1.0),
    "KNeighbors Regressor": KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
}


# ── Data Preparation ───────────────────────────────────────────────────────
def prepare_data(df):
    """
    Split data into train/test sets and standardize features.

    StandardScaler is used because SVR and KNN are distance-based models
    that are sensitive to feature scales.  Tree-based models are invariant
    to scaling, but a single scaler simplifies the pipeline.

    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    logger.info("Preparing data for modeling...")

    target = "ad_revenue_usd"
    drop_cols = [c for c in [target, "is_outlier"] if c in df.columns]

    X = df.drop(columns=drop_cols)
    y = df[target]
    feature_names = X.columns.tolist()

    logger.info(f"Features ({len(feature_names)}): {feature_names}")
    logger.info(f"Target: {target}")

    # 80/20 train-test split with a fixed seed for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42,
    )
    logger.info(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

    # Fit scaler on training data only to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_names, index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_names, index=X_test.index,
    )

    # Persist scaler and feature order for the Streamlit prediction UI
    save_artifact(scaler, "scaler.pkl")
    save_artifact(feature_names, "feature_names.pkl")
    logger.info("Scaler and feature names saved")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


# ── Evaluation Helpers ─────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    """Compute R², RMSE, and MAE on the test set."""
    y_pred = model.predict(X_test)
    return {
        "r2_score": round(r2_score(y_test, y_pred), 6),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
    }


def evaluate_train_score(model, X_train, y_train):
    """Compute R² on training data to detect overfitting."""
    y_pred_train = model.predict(X_train)
    return round(r2_score(y_train, y_pred_train), 6)


def run_cross_validation(model, X_train, y_train, cv=5):
    """
    Run k-fold cross-validation and return (mean_R², std_R²).

    For SVR, a subsample of 5000 rows is used because SVR's O(n²)
    training complexity makes full CV prohibitively slow.
    """
    if isinstance(model, SVR) and len(X_train) > 5000:
        sample_idx = np.random.RandomState(42).choice(
            len(X_train), size=5000, replace=False,
        )
        X_cv = X_train.iloc[sample_idx]
        y_cv = y_train.iloc[sample_idx]
    else:
        X_cv = X_train
        y_cv = y_train

    scores = cross_val_score(model, X_cv, y_cv, cv=cv, scoring="r2", n_jobs=-1)
    return round(scores.mean(), 6), round(scores.std(), 6)


# ── Training Loop ──────────────────────────────────────────────────────────
def train_all_models(X_train, X_test, y_train, y_test):
    """
    Train all 5 models, evaluate train/test performance, and run CV.

    Returns:
        results       : dict mapping model name → metrics dict
        trained_models: dict mapping model name → fitted estimator
    """
    logger.info("-" * 50)
    logger.info("Training 5 regression models...")
    logger.info("-" * 50)

    results = {}
    trained_models = {}

    for name, model in MODELS.items():
        logger.info(f"\n  Training: {name}...")

        # SVR is O(n²) — subsample large datasets for tractability
        if name == "SVR" and len(X_train) > 5000:
            logger.info(f"    Subsampling to 5,000 rows for SVR (speed)")
            sample_idx = np.random.RandomState(42).choice(
                len(X_train), size=5000, replace=False,
            )
            model.fit(X_train.iloc[sample_idx], y_train.iloc[sample_idx])
        else:
            model.fit(X_train, y_train)

        # Evaluate on held-out test set
        test_metrics = evaluate_model(model, X_test, y_test)

        # Evaluate on training set to compute overfitting gap
        train_r2 = evaluate_train_score(model, X_train, y_train)

        # Cross-validation for generalization estimate
        cv_mean, cv_std = run_cross_validation(model, X_train, y_train)

        # Gap = Train R² - Test R²; large gaps signal overfitting
        overfit_gap = round(train_r2 - test_metrics["r2_score"], 6)

        results[name] = {
            **test_metrics,
            "train_r2": train_r2,
            "cv_r2_mean": cv_mean,
            "cv_r2_std": cv_std,
            "overfit_gap": overfit_gap,
        }
        trained_models[name] = model

        logger.info(
            f"    Train R²: {train_r2:.4f} | Test R²: {test_metrics['r2_score']:.4f} | "
            f"Gap: {overfit_gap:.4f} | CV R²: {cv_mean:.4f} +/- {cv_std:.4f}"
        )
        logger.info(
            f"    RMSE: {test_metrics['rmse']:.4f} | MAE: {test_metrics['mae']:.4f}"
        )

        # Flag potential overfitting when the gap exceeds 5%
        if overfit_gap > 0.05:
            logger.warning(f"    !! Potential overfitting detected (gap > 0.05)")

    return results, trained_models


# ── Visualization: Model Comparison ────────────────────────────────────────
def plot_model_comparison(results):
    """Three-panel bar chart comparing R², RMSE, and MAE across models."""
    logger.info("Plotting model comparison...")

    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_primary"],
        "axes.facecolor": COLORS["bg_secondary"],
        "axes.edgecolor": COLORS["border"],
        "axes.labelcolor": COLORS["text_primary"],
        "text.color": COLORS["text_primary"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
    })

    model_names = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Train vs Test R²
    train_r2 = [results[m]["train_r2"] for m in model_names]
    test_r2 = [results[m]["r2_score"] for m in model_names]
    y_pos = np.arange(len(model_names))
    axes[0].barh(y_pos + 0.15, train_r2, 0.3, label="Train R2",
                color=COLORS["accent_primary"], alpha=0.8)
    axes[0].barh(y_pos - 0.15, test_r2, 0.3, label="Test R2",
                color=COLORS["accent_secondary"], alpha=0.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(model_names)
    axes[0].set_title("Train vs Test R-Squared", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)

    # Panel 2: RMSE with value annotations
    rmse_vals = [results[m]["rmse"] for m in model_names]
    bars = axes[1].barh(model_names, rmse_vals, color=CHART_PALETTE[:len(model_names)])
    axes[1].set_title("Root Mean Squared Error", fontsize=12, fontweight="bold")
    for bar, val in zip(bars, rmse_vals):
        axes[1].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=9, color=COLORS["text_primary"])

    # Panel 3: MAE with value annotations
    mae_vals = [results[m]["mae"] for m in model_names]
    bars = axes[2].barh(model_names, mae_vals, color=CHART_PALETTE[:len(model_names)])
    axes[2].set_title("Mean Absolute Error", fontsize=12, fontweight="bold")
    for bar, val in zip(bars, mae_vals):
        axes[2].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=9, color=COLORS["text_primary"])

    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = EDA_PLOT_DIR / "10_model_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: 10_model_comparison.png")


# ── Visualization: Residual Plots ──────────────────────────────────────────
def plot_residuals(trained_models, X_test, y_test):
    """Residual scatter plots (predicted vs residual) for all models."""
    logger.info("Plotting residuals...")

    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_primary"],
        "axes.facecolor": COLORS["bg_secondary"],
        "text.color": COLORS["text_primary"],
        "axes.labelcolor": COLORS["text_primary"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
    })

    n_models = len(trained_models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    for i, (name, model) in enumerate(trained_models.items()):
        y_pred = model.predict(X_test)
        residuals = y_test - y_pred
        color = CHART_PALETTE[i % len(CHART_PALETTE)]

        axes[i].scatter(y_pred, residuals, alpha=0.2, s=5, color=color)
        # Zero line — residuals should scatter around this
        axes[i].axhline(y=0, color=COLORS["text_primary"], linewidth=1, linestyle="--")
        axes[i].set_title(name, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Residuals")

    fig.suptitle("Residual Plots", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = EDA_PLOT_DIR / "11_residual_plots.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: 11_residual_plots.png")


# ── Visualization: Feature Importance ──────────────────────────────────────
def plot_feature_importance(trained_models, feature_names):
    """Horizontal bar chart of feature importances for tree-based models."""
    logger.info("Plotting feature importance...")

    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_primary"],
        "axes.facecolor": COLORS["bg_secondary"],
        "text.color": COLORS["text_primary"],
        "axes.labelcolor": COLORS["text_primary"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
    })

    # Only tree-based models expose feature_importances_
    tree_models = {
        name: model for name, model in trained_models.items()
        if hasattr(model, "feature_importances_")
    }

    if not tree_models:
        logger.info("  No tree-based models found, skipping")
        return

    fig, axes = plt.subplots(1, len(tree_models), figsize=(8 * len(tree_models), 8))
    if len(tree_models) == 1:
        axes = [axes]

    for i, (name, model) in enumerate(tree_models.items()):
        importances = model.feature_importances_
        sorted_idx = np.argsort(importances)
        sorted_features = [feature_names[j] for j in sorted_idx]
        sorted_importances = importances[sorted_idx]

        axes[i].barh(sorted_features, sorted_importances,
                    color=COLORS["accent_primary"], alpha=0.85)
        axes[i].set_title(f"{name}\nFeature Importance",
                         fontsize=12, fontweight="bold")
        axes[i].set_xlabel("Importance")

    fig.tight_layout()
    path = EDA_PLOT_DIR / "12_feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: 12_feature_importance.png")


# ── Visualization: Overfitting Analysis ────────────────────────────────────
def plot_overfitting_analysis(results):
    """Two-panel chart: Train vs Test R² bars and CV scores with error bars."""
    logger.info("Plotting overfitting analysis...")

    plt.rcParams.update({
        "figure.facecolor": COLORS["bg_primary"],
        "axes.facecolor": COLORS["bg_secondary"],
        "text.color": COLORS["text_primary"],
        "axes.labelcolor": COLORS["text_primary"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
    })

    model_names = list(results.keys())
    train_r2 = [results[m]["train_r2"] for m in model_names]
    test_r2 = [results[m]["r2_score"] for m in model_names]
    cv_r2 = [results[m]["cv_r2_mean"] for m in model_names]
    cv_std = [results[m]["cv_r2_std"] for m in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(model_names))
    width = 0.35

    # Left: Train vs Test R² side-by-side bars
    axes[0].bar(x - width / 2, train_r2, width, label="Train R2",
               color=COLORS["accent_primary"], alpha=0.8)
    axes[0].bar(x + width / 2, test_r2, width, label="Test R2",
               color=COLORS["accent_secondary"], alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=30, ha="right", fontsize=9)
    axes[0].set_ylabel("R-Squared Score")
    axes[0].set_title("Overfitting Check: Train vs Test R2",
                     fontsize=12, fontweight="bold")
    axes[0].legend()
    axes[0].set_ylim(0.85, 1.0)

    # Right: CV scores with std deviation error bars
    axes[1].bar(x, cv_r2, width, yerr=cv_std, capsize=5,
               color=COLORS["accent_primary"], alpha=0.8,
               error_kw={"ecolor": COLORS["accent_warning"], "linewidth": 2})
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=30, ha="right", fontsize=9)
    axes[1].set_ylabel("R-Squared Score")
    axes[1].set_title("5-Fold Cross-Validation R2 Scores",
                     fontsize=12, fontweight="bold")
    axes[1].set_ylim(0.85, 1.0)

    fig.suptitle("Overfitting Analysis", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = EDA_PLOT_DIR / "13_overfitting_analysis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: 13_overfitting_analysis.png")


# ── Full Pipeline ───────────────────────────────────────────────────────────
def run_model_training(df):
    """
    Execute the full model training pipeline:
      Prepare -> Train -> Evaluate -> Cross-validate -> Visualize -> Save.

    Selects the best model by test-set R², persists it, and generates
    four diagnostic plot files.

    Args:
        df: Cleaned, feature-engineered DataFrame.

    Returns:
        dict of model evaluation results.
    """
    logger.info("=" * 60)
    logger.info("STARTING MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    # Split and scale data
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)

    # Train all models with cross-validation and overfitting checks
    results, trained_models = train_all_models(X_train, X_test, y_train, y_test)

    # Select the best model by highest test R²
    best_name = max(results, key=lambda k: results[k]["r2_score"])
    best_model = trained_models[best_name]
    logger.info(f"\nBest model: {best_name} (R2 = {results[best_name]['r2_score']:.4f})")

    # Persist the best model and its name for the prediction UI
    save_model(best_model, "best_model.pkl")
    save_artifact(best_name, "best_model_name.pkl")
    logger.info(f"Best model saved to models/best_model.pkl")

    # Save all trained models individually for later comparison
    for name, model in trained_models.items():
        safe_name = name.lower().replace(" ", "_")
        save_model(model, f"{safe_name}.pkl")

    # Write results JSON consumed by the Streamlit Model Insights tab
    results_output = {"best_model": best_name, "metrics": results}
    with open(MODEL_RESULTS_PATH, "w") as f:
        json.dump(results_output, f, indent=2)
    logger.info(f"Results saved to {MODEL_RESULTS_PATH}")

    # Generate all diagnostic visualizations
    plot_model_comparison(results)
    plot_residuals(trained_models, X_test, y_test)
    plot_feature_importance(trained_models, feature_names)
    plot_overfitting_analysis(results)

    # Print a formatted summary table to the console
    logger.info("\n" + "=" * 70)
    logger.info("MODEL EVALUATION SUMMARY")
    logger.info("=" * 70)
    logger.info(
        f"{'Model':<28} {'Train R2':>10} {'Test R2':>10} {'Gap':>8} "
        f"{'CV R2':>12} {'RMSE':>10} {'MAE':>10}"
    )
    logger.info("-" * 90)
    for name, metrics in results.items():
        marker = " << BEST" if name == best_name else ""
        logger.info(
            f"{name:<28} {metrics['train_r2']:>10.4f} {metrics['r2_score']:>10.4f} "
            f"{metrics['overfit_gap']:>8.4f} {metrics['cv_r2_mean']:>6.4f}+/-{metrics['cv_r2_std']:.4f} "
            f"{metrics['rmse']:>10.4f} {metrics['mae']:>10.4f}{marker}"
        )
    logger.info("=" * 70)

    return results


