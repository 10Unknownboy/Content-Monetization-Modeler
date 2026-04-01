"""
main.py — Content Monetization Modeler Pipeline Orchestrator.

Runs the full ML pipeline:
  1. Data Preprocessing (clean, encode, detect outliers)
  2. Feature Engineering (derived engagement features)
  3. Exploratory Data Analysis (generate visualizations)
  4. Model Training & Evaluation (5 regression models)

Usage:
    python main.py
"""

import sys
import time

# Import each pipeline stage from the src package
from src.data_preprocessing import run_preprocessing
from src.feature_engineering import run_feature_engineering
from src.eda import run_eda
from src.model_training import run_model_training
from src.utils import get_logger

# Initialize a module-level logger for the orchestrator
logger = get_logger("main")


def main():
    """Execute the complete Content Monetization Modeler pipeline."""

    # Record start time to measure total pipeline duration
    start = time.time()

    # Print a banner to clearly mark the beginning of a pipeline run
    logger.info("=" * 70)
    logger.info("   CONTENT MONETIZATION MODELER — FULL PIPELINE")
    logger.info("=" * 70)

    try:
        # ── Step 1: Data Preprocessing ──────────────────────────────────
        # Loads raw CSV, removes duplicates, imputes missing values,
        # parses dates into temporal features, encodes categoricals,
        # and flags outliers via IQR.
        logger.info("\n[STEP 1/4] Data Preprocessing")
        df, encoders = run_preprocessing()

        # ── Step 2: Feature Engineering ─────────────────────────────────
        # Creates derived metrics (engagement rate, like/comment ratio,
        # watch ratio, views per subscriber, avg watch per view).
        logger.info("\n[STEP 2/4] Feature Engineering")
        df = run_feature_engineering(df)

        # ── Step 3: Exploratory Data Analysis ───────────────────────────
        # Generates and saves 9+ matplotlib/seaborn plots to
        # outputs/eda_plots/ for visual exploration of the dataset.
        logger.info("\n[STEP 3/4] Exploratory Data Analysis")
        run_eda(df, encoders)

        # ── Step 4: Model Training & Evaluation ────────────────────────
        # Trains 5 regression models, evaluates on train/test sets,
        # runs 5-fold cross-validation, checks for overfitting,
        # and persists the best model as a .pkl artifact.
        logger.info("\n[STEP 4/4] Model Training & Evaluation")
        results = run_model_training(df)

        # Calculate and report total elapsed time
        elapsed = time.time() - start
        logger.info("\n" + "=" * 70)
        logger.info(f"   PIPELINE COMPLETE — Total time: {elapsed:.1f}s")
        logger.info("=" * 70)

    except Exception as e:
        # Catch any unhandled exception, log the traceback, and exit
        # with a non-zero status code so CI/CD pipelines detect failure.
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


# Standard Python entry point guard — ensures main() only runs when
# this script is executed directly, not when imported as a module.
if __name__ == "__main__":
    main()







