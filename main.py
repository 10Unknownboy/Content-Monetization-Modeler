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
from src.data_preprocessing import run_preprocessing
from src.feature_engineering import run_feature_engineering
from src.eda import run_eda
from src.model_training import run_model_training
from src.utils import get_logger

logger = get_logger("main")


def main():
    """Execute the complete Content Monetization Modeler pipeline."""
    start = time.time()

    logger.info("=" * 70)
    logger.info("   CONTENT MONETIZATION MODELER — FULL PIPELINE")
    logger.info("=" * 70)

    try:
        # Step 1: Data Preprocessing
        logger.info("\n[STEP 1/4] Data Preprocessing")
        df, encoders = run_preprocessing()

        # Step 2: Feature Engineering
        logger.info("\n[STEP 2/4] Feature Engineering")
        df = run_feature_engineering(df)

        # Step 3: Exploratory Data Analysis
        logger.info("\n[STEP 3/4] Exploratory Data Analysis")
        run_eda(df, encoders)

        # Step 4: Model Training & Evaluation
        logger.info("\n[STEP 4/4] Model Training & Evaluation")
        results = run_model_training(df)

        elapsed = time.time() - start
        logger.info("\n" + "=" * 70)
        logger.info(f"   PIPELINE COMPLETE — Total time: {elapsed:.1f}s")
        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
