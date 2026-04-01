"""
Utility module for Content Monetization Modeler.
Provides centralized path configuration, logging, and model I/O helpers.

This module is imported by every other module in the project, so it
intentionally has zero intra-project imports to avoid circular dependencies.
"""

import os
import logging
import joblib
from pathlib import Path
from dotenv import load_dotenv

# ── Load environment variables ──────────────────────────────────────────────
# Reads .env at the project root so paths like DATA_PATH can be overridden
# without touching source code (useful for CI, Docker, and team setups).
load_dotenv()

# ── Project root ────────────────────────────────────────────────────────────
# Resolve the project root relative to this file's location (src/utils.py).
# .parent → src/   .parent.parent → project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Configurable paths (from .env with sensible defaults) ───────────────────
# DATA_PATH          : Raw CSV input file.
# CLEANED_DATA_PATH  : Output of the preprocessing stage.
# MODEL_DIR          : Directory for serialized models & artifacts.
# OUTPUT_DIR         : General outputs (plots, results JSON).
# EDA_PLOT_DIR       : Subdirectory specifically for EDA chart images.
# MODEL_RESULTS_PATH : JSON file that stores all model evaluation metrics.
DATA_PATH = PROJECT_ROOT / os.getenv("DATA_PATH", "data/youtube_ad_revenue_dataset.csv")
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_dataset.csv"
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_DIR", "models/")
OUTPUT_DIR = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs/")
EDA_PLOT_DIR = OUTPUT_DIR / "eda_plots"
MODEL_RESULTS_PATH = OUTPUT_DIR / "model_results.json"

# ── Ensure directories exist ────────────────────────────────────────────────
# Create output directories on import so downstream code never has to worry
# about missing folders when saving files.
for directory in [MODEL_DIR, OUTPUT_DIR, EDA_PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ── Modern dark theme color palette ─────────────────────────────────────────
# A carefully curated set of colors used across matplotlib, seaborn, and
# Plotly charts as well as the Streamlit custom CSS.  The palette follows a
# dark-mode design language with indigo (#6C63FF) as the primary accent and
# teal (#00D4AA) as the secondary accent.
COLORS = {
    # Background layers (darkest → lightest)
    "bg_primary": "#0B1120",      # Main page / figure background
    "bg_secondary": "#111A2E",    # Axes / card background
    "bg_card": "#162038",         # Elevated card surfaces
    "bg_hover": "#1C2A4A",        # Hover / active state background

    # Borders / dividers
    "border": "#1E3A5F",

    # Text hierarchy
    "text_primary": "#E8ECF4",    # Headings, labels
    "text_secondary": "#8899B4",  # Tick labels, captions
    "text_muted": "#526585",      # Placeholder / disabled text

    # Accent colors for data visualization and UI elements
    "accent_primary": "#6C63FF",    # Indigo — primary brand color
    "accent_secondary": "#00D4AA",  # Teal — secondary highlight
    "accent_warning": "#FFB347",    # Amber — warnings, thresholds
    "accent_danger": "#FF6B6B",     # Red — errors, negative values
    "accent_info": "#4ECDC4",       # Cyan — informational badges

    # Gradient endpoints for hero banners / gauge fills
    "gradient_start": "#6C63FF",
    "gradient_end": "#00D4AA",

    # Named chart series colors for quick reference
    "chart_green": "#00D4AA",
    "chart_blue": "#4EA8DE",
    "chart_purple": "#6C63FF",
    "chart_orange": "#FFB347",
    "chart_pink": "#FF6B9D",
    "chart_teal": "#4ECDC4",
}

# Ordered palette for multi-series charts (up to 8 distinct series).
CHART_PALETTE = [
    "#6C63FF", "#00D4AA", "#4EA8DE", "#FFB347",
    "#FF6B9D", "#4ECDC4", "#A78BFA", "#F59E0B",
]


# ── Logger setup ────────────────────────────────────────────────────────────
def get_logger(name):
    """
    Create a configured logger with console output.

    Uses a check on existing handlers to avoid duplicate log lines when
    the same logger name is requested more than once (e.g. during testing
    or interactive REPL sessions).

    Args:
        name: Logger namespace (typically the module name).

    Returns:
        A logging.Logger instance writing INFO+ messages to stderr.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)

        # Stream handler directs output to the console (stderr)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s — %(levelname)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


# ── Model I/O ───────────────────────────────────────────────────────────────
def save_model(model, filename):
    """
    Serialize a trained model to the models/ directory using joblib.

    Joblib is preferred over pickle for scikit-learn estimators because it
    handles large NumPy arrays more efficiently.

    Args:
        model   : A fitted scikit-learn estimator.
        filename: Target filename (e.g. "best_model.pkl").

    Returns:
        The full Path to the saved file.
    """
    filepath = MODEL_DIR / filename
    joblib.dump(model, filepath)
    return filepath


def load_model(filename):
    """
    Load a serialized model from the models/ directory.

    Args:
        filename: Name of the .pkl file to load.

    Returns:
        The deserialized scikit-learn estimator.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    filepath = MODEL_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return joblib.load(filepath)


def save_artifact(obj, filename):
    """
    Save any picklable object (scaler, encoder list, feature names, etc.)
    to the models/ directory for later retrieval.

    Args:
        obj     : The Python object to persist.
        filename: Target filename (e.g. "scaler.pkl").

    Returns:
        The full Path to the saved file.
    """
    filepath = MODEL_DIR / filename
    joblib.dump(obj, filepath)
    return filepath


def load_artifact(filename):
    """
    Load any picklable object previously saved via save_artifact().

    Args:
        filename: Name of the .pkl file to load.

    Returns:
        The deserialized Python object.

    Raises:
        FileNotFoundError: If the artifact file does not exist.
    """
    filepath = MODEL_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found: {filepath}")
    return joblib.load(filepath)
















