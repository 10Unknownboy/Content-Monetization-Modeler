"""
Utility module for Content Monetization Modeler.
Provides centralized path configuration, logging, and model I/O helpers.
"""

import os
import logging
import joblib
from pathlib import Path
from dotenv import load_dotenv

# ── Load environment variables ──────────────────────────────────────────────
load_dotenv()

# ── Project root ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Configurable paths (from .env with sensible defaults) ───────────────────
DATA_PATH = PROJECT_ROOT / os.getenv("DATA_PATH", "data/youtube_ad_revenue_dataset.csv")
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_dataset.csv"
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_DIR", "models/")
OUTPUT_DIR = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs/")
EDA_PLOT_DIR = OUTPUT_DIR / "eda_plots"
MODEL_RESULTS_PATH = OUTPUT_DIR / "model_results.json"

# ── Ensure directories exist ────────────────────────────────────────────────
for directory in [MODEL_DIR, OUTPUT_DIR, EDA_PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ── Modern dark theme color palette ─────────────────────────────────────────
COLORS = {
    "bg_primary": "#0B1120",
    "bg_secondary": "#111A2E",
    "bg_card": "#162038",
    "bg_hover": "#1C2A4A",
    "border": "#1E3A5F",
    "text_primary": "#E8ECF4",
    "text_secondary": "#8899B4",
    "text_muted": "#526585",
    "accent_primary": "#6C63FF",
    "accent_secondary": "#00D4AA",
    "accent_warning": "#FFB347",
    "accent_danger": "#FF6B6B",
    "accent_info": "#4ECDC4",
    "gradient_start": "#6C63FF",
    "gradient_end": "#00D4AA",
    "chart_green": "#00D4AA",
    "chart_blue": "#4EA8DE",
    "chart_purple": "#6C63FF",
    "chart_orange": "#FFB347",
    "chart_pink": "#FF6B9D",
    "chart_teal": "#4ECDC4",
}

# Ordered palette for charts
CHART_PALETTE = [
    "#6C63FF", "#00D4AA", "#4EA8DE", "#FFB347",
    "#FF6B9D", "#4ECDC4", "#A78BFA", "#F59E0B",
]

# ── Logger setup ────────────────────────────────────────────────────────────
def get_logger(name):
    """Create a configured logger with console output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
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
    """Serialize a model to the models/ directory using joblib."""
    filepath = MODEL_DIR / filename
    joblib.dump(model, filepath)
    return filepath


def load_model(filename):
    """Load a serialized model from the models/ directory."""
    filepath = MODEL_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return joblib.load(filepath)


def save_artifact(obj, filename):
    """Save any picklable object (scaler, encoder, etc.) to models/ dir."""
    filepath = MODEL_DIR / filename
    joblib.dump(obj, filepath)
    return filepath


def load_artifact(filename):
    """Load any picklable object from models/ dir."""
    filepath = MODEL_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found: {filepath}")
    return joblib.load(filepath)
