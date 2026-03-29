# Content Monetization Modeler

> A machine learning pipeline that predicts YouTube ad revenue using regression models, with an interactive Streamlit web application for real-time predictions and visual analytics.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Approach](#approach)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Evaluation](#model-evaluation)
- [Key Insights](#key-insights)
- [License](#license)

---

## Overview

As video creators and media companies increasingly rely on platforms like YouTube for income, predicting potential ad revenue becomes essential for business planning and content strategy. This project builds an end-to-end ML pipeline that estimates YouTube ad revenue for individual videos based on performance metrics and contextual features.

### Business Use Cases

- **Content Strategy Optimization** -- Helps creators determine what type of content yields the highest returns
- **Revenue Forecasting** -- Media companies can predict expected income from future video uploads
- **Creator Support Tools** -- Can be integrated into platforms offering analytics services to YouTubers
- **Ad Campaign Planning** -- Enables advertisers to forecast ROI based on content performance metrics

---

## Problem Statement

As video creators and media companies increasingly rely on platforms like YouTube for income, predicting potential ad revenue becomes essential for business planning and content strategy. This project builds regression models that estimate YouTube ad revenue for individual videos based on various performance and contextual features.

## Business Use Cases

- **Content Strategy Optimization**: Helps creators determine what type of content yields the highest returns.
- **Revenue Forecasting**: Media companies can predict expected income from future video uploads.
- **Creator Support Tools**: Can be integrated into platforms offering analytics services to YouTubers.
- **Ad Campaign Planning**: Enables advertisers to forecast ROI based on content performance metrics.

---

## Approach

The project follows a structured, end-to-end machine learning workflow:

### Step 1 -- Data Preprocessing
- Load and inspect the raw dataset (122,400 rows, 12 columns)
- Remove ~2,400 duplicate records (~2% of data)
- Impute ~5% missing values in `likes`, `comments`, and `watch_time_minutes` using median imputation
- Parse the `date` column into temporal features (`year`, `month`, `day_of_week`, `hour`)
- Label-encode categorical variables (`category`, `device`, `country`)
- Detect outliers using the IQR method (flagged but not removed to preserve data)

### Step 2 -- Feature Engineering
Create 5 derived features capturing engagement and viewing patterns:

| Feature | Formula |
|---|---|
| `engagement_rate` | (likes + comments) / views |
| `like_comment_ratio` | likes / (comments + 1) |
| `watch_ratio` | watch_time / (video_length * views + 1) |
| `views_per_subscriber` | views / (subscribers + 1) |
| `avg_watch_per_view` | watch_time / (views + 1) |

### Step 3 -- Exploratory Data Analysis (EDA)
Generate 12+ visualizations including:
- Feature distributions and correlation heatmaps
- Revenue breakdowns by category, device, and country
- Scatter plots for key feature relationships
- Outlier detection box plots and pair plots
- Target variable distribution analysis

### Step 4 -- Model Building and Evaluation
Train and evaluate 5 regression models with overfitting checks:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- SVR (Support Vector Regressor)
- KNeighbors Regressor

Evaluation includes:
- Train vs Test R-Squared comparison
- 5-fold cross-validation
- Overfitting gap analysis
- Residual plots and feature importance

### Step 5 -- Streamlit App Development
Build a 4-tab interactive web application:
- **Home** -- Project overview and dataset summary
- **EDA Dashboard** -- Interactive charts with filtering
- **Predict Revenue** -- Real-time revenue prediction with gauge visualization
- **Model Insights** -- Performance comparison, overfitting analysis, and generated plots

---

## Features

- Complete data preprocessing pipeline with automated cleaning
- 5 engineered features capturing engagement patterns
- 12+ EDA visualizations with modern dark theme
- 5 regression models with cross-validation and overfitting detection
- Interactive Streamlit app with real-time predictions
- Revenue gauge visualization and percentile context
- Dynamic filtering by category, device, and country
- Model comparison with train/test gap analysis
- Serialized models for production deployment

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Static Visualization | Matplotlib, Seaborn |
| Interactive Visualization | Plotly |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Environment Config | python-dotenv |

---

## Project Structure

```
Content Monetization Modeler/
|-- data/
|   |-- youtube_ad_revenue_dataset.csv   # Raw dataset (122,400 rows)
|   |-- cleaned_dataset.csv             # Processed dataset (generated)
|-- data_insights/
|   |-- _inspect.py                     # Dataset inspection script
|   |-- _data_info.txt                  # Dataset summary output
|-- src/
|   |-- __init__.py                     # Package init
|   |-- utils.py                        # Config, paths, color palette, helpers
|   |-- data_preprocessing.py           # Cleaning, encoding, outlier detection
|   |-- feature_engineering.py          # Derived feature creation
|   |-- eda.py                          # EDA visualization generation
|   |-- model_training.py              # Training, evaluation, cross-validation
|-- models/                             # Serialized models and artifacts (generated)
|-- outputs/
|   |-- eda_plots/                      # EDA plot images (generated)
|   |-- model_results.json              # Model evaluation metrics (generated)
|-- app.py                              # Streamlit web application
|-- main.py                             # Pipeline orchestrator
|-- requirements.txt                    # Python dependencies
|-- .env.example                        # Environment variable template
|-- .gitignore
|-- LICENSE
|-- README.md
```

---

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Step 1 -- Clone the Repository

```bash
git clone <repository-url>
cd "Content Monetization Modeler"
```

### Step 2 -- Create Virtual Environment

```bash
python -m venv venv
```

Activate:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 -- Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 -- Configure Environment

```bash
copy .env.example .env
```

Edit `.env` if you need to customize default paths.

---

## Usage

### Run the Full ML Pipeline

```bash
python main.py
```

This executes the complete workflow:
1. Loads and preprocesses the raw dataset
2. Engineers derived features
3. Generates EDA visualizations (saved to `outputs/eda_plots/`)
4. Trains 5 regression models with cross-validation
5. Evaluates and compares model performance
6. Saves the best model and all artifacts to `models/`

### Launch the Streamlit App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` with 4 tabs:
- **Home** -- Dataset overview and summary statistics
- **EDA Dashboard** -- Interactive Plotly charts with category/device/country filters
- **Predict Revenue** -- Input video metrics for real-time revenue prediction
- **Model Insights** -- Model comparison, overfitting analysis, and generated plots

---

## Dataset

| Property | Value |
|---|---|
| Name | YouTube Monetization Modeler |
| Format | CSV |
| Rows | ~122,000 |
| Source | Synthetic (created for learning purposes) |
| Target | `ad_revenue_usd` |

### Columns

| Column | Description | Type |
|---|---|---|
| `video_id` | Unique video identifier | string |
| `date` | Upload/report date | datetime |
| `views` | View count | int |
| `likes` | Like count | float |
| `comments` | Comment count | float |
| `watch_time_minutes` | Total watch time | float |
| `video_length_minutes` | Video duration | float |
| `subscribers` | Channel subscriber count | int |
| `category` | Video category (6 types) | string |
| `device` | Viewing device (4 types) | string |
| `country` | Viewer country (6 countries) | string |
| `ad_revenue_usd` | Revenue generated (target) | float |

---

## Model Evaluation

### Metrics

| Metric | Description |
|---|---|
| R-Squared (R2) | Proportion of variance explained (higher is better) |
| RMSE | Root Mean Squared Error (lower is better) |
| MAE | Mean Absolute Error (lower is better) |
| CV R2 | 5-fold cross-validation R-Squared |
| Overfit Gap | Train R2 minus Test R2 (lower is better) |

Model results are saved to `outputs/model_results.json` after running the pipeline.

---

## Key Insights

- **Watch Time** is the strongest predictor of ad revenue, confirming that viewer retention drives monetization
- **Engagement Rate** (likes + comments relative to views) shows strong positive correlation with revenue
- **Views** contribute to revenue but the relationship is moderated by engagement quality
- **Subscribers** have a moderate effect on per-video revenue
- **Category, Device, and Country** provide contextual adjustments but are not primary revenue drivers

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
