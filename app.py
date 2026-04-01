"""
app.py — Streamlit Web Application for Content Monetization Modeler.

Provides four interactive tabs:
  1. Home          — Project overview, dataset summary, revenue distribution.
  2. EDA Dashboard — Filterable Plotly charts for exploratory analysis.
  3. Predict Revenue — Input form with real-time model prediction & gauge.
  4. Model Insights — Performance comparison, overfitting analysis, plots.

Uses a modern dark colour palette with indigo/teal accents and the
Plotly "plotly_dark" template for visual consistency.

Usage:
    streamlit run app.py
"""

import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from src.utils import (
    load_model, load_artifact,
    CLEANED_DATA_PATH, MODEL_RESULTS_PATH, EDA_PLOT_DIR,
    COLORS, CHART_PALETTE,
)

# ── Page Config ─────────────────────────────────────────────────────────────
# Must be the first Streamlit command in the script.
st.set_page_config(
    page_title="Content Monetization Modeler",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour constants for Plotly ─────────────────────────────────────────────
# Aliased from the shared COLORS dict for brevity inside chart code.
PLOTLY_TEMPLATE = "plotly_dark"
BG = COLORS["bg_primary"]         # Figure background
CARD = COLORS["bg_secondary"]     # Axes / card background
TXT = COLORS["text_primary"]      # Title, label text
ACCENT = COLORS["accent_primary"]   # Indigo bars / markers
ACCENT2 = COLORS["accent_secondary"]  # Teal secondary series
WARN = COLORS["accent_warning"]    # Threshold lines
DANGER = COLORS["accent_danger"]   # Negative-correlation bars


# ── Cached data loaders ─────────────────────────────────────────────────────

@st.cache_data
def load_dataset():
    """Load the cleaned dataset, stopping the app if it doesn't exist."""
    if CLEANED_DATA_PATH.exists():
        return pd.read_csv(CLEANED_DATA_PATH)
    st.error("Cleaned dataset not found. Run `python main.py` first.")
    st.stop()


@st.cache_data
def load_results():
    """Load model evaluation results JSON (may be None if not yet generated)."""
    if MODEL_RESULTS_PATH.exists():
        with open(MODEL_RESULTS_PATH) as f:
            return json.load(f)
    return None


@st.cache_resource
def load_prediction_artifacts():
    """
    Load the best model, scaler, encoders, and feature names.

    Uses @st.cache_resource because scikit-learn models are not
    hashable and must be cached by identity, not value.
    """
    try:
        model = load_model("best_model.pkl")
        scaler = load_artifact("scaler.pkl")
        encoders = load_artifact("label_encoders.pkl")
        feature_names = load_artifact("feature_names.pkl")
        best_name = load_artifact("best_model_name.pkl")
        return model, scaler, encoders, feature_names, best_name
    except FileNotFoundError as e:
        st.error(f"Model artifacts not found: {e}. Run `python main.py` first.")
        st.stop()


# ── Plotly layout helper ────────────────────────────────────────────────────

def dark_layout(fig, height=None):
    """
    Apply the project's dark theme to any Plotly figure.

    Centralizes all theme-related layout settings so individual chart
    functions only need to call dark_layout(fig) after building.
    """
    layout_args = {
        "template": PLOTLY_TEMPLATE,
        "paper_bgcolor": BG,
        "plot_bgcolor": CARD,
        "font_color": TXT,
        "margin": dict(l=20, r=20, t=40, b=20),
    }
    if height:
        layout_args["height"] = height
    fig.update_layout(**layout_args)
    return fig


# ── Sidebar Navigation ─────────────────────────────────────────────────────

def render_sidebar():
    """Render a clean sidebar radio-button navigation panel."""
    tab = st.sidebar.radio(
        "Navigation",
        ["Home", "EDA Dashboard", "Predict Revenue", "Model Insights"],
        label_visibility="collapsed",
    )
    return tab


# ═══════════════════════════════════════════════════════════════════════════
# Tab 1: Home
# ═══════════════════════════════════════════════════════════════════════════

def render_home(df):
    """Home tab with project overview, key metrics, and dataset summary."""
    st.title("Content Monetization Modeler")
    st.markdown(
        "A machine learning pipeline that predicts YouTube ad revenue based on "
        "video performance metrics, engagement patterns, and contextual features."
    )
    st.markdown("---")

    # ── Key metrics row ─────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Features", f"{df.shape[1]}")
    col3.metric("Avg Revenue", f"${df['ad_revenue_usd'].mean():.2f}")
    col4.metric(
        "Revenue Range",
        f"${df['ad_revenue_usd'].min():.0f} - ${df['ad_revenue_usd'].max():.0f}",
    )
    st.markdown("---")

    # ── Revenue distribution histogram ──────────────────────────────────
    fig = px.histogram(
        df, x="ad_revenue_usd", nbins=60,
        color_discrete_sequence=[ACCENT],
    )
    fig.update_layout(
        title="Revenue Distribution Overview",
        xaxis_title="Ad Revenue (USD)",
        yaxis_title="Count",
    )
    dark_layout(fig, height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Two-column layout: stats table + column info ────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Summary Statistics")
        st.dataframe(
            df.describe().round(2).style.format("{:.2f}"),
            use_container_width=True,
        )

    with col_right:
        st.subheader("Column Information")
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Null": df.isnull().sum().values,
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Sample data preview ─────────────────────────────────────────────
    st.subheader("Sample Data")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# Tab 2: EDA Dashboard
# ═══════════════════════════════════════════════════════════════════════════

def render_eda(df):
    """EDA tab with interactive Plotly charts and category/device/country filters."""
    st.title("Exploratory Data Analysis")

    # Decode label-encoded categoricals for user-friendly display
    try:
        encoders = load_artifact("label_encoders.pkl")
    except FileNotFoundError:
        encoders = {}

    display_df = df.copy()
    for col_name in ["category", "device", "country"]:
        if col_name in display_df.columns and col_name in encoders:
            try:
                display_df[col_name] = encoders[col_name].inverse_transform(
                    display_df[col_name].astype(int)
                )
            except Exception:
                pass  # Gracefully skip if inverse transform fails

    # ── Filter controls ─────────────────────────────────────────────────
    st.markdown("---")
    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        categories = (
            ["All"] + sorted(display_df["category"].unique().tolist())
            if "category" in display_df.columns else ["All"]
        )
        selected_cat = st.selectbox("Category", categories)

    with filter_col2:
        devices = (
            ["All"] + sorted(display_df["device"].unique().tolist())
            if "device" in display_df.columns else ["All"]
        )
        selected_dev = st.selectbox("Device", devices)

    with filter_col3:
        countries = (
            ["All"] + sorted(display_df["country"].unique().tolist())
            if "country" in display_df.columns else ["All"]
        )
        selected_cty = st.selectbox("Country", countries)

    # Apply selected filters
    filtered = display_df.copy()
    if selected_cat != "All":
        filtered = filtered[filtered["category"] == selected_cat]
    if selected_dev != "All":
        filtered = filtered[filtered["device"] == selected_dev]
    if selected_cty != "All":
        filtered = filtered[filtered["country"] == selected_cty]

    st.markdown(f"**Showing {len(filtered):,} records**")
    st.markdown("---")

    # ── Row 1: Revenue histogram + Top correlations bar ─────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Revenue Distribution")
        fig = px.histogram(
            filtered, x="ad_revenue_usd", nbins=50,
            color_discrete_sequence=[ACCENT],
        )
        fig.update_layout(xaxis_title="Ad Revenue (USD)", yaxis_title="Count")
        dark_layout(fig, 400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top Feature Correlations with Revenue")
        numeric_cols = filtered.select_dtypes(include=[np.number]).columns
        exclude = ["is_outlier"]
        numeric_cols = [c for c in numeric_cols if c not in exclude]

        if "ad_revenue_usd" in numeric_cols:
            # Compute and sort correlations with the target
            corr = (
                filtered[numeric_cols].corr()["ad_revenue_usd"]
                .drop("ad_revenue_usd")
                .sort_values(ascending=True)
            )
            fig = go.Figure(go.Bar(
                x=corr.values, y=corr.index, orientation="h",
                marker_color=[ACCENT if v > 0 else DANGER for v in corr.values],
            ))
            fig.update_layout(xaxis_title="Correlation")
            dark_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

    # ── Row 2: Revenue by category + device ─────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        if "category" in filtered.columns:
            st.subheader("Revenue by Category")
            fig = px.box(
                filtered, x="category", y="ad_revenue_usd",
                color="category", color_discrete_sequence=CHART_PALETTE,
            )
            fig.update_layout(showlegend=False)
            dark_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "device" in filtered.columns:
            st.subheader("Revenue by Device")
            fig = px.box(
                filtered, x="device", y="ad_revenue_usd",
                color="device", color_discrete_sequence=CHART_PALETTE,
            )
            fig.update_layout(showlegend=False)
            dark_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Feature scatter + Revenue by country ─────────────────────
    st.markdown("---")
    st.subheader("Feature vs Revenue Relationships")

    scatter_feature = st.selectbox(
        "Select feature for scatter plot",
        ["views", "watch_time_minutes", "likes", "comments",
         "subscribers", "engagement_rate", "video_length_minutes"],
        index=0,
    )
    scatter_col1, scatter_col2 = st.columns(2)

    with scatter_col1:
        if scatter_feature in filtered.columns:
            # Cap sample size for interactive performance
            sample = filtered.sample(min(3000, len(filtered)), random_state=42)
            fig = px.scatter(
                sample, x=scatter_feature, y="ad_revenue_usd",
                color_discrete_sequence=[ACCENT], opacity=0.4,
                title=f"{scatter_feature} vs Revenue",
            )
            dark_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

    with scatter_col2:
        if "country" in filtered.columns:
            st.subheader("Revenue by Country")
            fig = px.box(
                filtered, x="country", y="ad_revenue_usd",
                color="country", color_discrete_sequence=CHART_PALETTE,
            )
            fig.update_layout(showlegend=False)
            dark_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

    # ── Row 4: Full correlation heatmap ─────────────────────────────────
    st.markdown("---")
    st.subheader("Feature Correlation Heatmap")

    numeric_only = filtered[numeric_cols].drop(columns=["is_outlier"], errors="ignore")
    corr_matrix = numeric_only.corr()

    fig = px.imshow(
        corr_matrix, text_auto=".2f",
        color_continuous_scale=["#0B1120", "#6C63FF", "#00D4AA"],
    )
    dark_layout(fig, 600)
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# Tab 3: Predict Revenue
# ═══════════════════════════════════════════════════════════════════════════

def render_predict():
    """Prediction tab — input form, feature engineering, model inference."""
    st.title("Predict Ad Revenue")
    st.markdown(
        "Enter video performance metrics below to get an estimated "
        "ad revenue prediction."
    )

    # Load pre-trained model and transformation artifacts
    model, scaler, encoders, feature_names, best_name = load_prediction_artifacts()
    st.info(f"Using model: **{best_name}**")
    st.markdown("---")

    # ── Input form — three columns of metrics ───────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        views = st.number_input(
            "Views", min_value=0, max_value=1000000, value=10000, step=100,
        )
        likes = st.number_input(
            "Likes", min_value=0, max_value=100000, value=1100, step=10,
        )
        comments = st.number_input(
            "Comments", min_value=0, max_value=50000, value=275, step=5,
        )

    with col2:
        watch_time = st.number_input(
            "Watch Time (minutes)", min_value=0.0,
            max_value=100000.0, value=37500.0, step=100.0,
        )
        video_length = st.number_input(
            "Video Length (minutes)", min_value=0.1,
            max_value=60.0, value=16.0, step=0.5,
        )
        subscribers = st.number_input(
            "Subscribers", min_value=0,
            max_value=10000000, value=500000, step=1000,
        )

    with col3:
        # Populate dropdowns from the fitted label encoder classes
        cat_options = (
            list(encoders["category"].classes_) if "category" in encoders else []
        )
        dev_options = (
            list(encoders["device"].classes_) if "device" in encoders else []
        )
        cty_options = (
            list(encoders["country"].classes_) if "country" in encoders else []
        )

        category = st.selectbox("Category", cat_options, index=0 if cat_options else 0)
        device = st.selectbox("Device", dev_options, index=0 if dev_options else 0)
        country = st.selectbox("Country", cty_options, index=0 if cty_options else 0)

    # ── Temporal feature inputs ─────────────────────────────────────────
    col4, col5 = st.columns(2)
    with col4:
        month = st.slider("Month", 1, 12, 6)
        day_of_week = st.slider("Day of Week (0=Mon)", 0, 6, 3)
    with col5:
        year = st.number_input("Year", 2020, 2030, 2024)
        hour = st.slider("Hour", 0, 23, 12)

    st.markdown("---")

    # ── Predict button ──────────────────────────────────────────────────
    if st.button("Predict Revenue", type="primary", use_container_width=True):
        try:
            # Encode user-selected categoricals to match training encoding
            cat_encoded = (
                encoders["category"].transform([category])[0]
                if "category" in encoders else 0
            )
            dev_encoded = (
                encoders["device"].transform([device])[0]
                if "device" in encoders else 0
            )
            cty_encoded = (
                encoders["country"].transform([country])[0]
                if "country" in encoders else 0
            )

            # Replicate the feature engineering from the training pipeline
            engagement_rate = (likes + comments) / (views + 1)
            like_comment_ratio = likes / (comments + 1)
            watch_ratio = watch_time / (video_length * views + 1)
            views_per_subscriber = views / (subscribers + 1)
            avg_watch_per_view = watch_time / (views + 1)

            # Build a feature map matching the training column order
            feature_map = {
                "views": views,
                "likes": likes,
                "comments": comments,
                "watch_time_minutes": watch_time,
                "video_length_minutes": video_length,
                "subscribers": subscribers,
                "category": cat_encoded,
                "device": dev_encoded,
                "country": cty_encoded,
                "year": year,
                "month": month,
                "day_of_week": day_of_week,
                "hour": hour,
                "engagement_rate": engagement_rate,
                "like_comment_ratio": like_comment_ratio,
                "watch_ratio": watch_ratio,
                "views_per_subscriber": views_per_subscriber,
                "avg_watch_per_view": avg_watch_per_view,
            }

            # Assemble input in the exact feature order the model expects
            input_values = [feature_map.get(f, 0) for f in feature_names]
            input_df = pd.DataFrame([input_values], columns=feature_names)

            # Scale features using the same scaler from training
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]

            # Clamp prediction to the dataset's observed revenue range
            df = load_dataset()
            rev_min = df["ad_revenue_usd"].min()
            rev_max = df["ad_revenue_usd"].max()
            prediction_clamped = float(np.clip(prediction, rev_min, rev_max))

            # ── Display result ──────────────────────────────────────────
            st.markdown("---")
            res_col1, res_col2, res_col3 = st.columns([1, 2, 1])

            with res_col2:
                st.success(f"Estimated Ad Revenue: **${prediction_clamped:.2f}**")

                # Calculate percentile rank within the dataset
                percentile = (df["ad_revenue_usd"] < prediction_clamped).mean() * 100
                percentile = min(percentile, 99.9)  # Cap for realism

                st.markdown(
                    f"This prediction is higher than **{percentile:.1f}%** "
                    f"of all videos in the dataset."
                )

                # Visual gauge indicator
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prediction_clamped,
                    number={"prefix": "$", "font": {"size": 36, "color": TXT}},
                    gauge={
                        "axis": {
                            "range": [rev_min, rev_max],
                            "tickcolor": COLORS["text_secondary"],
                        },
                        "bar": {"color": ACCENT},
                        "bgcolor": CARD,
                        "steps": [
                            {"range": [rev_min, rev_min + (rev_max - rev_min) * 0.33],
                             "color": COLORS["bg_card"]},
                            {"range": [rev_min + (rev_max - rev_min) * 0.33,
                                       rev_min + (rev_max - rev_min) * 0.66],
                             "color": COLORS["bg_hover"]},
                            {"range": [rev_min + (rev_max - rev_min) * 0.66, rev_max],
                             "color": COLORS["border"]},
                        ],
                    },
                    title={"text": "Revenue Gauge", "font": {"color": TXT}},
                ))
                dark_layout(fig, 300)
                st.plotly_chart(fig, use_container_width=True)

                # Show raw prediction if clamping changed it
                if abs(prediction - prediction_clamped) > 0.01:
                    st.caption(
                        f"Raw model output: ${prediction:.2f} "
                        f"(clamped to dataset range ${rev_min:.0f}-${rev_max:.0f})"
                    )

                # Expandable input summary for debugging
                with st.expander("View Input Summary"):
                    summary_df = pd.DataFrame({
                        "Feature": feature_names,
                        "Value": input_values,
                    }).round(4)
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Tab 4: Model Insights
# ═══════════════════════════════════════════════════════════════════════════

def render_insights():
    """Model insights — comparison table, overfitting analysis, and plots."""
    st.title("Model Insights")

    results = load_results()
    if not results:
        st.warning("No model results found. Run `python main.py` first.")
        return

    best_name = results.get("best_model", "")
    metrics = results.get("metrics", {})

    st.markdown(f"**Best Model:** {best_name}")
    st.markdown("---")

    # ── Model comparison table ──────────────────────────────────────────
    st.subheader("Model Performance Comparison")
    comparison_data = []
    for name, m in metrics.items():
        row = {
            "Model": name,
            "Train R2": m.get("train_r2", "N/A"),
            "Test R2": m["r2_score"],
            "Overfit Gap": m.get("overfit_gap", "N/A"),
            "CV R2 Mean": m.get("cv_r2_mean", "N/A"),
            "CV R2 Std": m.get("cv_r2_std", "N/A"),
            "RMSE": m["rmse"],
            "MAE": m["mae"],
            "Best": "Yes" if name == best_name else "",
        }
        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    st.markdown("---")

    # ── Interactive comparison charts ────────────────────────────────────
    col1, col2 = st.columns(2)
    model_names = list(metrics.keys())

    with col1:
        st.subheader("R-Squared Score Comparison")
        r2_values = [metrics[m]["r2_score"] for m in model_names]
        colors = [
            ACCENT if m == best_name else COLORS["chart_blue"]
            for m in model_names
        ]

        fig = go.Figure(go.Bar(
            x=r2_values, y=model_names, orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in r2_values],
            textposition="outside",
            textfont=dict(color=TXT),
        ))
        fig.update_layout(xaxis_title="R-Squared")
        dark_layout(fig, 350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Error Metrics Comparison")
        rmse_values = [metrics[m]["rmse"] for m in model_names]
        mae_values = [metrics[m]["mae"] for m in model_names]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="RMSE", x=model_names, y=rmse_values,
            marker_color=ACCENT,
            text=[f"{v:.2f}" for v in rmse_values],
            textposition="outside", textfont=dict(color=TXT),
        ))
        fig.add_trace(go.Bar(
            name="MAE", x=model_names, y=mae_values,
            marker_color=ACCENT2,
            text=[f"{v:.2f}" for v in mae_values],
            textposition="outside", textfont=dict(color=TXT),
        ))
        fig.update_layout(barmode="group", yaxis_title="Error Value")
        dark_layout(fig, 350)
        st.plotly_chart(fig, use_container_width=True)

    # ── Overfitting analysis charts ─────────────────────────────────────
    if all("train_r2" in metrics[m] for m in model_names):
        st.markdown("---")
        st.subheader("Overfitting Analysis")
        col_ov1, col_ov2 = st.columns(2)

        with col_ov1:
            # Train vs Test R² side-by-side bars
            train_r2 = [metrics[m]["train_r2"] for m in model_names]
            test_r2 = [metrics[m]["r2_score"] for m in model_names]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Train R2", x=model_names, y=train_r2,
                marker_color=ACCENT, textfont=dict(color=TXT),
            ))
            fig.add_trace(go.Bar(
                name="Test R2", x=model_names, y=test_r2,
                marker_color=ACCENT2, textfont=dict(color=TXT),
            ))
            fig.update_layout(
                barmode="group", yaxis_title="R-Squared",
                title="Train vs Test R-Squared",
            )
            dark_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

        with col_ov2:
            # Overfitting gap bars with a 0.05 threshold line
            gaps = [metrics[m].get("overfit_gap", 0) for m in model_names]
            gap_colors = [DANGER if g > 0.05 else ACCENT2 for g in gaps]

            fig = go.Figure(go.Bar(
                x=model_names, y=gaps,
                marker_color=gap_colors,
                text=[f"{g:.4f}" for g in gaps],
                textposition="outside", textfont=dict(color=TXT),
            ))
            fig.add_hline(
                y=0.05, line_dash="dash", line_color=WARN,
                annotation_text="Overfitting threshold (0.05)",
            )
            fig.update_layout(
                yaxis_title="Train - Test Gap",
                title="Overfitting Gap per Model",
            )
            dark_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

    # ── Static EDA plots gallery ────────────────────────────────────────
    st.markdown("---")
    st.subheader("Generated Analysis Plots")

    plot_files = sorted(EDA_PLOT_DIR.glob("*.png"))
    if plot_files:
        # Display plots in a two-column grid
        for i in range(0, len(plot_files), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(plot_files):
                    with col:
                        plot_name = plot_files[idx].stem.replace("_", " ").title()
                        st.markdown(f"**{plot_name}**")
                        st.image(str(plot_files[idx]), use_container_width=True)
    else:
        st.info("No plots generated yet. Run `python main.py` to generate EDA plots.")

    # ── Key insights summary ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Key Insights")
    st.markdown(
        """
        **What drives YouTube ad revenue?**

        Based on the analysis and model feature importances:

        1. **Watch Time** is the strongest predictor of ad revenue. Videos that keep
           viewers engaged for longer generate significantly more ad income.

        2. **Engagement Rate** (likes + comments relative to views) shows a strong
           positive correlation with revenue, indicating that interactive content
           is more profitable.

        3. **Views** contribute to revenue but the relationship is moderated by
           other factors like watch time and engagement quality.

        4. **Subscribers** have a moderate effect — larger channels tend to earn more,
           but the per-video impact depends on engagement.

        5. **Category, Device, and Country** provide contextual adjustments but are
           not primary revenue drivers in this dataset.
        """
    )


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Main Streamlit application — routes to the selected tab."""
    tab = render_sidebar()
    df = load_dataset()

    if tab == "Home":
        render_home(df)
    elif tab == "EDA Dashboard":
        render_eda(df)
    elif tab == "Predict Revenue":
        render_predict()
    elif tab == "Model Insights":
        render_insights()


if __name__ == "__main__":
    main()


