from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Project 2 — Predictive Maintenance Showcase",
    page_icon="⚙️",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs" / "day2"
MODEL_PATH = OUTPUTS_DIR / "hist_gradient_boosting.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
ERROR_ANALYSIS_PATH = OUTPUTS_DIR / "error_analysis_by_machine.csv"
FEATURE_IMP_PATH = OUTPUTS_DIR / "feature_importance.csv"

@st.cache_resource
def load_model(path: Path):
    if path.exists():
        return joblib.load(path)
    return None


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


st.sidebar.title("Controls")

threshold = st.sidebar.slider(
    "Decision Threshold (HistGradientBoosting)",
    min_value=0.05,
    max_value=0.95,
    value=0.90,
    step=0.05,
    help="Tuned operating point for HistGradientBoosting is 0.90 (F1 = 0.80).",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Scope & Boundaries:** Educational / non-diagnostic reference pipeline "
    "built on synthetic Azure PdM benchmark data. Re-validate thresholds and "
    "feature baselines on target hardware before any operational rollout."
)

st.title("⚙️ Manufacturing Predictive Maintenance")
st.caption(
    "Interactive showcase for **HistGradientBoosting** (recommended) vs. "
    "**Random Forest** on Azure PdM telemetry & failure logs."
)

comparison_df = load_csv(COMPARISON_PATH)
metrics_data = load_json(METRICS_PATH)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Recommended Model", "HistGradientBoosting")
col2.metric("HGB ROC-AUC", "0.9839")
col3.metric("HGB F1 @ 0.90", "0.80", "+0.05 vs RF")
col4.metric("Selected Threshold", f"{threshold:.2f}")

if comparison_df is not None:
    with st.expander("View full model comparison table (`model_comparison.csv`)"):
        st.dataframe(comparison_df, use_container_width=True)

st.markdown("---")

tab_sim, tab_err, tab_plots = st.tabs(
    ["🎛️ Threshold & Inference", "🔍 Error Analysis by Machine", "📈 Curves & Features"]
)

with tab_sim:
    st.subheader("Live Prediction Simulator")
    model = load_model(MODEL_PATH)

    if model is None:
        st.warning(
            f"Saved model not found at `{MODEL_PATH.relative_to(BASE_DIR)}`. "
            "Export your trained `HistGradientBoosting` pipeline with "
            "`joblib.dump(model, 'outputs/day2/hist_gradient_boosting.joblib')` "
            "to enable live scoring."
        )
        demo_prob = st.number_input(
            "Sample failure probability (fallback preview)",
            min_value=0.0,
            max_value=1.0,
            value=0.72,
            step=0.01,
        )
        pred_label = "FAILURE ALERT (1)" if demo_prob >= threshold else "NORMAL (0)"
        st.info(f"At threshold **{threshold:.2f}**, probability **{demo_prob:.2f}** → **{pred_label}**")
    else:
        st.success(f"Loaded model from `{MODEL_PATH.name}`")
        uploaded = st.file_uploader(
            "Upload feature CSV matching training columns to score rows",
            type=["csv"],
        )
        if uploaded is not None:
            input_df = pd.read_csv(uploaded)
            st.write("Preview of uploaded rows:", input_df.head())

            try:
                probs = model.predict_proba(input_df)[:, 1]
                preds = (probs >= threshold).astype(int)

                result_df = input_df.copy()
                result_df["failure_probability"] = np.round(probs, 4)
                result_df["predicted_failure"] = preds

                flagged = int(preds.sum())
                st.metric("Flagged Rows at Current Threshold", f"{flagged} / {len(result_df)}")
                st.dataframe(result_df, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not score uploaded file: {exc}")

with tab_err:
    st.subheader("Per-Machine Error Analysis")
    err_df = load_csv(ERROR_ANALYSIS_PATH)

    if err_df is None:
        st.warning(
            f"`{ERROR_ANALYSIS_PATH.relative_to(BASE_DIR)}` not found. "
            "Run `./run_pipeline.sh` to generate Day 2 error analysis artifacts."
        )
    else:
        id_col = next((c for c in err_df.columns if c.lower() == "machineid"), None)
        if id_col:
            selected_ids = st.multiselect(
                "Filter by machineID (leave empty for all)",
                options=sorted(err_df[id_col].unique().tolist()),
            )
            display_df = err_df[err_df[id_col].isin(selected_ids)] if selected_ids else err_df
        else:
            display_df = err_df

        st.dataframe(display_df, use_container_width=True)

        # Quick bar chart if fp / fn columns exist
        err_cols = [c for c in display_df.columns if c.lower() in {"fp", "fn", "false_positives", "false_negatives"}]
        if id_col and err_cols:
            st.markdown("#### False Positives vs. False Negatives")
            st.bar_chart(display_df.set_index(id_col)[err_cols])

with tab_plots:
    st.subheader("Saved Evaluation Artifacts")

    plot_files = sorted(OUTPUTS_DIR.glob("*.png"))
    if plot_files:
        cols = st.columns(2)
        for idx, img_path in enumerate(plot_files):
            with cols[idx % 2]:
                st.image(str(img_path), caption=img_path.name, use_container_width=True)
    else:
        st.info("No PNG plots found in `outputs/day2/`. Run `./run_pipeline.sh` to generate ROC/PR curves and confusion matrices.")

    feat_df = load_csv(FEATURE_IMP_PATH)
    if feat_df is not None:
        st.markdown("#### Feature Importance")
        st.dataframe(feat_df.head(20), use_container_width=True)
