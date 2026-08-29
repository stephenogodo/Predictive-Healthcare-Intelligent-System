# ============================================================
# PREDICTIVE HEALTHCARE INTELLIGENT SYSTEM
# STREAMLIT DASHBOARD (PRODUCTION READY)
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from helper.prediction import (
    generate_readmission_predictions,
    readmission_model,
    risk_category_thresholds
)

from helper.explainability import (
    generate_shap_summary
)

from helper.forecasting import (
    generate_ed_forecast
)

from helper.metrics import (
    calculate_dashboard_kpis
)

from helper.data_split import (
    get_test_patient_ids
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Healthcare Intelligent System",
    page_icon="🏥",
    layout="wide"
)

# ============================================================
# CACHE DATA LOADING
# ============================================================

@st.cache_data
def load_dataset():

    data_path = "datasets/processed/read_ml.csv"

    return pd.read_csv(data_path)


# ============================================================
# LOAD DATA
# ============================================================

readmission_df = load_dataset()

# ------------------------------------------------------------
# Restrict to the genuinely held-out test-set patients.
#
# Without this, the dashboard evaluated the model against the full
# dataset (train + test combined) -- so predictions for ~80% of
# patients shown live were the model looking at data it had already
# trained on, producing dramatically inflated apparent performance
# that had nothing to do with real generalization (see CHANGELOG).
# This uses the exact same patient-grouped temporal split as
# training, via the shared helper, so a patient can never appear in
# the dashboard and in the model's training set at the same time.
# ------------------------------------------------------------

test_patient_ids = get_test_patient_ids(readmission_df, test_fraction=0.20)
readmission_df = readmission_df[
    readmission_df["patient_id"].isin(test_patient_ids)
].reset_index(drop=True)

# ============================================================
# GENERATE PREDICTIONS
# ============================================================

prediction_results_df = generate_readmission_predictions(
    readmission_df
)

# ============================================================
# DASHBOARD TITLE
# ============================================================

st.title("🏥 Predictive Healthcare Intelligent System")

st.markdown(
    """
    AI-powered clinical decision support platform for:

    - 30-Day Readmission Risk Prediction
    - Emergency Department Demand Forecasting
    - Healthcare Operational Intelligence
    - Explainable Clinical AI
    """
)

# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("🔎 Dashboard Filters")

# ============================================================
# HOSPITAL FILTER
# ============================================================

selected_hospitals = st.sidebar.multiselect(
    "Hospital",
    options=sorted(
        prediction_results_df["hospital"]
        .dropna()
        .unique()
    )
)

# ============================================================
# ADMISSION TYPE FILTER
# ============================================================

selected_admission_types = st.sidebar.multiselect(
    "Admission Type",
    options=sorted(
        prediction_results_df["admission_type"]
        .dropna()
        .unique()
    )
)



# ============================================================
# RISK CATEGORY FILTER
# ============================================================

selected_risk_categories = st.sidebar.multiselect(
    "Risk Category",
    options=sorted(
        prediction_results_df["risk_category"]
        .dropna()
        .unique()
    )
)
# ============================================================
# PATIENT SEARCH
# ============================================================

patient_search = st.sidebar.text_input(
    "Search Patient ID"
)

# ============================================================
# APPLY FILTERS
# ============================================================

# ============================================================
# APPLY FILTERS
# ============================================================

dashboard_df = prediction_results_df.copy()

# ============================================================
# HOSPITAL FILTER
# ============================================================

if selected_hospitals:

    dashboard_df = dashboard_df[
        dashboard_df["hospital"]
        .isin(selected_hospitals)
    ]

# ============================================================
# ADMISSION TYPE FILTER
# ============================================================

if selected_admission_types:

    dashboard_df = dashboard_df[
        dashboard_df["admission_type"]
        .isin(selected_admission_types)
    ]

# ============================================================
# RISK CATEGORY FILTER
# ============================================================

if selected_risk_categories:

    dashboard_df = dashboard_df[
        dashboard_df["risk_category"]
        .isin(selected_risk_categories)
    ]

# ============================================================
# PATIENT SEARCH
# ============================================================

if patient_search:

    dashboard_df = dashboard_df[
        dashboard_df["patient_id"]
        .astype(str)
        .str.contains(patient_search)
    ]

# ============================================================
# EMPTY FILTER PROTECTION
# ============================================================

if dashboard_df.empty:

    st.warning(
        "No patients match the selected filters."
    )

    st.stop()

# ============================================================
# FILTERED PATIENT COUNT
# ============================================================

st.sidebar.success(
    f"Filtered Patients: {len(dashboard_df)}"
)

# ============================================================
# TAB NAVIGATION
# ============================================================

main_tab1, main_tab2, main_tab3 = st.tabs([
    "🏥 Readmission Dashboard",
    "🚑 ED Forecasting",
    "🧠 SHAP Explainability"
])

# ============================================================
# TAB 1 — READMISSION DASHBOARD
# ============================================================

with main_tab1:

    st.header("🏥 Readmission Risk Dashboard")

    # ========================================================
    # KPI SECTION
    # ========================================================

    st.subheader("📊 KPI Summary")

    kpis = calculate_dashboard_kpis(
        dashboard_df
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            label="Readmission Rate",
            value=f"{kpis['readmission_rate']}%"
        )

    with col2:

        st.metric(
            label="High Risk Patients",
            value=kpis["high_risk_patients"]
        )

    with col3:

        st.metric(
            label="Average Risk Score",
            value=f"{kpis['average_risk_score']}%"
        )

    with col4:

        st.metric(
            label="Average Length of Stay",
            value=f"{kpis['average_length_of_stay']} Days"
        )

    # ========================================================
    # MODEL VALIDATION: ACTUAL VS PREDICTED
    # ========================================================
    # This is the direct, checkable answer to "does the model's risk
    # ranking actually mean anything?" -- it compares each predicted
    # risk_category against the real historical outcome
    # (readmitted_within_30days), for whichever patients are currently
    # shown after filters. This is only possible because this is
    # held-out evaluation data with known outcomes, not live
    # prediction on current patients whose outcome isn't known yet.
    # See README (Model Evaluation) and CHANGELOG for the full
    # investigation this is based on.

    st.subheader("✅ Model Validation: Actual vs. Predicted")

    st.caption(
        "Real historical outcome rate for the patients currently shown, "
        "grouped by predicted risk category. Exists so the model's "
        "actual accuracy is checkable here directly, not just described "
        "in project documentation."
    )

    if "readmitted_within_30days" in dashboard_df.columns:

        validation_summary = (
            dashboard_df
            .groupby("risk_category", observed=True)["readmitted_within_30days"]
            .agg(["mean", "count"])
        )

        validation_summary["mean"] = (validation_summary["mean"] * 100).round(1)
        validation_summary.columns = ["Actual Readmission Rate (%)", "Patient Count"]

        st.dataframe(validation_summary)

    else:

        st.info("Ground-truth outcome column not available in this view.")

    # ========================================================
    # PATIENT TABLE
    # ========================================================

    st.subheader("🧠 Patient Readmission Risk Scores")

    risk_display_columns = [

        "patient_id",

        "hospital",

        "admission_type",

        "length_of_stay_days",

        "prev_admissions",

        "num_comorbidities",

        "readmission_risk_score",

        "risk_category"

    ]

    st.dataframe(
        dashboard_df[risk_display_columns],
        use_container_width=True,
        height=500
    )

    # ========================================================
    # RISK DISTRIBUTION CHART
    # ========================================================

    st.subheader("📈 Risk Distribution")

    # ------------------------------------------------------------
    # Custom bin edges aligned to the actual risk_category cutoffs.
    #
    # A plain histogram with auto-computed evenly-spaced bins has no
    # knowledge of where the category boundaries actually sit (see
    # risk_category_thresholds above) -- since those boundaries rarely
    # land exactly on a bin edge, individual bins end up straddling two
    # categories and showing mixed colors, which looks like a data bug
    # but is really a binning artifact. Fixed by building bin edges in
    # three segments (one per category) so every bin falls entirely
    # within a single risk_category by construction. Also uses an
    # explicit semantic color map (blue/amber/red) instead of Plotly's
    # arbitrary default sequence, which didn't correspond to severity.
    # ------------------------------------------------------------

    RISK_COLOR_MAP = {
        "Low Risk": "#1f77b4",
        "Moderate Risk": "#ff9f1c",
        "High Risk": "#d62728",
    }

    def _build_aligned_bins(scores, low_bound, high_bound):
        data_min, data_max = float(scores.min()), float(scores.max())
        bin_width = max((data_max - data_min) / 30, 0.01)

        def segment_edges(start, end, width):
            if end <= start:
                return np.array([])
            edges = np.arange(start, end, width)
            if len(edges) == 0 or edges[-1] < end:
                edges = np.append(edges, end)
            return edges

        segments = [
            (segment_edges(data_min, low_bound, bin_width), "Low Risk"),
            (segment_edges(low_bound, high_bound, bin_width), "Moderate Risk"),
            (segment_edges(high_bound, data_max, bin_width), "High Risk"),
        ]

        rows = []
        for edges, label in segments:
            if len(edges) < 2:
                continue
            counts, _ = np.histogram(scores, bins=edges)
            if counts.sum() == 0:
                continue
            for i in range(len(counts)):
                if counts[i] == 0:
                    continue
                rows.append({
                    "bin_center": (edges[i] + edges[i + 1]) / 2,
                    "bin_width": edges[i + 1] - edges[i],
                    "count": int(counts[i]),
                    "risk_category": label,
                })
        return pd.DataFrame(rows)

    _bin_df = _build_aligned_bins(
        dashboard_df["readmission_risk_score"],
        risk_category_thresholds["low_moderate_boundary"],
        risk_category_thresholds["moderate_high_boundary"],
    )

    risk_chart = go.Figure()
    for _label in ["Low Risk", "Moderate Risk", "High Risk"]:
        _sub = _bin_df[_bin_df["risk_category"] == _label]
        if _sub.empty:
            continue
        risk_chart.add_trace(go.Bar(
            x=_sub["bin_center"],
            y=_sub["count"],
            width=_sub["bin_width"],
            name=_label,
            marker_color=RISK_COLOR_MAP[_label],
        ))

    risk_chart.update_layout(
        title="Readmission Risk Distribution",
        xaxis_title="readmission_risk_score",
        yaxis_title="count",
        bargap=0,
        legend_title="risk_category",
    )

    st.plotly_chart(
        risk_chart,
        use_container_width=True
    )

    # ========================================================
    # HOSPITAL ANALYTICS
    # ========================================================
    # Uses the actual historical outcome (readmitted_within_30days),
    # not predicted_readmission. predicted_readmission is a binary
    # classification at a ~50% probability cutoff the model almost
    # never crosses post-leakage-fix (see CHANGELOG) -- grouping by
    # that metric made nearly every hospital show a flat 0%, which
    # looked like "only 1-2 hospitals have readmissions" but was
    # really just an artifact of the near-degenerate metric.

    st.subheader("🏥 Hospital Analytics")

    st.caption(
        "Actual historical readmission rate, not the model's predicted "
        "classification -- see the Model Validation section above for why."
    )

    hospital_chart_df = (
        dashboard_df
        .groupby("hospital")[
            "readmitted_within_30days"
        ]
        .mean()
        .reset_index()
    )

    hospital_chart_df[
        "readmitted_within_30days"
    ] *= 100

    hospital_chart = px.bar(
        hospital_chart_df,
        x="hospital",
        y="readmitted_within_30days",
        color="hospital",
        title="Actual Readmission Rate by Hospital",
        labels={
            "readmitted_within_30days":
            "Readmission Rate (%)"
        }
    )

    st.plotly_chart(
        hospital_chart,
        use_container_width=True
    )

    # ========================================================
    # ADMISSION TYPE ANALYTICS
    # ========================================================
    # Same fix as Hospital Analytics above, same reason.

    st.subheader("🚑 Admission Type Analytics")

    st.caption(
        "Actual historical readmission rate, not the model's predicted "
        "classification -- see the Model Validation section above for why."
    )

    admission_chart_df = (
        dashboard_df
        .groupby("admission_type")[
            "readmitted_within_30days"
        ]
        .mean()
        .reset_index()
    )

    admission_chart_df[
        "readmitted_within_30days"
    ] *= 100

    admission_chart = px.bar(
        admission_chart_df,
        x="admission_type",
        y="readmitted_within_30days",
        color="admission_type",
        title="Actual Readmission Rate by Admission Type",
        labels={
            "readmitted_within_30days":
            "Readmission Rate (%)"
        }
    )

    st.plotly_chart(
        admission_chart,
        use_container_width=True
    )

# ============================================================
# TAB 2 — ED FORECASTING
# ============================================================

with main_tab2:

    st.header("🚑 Emergency Department Forecasting")

    st.markdown(
        """
        AI-powered 7-day Emergency Department
        demand forecast for operational planning.
        """
    )

    try:

        # ====================================================
        # GENERATE FORECAST
        # ====================================================

        forecast_results = generate_ed_forecast()

        # ====================================================
        # DISPLAY FORECAST TABLE
        # ====================================================

        st.subheader("📋 Forecast Results")

        st.dataframe(
            forecast_results,
            use_container_width=True
        )

        # ====================================================
        # FORECAST CHART
        # ====================================================

        forecast_chart = px.line(
            forecast_results,
            x="forecast_day",
            y="predicted_ed_demand",
            markers=True,
            title="7-Day ED Demand Forecast"
        )

        st.plotly_chart(
            forecast_chart,
            use_container_width=True
        )

    except Exception as forecast_error:

        st.error(
            f"Forecasting Error: {forecast_error}"
        )

# ============================================================
# TAB 3 — SHAP EXPLAINABILITY
# ============================================================

with main_tab3:

    st.header("🧠 SHAP Explainability")

    st.markdown(
        """
        Explainable AI analysis showing the most
        influential clinical variables contributing
        to readmission risk prediction.
        """
    )

    try:

        shap_fig = generate_shap_summary(
            readmission_model,
            dashboard_df.head(100)
        )

        st.pyplot(shap_fig)

    except Exception as shap_error:

        st.error(
            f"SHAP Error: {shap_error}"
        )

# ============================================================
# DOWNLOAD RESULTS
# ============================================================

st.markdown("---")

st.subheader("⬇️ Download Dashboard Results")

csv_export = dashboard_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Results",
    data=csv_export,
    file_name="readmission_dashboard_results.csv",
    mime="text/csv"
)

# ============================================================
# CLINICAL INSIGHTS PANEL
# ============================================================

st.markdown("---")

st.info(
    """
    Clinical AI Insights:

    - High-risk patients demonstrate increased
      previous admissions and comorbidity burden.

    - Longer hospital stay correlates strongly
      with elevated readmission probability.

    - Emergency admissions demonstrate higher
      operational risk profiles.

    - SHAP explainability identifies the most
      influential patient-level risk factors.
    """
)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    """
    Predictive Healthcare Intelligent System
    | 
    | Clinical AI Decision Support Dashboard
    """
)