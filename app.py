
import streamlit as st
import pandas as pd

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Workers' Compensation Risk Analytics",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# Dashboard Styling
# --------------------------------------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #F0F5FA;
        border: 1px solid #D6E2EF;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #17365D;
    }

    h1, h2, h3 {
        color: #17365D;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Historical Risk Distribution
# --------------------------------------------------
risk_data = pd.DataFrame({
    "Risk Category": ["Low", "Moderate", "High"],
    "Claims": [170120, 47620, 2562]
})

risk_data["Percentage"] = (
    risk_data["Claims"] / risk_data["Claims"].sum() * 100
).round(2)

# Previously reported validation results
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "XGBoost",
        "Random Forest",
        "Neural Network"
    ],
    "Accuracy (%)": [61.25, 60.32, 55.11, 63.37],
    "Balanced Accuracy (%)": [54.78, 58.72, 50.80, 41.49]
})

# --------------------------------------------------
# Sidebar Navigation
# --------------------------------------------------
with st.sidebar:

    st.title("📊 Risk Analytics")

    st.caption("Workers' Compensation")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Executive Overview",
            "📈 Injury Risk Analysis",
            "🤖 Model Comparison",
            "ℹ️ About the Project"
        ]
    )

    st.divider()

    st.markdown("**University of San Diego**")
    st.caption("ADS 599 | Applied Data Science Capstone")

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/Sushma-Kafle/ADS-599-Capstone-Project)"
    )

# --------------------------------------------------
# PAGE 1: Executive Overview
# --------------------------------------------------
if page == "🏠 Executive Overview":

    st.title("Workers' Compensation Risk Analytics")

    st.caption(
        "Understand injury risks, explore model performance, "
        "and support informed claims decisions."
    )

    st.divider()

    # Key performance indicators
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Claims", "220,302")
    col2.metric("Study Period", "2015–2024")
    col3.metric("ML Models", "4")
    col4.metric("High-Risk Claims", "1.16%")

    st.divider()

    left, right = st.columns([3, 2])

    with left:

        st.subheader("Historical Injury Risk Distribution")

        st.bar_chart(
            risk_data.set_index("Risk Category")[["Claims"]],
            color="#376A9E"
        )

    with right:

        st.subheader("Key Findings")

        st.success(
            "77.22% of historical claims fall into "
            "the low-risk category."
        )

        st.warning(
            "21.62% fall into the moderate-risk category."
        )

        st.error(
            "1.16% fall into the high-risk category."
        )

        st.write(
            "Although high-risk claims represent a small "
            "portion of the dataset, identifying them is "
            "an important modeling objective."
        )

    st.divider()

    st.subheader("Business Value")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🔍 Risk Identification")
        st.write(
            "Explore patterns associated with potentially "
            "higher-risk workplace injuries."
        )

    with col2:
        st.markdown("#### 📊 Model Evaluation")
        st.write(
            "Compare machine learning approaches and "
            "understand their predictive strengths."
        )

    with col3:
        st.markdown("#### 🎯 Decision Support")
        st.write(
            "Provide analytical insights to support "
            "professional claims review."
        )

    st.info(
        "Risk categories are engineered injury indicators, "
        "not estimates of actual financial claim severity."
    )

# --------------------------------------------------
# PAGE 2: Injury Risk Analysis
# --------------------------------------------------
elif page == "📈 Injury Risk Analysis":

    st.title("Injury Risk Analysis")

    st.write(
        "Explore the historical distribution of injury "
        "risk categories."
    )

    # Interactive risk category filter
    selected_risks = st.multiselect(
        "Select risk categories",
        options=["Low", "Moderate", "High"],
        default=["Low", "Moderate", "High"]
    )

    filtered_data = risk_data[
        risk_data["Risk Category"].isin(selected_risks)
    ]

    if filtered_data.empty:

        st.warning("Please select at least one risk category.")

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Selected Claims",
            f"{filtered_data['Claims'].sum():,}"
        )

        col2.metric(
            "Share of All Claims",
            f"{filtered_data['Percentage'].sum():.2f}%"
        )

        # Allow users to switch between counts and percentages
        display_metric = st.radio(
            "Display by",
            ["Claims", "Percentage"],
            horizontal=True
        )

        st.bar_chart(
            filtered_data.set_index("Risk Category")[
                [display_metric]
            ],
            color="#376A9E"
        )

        st.dataframe(
            filtered_data,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            label="⬇ Download Risk Summary",
            data=filtered_data.to_csv(index=False),
            file_name="injury_risk_summary.csv",
            mime="text/csv"
        )

    st.divider()

    st.subheader("Understanding Risk Categories")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("**Low Risk**")
        st.write(
            "Neither fracture nor multiple-body-part "
            "injury indicator is present."
        )

    with col2:
        st.warning("**Moderate Risk**")
        st.write(
            "Either fracture or multiple-body-part "
            "injury indicator is present."
        )

    with col3:
        st.error("**High Risk**")
        st.write(
            "Both fracture and multiple-body-part "
            "injury indicators are present."
        )

# --------------------------------------------------
# PAGE 3: Model Comparison
# --------------------------------------------------
elif page == "🤖 Model Comparison":

    st.title("Machine Learning Model Comparison")

    st.caption(
        "Explore previously reported validation performance."
    )

    # Allow users to choose models
    selected_models = st.multiselect(
        "Select models to compare",
        options=results["Model"].tolist(),
        default=results["Model"].tolist()
    )

    filtered_results = results[
        results["Model"].isin(selected_models)
    ]

    # Allow users to choose evaluation metrics
    metric = st.selectbox(
        "Choose an evaluation metric",
        ["Accuracy (%)", "Balanced Accuracy (%)"]
    )

    if filtered_results.empty:

        st.warning("Please select at least one model.")

    else:

        # Rank selected models by chosen metric
        ranked_results = filtered_results.sort_values(
            metric,
            ascending=False
        )

        best_model = ranked_results.iloc[0]

        col1, col2 = st.columns(2)

        col1.metric(
            "Highest-Scoring Selected Model",
            best_model["Model"]
        )

        col2.metric(
            metric,
            f"{best_model[metric]:.2f}%"
        )

        st.subheader("Performance Visualization")

        st.bar_chart(
            ranked_results.set_index("Model")[[metric]],
            color="#376A9E"
        )

        st.subheader("Detailed Performance Results")

        st.dataframe(
            ranked_results,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            label="⬇ Download Model Comparison",
            data=ranked_results.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    st.divider()

    st.subheader("Understanding the Metrics")

    with st.expander("What is Accuracy?"):
        st.write(
            "Accuracy measures the percentage of all "
            "predictions that are correct."
        )

    with st.expander("What is Balanced Accuracy?"):
        st.write(
            "Balanced accuracy gives equal importance "
            "to each risk category by averaging their recall."
        )

    with st.expander("Why does class imbalance matter?"):
        st.write(
            "Most historical claims belong to the low-risk "
            "category. A model can achieve relatively high "
            "overall accuracy while performing poorly on "
            "less common high-risk claims."
        )

    st.info(
        "XGBoost achieved the highest reported balanced "
        "accuracy, while the Neural Network achieved the "
        "highest reported overall accuracy."
    )

    st.caption(
        "Results are preliminary validation metrics and "
        "remain subject to final reconciliation."
    )

# --------------------------------------------------
# PAGE 4: About the Project
# --------------------------------------------------
elif page == "ℹ️ About the Project":

    st.title("About the Project")

    st.subheader("Research Objective")

    st.write(
        "This research investigates how machine learning "
        "can support workers' compensation injury risk "
        "classification using historical claims data."
    )

    st.subheader("Dataset")

    st.write(
        "The study uses Oregon Workers' Compensation "
        "Record-Level Claims data, containing 220,302 "
        "records and 31 original variables."
    )

    st.subheader("Machine Learning Approaches")

    st.markdown("""
    - Logistic Regression
    - Random Forest
    - XGBoost
    - Neural Network
    """)

    st.subheader("Responsible Use and Limitations")

    st.write(
        "The engineered risk categories are injury-based "
        "indicators and do not represent actual claim "
        "costs, reserves, or clinical severity."
    )

    st.write(
        "This dashboard supports research and analytical "
        "exploration. It should not replace professional "
        "claims judgment or determine claim eligibility."
    )

    st.subheader("Project Information")

    st.write("University of San Diego")
    st.write("Master of Science in Applied Data Science")
    st.write("ADS 599 — Capstone Project")

    st.markdown(
        "[Explore the Project Repository]"
        "(https://github.com/Sushma-Kafle/ADS-599-Capstone-Project)"
    )

# --------------------------------------------------
# Dashboard Footer
# --------------------------------------------------
st.divider()

st.caption(
    "Workers' Compensation Risk Analytics | "
    "University of San Diego | ADS 599 Capstone Project"
)
