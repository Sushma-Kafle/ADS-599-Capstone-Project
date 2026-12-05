
import streamlit as st
import pandas as pd

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Workers' Compensation Risk Analytics",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==================================================
# 2. DASHBOARD STYLING
# ==================================================

st.markdown("""
<style>

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        font-size: 36px !important;
        color: #17365D !important;
    }

    h2 {
        font-size: 28px !important;
        color: #17365D !important;
    }

    h3 {
        font-size: 24px !important;
        color: #17365D !important;
    }

    p, label, li {
        font-size: 18px !important;
        line-height: 1.5;
    }

    [data-testid="stMetric"] {
        background-color: #F0F5FA;
        border: 1px solid #D6E2EF;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 18px !important;
        color: #17365D !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 34px !important;
        color: #17365D !important;
    }

    [data-testid="stCaptionContainer"] p {
        font-size: 16px !important;
    }

    [data-testid="stSidebar"] p {
        font-size: 17px !important;
    }

    .summary-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 18px;
        margin-bottom: 16px;
        background-color: white;
        color: #243447;
    }

    .summary-table th {
        background-color: #17365D;
        color: white;
        padding: 12px;
        text-align: left;
    }

    .summary-table td {
        padding: 12px;
        border-bottom: 1px solid #D6E2EF;
    }

    .risk-card {
        padding: 16px;
        margin-bottom: 12px;
        border-radius: 8px;
        font-size: 18px;
        line-height: 1.5;
    }

    .low-risk {
        background-color: #E8F5E9;
        border-left: 6px solid #2E7D32;
        color: #1B5E20;
    }

    .moderate-risk {
        background-color: #FFF4D6;
        border-left: 6px solid #D69E00;
        color: #795500;
    }

    .high-risk {
        background-color: #FDE8E8;
        border-left: 6px solid #C62828;
        color: #922020;
    }

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HISTORICAL DATA AND MODEL RESULTS
# ==================================================

risk_data = pd.DataFrame({
    "Risk Category": ["Low", "Moderate", "High"],
    "Claims": [170120, 47620, 2562]
})

total_claims = risk_data["Claims"].sum()

risk_data["Percentage"] = (
    risk_data["Claims"] / total_claims * 100
).round(2)

# Consistent risk category colors
risk_colors = {
    "Low": "#2E7D32",
    "Moderate": "#D69E00",
    "High": "#C62828"
}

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


# ==================================================
# 4. REUSABLE VISUALIZATION FUNCTIONS
# ==================================================

# Display a readable HTML table
def display_table(data):

    table_html = data.to_html(
        index=False,
        classes="summary-table",
        border=0,
        escape=True
    )

    st.markdown(
        table_html,
        unsafe_allow_html=True
    )


# Display horizontal bars for injury risk
def display_risk_chart(data, metric="Percentage"):

    for _, row in data.iterrows():

        category = row["Risk Category"]
        claims = row["Claims"]
        percentage = row["Percentage"]
        color = risk_colors[category]

        if metric == "Claims":
            value = f"{claims:,} claims"
            width = claims / total_claims * 100
        else:
            value = f"{percentage:.2f}%"
            width = percentage

        st.markdown(f"""
        <div style="
            margin-top: 16px;
            margin-bottom: 20px;
        ">

            <div style="
                display: flex;
                justify-content: space-between;
                font-size: 20px;
                font-weight: 600;
            ">
                <span>{category} Risk</span>
                <span>{value}</span>
            </div>

            <div style="
                background-color: #E8EDF2;
                height: 30px;
                border-radius: 5px;
                margin-top: 8px;
            ">

                <div style="
                    width: {width}%;
                    height: 30px;
                    background-color: {color};
                    border-radius: 5px;
                ">
                </div>

            </div>

            <div style="
                font-size: 16px;
                margin-top: 5px;
            ">
                {claims:,} claims | {percentage:.2f}% of all claims
            </div>

        </div>
        """, unsafe_allow_html=True)


# Display horizontal bars for model performance
def display_model_chart(data, metric):

    ranked_data = data.sort_values(
        metric,
        ascending=False
    )

    for _, row in ranked_data.iterrows():

        model = row["Model"]
        value = row[metric]

        st.markdown(f"""
        <div style="
            margin-top: 16px;
            margin-bottom: 22px;
        ">

            <div style="
                display: flex;
                justify-content: space-between;
                font-size: 19px;
                font-weight: 600;
            ">
                <span>{model}</span>
                <span>{value:.2f}%</span>
            </div>

            <div style="
                background-color: #E8EDF2;
                height: 30px;
                border-radius: 5px;
                margin-top: 8px;
            ">

                <div style="
                    width: {value}%;
                    height: 30px;
                    background-color: #376A9E;
                    border-radius: 5px;
                ">
                </div>

            </div>

        </div>
        """, unsafe_allow_html=True)

    st.caption("Bar scale: 0–100%")


# Display definitions of the three risk categories
def display_risk_definitions():

    st.subheader("Understanding Risk Categories")

    st.markdown("""
    <div class="risk-card low-risk">
        <strong>Low Risk</strong><br>
        Neither fracture nor multiple-body-part injury
        indicator is present.
    </div>

    <div class="risk-card moderate-risk">
        <strong>Moderate Risk</strong><br>
        Either fracture or multiple-body-part injury
        indicator is present.
    </div>

    <div class="risk-card high-risk">
        <strong>High Risk</strong><br>
        Both fracture and multiple-body-part injury
        indicators are present.
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("📊 Risk Analytics")

    st.caption("Workers' Compensation")

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "Executive Overview",
            "Injury Risk Analysis",
            "Model Comparison",
            "About the Project"
        ]
    )

    st.divider()

    st.markdown("**University of San Diego**")

    st.caption(
        "ADS 599 | Applied Data Science Capstone"
    )

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/Sushma-Kafle/"
        "ADS-599-Capstone-Project)"
    )


# ==================================================
# 6. EXECUTIVE OVERVIEW
# ==================================================

if page == "Executive Overview":

    st.title("Workers' Compensation Risk Analytics")

    st.caption(
        "Understanding injury risks and machine learning "
        "performance to support informed decisions."
    )

    st.divider()

    st.header("Project Overview")

    # Compact two-by-two KPI layout
    col1, col2 = st.columns(2)

    col1.metric("Total Claims", f"{total_claims:,}")
    col2.metric("Study Period", "2015–2024")

    col3, col4 = st.columns(2)

    col3.metric("Machine Learning Models", "4")
    col4.metric("High-Risk Claims", "1.16%")

    st.divider()

    st.header("Historical Injury Risk Distribution")

    # Color-coded horizontal bars
    display_risk_chart(risk_data)

    st.divider()

    st.header("Key Findings")

    st.markdown("""
    <div class="risk-card low-risk">
        <strong>77.22% — Low Risk</strong><br>
        Most historical claims fall into the low-risk category.
    </div>

    <div class="risk-card moderate-risk">
        <strong>21.62% — Moderate Risk</strong><br>
        Approximately one in five claims contains one
        of the two injury risk indicators.
    </div>

    <div class="risk-card high-risk">
        <strong>1.16% — High Risk</strong><br>
        High-risk claims are uncommon, creating a
        significant class imbalance challenge.
    </div>
    """, unsafe_allow_html=True)

    st.header("Business Value")

    st.markdown("""
    **Risk Identification**

    Understand patterns associated with higher-risk
    workplace injuries.

    **Model Evaluation**

    Compare machine learning approaches and their
    ability to identify different risk categories.

    **Decision Support**

    Provide analytical insights to support professional
    claims review.
    """)

    st.info(
        "Risk categories are engineered injury indicators, "
        "not estimates of actual financial claim severity."
    )


# ==================================================
# 7. INJURY RISK ANALYSIS
# ==================================================

elif page == "Injury Risk Analysis":

    st.title("Injury Risk Analysis")

    st.write(
        "Explore the historical distribution of injury "
        "risk categories."
    )

    # Interactive category selection
    selected_risks = st.multiselect(
        "Select injury risk categories",
        options=["Low", "Moderate", "High"],
        default=["Low", "Moderate", "High"]
    )

    filtered_data = risk_data[
        risk_data["Risk Category"].isin(selected_risks)
    ].copy()

    if filtered_data.empty:

        st.warning(
            "Please select at least one risk category."
        )

    else:

        selected_claims = filtered_data["Claims"].sum()

        selected_percentage = (
            selected_claims / total_claims * 100
        )

        # Vertically stacked KPI cards
        st.metric(
            "Selected Claims",
            f"{selected_claims:,}"
        )

        st.metric(
            "Share of All Claims",
            f"{selected_percentage:.2f}%"
        )

        st.divider()

        st.header("Risk Distribution")

        display_metric = st.radio(
            "Display results by",
            ["Percentage", "Claims"],
            horizontal=True
        )

        # Display filtered horizontal chart
        display_risk_chart(
            filtered_data,
            display_metric
        )

        st.divider()

        st.header("Risk Summary")

        # Format values for readable presentation
        formatted_data = filtered_data.copy()

        formatted_data["Claims"] = (
            formatted_data["Claims"]
            .map(lambda x: f"{x:,}")
        )

        formatted_data["Percentage"] = (
            formatted_data["Percentage"]
            .map(lambda x: f"{x:.2f}%")
        )

        display_table(formatted_data)

        # Download selected risk summary
        st.download_button(
            label="⬇ Download Risk Summary",
            data=filtered_data.to_csv(index=False),
            file_name="injury_risk_summary.csv",
            mime="text/csv"
        )

    st.divider()

    display_risk_definitions()


# ==================================================
# 8. MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.title("Machine Learning Model Comparison")

    st.write(
        "Compare the reported validation performance "
        "of four machine learning models."
    )

    # Select models
    selected_models = st.multiselect(
        "Select models to compare",
        options=results["Model"].tolist(),
        default=results["Model"].tolist()
    )

    # Select evaluation metric
    metric = st.selectbox(
        "Choose a performance metric",
        [
            "Balanced Accuracy (%)",
            "Accuracy (%)"
        ]
    )

    filtered_results = results[
        results["Model"].isin(selected_models)
    ].copy()

    if filtered_results.empty:

        st.warning(
            "Please select at least one model."
        )

    else:

        ranked_results = filtered_results.sort_values(
            metric,
            ascending=False
        )

        best_model = ranked_results.iloc[0]

        st.metric(
            "Highest-Scoring Selected Model",
            best_model["Model"]
        )

        st.metric(
            metric,
            f"{best_model[metric]:.2f}%"
        )

        st.divider()

        st.header("Performance Comparison")

        # Horizontal bars with readable metric labels
        display_model_chart(
            ranked_results,
            metric
        )

        st.divider()

        st.header("Detailed Results")

        formatted_results = ranked_results.copy()

        for column in [
            "Accuracy (%)",
            "Balanced Accuracy (%)"
        ]:

            formatted_results[column] = (
                formatted_results[column]
                .map(lambda x: f"{x:.2f}%")
            )

        display_table(formatted_results)

        st.download_button(
            label="⬇ Download Model Comparison",
            data=ranked_results.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    st.divider()

    st.header("Model Interpretation")

    st.info(
        "XGBoost achieved the highest reported balanced "
        "accuracy at 58.72%, while the Neural Network "
        "achieved the highest reported overall accuracy "
        "at 63.37%."
    )

    st.subheader("Understanding Performance Metrics")

    with st.expander("What is Accuracy?"):

        st.write(
            "Accuracy measures the percentage of all "
            "predictions that are correct."
        )

    with st.expander("What is Balanced Accuracy?"):

        st.write(
            "Balanced accuracy gives equal importance "
            "to each risk category by averaging recall "
            "across the categories."
        )

    with st.expander("Why does class imbalance matter?"):

        st.write(
            "Most historical claims belong to the low-risk "
            "category. Overall accuracy alone may therefore "
            "hide poor performance on less common "
            "high-risk claims."
        )

    st.caption(
        "The displayed validation results are preliminary "
        "and remain subject to final reconciliation."
    )


# ==================================================
# 9. ABOUT THE PROJECT
# ==================================================

elif page == "About the Project":

    st.title("About the Project")

    st.header("Research Objective")

    st.write(
        "This research investigates how machine learning "
        "can support workers' compensation injury risk "
        "classification using historical claims data."
    )

    st.divider()

    st.header("Dataset")

    st.write(
        "The study uses Oregon Workers' Compensation "
        "Record-Level Claims data."
    )

    st.metric("Historical Claims", f"{total_claims:,}")

    st.metric("Original Variables", "31")

    st.metric("Claim Reference Years", "2015–2024")

    st.divider()

    st.header("Machine Learning Approaches")

    st.markdown("""
    - **Logistic Regression:** Interpretable baseline model.
    - **Random Forest:** Ensemble learning approach.
    - **XGBoost:** Gradient-boosted decision trees.
    - **Neural Network:** Nonlinear learning approach.
    """)

    st.divider()

    st.header("Application Features")

    st.markdown("""
    - Interactive executive overview.
    - Historical injury risk analysis.
    - Model performance comparison.
    - Downloadable analytical summaries.
    - User-friendly visualizations.
    """)

    st.divider()

    st.header("Responsible Use and Limitations")

    st.write(
        "The engineered risk categories are injury-based "
        "indicators and do not represent actual claim "
        "costs, reserves, or clinical severity."
    )

    st.write(
        "This application supports analytical exploration "
        "and does not generate individual claim predictions "
        "or replace professional claims judgment."
    )

    st.divider()

    st.header("Project Information")

    st.markdown("""
    **University of San Diego**

    Master of Science in Applied Data Science

    ADS 599 — Capstone Project
    """)

    st.markdown(
        "[Explore the Project Repository]"
        "(https://github.com/Sushma-Kafle/"
        "ADS-599-Capstone-Project)"
    )


# ==================================================
# 10. DASHBOARD FOOTER
# ==================================================

st.divider()

st.caption(
    "Workers' Compensation Risk Analytics"
)

st.caption(
    "University of San Diego | ADS 599 Capstone Project"
)
