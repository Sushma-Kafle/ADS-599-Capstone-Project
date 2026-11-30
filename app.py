import streamlit as st
import pandas as pd

# Configure dashboard page
st.set_page_config(
    page_title="Workers' Compensation Risk Dashboard",
    layout="wide"
)

st.title("Workers' Compensation Injury Risk Dashboard")
st.write("ADS 599 Capstone Project")
st.caption("Interactive exploration of machine learning model performance")

st.info(
    "This project predicts engineered injury risk categories "
    "(Low, Moderate, High), not actual claim costs or reserves."
)

# Project overview
st.header("Project Overview")

st.write(
    "This dashboard explores how machine learning can support "
    "workers' compensation injury risk assessment."
)

# Model performance comparison
st.header("Machine Learning Model Comparison")

st.warning(
    "These are previously reported validation results. "
    "Final metrics will be updated after reconciling the notebooks."
)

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

# Display model performance table
st.dataframe(
    results,
    hide_index=True,
    use_container_width=True
)

# Interactive metric selection
metric = st.selectbox(
    "Choose a performance metric",
    ["Accuracy (%)", "Balanced Accuracy (%)"]
)

# Display model comparison chart
st.bar_chart(results.set_index("Model")[metric])

# Model interpretation
st.header("Model Interpretation")

st.write(
    "Overall accuracy does not tell the full story. "
    "Balanced accuracy is particularly important when "
    "the injury risk categories have different numbers of claims."
)

st.write(
    "The Neural Network showed the highest reported overall "
    "accuracy, while XGBoost had the highest reported "
    "balanced accuracy. These results require final verification."
)

# Project limitations
st.header("Limitations")

st.write(
    "The target variable is an engineered injury risk proxy. "
    "The models have not been validated for predicting actual "
    "claim reserves or financial severity."
)

st.write(
    "Model predictions should support further review, "
    "not replace professional claims judgment."
)

# GitHub repository link
st.header("Project Repository")

st.markdown(
    "[View our GitHub repository]"
    "(https://github.com/Sushma-Kafle/ADS-599-Capstone-Project)"
)
