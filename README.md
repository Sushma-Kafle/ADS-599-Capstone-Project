
<div align="center">

<img src="./images/ads599-banner.svg" alt="Predicting Workers' Compensation Claim Severity Using Machine Learning" width="100%" />

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

**ADS 599 · Applied Data Science Capstone**  
Master of Applied Data Science · University of San Diego  

**Authors:** Sushma Kafle & Faye Shawntel Corprew
**Status:** In Progress

[![Live Dashboard](https://img.shields.io/badge/Launch-Interactive%20Dashboard-2E7D32?style=for-the-badge&logo=streamlit&logoColor=white)](https://sushma-kafle-ads-599-capstone-project-app-ngdkub.streamlit.app/)

</div>

---

## Abstract

This study explored the use of machine learning to classify injury risk in workers’ compensation claims using the Oregon Workers’ Compensation Record-Level Claims dataset. The dataset contained 220,302 records, which were used to develop an exploratory three-category injury risk classification consisting of Low, Moderate and High risk. Four machine learning models were evaluated: Logistic Regression, XGBoost, Random Forest and Neural Network. Data preprocessing, feature engineering and model evaluation were performed to identify patterns in historical claim characteristics. The models were compared using validation accuracy, balanced accuracy and macro F1 score to account for class imbalance. Results showed that the Neural Network achieved the highest overall accuracy of 62.55%, while XGBoost achieved the highest balanced accuracy of 58.72%. Logistic Regression produced the highest macro F1 score of 0.4083, indicating that different models performed better depending on the evaluation metric. Although the findings demonstrated the potential of machine learning to identify patterns in injury characteristics, the models had difficulty consistently identifying less common risk categories. Additionally, the dataset did not contain actual claim costs or reserves, limiting the ability to predict financial claim severity. Overall, the study provides an exploratory framework for understanding injury risk classification and highlights the importance of improved data availability and further model validation before practical implementation.

---

## Table of Contents

- [Abstract](#abstract)

- [Executive Summary](#executive-summary)
- [Business Background](#business-background)
- [Problem Statement](#problem-statement)
- [Summary of Findings](#summary-of-findings)
- [Business Questions](#business-questions)
- [Scope of Analysis](#scope-of-analysis)
- [Analytical Approach](#analytical-approach)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Model Evaluation](#model-evaluation)
- [Key Findings and Visualizations](#key-findings-and-visualizations)
- [Limitations](#limitations)
- [Solution Details](#solution-details)
- [Concluding Summary](#concluding-summary)
- [Call to Action and Future Directions](#call-to-action-and-future-directions)
- [Tools & Technologies](#tools--technologies)
- [Run the Application](#run-the-application)
- [Repository Navigation](#repository-navigation)
- [Project Contributors](#project-contributors)
- [Acknowledgments](#acknowledgments)


---

## Executive Summary

Can machine learning support the identification of potentially higher-risk workers' compensation claims using historical injury, occupational and employment characteristics?

This project investigates four machine learning approaches to classify engineered injury risk categories and translates research findings into an interactive web-based analytical tool.

| 📋 Historical Claims | 📊 Original Variables | 📅 Study Period | 🧠 ML Models |
|:--:|:--:|:--:|:--:|
| **220,302** | **31** | **2015–2024** | **4** |

---

## Business Background

Workers' compensation claims present significant operational and financial challenges for employers, insurance organizations and claims management professionals.

This research explores how machine learning can support:

- Early identification of potentially higher-risk injury claims.
- Data-driven prioritization of claims for further review.
- Improved understanding of occupational injury risk patterns.
- More informed allocation of claims management resources.
- Transparent evaluation of predictive modeling approaches.

The project demonstrates how historical claims data can be transformed into meaningful analytical insights to support professional decision-making.

---

## Problem Statement

Workers' compensation professionals face challenges in
identifying potentially higher-risk injury claims.

This research investigates whether historical injury,
occupational, demographic and employment characteristics
can support the classification of engineered injury risk
categories using machine learning.

Actual financial claim severity is not available in the
dataset. Therefore, an injury-based risk proxy is used
instead of observed claim costs.

---

## Summary of Findings

- High-risk claims represent only 1.16% of historical records.
- Logistic Regression achieved the highest Macro F1-score.
- XGBoost achieved the highest balanced accuracy.
- Neural Network achieved the highest overall accuracy.
- Overall accuracy alone is insufficient for evaluating
  imbalanced injury risk categories.
- The interactive dashboard makes research findings
  accessible to stakeholders.

---

## Business Questions

1. Can machine learning effectively classify workers' compensation claims into engineered injury risk categories?
2. Which modeling approaches provide the strongest performance across imbalanced risk categories?
3. How can class imbalance be addressed to improve the identification of high-risk injuries?
4. How can machine learning outcomes be translated into an accessible analytical decision-support application?

---

## Scope of Analysis

The study utilizes publicly available **Oregon Workers' Compensation Record-Level Claims** data.

| Dataset Characteristic | Description |
|---|---|
| Data source | Oregon Department of Consumer and Business Services |
| Total records | 220,302 |
| Original variables | 31 |
| Claim reference years | 2015–2024 |
| Unit of analysis | Individual workers' compensation claim |
| Selected predictors | 13 |
| Target variable | Engineered injury risk category |

### Key Predictor Categories

| Category | Variables |
|---|---|
| Demographic | Age range, gender |
| Occupational | Occupation code, employment tenure |
| Injury characteristics | Event, source, secondary source of injury |
| Employer characteristics | Industry sector, ownership, number of employees |
| Geographic | County of injury |
| Temporal | Injury year, injury quarter |

The analysis focuses on historical Oregon claims from
2015–2024. Actual claim costs, reserves and clinical severity
are outside the scope because these outcomes are unavailable.

---

## Analytical Approach

```text
Oregon Workers' Compensation Claims
                  │
                  ▼
       Exploratory Data Analysis
                  │
                  ▼
          Feature Engineering
                  │
                  ▼
     Data Preparation & Processing
                  │
                  ▼
        Machine Learning Models
                  │
       ┌──────────┼──────────┐
       │          │          │
       ├── Logistic Regression
       ├── Random Forest
       ├── XGBoost
       └── Neural Network
                  │
                  ▼
          Model Evaluation
                  │
                  ▼
     Interactive Streamlit Dashboard
```

### Data Preparation

The Logistic Regression and XGBoost experiments employ a stratified 70/15/15 data partitioning strategy.

| Dataset | Records | Proportion |
|---|---:|---:|
| Training | 154,211 | 70% |
| Validation | 33,045 | 15% |
| Testing | 33,046 | 15% |

Preprocessing includes categorical encoding, numerical scaling, missing-value handling and training-based class weighting.

Preprocessing transformations are fitted exclusively on training data to mitigate data leakage.

### Modeling Approaches

- **Logistic Regression:** Establishes an interpretable statistical baseline.
- **Random Forest:** Captures nonlinear relationships through ensemble decision trees.
- **XGBoost:** Employs gradient boosting to capture complex feature interactions.
- **Neural Network:** Explores nonlinear representations of occupational and injury characteristics.

---

## Exploratory Data Analysis

Exploratory analysis was conducted to assess data quality, identify occupational injury patterns, examine temporal trends and evaluate the distribution of the engineered target variable.

### Key Findings

- No duplicate records were identified.
- Sprains and strains represented a substantial proportion of historical injuries.
- Missing values and nonclassifiable categories required careful preprocessing.
- The target variable exhibited substantial class imbalance.

### Injury Risk Distribution

| Risk Category | Claims | Percentage |
|---|---:|---:|
| 🟢 Low | 170,120 | 77.22% |
| 🟡 Moderate | 47,620 | 21.62% |
| 🔴 High | 2,562 | 1.16% |
| **Total** | **220,302** | **100%** |

The relatively small proportion of high-risk claims highlights the importance of evaluating minority-class performance rather than relying exclusively on overall accuracy.

---

## Feature Engineering

The target variable was constructed using two injury-related indicators:

- Fracture indicator
- Multiple-body-part injury indicator

The engineered risk score is defined as:

**Risk Score = Fracture Indicator + Multiple Body Parts Indicator**

| Risk Score | Classification | Definition |
|:--:|---|---|
| 0 | Low | Neither indicator is present |
| 1 | Moderate | One indicator is present |
| 2 | High | Both indicators are present |

Additional feature engineering included:

- Industry sector extraction from NAICS codes.
- Injury year and quarter derivation.
- Categorical variable preparation.
- Exclusion of target-defining variables to mitigate data leakage.

> The engineered target represents an injury-based risk proxy rather than actual financial claim severity, claim reserves or clinical severity.

---

## Model Evaluation

Model performance is assessed using metrics appropriate for imbalanced multiclass classification.

| Evaluation Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification performance |
| Balanced Accuracy | Assigns equal importance to each risk category |
| Precision | Measures the reliability of predicted classifications |
| Recall | Measures the identification of actual risk categories |
| Macro F1-score | Evaluates precision and recall across classes |
| Confusion Matrix | Examines classification errors |


### Model Validation Results

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 61.25% | 54.78% | **0.4083** |
| XGBoost | 60.32% | **58.72%** | 0.4057 |
| Neural Network | **62.55%** | 41.74% | 0.3948 |
| Random Forest | 59.41% | 56.05% | 0.3924 |

Logistic Regression achieved the highest Macro F1-score,
XGBoost achieved the highest balanced accuracy, and the
Neural Network achieved the highest overall accuracy.

These results demonstrate the importance of evaluating
multiple performance metrics when comparing models on
imbalanced claims data.

---

## Key Findings and Visualizations

### Injury Risk Distribution

<p align="center">
  <img src="./images/Risk_Distribution.png" width="750" alt="Injury Risk Distribution">
</p>

### Injury Risk by Industry

<p align="center">
  <img src="./images/Risk_injury_by_Industry.png" width="850" alt="Injury Risk by Industry">
</p>

### Machine Learning Model Performance

<p align="center">
  <img src="./images/Model_Perfomace.png" width="850" alt="Model Performance Comparison">
</p>

---

## Limitations

- Substantial imbalance across injury risk categories.
- Limited representation of high-risk claims.
- Engineered injury risk labels rather than observed financial severity.
- Potential limitations in generalizability beyond Oregon.
- Trade-offs between minority-class recall and precision.
- Need for further model tuning and independent validation.

Model outcomes should complement rather than replace professional claims judgment.

---

## Solution Details

<div align="center">

### Workers' Compensation Risk Analytics Dashboard

[![Open Application](https://img.shields.io/badge/Open-Live%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sushma-kafle-ads-599-capstone-project-app-ngdkub.streamlit.app/)

</div>

An interactive web application was developed using Streamlit to translate machine learning outcomes into accessible analytical insights.

### Application Features

| Component | Functionality |
|---|---|
| Executive Overview | Key project statistics and historical risk distribution |
| Injury Risk Analysis | Interactive filtering of risk categories |
| Model Comparison | Dynamic selection of models and evaluation metrics |
| Data Visualization | Color-coded risk distributions and performance charts |
| CSV Export | Downloadable analytical summaries |
| About the Project | Research methodology and responsible-use information |

### How Users Interact

1. Navigate to the desired analytical section.
2. Select injury risk categories to explore historical claim distributions.
3. Compare claim counts and proportional distributions.
4. Select machine learning models and evaluation metrics.
5. Examine comparative performance visualizations.
6. Download analytical summaries for further investigation.

The application serves as a research-oriented decision-support artifact, bridging computational modeling and stakeholder-level interpretation.

It currently supports historical analysis and model performance exploration rather than individual claim-level predictive inference.

---

## Concluding Summary

This study demonstrates the potential of machine learning
to support workers' compensation injury risk analysis.

The findings highlight the importance of class imbalance,
appropriate evaluation metrics, and responsible interpretation
of predictive outcomes.

The interactive analytical dashboard translates research
findings into accessible insights. However, further validation
is necessary before applying these models to operational
claim-level decisions.

---

## Call to Action and Future Directions

Further research should prioritize independent validation,
minority-class performance and access to observed claim
severity outcomes before operational implementation.

- Systematic hyperparameter optimization.
- Additional cross-validation and independent test evaluation.
- Bootstrap confidence intervals for model performance.
- Explainable AI and feature importance analysis.
- Integration of trained models into the web application.
- Individual claim risk assessment and batch prediction.
- Validation using additional workers' compensation datasets.

---

## Tools & Technologies

**Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · Neural Networks · Jupyter Notebook · Streamlit · GitHub**

---

## Run the Application

```bash
git clone https://github.com/Sushma-Kafle/ADS-599-Capstone-Project.git

cd ADS-599-Capstone-Project

python3 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

streamlit run app.py
```

Alternatively, access the deployed application directly:

[Workers' Compensation Risk Analytics Dashboard](https://sushma-kafle-ads-599-capstone-project-app-ngdkub.streamlit.app/)

---

## Repository Navigation

| Resource | Description |
|---|---|
| [Main Notebook](./Final%20Capstone%20Project%20.ipynb) | Complete end-to-end analytical workflow |
| [Code Library](./code/) | Organized analytical and modeling notebooks |
| [Data](./data/) | Dataset source, documentation, and access instructions |
| [Images](./images/) | Project visuals and illustrations |
| [Other Materials](./other_materials/) | Supporting research and presentation materials |

---

## Project Contributors

| Contributor | Academic Program |
|---|---|
| Sushma Kafle | Master of Applied Data Science |
| F. Corprew | Master of Applied Data Science |

**University of San Diego**  
ADS 599 — Applied Data Science Capstone

---

## Acknowledgments

Developed as a collaborative capstone research project for the University of San Diego Master of Applied Data Science program.

Acknowledgment is extended to the Oregon Department of Consumer and Business Services for providing publicly available workers' compensation data and to the open-source data science community for the computational tools supporting this research. AI assistance supported troubleshooting, documentation and technical outputs were reviewed during project development.

---

<div align="center">

**Transforming Historical Claims Data into Actionable Analytical Insights**

University of San Diego · Applied Data Science · 2026

</div>
