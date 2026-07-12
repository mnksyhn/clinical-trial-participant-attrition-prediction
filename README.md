# Machine Learning Approach for Predicting Participant Attrition in Clinical Trials

## Overview

Clinical trial participant attrition is a major challenge that can affect study duration, operational efficiency, statistical power, and overall trial success.

This project aims to develop machine learning models to predict participant attrition percentage in clinical trials using trial characteristics and adverse event (AE) information.

Two modeling scenarios were evaluated:

1. **Without Adverse Event Information**
2. **With Adverse Event Information**

Explainable AI techniques were applied to interpret model predictions and identify important features contributing to participant attrition prediction.

---

# Research Question

Can machine learning models predict participant attrition risk using clinical trial characteristics and adverse event-related information?

---

# Dataset

## Source

**AstraZeneca Clinical Trial Attrition Dataset**

The dataset was developed using information collected from:

- ClinicalTrials.gov
- AACT (Aggregate Analysis of ClinicalTrials.gov)

The final dataset represents aggregated clinical trial/cohort-level information from completed respiratory disease trials.

Dataset repository:

https://github.com/AstraZeneca/CTELC-Patient-Attrition-Model/blob/master/data/analysis_ready/Indexed_Analysis_Ready.csv

## Dataset Characteristics

- Therapeutic area: Respiratory diseases
- Trial phases: Phase II–IV
- Study period: 1998–2018
- Data level: Aggregated trial/cohort-level data
- Prediction task: Regression

> Note: The analysis was performed at the aggregated trial/cohort level, not individual patient level.

---

# Prediction Target

The target variable was:

**dwp_all**

Overall participant attrition percentage due to:

- Subject-related reasons
- Site-related reasons
- Adverse event-related reasons

---

# Features

The dataset includes features from different categories:

## Clinical Trial Characteristics

- Trial duration
- Treatment duration
- Trial phase
- Number of enrolled participants


## Patient Demographics

- Mean age
- Female proportion
- Race distribution


## Disease and Sponsor Characteristics

- Disease category
- Industry sponsor information


## Geographic Characteristics

- GDP-related indicators
- Country economic tier information


## Adverse Event Information

- Serious adverse event-related attrition
- Other adverse event-related attrition
- AE category information

---

# Methodology

## Data Processing

The following preprocessing steps were applied:

- Exploratory Data Analysis
- Missing value assessment
- Feature preprocessing
- One-hot encoding for categorical variables
- Train-test split
- Group-based validation using trial identifier


## Machine Learning Models

The following regression algorithms were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor


## Hyperparameter Optimization

Hyperparameter tuning was performed using:

- RandomizedSearchCV

Optimized models:

- Random Forest
- Gradient Boosting
- CatBoost

---

# Validation Strategy

To prevent information leakage between trials:

- GroupKFold cross-validation was applied.
- Trial identifier (`nct_id`) was used as the grouping variable.

This ensured that samples from the same clinical trial were not distributed across training and validation folds.

---

# Model Performance

## Test Set Results

| Scenario | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Without AE Information | CatBoost | 8.695 | 5.827 | 0.293 |
| Without AE Information | Random Forest | 8.724 | 5.881 | 0.288 |
| With AE Information | CatBoost | 8.190 | 5.498 | 0.372 |
| With AE Information | Random Forest | 8.275 | 5.600 | 0.359 |

---

# Explainable AI

Model interpretation was performed using:

- Feature Importance
- SHAP (SHapley Additive exPlanations)

The analysis evaluated:

- Which variables contributed most to model predictions
- How individual features influenced participant attrition predictions

Important predictive features included:

- Trial duration
- Treatment duration
- Sample size
- Adverse event-related variables

---

# Key Findings

- Including adverse event information improved model performance.
- CatBoost achieved the best predictive performance among evaluated models.
- Explainability analysis provided insights into factors contributing to participant attrition prediction.

---

# Technologies

## Programming Language

- Python

## Libraries

- Pandas
- NumPy
- Scikit-learn
- CatBoost
- LightGBM
- XGBoost
- SHAP
- Matplotlib
- Seaborn

---

# Project Structure

---

# Author

**Menekşe Ayhan**

Clinical Research Coordinator | Data Analyst & Data Scientist

---
