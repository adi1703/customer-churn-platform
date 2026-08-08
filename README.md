# Customer Churn Prediction Platform

An end-to-end machine learning platform that predicts whether a customer is likely to churn.

The project demonstrates the complete machine learning workflow from data preprocessing and feature engineering to model training, evaluation, explainability, model serialization, and prediction.

---

## Project Objective

Customer churn is an important business problem because losing existing customers can significantly impact revenue.

The objective of this project is to build a machine learning system that:

- Cleans customer data
- Handles missing values
- Processes categorical features
- Trains a classification model
- Predicts customer churn
- Produces churn probabilities
- Evaluates model performance
- Provides model explainability using SHAP
- Saves the complete ML pipeline
- Loads the trained pipeline for future predictions

---

## Project Architecture

```text
Customer Dataset
       |
       v
Data Loading
       |
       v
Data Preprocessing
       |
       v
Train/Test Split
       |
       v
ML Pipeline
   +-----------+
   | Imputation|
   +-----------+
       |
       v
One-Hot Encoding
       |
       v
Logistic Regression
       |
       +----------------+
       |                |
       v                v
   Evaluation        SHAP
       |
       v
Saved ML Pipeline
       |
       v
Prediction Service