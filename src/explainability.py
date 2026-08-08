import shap

import shap

import shap


import shap
import numpy as np
import pandas as pd


import shap
import numpy as np


def explain_model(model, X_train, X_test):

    # Ensure all features are numeric
    X_train = X_train.astype(float)
    X_test = X_test.astype(float)

    # Create SHAP explainer for the trained model
    explainer = shap.Explainer(
        model,
        X_train
    )

    # Generate explanations for test data
    shap_values = explainer(X_test)

    # Ensure SHAP values are numeric
    shap_values.values = np.asarray(
        shap_values.values,
        dtype=np.float64
    )

    print(
        "SHAP values shape:",
        shap_values.values.shape
    )

    print(
        "SHAP values dtype:",
        shap_values.values.dtype
    )

    # Global feature importance
    shap.plots.bar(shap_values)

    # Distribution of feature impact
    shap.plots.beeswarm(shap_values)