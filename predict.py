from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import prepare_data
from src.model_utils import load_model
from src.prediction import predict_customer


# --------------------------------------------------
# 1. Load Data
# --------------------------------------------------

df = load_data()

df = preprocess_data(df)


# --------------------------------------------------
# 2. Prepare Test Data
# --------------------------------------------------

X_train, X_test, y_train, y_test = prepare_data(df)


# --------------------------------------------------
# 3. Load Saved Pipeline
# --------------------------------------------------

pipeline = load_model(
    "models/churn_pipeline.pkl"
)

print("Saved pipeline loaded successfully.")


# --------------------------------------------------
# 4. Predict
# --------------------------------------------------

predictions, probabilities = predict_customer(
    pipeline,
    X_test
)


# --------------------------------------------------
# 5. Display Results
# --------------------------------------------------

print("\nPredictions:")
print(predictions[:10])

print("\nProbabilities:")
print(probabilities[:10])