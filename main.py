from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import prepare_data
from src.pipeline import create_pipeline
from src.evaluation import evaluate_model
from src.explainability import explain_model
from src.model_utils import save_model


# --------------------------------------------------
# 1. Load Data
# --------------------------------------------------

df = load_data()


# --------------------------------------------------
# 2. Basic Data Preprocessing
# --------------------------------------------------

df = preprocess_data(df)


# --------------------------------------------------
# 3. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = prepare_data(df)

print("Training Features:", X_train.shape)
print("Testing Features :", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels :", y_test.shape)


# --------------------------------------------------
# 4. Create Production Pipeline
# --------------------------------------------------

pipeline = create_pipeline(X_train)

print("\nPipeline created successfully.")


# --------------------------------------------------
# 5. Train Pipeline
# --------------------------------------------------

pipeline.fit(
    X_train,
    y_train
)

print("Pipeline trained successfully.")


# --------------------------------------------------
# 6. Make Predictions
# --------------------------------------------------

predictions = pipeline.predict(
    X_test
)

probabilities = pipeline.predict_proba(
    X_test
)

print("\nPredictions:")
print(predictions[:5])

print("\nPrediction Probabilities:")
print(probabilities[:5])


# --------------------------------------------------
# 7. Model Evaluation
# --------------------------------------------------

print("\nModel Evaluation:")

evaluate_model(
    pipeline,
    X_test,
    y_test
)


# --------------------------------------------------
# 8. SHAP Explainability
# --------------------------------------------------

print("\nSHAP Explainability:")

preprocessor = pipeline.named_steps["preprocessor"]
trained_model = pipeline.named_steps["model"]

X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

explain_model(
    trained_model,
    X_train_transformed,
    X_test_transformed
)


# --------------------------------------------------
# 9. Save Complete Pipeline
# --------------------------------------------------

save_model(
    pipeline,
    "models/churn_pipeline.pkl"
)

print("\nComplete pipeline saved successfully.")
