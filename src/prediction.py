def predict_customer(pipeline, customer_data):

    prediction = pipeline.predict(
        customer_data
    )

    probability = pipeline.predict_proba(
        customer_data
    )

    return prediction, probability