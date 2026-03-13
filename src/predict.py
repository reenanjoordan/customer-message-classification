def predict_categories(model, vectorizer, messages):

    print("Generating predictions...")

    X_vec = vectorizer.transform(messages)

    predictions = model.predict(X_vec)

    return predictions