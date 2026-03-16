from sklearn.metrics import accuracy_score, classification_report


def evaluate_model(train_model, X_test, y_test):
    model = train_model
    y_pred = model.predict_test(X_test)
    acc = accuracy_score(y_test, y_pred)
    cls = classification_report(y_test, y_pred)
    print(f"Accuracy: {acc}")
    print(f"Classification Report: {cls}")
