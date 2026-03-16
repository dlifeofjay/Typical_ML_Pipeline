import joblib

def train_model(Model, X_train, y_train):
    model = Model()
    model.fit_train(X_train, y_train)
    joblib.dump(model, "artifacts/model.joblib")
    return model