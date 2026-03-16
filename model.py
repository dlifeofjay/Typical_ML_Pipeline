from sklearn.linear_model import LogisticRegression


class Model:
    def __init__(self):
        self.model = LogisticRegression()
        print("Loaded in model")

    def fit_train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        print(f"Successfully trained model: {self.model.score(X_train, y_train)}")

    def predict_test(self, X_test):
        return self.model.predict(X_test)