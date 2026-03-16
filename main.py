from data_load import load_data
from preprocessing import clean_data, preprocess, split, balance_data, last_split
from model import Model
from trainer import train_model
from evaluation import evaluate_model

def main():
    df = load_data()
    df, num_col, obj_col = clean_data(df)
    X, y = preprocess(df, num_col, obj_col)
    X_train, X_test, y_train, y_test = split(X, y)
    X_train, y_train = balance_data(X_train, y_train)
    X_train, X_test, y_train, y_test = last_split(X_train, y_train)
    model = train_model(Model, X_train, y_train)
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()


