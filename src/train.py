import pickle
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from preprocessing import load_data, preprocess_data, split_data

def train_model():
    # Load & preprocess
    df = load_data()
    
    X, y, mlb, encoder = preprocess_data(df)

    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Model
    model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    print("\nModel Performance:\n")
    print(classification_report(y_test, y_pred))

    # Save everything
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/mlb.pkl", "wb") as f:
        pickle.dump(mlb, f)

    with open("models/encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    with open("models/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    print("\nModel saved successfully!")

if __name__ == "__main__":
    train_model()