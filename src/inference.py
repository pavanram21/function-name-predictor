import pickle
import pandas as pd

# Load saved components
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/mlb.pkl", "rb") as f:
    mlb = pickle.load(f)

with open("models/encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


def preprocess_input(sample):
    df = pd.DataFrame([sample])

    # Convert list properly
    df["parameter_types"] = df["parameter_types"].apply(lambda x: x)

    # Encode parameter types
    param_encoded = pd.DataFrame(
        mlb.transform(df["parameter_types"]),
        columns=mlb.classes_
    )

    # Encode categorical features
    cat_encoded = encoder.transform(
        df[["return_type", "operation_type"]]
    )

    cat_df = pd.DataFrame(
        cat_encoded,
        columns=encoder.get_feature_names_out()
    )

    # Combine features
    X_final = pd.concat(
        [df["num_parameters"], param_encoded, cat_df],
        axis=1
    )

    return X_final


def predict(sample):
    X = preprocess_input(sample)
    probs = model.predict_proba(X)
    prediction = model.predict(X)

    return {    
    "prediction": label_encoder.inverse_transform(prediction)[0],
    "confidence": round(float(max(probs[0]) * 100), 2)
    
}
    


if __name__ == "__main__":

    samples = [
        {
            "num_parameters": 2,
            "parameter_types": ["int", "int"],
            "return_type": "int",
            "operation_type": "addition"
        },
        {
            "num_parameters": 1,
            "parameter_types": ["list"],
            "return_type": "list",
            "operation_type": "sorting"
        },
        {
            "num_parameters": 2,
            "parameter_types": ["int", "int"],
            "return_type": "int",
            "operation_type": "subtraction"
        }
    ]

    for sample in samples:
        result = predict(sample)

        print("\nInput:", sample)
        print("Predicted function name:", result["prediction"])
        print("Confidence:", result["confidence"], "%")
