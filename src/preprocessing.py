import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split

def load_data(path="data/dataset.csv"):
    return pd.read_csv(path)

def preprocess_data(df):
    # Target
    y = df["function_name"]

    # Features
    X = df.drop("function_name", axis=1)

    # Convert string list to actual list
    X["parameter_types"] = X["parameter_types"].apply(eval)

    # Multi-label encoding
    mlb = MultiLabelBinarizer()
    param_encoded = pd.DataFrame(
        mlb.fit_transform(X["parameter_types"]),
        columns=mlb.classes_
    )

    # One-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    cat_encoded = encoder.fit_transform(
        X[["return_type", "operation_type"]]
    )

    cat_df = pd.DataFrame(
        cat_encoded,
        columns=encoder.get_feature_names_out()
    )

    # Combine features
    X_final = pd.concat(
        [X["num_parameters"], param_encoded, cat_df],
        axis=1
    )

    return X_final, y, mlb, encoder

def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)

if __name__ == "__main__":
    df = load_data()
    X, y, mlb, encoder = preprocess_data(df)

    print("Feature shape:", X.shape)
    print("Sample features:\n", X.head())