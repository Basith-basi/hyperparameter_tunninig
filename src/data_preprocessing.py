import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess_data(file_path):

    # Load dataset
    df = pd.read_csv(file_path)

    print("Dataset Loaded Successfully")
    print(df.head())

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Remove duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Rows: {duplicates}")

    if duplicates > 0:
        df = df.drop_duplicates()
        print("Duplicate rows removed successfully!")

    # Features and Target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print(f"\nTrain Shape: {X_train.shape}")
    print(f"Test Shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    preprocess_data("data/heart.csv")