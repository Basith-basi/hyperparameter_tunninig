import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data_preprocessing import preprocess_data


def train_baseline_model(X_train, X_test, y_train, y_test):

    print("\n" + "=" * 50)
    print("Training Baseline Model")
    print("=" * 50)

    # Create Random Forest Model
    model = RandomForestClassifier(random_state=42)

    # Train the model
    model.fit(X_train, y_train)

    # Predict on test data
    y_pred = model.predict(X_test)

    # Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Print Results
    print("\nBaseline Model Performance")
    print("-" * 30)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # Save Model
    joblib.dump(model, "models/baseline_model.pkl")

    print("\nBaseline Model Saved Successfully!")
    print("Location: models/baseline_model.pkl")

    # Return model and metrics
    return model, accuracy, precision, recall, f1


# ------------------------------
# Run this file directly
# ------------------------------
if __name__ == "__main__":

    # Load Dataset
    X_train, X_test, y_train, y_test = preprocess_data("data/heart.csv")

    # Train Model
    model, accuracy, precision, recall, f1 = train_baseline_model(
        X_train,
        X_test,
        y_train,
        y_test
    )