import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data_preprocessing import preprocess_data


def tune_model(X_train, y_train, X_test, y_test):

    print("\n" + "=" * 50)
    print("Hyperparameter Tuning")
    print("=" * 50)

    # Create Random Forest Model
    model = RandomForestClassifier(random_state=42)

    # Parameter Grid
    param_grid = {

        "n_estimators": [50, 100, 200],

        "max_depth": [5, 10, 20, None],

        "min_samples_split": [2, 5, 10],

        "min_samples_leaf": [1, 2, 4],

        "bootstrap": [True, False],

        "criterion": ["gini", "entropy"]

    }

    # Apply GridSearchCV
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1
    )

    # Train Model
    grid.fit(X_train, y_train)

    print("\nHyperparameter Tuning Completed!")

    # Best Parameters
    print("\nBest Parameters")
    print(grid.best_params_)

    # Best CV Score
    print("\nBest Cross Validation Accuracy")
    print(grid.best_score_)

    # Save CV Results
    results = pd.DataFrame(grid.cv_results_)

    results.to_csv(
        "outputs/cv_results.csv",
        index=False
    )

    print("\nCV Results Saved Successfully!")

    # Best Model
    best_model = grid.best_estimator_

    # Save Best Model
    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    print("Best Model Saved Successfully!")

    # Prediction
    y_pred = best_model.predict(X_test)

    # Evaluation Metrics
    tuned_accuracy = accuracy_score(y_test, y_pred)
    tuned_precision = precision_score(y_test, y_pred)
    tuned_recall = recall_score(y_test, y_pred)
    tuned_f1 = f1_score(y_test, y_pred)

    print("\nTuned Model Performance")
    print("-" * 30)
    print(f"Accuracy : {tuned_accuracy:.4f}")
    print(f"Precision: {tuned_precision:.4f}")
    print(f"Recall   : {tuned_recall:.4f}")
    print(f"F1 Score : {tuned_f1:.4f}")

    return (
        grid,
        best_model,
        tuned_accuracy,
        tuned_precision,
        tuned_recall,
        tuned_f1
    )


# ---------------------------------
# Run this file independently
# ---------------------------------
if __name__ == "__main__":

    # Load Dataset
    X_train, X_test, y_train, y_test = preprocess_data("data/heart.csv")

    # Tune Model
    (
        grid,
        best_model,
        tuned_accuracy,
        tuned_precision,
        tuned_recall,
        tuned_f1
    ) = tune_model(
        X_train,
        y_train,
        X_test,
        y_test
    )