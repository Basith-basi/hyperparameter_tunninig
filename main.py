import joblib
import pandas as pd

from src.data_preprocessing import preprocess_data
from src.baseline_model import train_baseline_model
from src.hyperparameter_tuning import tune_model
from src.evaluation import evaluate_model


def main():

    print("=" * 50)
    print("Hyperparameter Tuning Project")
    print("=" * 50)

    # Data Preprocessing
    X_train, X_test, y_train, y_test = preprocess_data("data/heart.csv")

    # Baseline Model
    baseline_model, baseline_accuracy, baseline_precision, baseline_recall, baseline_f1 = train_baseline_model(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Evaluate Baseline
    evaluate_model(baseline_model, X_test, y_test)

    # Hyperparameter Tuning
    grid, best_model, tuned_accuracy, tuned_precision, tuned_recall, tuned_f1 = tune_model(
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Save Best Model
    joblib.dump(best_model, "models/best_model.pkl")

    print("\nBest Model Saved Successfully!")

    # Evaluate Tuned Model
    evaluate_model(best_model, X_test, y_test)

    # Compare Models
    comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Baseline": [
            baseline_accuracy,
            baseline_precision,
            baseline_recall,
            baseline_f1
        ],
        "Tuned": [
            tuned_accuracy,
            tuned_precision,
            tuned_recall,
            tuned_f1
        ]
    })

    comparison.to_csv(
        "outputs/model_comparison.csv",
        index=False
    )

    print("Model Comparison Saved Successfully!")
    print("\nProject Completed Successfully!")


if __name__ == "__main__":
    main()