import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from src.data_preprocessing import preprocess_data


def evaluate_model(model, X_test, y_test):

    print("\nEvaluating Model...")

    # Predict Class Labels
    y_pred = model.predict(X_test)

    # Predict Probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # -------------------------
    # Classification Report
    # -------------------------
    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred))

    # -------------------------
    # Confusion Matrix
    # -------------------------
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease","Disease"],
        yticklabels=["No Disease","Disease"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.savefig("outputs/confusion_matrix.png")

    plt.close()

    print("Confusion Matrix saved to outputs/confusion_matrix.png")
    # -------------------------
    # ROC Curve
    # -------------------------
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.2f}"
    )

    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.savefig("outputs/roc_curve.png")

    plt.close()

    
print("ROC Curve saved to outputs/roc_curve.png")


if __name__ == "__main__":

    # Load Data
    X_train, X_test, y_train, y_test = preprocess_data("data/heart.csv")

    # Load Baseline Model
    model = joblib.load("models/baseline_model.pkl")

    # Evaluate
    evaluate_model(model, X_test, y_test)