import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from data_preprocessing import preprocess_data


# Load Data
X_train, X_test, y_train, y_test = preprocess_data("data/heart.csv")

# Load Best Model
best_model = joblib.load("models/best_model.pkl")

# Prediction
y_pred = best_model.predict(X_test)

# Probability
y_prob = best_model.predict_proba(X_test)[:,1]

print("\nEvaluation of Tuned Model")

print("Accuracy :", accuracy_score(y_test,y_pred))
print("Precision :", precision_score(y_test,y_pred))
print("Recall :", recall_score(y_test,y_pred))
print("F1 Score :", f1_score(y_test,y_pred))

print("\nClassification Report")

print(classification_report(y_test,y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test,y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Best Model Confusion Matrix")

plt.savefig("outputs/best_confusion_matrix.png")

plt.close()

# ROC Curve
fpr,tpr,_ = roc_curve(y_test,y_prob)

roc_auc = auc(fpr,tpr)

plt.figure(figsize=(6,5))

plt.plot(fpr,tpr,label=f"AUC={roc_auc:.2f}")

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Best Model ROC Curve")

plt.legend()

plt.savefig("outputs/best_roc_curve.png")

plt.close()

print("\nEvaluation Completed")
