
 Hyperparameter Tuning for Heart Disease Prediction

 Project Overview

This project builds a **Random Forest Classifier** to predict heart disease and improves its performance using **GridSearchCV** for hyperparameter tuning.

 Features

* Data preprocessing
* Baseline Random Forest model
* Hyperparameter tuning with GridSearchCV
* Model evaluation using Accuracy, Precision, Recall, and F1-Score
* Confusion Matrix and ROC Curve
* Model comparison (Baseline vs Tuned)
* Save trained models and cross-validation results

 Project Structure


hyperparameter_tunning/
│── data/
│── models/
│── outputs/
│── src/
│── main.py
│── README.md
│── requirements.txt


 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

 How to Run

1. Install dependencies:

   
   pip install -r requirements.txt
   
2. Run the project:

   
   python main.py


 Output

* `baseline_model.pkl`
* `best_model.pkl`
* `cv_results.csv`
* `model_comparison.csv`
* Confusion Matrix
* ROC Curve

