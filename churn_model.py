"""
Predictive Customer Churn Analysis
Run: python churn_model.py
Install: pip install pandas numpy scikit-learn matplotlib joblib
Keep customer_churn_model_v2.csv in the same folder.
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report,
                             confusion_matrix, RocCurveDisplay)

df = pd.read_csv("customer_churn_model_v2.csv")
df["Churn"] = df["Churn"].astype(str).str.strip().str.title()
X = df.drop(columns=["CustomerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
numeric = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical = X_train.select_dtypes(exclude=["number"]).columns.tolist()

preprocess = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ]), numeric),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])
pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                 random_state=42))
])
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
prob = pipeline.predict_proba(X_test)[:, 1]

print("Precision:", precision_score(y_test, pred, zero_division=0))
print("Recall:", recall_score(y_test, pred, zero_division=0))
print("F1-score:", f1_score(y_test, pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, prob))
print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
print("Confusion matrix:\\n", confusion_matrix(y_test, pred))

RocCurveDisplay.from_predictions(y_test, prob)
plt.title("Customer Churn ROC Curve")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=160)
plt.show()

results = X_test.copy()
results.insert(0, "CustomerID", df.loc[X_test.index, "CustomerID"].values)
results["ActualChurn"] = np.where(y_test == 1, "Yes", "No")
results["PredictedChurn"] = np.where(pred == 1, "Yes", "No")
results["ChurnProbability"] = prob
results["RiskBand"] = pd.cut(prob, [-0.001, 0.30, 0.60, 1.001],
                             labels=["Low", "Medium", "High"])
results.to_csv("churn_test_predictions.csv", index=False)
joblib.dump(pipeline, "churn_logistic_regression_pipeline.joblib")
print("Saved predictions, model pipeline, and ROC curve.")
