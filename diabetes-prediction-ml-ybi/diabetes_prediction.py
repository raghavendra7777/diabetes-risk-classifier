# Diabetes Prediction using Machine Learning - YBI Internship

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Step 2: Load Dataset
url = "https://github.com/YBIFoundation/Dataset/raw/main/Diabetes.csv"
diabetes = pd.read_csv(url)
print("Dataset shape:", diabetes.shape)

# Step 3: Data Exploration
print(diabetes.info())
print(diabetes.describe())

# Step 4: Handle Invalid Zero Values
cols = ['glucose','diastolic','triceps','insulin','bmi']
for col in cols:
    diabetes[col] = diabetes[col].replace(0, diabetes[col].median())

# Step 5: Define Features & Target
X = diabetes.drop('diabetes', axis=1)
y = diabetes['diabetes']

X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.3, 
                                                    random_state=42, 
                                                    stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 6: Train Models
log_model = LogisticRegression(max_iter=500)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

# Step 7: Evaluate Models
def evaluate_model(name, y_test, y_pred):
    print(f"\nModel: {name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

evaluate_model("Logistic Regression", y_test, y_pred_log)
evaluate_model("Random Forest", y_test, y_pred_rf)
evaluate_model("XGBoost", y_test, y_pred_xgb)

# Step 8: Feature Importance
rf_importances = pd.Series(rf_model.feature_importances_, index=diabetes.drop('diabetes',axis=1).columns)
xgb_importances = pd.Series(xgb_model.feature_importances_, index=diabetes.drop('diabetes',axis=1).columns)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
rf_importances.sort_values().plot(kind='barh', title="Random Forest Feature Importance")
plt.subplot(1,2,2)
xgb_importances.sort_values().plot(kind='barh', title="XGBoost Feature Importance")
plt.show()
