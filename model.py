# ===============================================================
# EMPLOYEE ATTRITION PREDICTION MODEL - TRAIN, EVALUATE & SAVE
# ===============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import joblib
import os

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb

warnings.filterwarnings("ignore")

# ===============================================================
# LOAD DATASET
# ===============================================================
df = pd.read_csv("Dataset/Dataset.csv")

print(f"✅ Dataset loaded with shape: {df.shape}")
print(f"Class distribution:\n{df['Attrition'].value_counts(normalize=True) * 100}\n")

# ===============================================================
# ENCODE CATEGORICAL FEATURES
# ===============================================================
df['Attrition'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
df['Gender'] = df['Gender'].apply(lambda x: 1 if x == 'Male' else 0)
df['Over18'] = df['Over18'].apply(lambda x: 1 if x == 'Y' else 0)
df['OverTime'] = df['OverTime'].apply(lambda x: 1 if x == 'Yes' else 0)

# One-hot encode categorical features
cat_cols = ['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus']
df = df.drop(cat_cols, axis=1).join(pd.get_dummies(df[cat_cols], dtype=int))

# Drop unnecessary columns
df = df.drop(['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'], axis=1)

# ===============================================================
# SPLIT DATA
# ===============================================================
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Handle imbalance using SMOTE
print("🔄 Balancing dataset using SMOTE...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print(f"Class distribution after SMOTE:\n{pd.Series(y_res).value_counts()}\n")

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

# ===============================================================
# STANDARDIZATION FOR SCALING MODELS
# ===============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================================================
# TRAIN MODELS
# ===============================================================
# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss', use_label_encoder=False, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000, solver='lbfgs')
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

# Voting Ensemble
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(max_iter=1000, solver='lbfgs'))
])

voting_clf = VotingClassifier(
    estimators=[
        ('rf', rf_model),
        ('xgb', xgb_model),
        ('lr', lr_pipeline)
    ],
    voting='soft'
)
voting_clf.fit(X_train_scaled, y_train)
voting_pred = voting_clf.predict(X_test_scaled)

# Stacking Ensemble
estimators = [
    ('rf', rf_model),
    ('xgb', xgb_model),
    ('lr', lr_pipeline)
]
final_model = xgb.XGBClassifier(eval_metric='logloss', use_label_encoder=False, random_state=42)
stack_clf = StackingClassifier(estimators=estimators, final_estimator=final_model, passthrough=False)
stack_clf.fit(X_train_scaled, y_train)
stack_pred = stack_clf.predict(X_test_scaled)

# ===============================================================
# EVALUATE MODELS
# ===============================================================
def evaluate(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    print(f"\n📈 {name} Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=['Stay (0)', 'Leave (1)']))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)

evaluate("Random Forest", y_test, rf_pred)
evaluate("XGBoost", y_test, xgb_pred)
evaluate("Logistic Regression", y_test, lr_pred)
evaluate("Voting Ensemble", y_test, voting_pred)
evaluate("Stacking Ensemble", y_test, stack_pred)

# ===============================================================
# COMPARE ALL MODELS
# ===============================================================
models = {
    'Random Forest': rf_model,
    'XGBoost': xgb_model,
    'Logistic Regression': lr_model,
    'Voting Ensemble': voting_clf,
    'Stacking Ensemble': stack_clf
}

accuracies = {}
for name, model in models.items():
    if name in ['Random Forest', 'XGBoost']:
        acc = model.score(X_test, y_test)
    else:
        acc = accuracy_score(y_test, model.predict(X_test_scaled))
    accuracies[name] = acc

print("\n=== 🔍 Model Accuracy Comparison ===")
for k, v in accuracies.items():
    print(f"{k}: {v:.4f}")

# ===============================================================
# SAVE TRAINED MODELS & SCALER
# ===============================================================
os.makedirs("Saved_Models", exist_ok=True)
joblib.dump(rf_model, "Saved_Models/random_forest_model.pkl")
joblib.dump(xgb_model, "Saved_Models/xgboost_model.pkl")
joblib.dump(lr_model, "Saved_Models/logistic_regression_model.pkl")
joblib.dump(voting_clf, "Saved_Models/voting_ensemble_model.pkl")
joblib.dump(stack_clf, "Saved_Models/stacking_ensemble_model.pkl")
joblib.dump(scaler, "Saved_Models/scaler.pkl")

print("\n✅ All trained models and scaler have been saved successfully in the 'Saved_Models' folder.")
