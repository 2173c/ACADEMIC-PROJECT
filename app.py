# ===============================================================
# EMPLOYEE ATTRITION PREDICTION - LOAD MODELS & PREDICT
# ===============================================================

import pandas as pd
import joblib
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# ===============================================================
# LOAD SAVED MODELS & SCALER
# ===============================================================
print("📦 Loading saved models...")
rf_model = joblib.load("Saved_Models/random_forest_model.pkl")
xgb_model = joblib.load("Saved_Models/xgboost_model.pkl")
lr_model = joblib.load("Saved_Models/logistic_regression_model.pkl")
voting_clf = joblib.load("Saved_Models/voting_ensemble_model.pkl")
stack_clf = joblib.load("Saved_Models/stacking_ensemble_model.pkl")
scaler = joblib.load("Saved_Models/scaler.pkl")
print("✅ Models and scaler loaded successfully.\n")

# ===============================================================
# LOAD REFERENCE TRAINING DATA (for consistent column alignment)
# ===============================================================
train_df = pd.read_csv("Dataset/Dataset.csv")

# ===============================================================
# PREPROCESSING FUNCTION
# ===============================================================
def preprocess_input(df_input, reference_df):
    df = df_input.copy()

    # Encode binary categorical columns
    df['Attrition'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    df['Gender'] = df['Gender'].apply(lambda x: 1 if x == 'Male' else 0)
    df['Over18'] = df['Over18'].apply(lambda x: 1 if x == 'Y' else 0)
    df['OverTime'] = df['OverTime'].apply(lambda x: 1 if x == 'Yes' else 0)

    # One-hot encode other categorical columns
    cat_cols = ['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus']
    df = df.drop(cat_cols, axis=1).join(pd.get_dummies(df[cat_cols], dtype=int))

    # Drop unnecessary columns
    df = df.drop(['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'], axis=1)

    # Reference column structure from training
    ref = reference_df.copy()
    ref['Attrition'] = ref['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    ref['Gender'] = ref['Gender'].apply(lambda x: 1 if x == 'Male' else 0)
    ref['Over18'] = ref['Over18'].apply(lambda x: 1 if x == 'Y' else 0)
    ref['OverTime'] = ref['OverTime'].apply(lambda x: 1 if x == 'Yes' else 0)
    ref = ref.drop(['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'], axis=1)
    ref = ref.drop('Attrition', axis=1)
    ref = ref.drop(['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus'], axis=1)\
             .join(pd.get_dummies(reference_df[['BusinessTravel', 'Department', 'EducationField',
                                                'JobRole', 'MaritalStatus']], dtype=int))

    # Add missing dummy columns
    for col in ref.columns:
        if col not in df.columns:
            df[col] = 0

    # Ensure same column order
    df = df[ref.columns]

    return df

# ===============================================================
# INPUT DATA
# ===============================================================
data = {
    "Age": [49],
    "Attrition": ["No"],
    "BusinessTravel": ["Travel_Frequently"],
    "DailyRate": [279],
    "Department": ["Research & Development"],
    "DistanceFromHome": [8],
    "Education": [1],
    "EducationField": ["Life Sciences"],
    "EmployeeCount": [1],
    "EmployeeNumber": [2],
    "EnvironmentSatisfaction": [3],
    "Gender": ["Male"],
    "HourlyRate": [61],
    "JobInvolvement": [2],
    "JobLevel": [2],
    "JobRole": ["Research Scientist"],
    "JobSatisfaction": [2],
    "MaritalStatus": ["Married"],
    "MonthlyIncome": [5130],
    "MonthlyRate": [24907],
    "NumCompaniesWorked": [1],
    "Over18": ["Y"],
    "OverTime": ["No"],
    "PercentSalaryHike": [23],
    "PerformanceRating": [4],
    "RelationshipSatisfaction": [4],
    "StandardHours": [80],
    "StockOptionLevel": [1],
    "TotalWorkingYears": [10],
    "TrainingTimesLastYear": [3],
    "WorkLifeBalance": [3],
    "YearsAtCompany": [10],
    "YearsInCurrentRole": [7],
    "YearsSinceLastPromotion": [1],
    "YearsWithCurrManager": [7]
}


input_df = pd.DataFrame(data)
processed_input = preprocess_input(input_df, train_df)
X_scaled = scaler.transform(processed_input)

# ===============================================================
# MAKE PREDICTIONS
# ===============================================================
print("===================================")
print("🧠 Employee Attrition Predictions\n")

pred_rf = rf_model.predict(processed_input)[0]
pred_xgb = xgb_model.predict(processed_input)[0]
pred_lr = lr_model.predict(X_scaled)[0]
pred_voting = voting_clf.predict(X_scaled)[0]
pred_stack = stack_clf.predict(X_scaled)[0]

def interpret(pred):
    return "🔴 Likely to LEAVE" if pred == 1 else "🟢 Likely to STAY"

print(f"Random Forest       : {interpret(pred_rf)}")
print(f"XGBoost             : {interpret(pred_xgb)}")
print(f"Logistic Regression : {interpret(pred_lr)}")
print(f"Voting Ensemble     : {interpret(pred_voting)}")
print(f"Stacking Ensemble   : {interpret(pred_stack)}")

print("===================================")
