import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/B.csv")
df = df.drop(columns=["student_id"])

df["total_skill_score"] = df["technical_skill_score"] + df["soft_skill_score"]

df["academic_performance"] = (
    df["ssc_percentage"] +
    df["hsc_percentage"] +
    df["degree_percentage"] +
    df["cgpa"] * 25
) / 4

df["experience_score"] = (
    df["internship_count"] +
    df["live_projects"] +
    df["work_experience_months"] / 12 +
    df["certifications"]
)

X = df.drop(columns=["placement_status", "salary_package_lpa"])
y_class = df["placement_status"]
y_reg = df["salary_package_lpa"]

X_train, X_test, y_class_train, y_class_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

_, _, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(include="object").columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

models_class = {
    "logistic": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(),
    "rf2": RandomForestClassifier(n_estimators=200)
}

models_reg = {
    "linear": LinearRegression(),
    "rf": RandomForestRegressor(),
    "rf2": RandomForestRegressor(n_estimators=200)
}

best_class_model = None
best_f1 = 0

for name, model in models_class.items():
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", model)
    ])
    
    pipeline.fit(X_train, y_class_train)
    preds = pipeline.predict(X_test)

    f1 = f1_score(y_class_test, preds)

    if f1 > best_f1:
        best_f1 = f1
        best_class_model = pipeline

print("Best Classification F1:", best_f1)

best_reg_model = None
best_r2 = -np.inf

for name, model in models_reg.items():
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", model)
    ])
    
    pipeline.fit(X_train, y_reg_train)
    preds = pipeline.predict(X_test)

    r2 = r2_score(y_reg_test, preds)

    if r2 > best_r2:
        best_r2 = r2
        best_reg_model = pipeline
print("Best Regression R2:", best_r2)

os.makedirs("models", exist_ok=True)
with open("models/class_model.pkl", "wb") as f:
    pickle.dump(best_class_model, f)
with open("models/reg_model.pkl", "wb") as f:
    pickle.dump(best_reg_model, f)