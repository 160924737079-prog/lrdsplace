import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import r2_score
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("placement_package_dataset.csv")

# ==========================
# Required Features
# ==========================

features = [
    "cgpa",
    "branch",
    "internships_count",
    "projects_count",
    "coding_skill_score",
    "aptitude_score",
    "communication_skill_score",
    "certifications_count"
]

target = "salary_package_lpa"

X = df[features]
y = df[target]

# ==========================
# Categorical/Numerical
# ==========================

categorical = ["branch"]

numerical = [
    "cgpa",
    "internships_count",
    "projects_count",
    "coding_skill_score",
    "aptitude_score",
    "communication_skill_score",
    "certifications_count"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical)
    ]
)

# ==========================
# Models
# ==========================

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "SVR": SVR()
}

# Optional (Install xgboost first)
try:
    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        random_state=42,
        objective="reg:squarederror"
    )
except:
    print("XGBoost not installed.")

# ==========================
# Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

best_model = None
best_score = -999

print("\nTraining Models...\n")

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)

    score = r2_score(y_test, pred)

    print(f"{name} R² Score : {score:.4f}")

    if score > best_score:
        best_score = score
        best_model = pipeline

print("\nBest Model Saved Successfully!")

joblib.dump(best_model, "placement_package_model.pkl")