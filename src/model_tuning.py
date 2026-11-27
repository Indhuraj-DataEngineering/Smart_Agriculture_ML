
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/processed/crop_yield_featured.csv")

print("Dataset Shape:", df.shape)

# 2. Select features and target
X = df[
    [
        "Crop",
        "Crop_Year",
        "Season",
        "State",
        "Area",
        "Annual_Rainfall",
        "Fertilizer",
        "Pesticide",
        "Fertilizer_per_Area",
        "Pesticide_per_Area"
    ]
]

y = df["Yield"]

# 3. Identify columns
categorical_columns = ["Crop", "Season", "State"]

numerical_columns = [
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Fertilizer_per_Area",
    "Pesticide_per_Area"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_columns
        )
    ]
)

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 6. Create pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            random_state=42,
            n_jobs=1
        ))
    ]
)

# 7. Define hyperparameters
param_grid = {
    "model__n_estimators": [100, 150, 200],
    "model__max_depth": [None, 15, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.8]
}

# 8. Randomized Search CV
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=8,
    cv=3,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nStarting Hyperparameter Tuning...")

random_search.fit(X_train, y_train)

# 9. Best parameters
print("\n========== BEST PARAMETERS ==========")
print(random_search.best_params_)

print("\nBest Cross Validation RMSE:")
print(-random_search.best_score_)

# 10. Evaluate tuned model
best_model = random_search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== TUNED MODEL PERFORMANCE ==========")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# 11. Save tuned model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/tuned_crop_yield_model.pkl"
)

# 12. Save tuning results
results = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2 Score"],
    "Value": [mae, rmse, r2]
})

results.to_csv(
    "data/processed/tuned_model_results.csv",
    index=False
)

print("\nHyperparameter Tuning Completed Successfully!")
print("Saved: models/tuned_crop_yield_model.pkl")
print("Saved: data/processed/tuned_model_results.csv")
