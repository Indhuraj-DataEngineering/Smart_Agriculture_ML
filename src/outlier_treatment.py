import pandas as pd
import os

# Load cleaned dataset
df = pd.read_csv("data/processed/crop_yield_cleaned.csv")

print("Original Dataset Shape:", df.shape)

# Check numeric columns
numeric_columns = [
    "Area",
    "Production",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Yield"
]

print("\nNegative Value Check:")

for column in numeric_columns:
    print(f"{column}: {(df[column] < 0).sum()}")

# Remove only invalid negative values
valid_data = df[(df[numeric_columns] >= 0).all(axis=1)].copy()

removed_records = len(df) - len(valid_data)

print("\nOutlier Treatment Results")
print("Original Records:", len(df))
print("Removed Invalid Records:", removed_records)
print("Remaining Records:", len(valid_data))

# Save treated dataset
os.makedirs("data/processed", exist_ok=True)

valid_data.to_csv(
    "data/processed/crop_yield_treated.csv",
    index=False
)

print("\nOutlier Treatment Completed Successfully!")
print("Saved: data/processed/crop_yield_treated.csv")