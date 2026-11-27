
import pandas as pd
import os

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/crop_yield_cleaned.csv")

print("Original Dataset Shape:", df.shape)

# 2. Check invalid negative values
numeric_columns = [
    "Area",
    "Production",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Yield"
]

print("\n========== INVALID VALUE CHECK ==========")

for column in numeric_columns:
    count = (df[column] < 0).sum()
    print(f"{column}: {count} negative values")

# 3. Remove rows containing impossible negative values
valid_data = df[(df[numeric_columns] >= 0).all(axis=1)].copy()

removed_records = len(df) - len(valid_data)

print("\n========== OUTLIER TREATMENT ==========")
print("Original Records:", len(df))
print("Removed Invalid Records:", removed_records)
print("Remaining Records:", len(valid_data))

# 4. Preserve genuine high and low values
print("\nGenuine agricultural extreme values are retained.")
print("No IQR-based deletion has been performed.")

# 5. Save treated dataset
os.makedirs("data/processed", exist_ok=True)

valid_data.to_csv(
    "data/processed/crop_yield_treated.csv",
    index=False
)

print("\nOutlier Treatment Completed Successfully!")
print("Saved: data/processed/crop_yield_treated.csv")
