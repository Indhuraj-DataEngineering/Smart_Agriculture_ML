import pandas as pd
import os

# Load treated dataset
df = pd.read_csv("data/processed/crop_yield_treated.csv")

print("Original Dataset Shape:", df.shape)

# Create a copy
df = df.copy()

# Create a new feature: Fertilizer per unit area
df["Fertilizer_per_Area"] = df["Fertilizer"] / df["Area"].replace(0, 1)

# Create a new feature: Pesticide per unit area
df["Pesticide_per_Area"] = df["Pesticide"] / df["Area"].replace(0, 1)

# Convert categorical columns to category type
categorical_columns = ["Crop", "Season", "State"]

for column in categorical_columns:
    df[column] = df[column].astype("category")

# Save feature-engineered dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/crop_yield_featured.csv",
    index=False
)

print("\nFeature Engineering Completed Successfully!")
print("New Dataset Shape:", df.shape)
print("\nNew Features:")
print("1. Fertilizer_per_Area")
print("2. Pesticide_per_Area")
print("\nSaved: data/processed/crop_yield_featured.csv")