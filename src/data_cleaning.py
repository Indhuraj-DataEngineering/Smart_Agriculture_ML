
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "crop_yield.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "crop_yield_cleaned.csv"

# Load dataset
df = pd.read_csv(RAW_FILE)

print("Original dataset shape:", df.shape)

# 1. Remove exact duplicate records
df = df.drop_duplicates()

# 2. Handle missing values
df = df.dropna(subset=["Crop", "Crop_Year", "Season", "State", "Area", "Production", "Yield"])

# 3. Remove invalid numerical records
df = df[
    (df["Area"] > 0) &
    (df["Production"] >= 0) &
    (df["Annual_Rainfall"] >= 0) &
    (df["Fertilizer"] >= 0) &
    (df["Pesticide"] >= 0) &
    (df["Yield"] >= 0)
]

# 4. Remove unnecessary spaces from categorical columns
df["Crop"] = df["Crop"].str.strip()
df["Season"] = df["Season"].str.strip()
df["State"] = df["State"].str.strip()

# 5. Reset index
df = df.reset_index(drop=True)

# 6. Save cleaned dataset
PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED_FILE, index=False)

# 7. Display cleaning results
print("\nData cleaning completed!")
print("Cleaned dataset shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\nCleaned dataset saved to:", PROCESSED_FILE)
print("\nFirst 5 cleaned records:")
print(df.head())
