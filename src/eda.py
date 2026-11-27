
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed/crop_yield_cleaned.csv")

print("\n========== DATASET OVERVIEW ==========")

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nColumn Names:")
print(df.columns)


# ==========================================
# 2. CROP DISTRIBUTION
# ==========================================

print("\n========== CROP DISTRIBUTION ==========")

print("\nNumber of Unique Crops:")
print(df["Crop"].nunique())

print("\nTop 10 Crops by Number of Records:")
print(df["Crop"].value_counts().head(10))


# ==========================================
# 3. STATE DISTRIBUTION
# ==========================================

print("\n========== STATE DISTRIBUTION ==========")

print("\nNumber of Unique States:")
print(df["State"].nunique())

print("\nTop 10 States by Number of Records:")
print(df["State"].value_counts().head(10))


# ==========================================
# 4. CROP YIELD ANALYSIS
# ==========================================

print("\n========== CROP YIELD ANALYSIS ==========")

crop_yield = df.groupby("Crop")["Yield"].mean()

print("\nTop 10 Crops by Average Yield:")
print(crop_yield.sort_values(ascending=False).head(10))


# ==========================================
# 5. STATE YIELD ANALYSIS
# ==========================================

print("\n========== STATE YIELD ANALYSIS ==========")

state_yield = df.groupby("State")["Yield"].mean()

print("\nTop 10 States by Average Crop Yield:")
print(state_yield.sort_values(ascending=False).head(10))


# ==========================================
# 6. SEASON ANALYSIS
# ==========================================

print("\n========== SEASON ANALYSIS ==========")

print("\nNumber of Records by Season:")
print(df["Season"].value_counts())

season_yield = df.groupby("Season")["Yield"].mean()

print("\nAverage Yield by Season:")
print(season_yield)


# ==========================================
# 7. YEARLY PRODUCTION ANALYSIS
# ==========================================

print("\n========== YEARLY PRODUCTION ANALYSIS ==========")

yearly_production = df.groupby("Crop_Year")["Production"].sum()

print("\nYearly Production:")
print(yearly_production)


# ==========================================
# 8. RAINFALL ANALYSIS
# ==========================================

print("\n========== RAINFALL ANALYSIS ==========")

print("\nAverage Annual Rainfall:")
print(df["Annual_Rainfall"].mean())

print("\nMaximum Annual Rainfall:")
print(df["Annual_Rainfall"].max())

print("\nMinimum Annual Rainfall:")
print(df["Annual_Rainfall"].min())


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df[
    ["Crop_Year", "Area", "Production",
     "Annual_Rainfall", "Fertilizer",
     "Pesticide", "Yield"]
].corr()

print(correlation)

print("\nEDA Basic Analysis Completed Successfully!")
