
import pandas as pd

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed/crop_yield_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# 2. OVERALL YIELD ANALYSIS
# ==========================================

print("\n========== OVERALL YIELD ANALYSIS ==========")

print(df["Yield"].describe())


# ==========================================
# 3. CROP-WISE OUTLIER DETECTION
# ==========================================

print("\n========== CROP-WISE OUTLIER ANALYSIS ==========")

results = []

for crop, group in df.groupby("Crop"):

    Q1 = group["Yield"].quantile(0.25)
    Q3 = group["Yield"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = group[
        (group["Yield"] < lower_limit) |
        (group["Yield"] > upper_limit)
    ]

    results.append({
        "Crop": crop,
        "Total Records": len(group),
        "Outliers": len(outliers),
        "Average Yield": round(group["Yield"].mean(), 2),
        "Lower Limit": round(lower_limit, 2),
        "Upper Limit": round(upper_limit, 2)
    })


# ==========================================
# 4. DISPLAY CROP-WISE RESULTS
# ==========================================

outlier_summary = pd.DataFrame(results)

outlier_summary = outlier_summary.sort_values(
    by="Outliers",
    ascending=False
)

print("\nCrop-wise Outlier Summary:")
print(outlier_summary.to_string(index=False))


# ==========================================
# 5. TOP 15 HIGHEST YIELD RECORDS
# ==========================================

print("\n========== TOP 15 HIGHEST YIELD RECORDS ==========")

top_records = df.nlargest(15, "Yield")

print(
    top_records[
        ["Crop", "State", "Crop_Year", "Area",
         "Production", "Yield"]
    ].to_string(index=False)
)


# ==========================================
# 6. SAVE CROP-WISE RESULTS
# ==========================================

outlier_summary.to_csv(
    "data/processed/crop_wise_outlier_summary.csv",
    index=False
)

print("\nCrop-wise Outlier Analysis Completed Successfully!")
print("Results saved to data/processed/crop_wise_outlier_summary.csv")
