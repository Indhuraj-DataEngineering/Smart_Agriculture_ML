
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed/crop_yield_cleaned.csv")

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")

print("Dataset loaded successfully!")


# ==========================================
# 2. TOP 10 CROPS BY AVERAGE YIELD
# ==========================================

crop_yield = df.groupby("Crop")["Yield"].mean()
top_crops = crop_yield.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_crops.values, y=top_crops.index)

plt.title("Top 10 Crops by Average Yield")
plt.xlabel("Average Yield")
plt.ylabel("Crop")
plt.tight_layout()

plt.savefig("visualizations/top_10_crops_yield.png")
plt.show()


# ==========================================
# 3. TOP 10 STATES BY AVERAGE YIELD
# ==========================================

state_yield = df.groupby("State")["Yield"].mean()
top_states = state_yield.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_states.values, y=top_states.index)

plt.title("Top 10 States by Average Crop Yield")
plt.xlabel("Average Yield")
plt.ylabel("State")
plt.tight_layout()

plt.savefig("visualizations/top_10_states_yield.png")
plt.show()


# ==========================================
# 4. CROP DISTRIBUTION
# ==========================================

top_crop_count = df["Crop"].value_counts().head(10)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_crop_count.values, y=top_crop_count.index)

plt.title("Top 10 Crops by Number of Records")
plt.xlabel("Number of Records")
plt.ylabel("Crop")
plt.tight_layout()

plt.savefig("visualizations/crop_distribution.png")
plt.show()


# ==========================================
# 5. YEARLY PRODUCTION TREND
# ==========================================

yearly_production = df.groupby("Crop_Year")["Production"].sum()

plt.figure(figsize=(12, 6))
sns.lineplot(x=yearly_production.index, y=yearly_production.values, marker="o")

plt.title("Yearly Agricultural Production Trend")
plt.xlabel("Year")
plt.ylabel("Total Production")
plt.tight_layout()

plt.savefig("visualizations/yearly_production.png")
plt.show()


# ==========================================
# 6. RAINFALL VS CROP YIELD
# ==========================================

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="Annual_Rainfall", y="Yield", alpha=0.5)

plt.title("Annual Rainfall vs Crop Yield")
plt.xlabel("Annual Rainfall")
plt.ylabel("Crop Yield")
plt.tight_layout()

plt.savefig("visualizations/rainfall_vs_yield.png")
plt.show()


# ==========================================
# 7. CORRELATION HEATMAP
# ==========================================

numeric_columns = [
    "Crop_Year",
    "Area",
    "Production",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Yield"
]

correlation = df[numeric_columns].corr()

plt.figure(figsize=(10, 7))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Agricultural Dataset Correlation Heatmap")
plt.tight_layout()

plt.savefig("visualizations/correlation_heatmap.png")
plt.show()


# ==========================================
# 8. COMPLETION
# ==========================================

print("\nAll visualizations created successfully!")

print("\nSaved files inside visualizations folder:")
print(os.listdir("visualizations"))
