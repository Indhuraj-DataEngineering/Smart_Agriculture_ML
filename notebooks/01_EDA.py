import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/crop_yield.csv")

plt.figure(figsize=(10, 6))

plt.boxplot(df["Yield"])

plt.title("Boxplot of Crop Yield")
plt.ylabel("Yield")

plt.show()