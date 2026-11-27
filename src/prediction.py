
import joblib
import pandas as pd

# Load the best trained model
model = joblib.load("models/best_crop_yield_model.pkl")

print("\n===================================")
print("     SMART AGRICULTURE SYSTEM")
print("       CROP YIELD PREDICTION")
print("===================================")

# Get user inputs
crop = input("Enter Crop Name: ")
year = int(input("Enter Crop Year: "))
season = input("Enter Season: ")
state = input("Enter State: ")

area = float(input("Enter Area: "))
rainfall = float(input("Enter Annual Rainfall: "))
fertilizer = float(input("Enter Fertilizer: "))
pesticide = float(input("Enter Pesticide: "))

# Feature engineering
fertilizer_per_area = fertilizer / area if area != 0 else 0
pesticide_per_area = pesticide / area if area != 0 else 0

# Prepare input data
input_data = pd.DataFrame([{
    "Crop": crop,
    "Crop_Year": year,
    "Season": season,
    "State": state,
    "Area": area,
    "Annual_Rainfall": rainfall,
    "Fertilizer": fertilizer,
    "Pesticide": pesticide,
    "Fertilizer_per_Area": fertilizer_per_area,
    "Pesticide_per_Area": pesticide_per_area
}])

# Predict yield
prediction = model.predict(input_data)[0]

print("\n===================================")
print("       PREDICTION RESULT")
print("===================================")

print("Crop:", crop)
print("State:", state)
print("Predicted Crop Yield:", round(prediction, 2))

print("\nPrediction Completed Successfully!")
