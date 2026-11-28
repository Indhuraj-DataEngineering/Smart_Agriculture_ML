
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained Random Forest model
model = joblib.load("models/best_crop_yield_model.pkl")

# Load dataset categories
df = pd.read_csv("data/processed/crop_yield_featured.csv")

crops = sorted(df["Crop"].dropna().unique().tolist())
seasons = sorted(df["Season"].dropna().unique().tolist())
states = sorted(df["State"].dropna().unique().tolist())


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None
    form_data = {}

    if request.method == "POST":

        form_data = request.form.to_dict()

        try:
            crop = request.form["crop"]
            year = int(request.form["year"])
            season = request.form["season"]
            state = request.form["state"]

            area = float(request.form["area"])
            rainfall = float(request.form["rainfall"])
            fertilizer = float(request.form["fertilizer"])
            pesticide = float(request.form["pesticide"])

            if area <= 0 or min(rainfall, fertilizer, pesticide) < 0:
                raise ValueError("Invalid input values")

            if crop not in crops or season not in seasons or state not in states:
                raise ValueError("Invalid category selected")

            input_data = pd.DataFrame([{
                "Crop": crop,
                "Crop_Year": year,
                "Season": season,
                "State": state,
                "Area": area,
                "Annual_Rainfall": rainfall,
                "Fertilizer": fertilizer,
                "Pesticide": pesticide,
                "Fertilizer_per_Area": fertilizer / area,
                "Pesticide_per_Area": pesticide / area
            }])

            result = model.predict(input_data)[0]
            prediction = round(float(result), 2)

        except (ValueError, KeyError):
            error = "Please enter valid values in all fields."

        except Exception as e:
            error = f"Prediction failed: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        crops=crops,
        seasons=seasons,
        states=states,
        form_data=form_data
    )


if __name__ == "__main__":
    app.run(debug=True)
