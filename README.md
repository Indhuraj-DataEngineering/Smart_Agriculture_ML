# 🌾 Smart Agriculture – Crop Yield Prediction

## 📌 Project Overview

AgriPredict is an end-to-end Machine Learning project designed to predict agricultural crop yield using historical agricultural data.

The project covers the complete Machine Learning workflow, including data cleaning, Exploratory Data Analysis (EDA), outlier treatment, feature engineering, model training, model comparison, hyperparameter tuning, and deployment using Flask.

The application allows users to enter agricultural parameters and receive a predicted crop yield.

## 🚀 Live Application

**Live Demo:** https://smart-agriculture-ml-s67r.onrender.com

## 🎯 Project Objectives

- Analyze historical agricultural data.
- Understand factors affecting crop yield.
- Perform data preprocessing and exploratory data analysis.
- Engineer meaningful agricultural features.
- Train and compare Machine Learning regression models.
- Select the best-performing model.
- Develop a web-based prediction application.
- Deploy the application online.

## 📊 Dataset

The dataset contains **19,689 records** with the following original features:

| Feature | Description |
|---|---|
| Crop | Crop name |
| Crop_Year | Year of cultivation |
| Season | Agricultural season |
| State | State where the crop was cultivated |
| Area | Cultivated area |
| Production | Total crop production |
| Annual_Rainfall | Annual rainfall |
| Fertilizer | Fertilizer usage |
| Pesticide | Pesticide usage |
| Yield | Target variable |

**Target Variable:** Yield

Production was excluded from model inputs to reduce the risk of target leakage.

## 🛠️ Project Workflow

### 1. Data Cleaning
- Checked dataset quality.
- Handled data preparation and cleaning.
- Prepared data for analysis and model development.

### 2. Exploratory Data Analysis (EDA)
- Analyzed distributions and patterns.
- Explored agricultural features.
- Visualized relationships between features and crop yield.

### 3. Outlier Detection and Treatment
- Identified outliers in numerical features.
- Applied outlier treatment during preprocessing.

### 4. Feature Engineering

Created two additional features:

- **Fertilizer_per_Area** = Fertilizer / Area
- **Pesticide_per_Area** = Pesticide / Area

These features represent fertilizer and pesticide usage relative to cultivated area.

### 5. Model Training

Trained and compared the following regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### 6. Model Evaluation

Evaluated models using:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

### 7. Model Selection

Random Forest performed best among the compared models on the evaluation dataset.

### 8. Model Tuning

Performed hyperparameter tuning to attempt to improve model performance. The tuned model did not outperform the original Random Forest model in the comparison.

### 9. Web Application

Developed a Flask application that allows users to enter agricultural parameters and obtain a crop yield prediction.

### 10. Deployment

Deployed the Flask application using Render.

## 📈 Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 149.8565 | 895.0924 | 0.0001 |
| Decision Tree | 11.1789 | 175.6120 | 0.9615 |
| Random Forest | 9.4895 | 127.0180 | 0.9799 |
| Gradient Boosting | 12.7437 | 143.5153 | 0.9743 |

**Selected Model: Random Forest Regressor**

- MAE: 9.4895
- RMSE: 127.0180
- R² Score: 0.9799

These scores reflect the evaluation performed during this project and do not guarantee performance across unseen agricultural regions or future years.

## 💻 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Flask
- HTML
- CSS
- Joblib
- Git
- GitHub
- Render

## 📁 Project Structure

```text
Smart_Agriculture_ML/
│
├── data/
│   ├── raw/
│   │   └── crop_yield.csv
│   └── processed/
│       ├── crop_yield_cleaned.csv
│       ├── crop_yield_treated.csv
│       └── crop_yield_featured.csv
│
├── notebooks/
│   └── 01_EDA.py
│
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── visualization.py
│   ├── outlier_detection.py
│   ├── outlier_treatment.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_tuning.py
│   └── prediction.py
│
├── models/
│   ├── best_crop_yield_model.pkl
│   └── tuned_crop_yield_model.pkl
│
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
│
├── visualizations/
├── requirements.txt
└── README.md
```

## ⚙️ How to Run the Project Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/Indhuraj-DataEngineering/Smart_Agriculture_ML.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Smart_Agriculture_ML
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Flask Application

```bash
python app/app.py
```

### Step 5: Open the Application

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## 🔮 Application Inputs

The web application accepts:

- Crop
- Crop Year
- Season
- State
- Area
- Annual Rainfall
- Fertilizer
- Pesticide

The application calculates the engineered features and uses the saved Machine Learning model to generate a yield prediction.

## 📌 Future Improvements

- Validate model performance across different crops and states.
- Improve generalization testing using future-year data.
- Explore additional Machine Learning algorithms.
- Improve the web application interface.
- Incorporate additional agricultural and environmental features.

## 👩‍💻 Author

**Indhuraj**

GitHub: https://github.com/Indhuraj-DataEngineering

---

⭐ If you find this project interesting, feel free to explore the repository and live application.
