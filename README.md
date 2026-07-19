# 🚗 Car Price Prediction

A machine learning project that predicts the resale (selling) price of a used car based on its age, mileage, fuel type, and other features, using **Linear Regression**. Built as an end-to-end learning project covering the full ML workflow: data cleaning, EDA, outlier removal, model training, evaluation, and deployment via a Streamlit web app.

## What it does

Given details about a used car (present/showroom price, kilometers driven, age, fuel type, seller type, transmission, and ownership history), the model predicts a likely selling price in lakhs (₹).

## Dataset

- 301 rows, sourced from a public Kaggle "Car Price Prediction" dataset
- Features: `Car_Name`, `Year`, `Present_Price`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`
- Target: `Selling_Price`

## Workflow

1. Data cleaning — removed duplicate rows
2. Feature engineering — converted `Year` into `Car_Age`
3. Categorical encoding — one-hot encoding for `Fuel_Type`, `Seller_Type`, `Transmission`
4. Exploratory Data Analysis — distribution plots, scatterplots, correlation heatmap
5. Outlier removal — Z-score method on `Kms_Driven` and `Present_Price`
6. Feature scaling — `StandardScaler`
7. Model — `LinearRegression` (scikit-learn)
8. Evaluation — RMSE and R²
9. Deployment — interactive Streamlit app

## Results

| Metric | Value |
|---|---|
| RMSE | 1.69 lakhs |
| R² | 0.842 |

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · SciPy · Streamlit · Joblib

## Running locally

```bash
git clone https://github.com/OjasCoder07/Car-Prediction-Model.git
cd Car-Prediction-Model

pip install -r requirements.txt

streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Project structure

```
├── app.py                  # Streamlit web app
├── car_price_model.pkl     # Trained model
├── scaler.pkl               # Fitted StandardScaler
├── columns.pkl               # Feature column order (for consistent input encoding)
├── notebooks/               # Jupyter notebook with full EDA + training pipeline
├── data/                    # Raw dataset
├── requirements.txt
└── README.md
```

## Limitations

This model is a Linear Regression fit on a small (301-row) dataset dominated by budget-to-midrange cars with modest mileage and age. It performs reliably within that range, but **does not extrapolate well** to inputs far outside the training distribution — for example, very high `Present_Price` (luxury cars) or very high `Kms_Driven`/`Car_Age` combinations can produce unrealistic predictions. The app includes a basic range check to warn users when inputs fall outside the training data's typical range.

## Learning project

This project was built to understand the complete scikit-learn ML pipeline (data → model → deployment) before applying similar techniques to real-world engineering datasets.
