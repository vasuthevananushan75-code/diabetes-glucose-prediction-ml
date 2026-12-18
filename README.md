# Diabetes Glucose Prediction Using Machine Learning

An experimental Machine Learning project that estimates future blood glucose values using historical diabetes records and a Random Forest Regression model.

## Project Overview

This project explores supervised machine learning techniques for glucose value prediction using historical patient records.

The system uses previous glucose measurements, insulin records, meal patterns, exercise information, and special events to estimate glucose values.

The project also includes an interactive web dashboard built with Streamlit.

## Main Features

- Historical diabetes data analysis
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Time-based feature engineering
- Patient-wise cross-validation
- Machine learning algorithm comparison
- Random Forest hyperparameter optimization
- Glucose prediction application
- Interactive Streamlit dashboard
- Feature importance visualization
- Automated project testing

## Dataset Information

Dataset: UCI Diabetes Dataset

Source:
https://archive.ics.uci.edu/dataset/34/diabetes

Dataset summary from the cleaning report:

- Original records: 29,330
- Patients: 70
- Valid glucose records: 13,522
- Invalid glucose records excluded: 9

Raw patient-level data is not included in this repository.

## Machine Learning Workflow

1. Data collection
2. Data quality inspection
3. Data cleaning
4. Exploratory data analysis
5. Feature engineering
6. Algorithm comparison
7. Patient-wise nested cross-validation
8. Hyperparameter optimization
9. Final Random Forest training
10. Prediction application development
11. Dashboard development
12. Automated testing

## Machine Learning Models Compared

- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Hist Gradient Boosting Regressor
- Baseline Median
- Previous Reading
- Average Previous Three Readings

## Final Model

Selected algorithm: Random Forest Regressor

### Nested Cross-Validation Results

| Evaluation Metric | Result |
|---|---:|
| MAE | 59.40 mg/dL |
| RMSE | 75.26 mg/dL |
| R² Score | 0.1183 |

Validation method: 5-fold patient-wise nested cross-validation.

Final hyperparameter tuning Group CV MAE: 59.08 mg/dL.

These are experimental results, not clinical performance claims.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
Diabetes-Glucose-Prediction-ML/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── final_glucose_model.pkl
│   ├── final_feature_list.json
│   └── final_model_metadata.json
│
├── outputs/
│   ├── figures/
│   ├── cleaned_nested_cv_summary.csv
│   └── final_feature_importance.csv
│
├── src/
│   ├── train_final_model.py
│   ├── predict_glucose.py
│   └── test_project.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Diabetes-Glucose-Prediction-ML
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

The trained model files must be present in the models directory.

The Dataset Analysis page also requires the locally generated processed dataset.

## Run Prediction from Terminal

```bash
python src/predict_glucose.py
```

## Run Automated Tests

```bash
python src/test_project.py
```

## Project Limitations

- The dataset contains a limited number of patients.
- Predictive performance is limited.
- External validation has not been performed.
- Model outputs are experimental estimates.
- Feature importance does not establish causation.
- The model is not clinically validated.

## Disclaimer

This project is developed for educational and research purposes only.

It is not a medical diagnostic system and must not be used for treatment decisions, insulin dosing, or medication adjustments.

## Author

Machine Learning Project

Diabetes Glucose Prediction Using Python and Scikit-learn.
