# Intelligent Financial Health and Credit Scoring System

## Project Overview

The Intelligent Financial Health and Credit Scoring System is a Machine Learning-based web application that predicts the likelihood of a customer experiencing serious financial delinquency within the next two years.

The system analyzes financial information, credit utilization, repayment history, income, and other credit-related details to estimate default probability and classify customers into different risk categories.

## Objectives

- Predict customer credit default risk using Machine Learning.
- Analyze customer financial and credit history.
- Compare Logistic Regression and XGBoost algorithms.
- Identify customers with different levels of credit risk.
- Provide real-time predictions through a Flask web application.
- Support batch predictions using CSV file uploads.

## Dataset

**Dataset:** Give Me Some Credit  
**Source:** Kaggle  
**Records:** 150,000  
**Target Variable:** SeriousDlqin2yrs

The target variable indicates whether a customer experienced serious delinquency within two years.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)
- Flask
- HTML
- CSS
- Jupyter Notebook

## Machine Learning Algorithms

1. Logistic Regression
2. XGBoost Classifier

XGBoost was selected as the final model based on its evaluation performance.

## Project Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Missing value treatment
5. Outlier handling
6. Feature engineering
7. Feature scaling
8. Class imbalance handling using SMOTE
9. Model training and comparison
10. Model evaluation and threshold optimization
11. Flask web application development
12. Individual and batch credit risk prediction

## Key Features

- Individual credit risk prediction
- Default probability calculation
- Low, Medium, and High risk classification
- Batch prediction through CSV upload
- Downloadable prediction report
- User-friendly web interface

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd Intelligent_Financial_Credit_Scoring
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn flask joblib
```

### 6. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Project Structure

```text
Intelligent_Financial_Credit_Scoring/
│
├── app.py
├── preprocessing.py
├── train_models.py
├── optimize_threshold.py
├── Credit_Scoring_Analysis.ipynb
│
├── models/
│   ├── final_credit_scoring_bundle.pkl
│   └── preprocessing_bundle.pkl
│
├── templates/
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   ├── batch.html
│   └── about.html
│
├── static/
│   └── css/
│       └── style.css
│
├── outputs/
│   └── predictions/
│
└── README.md
```

## Model Evaluation

The project evaluates the models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC score
- Confusion Matrix

The final XGBoost model achieved a test ROC-AUC score of approximately **0.8564**.

## Disclaimer

This project is developed for academic and educational purposes. Its predictions should not be treated as professional financial advice or used as the sole basis for actual lending decisions.

## Author

**Parameshwari Veeramuthu**  
BCA – Data Science  
Vels Institute of Science, Technology & Advanced Studies

