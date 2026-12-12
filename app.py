
import os
import io
import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    send_file
)


# ============================================================
# 1. FLASK APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "final_credit_scoring_bundle.pkl"
)

PREPROCESSING_PATH = os.path.join(
    BASE_DIR, "models", "preprocessing_bundle.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "predictions"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD TRAINED MODEL AND PREPROCESSING OBJECTS
# ============================================================

print("Loading credit scoring model...")

model_bundle = joblib.load(MODEL_PATH)
preprocessing_bundle = joblib.load(PREPROCESSING_PATH)

model = model_bundle["model"]
THRESHOLD = float(model_bundle["threshold"])

imputer = preprocessing_bundle["imputer"]
iqr_limits = preprocessing_bundle["iqr_limits"]

FEATURE_NAMES = preprocessing_bundle["feature_names"]


# ============================================================
# 3. ORIGINAL INPUT FEATURES
# ============================================================

INPUT_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents"
]


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def create_features(data):

    data = data.copy()

    data["income_to_debt_ratio"] = (
        data["MonthlyIncome"] / (data["DebtRatio"] + 0.01)
    )

    data["utilization_per_line"] = (
        data["RevolvingUtilizationOfUnsecuredLines"]
        / (data["NumberOfOpenCreditLinesAndLoans"] + 0.01)
    )

    data["total_late_payments"] = (
        data["NumberOfTime30-59DaysPastDueNotWorse"]
        + data["NumberOfTimes90DaysLate"]
        + data["NumberOfTime60-89DaysPastDueNotWorse"]
    )

    data["age_squared"] = data["age"] ** 2

    data["income_per_age"] = (
        data["MonthlyIncome"] / (data["age"] + 0.01)
    )

    return data


# ============================================================
# 5. INPUT PREPROCESSING
# ============================================================

def preprocess_input(data):

    data = data.copy()

    # Check required columns
    missing_columns = [
        column for column in INPUT_FEATURES
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Keep the correct feature order
    data = data[INPUT_FEATURES].copy()

    # Convert values to numeric.
    # Blank values are allowed and will be median-imputed.
    for column in INPUT_FEATURES:

        original = data[column]

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid_values = original.notna() & converted.isna()

        if invalid_values.any():
            raise ValueError(
                f"Column '{column}' contains non-numeric values."
            )

        data[column] = converted

    # Reject infinity values
    if np.isinf(data.to_numpy(dtype=float)).any():
        raise ValueError(
            "Input contains infinite values. Please check your CSV."
        )

    # Invalid ages are treated as missing,
    # matching the original preprocessing.py
    data.loc[data["age"] <= 0, "age"] = np.nan

    # Median imputation using the fitted training imputer
    imputed_values = imputer.transform(data)

    data = pd.DataFrame(
        imputed_values,
        columns=INPUT_FEATURES,
        index=data.index
    )

    # Apply saved training IQR limits
    for column, limits in iqr_limits.items():

        data[column] = data[column].clip(
            lower=limits["lower"],
            upper=limits["upper"]
        )

    # Feature engineering
    data = create_features(data)

    # Match exact training feature order
    data = data[FEATURE_NAMES]

    # Check for invalid values after preprocessing
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if data.isnull().any().any():
        raise ValueError(
            "Preprocessing produced missing values. "
            "Please check the input data."
        )

    return data


# ============================================================
# 6. GET TOP GLOBAL MODEL FEATURES
# ============================================================

def get_top_features():

    try:

        classifier = model.named_steps["classifier"]

        importances = classifier.feature_importances_

        feature_importance = pd.DataFrame({
            "name": FEATURE_NAMES,
            "importance": importances
        })

        feature_importance = feature_importance.sort_values(
            by="importance",
            ascending=False
        )

        top_features = feature_importance.head(3)

        return top_features.to_dict("records")

    except Exception:

        return []


# ============================================================
# 7. PREDICTION FUNCTION
# ============================================================

def predict_customer(input_data):

    processed_data = preprocess_input(input_data)

    probabilities = model.predict_proba(processed_data)

    # Probability of default class 1
    probability = float(probabilities[0][1])

    # Apply optimized threshold
    prediction = int(probability >= THRESHOLD)

    # Risk categories
    if probability < 0.15:

        risk_level = "Low"

    elif probability < THRESHOLD:

        risk_level = "Medium"

    else:

        risk_level = "High"

    # Convert probability into percentage
    probability_percent = f"{probability * 100:.2f}%"

    top_features = get_top_features()

    return {
        "prediction": prediction,
        "probability": probability,
        "probability_percent": probability_percent,
        "risk_level": risk_level,
        "top_features": top_features
    }


# ============================================================
# 8. HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template("index.html")


# ============================================================
# 9. INDIVIDUAL CREDIT PREDICTION
# ============================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        try:

            input_data = {}

            for column in INPUT_FEATURES:

                value = request.form.get(column, "").strip()

                if value == "":
                    raise ValueError(
                        f"Please enter a value for {column}."
                    )

                try:
                    input_data[column] = float(value)

                except ValueError:
                    raise ValueError(
                        f"Please enter a valid number for {column}."
                    )

            input_df = pd.DataFrame([input_data])

            result = predict_customer(input_df)

            return render_template(
                "result.html",
                prediction=result["prediction"],
                probability=result["probability"],
                probability_percent=result["probability_percent"],
                risk_level=result["risk_level"],
                top_features=result["top_features"]
            )

        except Exception as error:

            return render_template(
                "predict.html",
                error=str(error)
            )

    return render_template("predict.html")


# ============================================================
# 10. BATCH CSV PREDICTION
# ============================================================

@app.route("/batch", methods=["GET", "POST"])
def batch():

    if request.method == "POST":

        try:

            if "file" not in request.files:
                raise ValueError("Please select a CSV file.")

            file = request.files["file"]

            if file.filename == "":
                raise ValueError("No file selected.")

            if not file.filename.lower().endswith(".csv"):
                raise ValueError("Please upload a CSV file.")

            # Read uploaded CSV
            input_df = pd.read_csv(file)

            if input_df.empty:
                raise ValueError("The uploaded CSV file is empty.")

            # Preprocess the uploaded records
            processed_data = preprocess_input(input_df)

            # Predict probabilities
            probabilities = model.predict_proba(processed_data)[:, 1]

            # Apply optimized threshold
            predictions = (
                probabilities >= THRESHOLD
            ).astype(int)

            # Risk classification
            risk_levels = []

            for probability in probabilities:

                if probability < 0.15:
                    risk_levels.append("Low")

                elif probability < THRESHOLD:
                    risk_levels.append("Medium")

                else:
                    risk_levels.append("High")

            # Create output dataframe
            results_df = input_df.copy()

            results_df["Default_Probability"] = np.round(
                probabilities, 4
            )

            results_df["Predicted_Default"] = predictions

            results_df["Risk_Level"] = risk_levels

            # Save results
            output_path = os.path.join(
                OUTPUT_DIR,
                "batch_predictions.csv"
            )

            results_df.to_csv(
                output_path,
                index=False
            )

            # Display a limited number of rows in the page
            display_results = results_df.head(100).copy()

            display_results["Default_Probability"] = (
                display_results["Default_Probability"] * 100
            ).round(2).astype(str) + "%"

            results = display_results.to_dict("records")

            success = (
                f"Successfully analyzed {len(results_df)} borrower records."
            )

            return render_template(
                "batch.html",
                results=results,
                success=success,
                download_url="/download"
            )

        except Exception as error:

            return render_template(
                "batch.html",
                error=str(error)
            )

    return render_template("batch.html")


# ============================================================
# 11. DOWNLOAD BATCH PREDICTION RESULTS
# ============================================================

@app.route("/download")
def download():

    output_path = os.path.join(
        OUTPUT_DIR,
        "batch_predictions.csv"
    )

    if not os.path.exists(output_path):

        return "No prediction results available. Please run batch prediction first.", 404

    return send_file(
        output_path,
        as_attachment=True,
        download_name="credit_scoring_predictions.csv",
        mimetype="text/csv"
    )


# ============================================================
# 12. ABOUT PAGE
# ============================================================

@app.route("/about")
def about():

    return render_template("about.html")


# ============================================================
# 13. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("INTELLIGENT FINANCIAL HEALTH AND CREDIT SCORING SYSTEM")
    print("=" * 60)

    print(f"Optimized Threshold: {THRESHOLD}")
    print("Model: XGBoost")
    print("Flask Server: http://127.0.0.1:5000")

    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
