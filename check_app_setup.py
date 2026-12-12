
import os
import joblib

print("=" * 60)
print("CREDIT SCORING APPLICATION SETUP CHECK")
print("=" * 60)

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Required files
required_files = [
    "models/final_credit_scoring_bundle.pkl",
    "models/preprocessing_bundle.pkl",
    "templates/index.html",
    "templates/predict.html",
    "templates/result.html",
    "templates/batch.html",
    "templates/about.html",
    "static/css/style.css"
]

print("\n1. Checking project files...\n")

all_files_exist = True

for file in required_files:

    path = os.path.join(BASE_DIR, file)

    if os.path.exists(path):
        print("[OK] " + file)
    else:
        print("[MISSING] " + file)
        all_files_exist = False


print("\n2. Checking model bundle...\n")

try:

    model_path = os.path.join(
        BASE_DIR,
        "models",
        "final_credit_scoring_bundle.pkl"
    )

    bundle = joblib.load(model_path)

    print("[OK] Model bundle loaded")

    print("Available keys:", list(bundle.keys()))

    print("Threshold:", bundle["threshold"])

    model = bundle["model"]

    print("Model type:", type(model).__name__)

except Exception as error:

    print("[ERROR] Model loading failed:", error)


print("\n3. Checking preprocessing bundle...\n")

try:

    preprocessing_path = os.path.join(
        BASE_DIR,
        "models",
        "preprocessing_bundle.pkl"
    )

    preprocessing = joblib.load(preprocessing_path)

    print("[OK] Preprocessing bundle loaded")

    print("Available keys:", list(preprocessing.keys()))

    print(
        "Feature count:",
        len(preprocessing["feature_names"])
    )

    print(
        "Input imputer:",
        type(preprocessing["imputer"]).__name__
    )

except Exception as error:

    print("[ERROR] Preprocessing loading failed:", error)


print("\n" + "=" * 60)

if all_files_exist:
    print("FILE CHECK COMPLETED")
else:
    print("SOME REQUIRED FILES ARE MISSING")

print("=" * 60)
