
import os
import pickle
import joblib
import sklearn
import xgboost
import imblearn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

print("=" * 60)
print("MODEL FILE DIAGNOSTICS")
print("=" * 60)

print("Python environment packages:")
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)
print("Imbalanced-learn:", imblearn.__version__)
print("Joblib:", joblib.__version__)

files = [
    "xgboost_pipeline.pkl",
    "logistic_regression_pipeline.pkl",
    "xgboost_pipeline_notebook.pkl",
    "logistic_regression_pipeline_notebook.pkl"
]

for filename in files:
    path = os.path.join(MODEL_DIR, filename)

    print("\n" + "-" * 50)
    print("File:", filename)

    if not os.path.exists(path):
        print("STATUS: File not found")
        continue

    print("Size:", os.path.getsize(path), "bytes")

    for loader_name, loader in [
        ("pickle", pickle.load),
        ("joblib", joblib.load)
    ]:
        try:
            with open(path, "rb") as f:
                if loader_name == "pickle":
                    obj = loader(f)
                else:
                    obj = loader(path)

            print(loader_name, "LOAD SUCCESS")
            print("Object type:", type(obj))
        except Exception as e:
            print(loader_name, "LOAD FAILED:", repr(e))
