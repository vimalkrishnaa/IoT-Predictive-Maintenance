import os
import sys
import json
import joblib
import pandas as pd
from .data_preprocessing import flexible_rename


def score_new(input_csv: str, model_path: str = os.path.join("outputs", "model.joblib")) -> str:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model artifact not found: {model_path}. Run main.py first.")
    pipeline = joblib.load(model_path)

    df = pd.read_csv(input_csv)
    df = flexible_rename(df)

    # Minimal columns handling
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    # Identify feature columns used during training
    # We rely on the pipeline preprocessor to select and transform
    X = df.copy()

    y_prob = None
    try:
        y_prob = pipeline.predict_proba(X)[:, 1]
    except Exception:
        y_prob = None

    try:
        y_pred = pipeline.predict(X)
    except Exception:
        raise RuntimeError("Unable to generate predictions. Ensure input CSV has required columns.")

    out = pd.DataFrame({
        "Timestamp": df["Timestamp"].values if "Timestamp" in df.columns else pd.NaT,
        "Machine_ID": df["Machine ID"].values if "Machine ID" in df.columns else None,
        "Actual_Label": None,
        "Predicted_Label": y_pred,
        "Failure_Probability": y_prob if y_prob is not None else None,
    })

    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "prediction_results_new.csv")
    out.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.score_new <path_to_new_data.csv>")
        sys.exit(1)
    path = sys.argv[1]
    result = score_new(path)
    print(f"Scored file saved to: {result}")
