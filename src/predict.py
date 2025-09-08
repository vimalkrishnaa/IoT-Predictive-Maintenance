import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline


def _risk_band(p: float) -> str:
    if p >= 0.8:
        return "High"
    if p >= 0.5:
        return "Medium"
    return "Low"


def generate_predictions_csv(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_df: pd.DataFrame,
    outputs_dir: str,
    threshold: float = 0.5,
) -> str:
    os.makedirs(outputs_dir, exist_ok=True)

    try:
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    except Exception:
        try:
            decision_scores = pipeline.decision_function(X_test)
            y_prob = (decision_scores - decision_scores.min()) / (
                decision_scores.max() - decision_scores.min() + 1e-9
            )
        except Exception:
            y_prob = None

    if y_prob is not None:
        y_pred = (y_prob >= float(threshold)).astype(int)
    else:
        y_pred = pipeline.predict(X_test)
        y_prob = np.zeros_like(y_pred, dtype=float)

    out = pd.DataFrame({
        "Timestamp": meta_df["Timestamp"].values if "Timestamp" in meta_df.columns else pd.NaT,
        "Machine_ID": meta_df["Machine ID"].values if "Machine ID" in meta_df.columns else None,
        "Actual_Label": y_test.values,
        "Predicted_Label": y_pred,
        "Failure_Probability": y_prob,
    })

    out["Risk_Band"] = out["Failure_Probability"].apply(_risk_band)

    out_path = os.path.join(outputs_dir, "prediction_results.csv")
    out.to_csv(out_path, index=False)

    high_risk = out[out["Failure_Probability"] >= float(threshold)].copy()
    high_risk.sort_values(["Failure_Probability", "Timestamp"], ascending=[False, True], inplace=True)
    high_risk_path = os.path.join(outputs_dir, "high_risk_predictions.csv")
    high_risk.to_csv(high_risk_path, index=False)

    return out_path
