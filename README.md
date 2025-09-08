## IoT Predictive Maintenance ⚙️📊 (Python + Power BI)

Modern, end-to-end predictive maintenance pipeline: clean sensor data, explore, train ML, explain predictions, and export insights for Power BI dashboards.

### Table of Contents
- Features
- Project Structure
- Quick Start
- CLI Usage
- Data Expectations
- Pipeline Overview
- Outputs
- Power BI Guide
- Live Inference
- Reproducibility & Experiment Tracking
- Extend / Customize

## Features
- **Robust preprocessing**: flexible column mapping, timestamp parsing, numeric coercion, scaling, one-hot encoding
- **Configurable splits**: random, time-based, or group-by `Machine ID`
- **Model choices**: RandomForest, GradientBoosting, LogisticRegression, SVC (+ optional tuning)
- **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, classification report
- **Explainability**: feature importance, permutation importance, SHAP (tree models)
- **Power BI-ready**: `prediction_results.csv` with `Risk_Band`, plus summary aggregations
- **Operational**: logging, artifacts, run metadata, per-run archives, experiments log

## Project Structure
```text
.
├─ dataset/
│  └─ predictive_maintenance_dataset or predictive_maintenance_dataset.csv
├─ src/
│  ├─ data_preprocessing.py   # load, clean, split, build preprocessor
│  ├─ eda.py                  # EDA plots + daily/per-machine aggregations
│  ├─ model_training.py       # train/evaluate, importance, SHAP, metrics
│  ├─ predict.py              # export predictions (with Risk_Band)
│  └─ score_new.py            # live scoring for new CSVs
├─ outputs/                   # generated artifacts (kept clean in git)
├─ main.py                    # CLI orchestrator
├─ requirements.txt
└─ README.md
```

## Quick Start
1) Create venv (optional) and install deps:
```bash
pip install -r requirements.txt
```
2) Place your data at:
```text
dataset/predictive_maintenance_dataset  (file or folder of CSVs)
# or
dataset/predictive_maintenance_dataset.csv
```
3) Run the pipeline:
```bash
python main.py
```
4) Import into Power BI:
```text
outputs/prediction_results.csv
```

## CLI Usage
```bash
python main.py \
  --split_strategy {random|time|group} \
  --model {rf|gb|logreg|svc} \
  --tune --cv_folds 3 \
  --threshold 0.5 \
  --seed 42
```
- **split_strategy**: how to split train/test
- **model**: choose a classifier
- **tune**: enable GridSearchCV, **cv_folds** sets folds
- **threshold**: probability threshold for positive class
- **seed**: reproducibility for split and model

## Data Expectations
- Columns: `Timestamp`, `Machine ID`, `Vibration`, `Acoustic Signal`, `Temperature`, `Current`, `IMF_1`, `IMF_2`, `IMF_3`, `Label`
- Flexible synonyms auto-mapped (e.g., `timestamp`, `machine_id`, `label`).
- `Label`: 0 = healthy, 1 = faulty.

## Pipeline Overview
- **EDA**: class distribution, correlation heatmap, example time-series per machine
- **Preprocess**: parse timestamps, impute, scale, one-hot, split
- **Train**: selected model, optional hyperparameter tuning
- **Explain**: feature importance, permutation importance, SHAP
- **Export**: predictions (with `Risk_Band`), metrics, plots, reports

## Outputs
| File | Purpose |
|---|---|
| `outputs/prediction_results.csv` | Predictions for Power BI (Timestamp, Machine_ID, Actual_Label, Predicted_Label, Failure_Probability, Risk_Band) |
| `outputs/high_risk_predictions.csv` | Subset above threshold |
| `outputs/plots/` | `confusion_matrix.png`, `roc_curve.png`, `feature_importance.png`, `permutation_importance.png`, `shap_summary.png` |
| `outputs/model.joblib` | Trained pipeline (preprocessor + model) |
| `outputs/metrics.json` | Accuracy, Precision, Recall, F1, ROC-AUC, plus config |
| `outputs/feature_importance.csv` | Model-native importances (if available) |
| `outputs/permutation_importance.csv` | Permutation importances |
| `outputs/shap_importance.csv` | Mean absolute SHAP values (tree models) |
| `outputs/classification_report.csv` | Precision/Recall/F1 by class |
| `outputs/confusion_matrix.csv` | Confusion matrix |
| `outputs/daily_aggregations.csv` | Daily averages for key sensors |
| `outputs/per_machine_daily_aggregations.csv` | Daily averages per machine |
| `outputs/run_metadata.json` | Run metadata |
| `outputs/pipeline.log` | Logs |
| `outputs/runs/<timestamp>/` | Archived artifacts per run |
| `outputs/experiments.csv` | Append-only run log (params + metrics) |

## Power BI Guide
- **Load**: Home → Get Data → Text/CSV → select `outputs/prediction_results.csv` → Load
- **Set data types**: `Timestamp` (Date/Time), `Machine_ID` (Text), `Actual_Label`/`Predicted_Label` (Whole Number), `Failure_Probability` (Decimal), `Risk_Band` (Text)
- **Slicers**: `Machine_ID`, `Risk_Band`
- **Cards**: Average of `Failure_Probability`; Count of `Predicted_Label` filtered to 1
- **Line chart**: Axis=`Timestamp`; Values=Average of `Failure_Probability`; (optional Legend=`Machine_ID`)
- **Column chart**: Axis=`Risk_Band`; Values=Count of `Predicted_Label` (use data colors: Low=green, Medium=orange, High=red)
- **Table**: `Machine_ID`, `Timestamp`, `Failure_Probability`, `Risk_Band`, `Predicted_Label`, `Actual_Label` (sort by `Failure_Probability` desc)
- Optional: also load `outputs/high_risk_predictions.csv` and aggregations for extra pages

## Live Inference
- Score a new CSV using the saved model:
```bash
python -m src.score_new path/to/new_data.csv
```
- Output: `outputs/prediction_results_new.csv`

## Reproducibility & Experiment Tracking
- Set `--seed` to control randomness
- Each run archived under `outputs/runs/<timestamp>/`
- Cumulative `outputs/experiments.csv` logs parameters and scores

## Extend / Customize
- **New models**: add to `_build_model` and `_param_grid_for` in `src/model_training.py`
- **New features**: engineer in `src/data_preprocessing.py`
- **Threshold policy**: adjust `--threshold` or modify `Risk_Band` rules in `src/predict.py`

Happy building! If you encounter issues, open an issue or tweak the CLI to match your data. 😊
