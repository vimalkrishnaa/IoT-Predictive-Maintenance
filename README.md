IoT Predictive Maintenance - Python + Power BI

Project builds an end-to-end predictive maintenance pipeline and exports predictions for Power BI.

Project Structure
- `dataset/` put your data here
  - `predictive_maintenance_dataset` (file or directory) or `predictive_maintenance_dataset.csv`
- `src/`
  - `data_preprocessing.py` load/clean/feature prep
  - `eda.py` EDA plots
  - `model_training.py` train/evaluate model
  - `predict.py` export predictions
  - `score_new.py` score new CSVs with the trained model
- `main.py` orchestrates entire pipeline
- `outputs/` artifacts
  - `plots/` saved figures
  - `prediction_results.csv`, `high_risk_predictions.csv` (includes Risk_Band)
  - `model.joblib`, `metrics.json`, `feature_importance.csv`, `permutation_importance.csv`, `cv_results.csv`
  - `confusion_matrix.csv`, `classification_report.csv`, `run_metadata.json`, `pipeline.log`
  - `runs/<timestamp>/` archived copy of artifacts per run
  - `experiments.csv` cumulative run log with params + metrics
- `requirements.txt`

How to Run
1) Install deps: `pip install -r requirements.txt`
2) Place dataset at `dataset/predictive_maintenance_dataset` or `dataset/predictive_maintenance_dataset.csv`
3) Run (default random split, RandomForest): `python main.py`
   - Time-based split: `python main.py --split_strategy time`
   - Group split by Machine ID: `python main.py --split_strategy group`
   - Enable tuning (GridSearchCV): `python main.py --tune --cv_folds 3`
   - Set classification threshold: `python main.py --threshold 0.4`
   - Set random seed: `python main.py --seed 7`
   - Choose model: `python main.py --model rf|gb|logreg|svc`

Outputs
- Predictions: `outputs/prediction_results.csv` (full), `outputs/high_risk_predictions.csv` (thresholded)
  - Includes columns: Timestamp, Machine_ID, Actual_Label, Predicted_Label, Failure_Probability, Risk_Band
- Plots: `outputs/plots/`
- Model artifact: `outputs/model.joblib`
- Metrics: `outputs/metrics.json`
- Feature importance: `outputs/feature_importance.csv`
- Permutation importance: `outputs/permutation_importance.csv`
- Classification report: `outputs/classification_report.csv`
- Confusion matrix: `outputs/confusion_matrix.csv`
- CV Results (if tuned): `outputs/cv_results.csv`
- Run metadata: `outputs/run_metadata.json`
- Logs: `outputs/pipeline.log`
- Archived runs: `outputs/runs/<timestamp>/`
- Experiments log: `outputs/experiments.csv`

Live Inference (score a new CSV)
- Ensure `outputs/model.joblib` exists (run main.py once)
- Run: `python -m src.score_new path/to/new_data.csv`
- Output: `outputs/prediction_results_new.csv`

Notes
- Handles missing values, timestamp parsing, scaling, and one-hot encoding of `Machine ID`.
- Trains a selected model and reports Accuracy, Precision, Recall, F1, ROC-AUC.
- Plots include confusion matrix, ROC curve, feature importance, and permutation importance.
