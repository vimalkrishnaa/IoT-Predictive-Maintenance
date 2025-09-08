
import os
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import logging
from datetime import datetime
from shutil import copy2
from src.data_preprocessing import load_dataset, preprocess_data
from src.eda import run_eda_plots
from src.model_training import train_and_evaluate
from src.predict import generate_predictions_csv


def ensure_directories(base_outputs_dir: str) -> None:
    plots_dir = os.path.join(base_outputs_dir, "plots")
    os.makedirs(base_outputs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(os.path.join(base_outputs_dir, "runs"), exist_ok=True)


def setup_logging(outputs_dir: str) -> None:
    log_path = os.path.join(outputs_dir, "pipeline.log")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)


def resolve_input_path() -> str:
    primary = os.path.join("dataset", "predictive_maintenance_dataset")
    csv_fallback = os.path.join("dataset", "predictive_maintenance_dataset.csv")
    if os.path.isdir(primary) or os.path.isfile(primary):
        return primary
    if os.path.isfile(csv_fallback):
        return csv_fallback
    raise FileNotFoundError(
        "Dataset not found. Place your file or folder at 'dataset/predictive_maintenance_dataset' "
        "or 'dataset/predictive_maintenance_dataset.csv'"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="IoT Predictive Maintenance Pipeline")
    parser.add_argument(
        "--split_strategy",
        choices=["random", "time", "group"],
        default="random",
        help="Train/test split strategy",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning (GridSearchCV)",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=3,
        help="CV folds for tuning",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for positive class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting and model",
    )
    parser.add_argument(
        "--model",
        choices=["rf", "gb", "logreg", "svc"],
        default="rf",
        help="Model to train",
    )
    return parser.parse_args()


def archive_run(outputs_dir: str, run_id: str) -> None:
    run_dir = os.path.join(outputs_dir, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    # Copy selected artifacts
    for fname in [
        "prediction_results.csv",
        "high_risk_predictions.csv",
        "metrics.json",
        "classification_report.csv",
        "confusion_matrix.csv",
        "feature_importance.csv",
        "permutation_importance.csv",
        "cv_results.csv",
        "run_metadata.json",
        "model.joblib",
    ]:
        src = os.path.join(outputs_dir, fname)
        if os.path.exists(src):
            try:
                copy2(src, os.path.join(run_dir, fname))
            except Exception:
                pass
    # Copy plots directory
    plots_src = os.path.join(outputs_dir, "plots")
    plots_dst = os.path.join(run_dir, "plots")
    if os.path.isdir(plots_src):
        os.makedirs(plots_dst, exist_ok=True)
        for f in os.listdir(plots_src):
            src = os.path.join(plots_src, f)
            if os.path.isfile(src):
                try:
                    copy2(src, os.path.join(plots_dst, f))
                except Exception:
                    pass


def append_experiment_row(outputs_dir: str, args, metrics: dict, best_params: dict | None, run_id: str) -> None:
    exp_path = os.path.join(outputs_dir, "experiments.csv")
    row = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "split_strategy": args.split_strategy,
        "threshold": args.threshold,
        "seed": args.seed,
        "tune": bool(args.tune),
        "cv_folds": int(args.cv_folds),
        **metrics,
    }
    if best_params is not None:
        for k, v in best_params.items():
            row[f"best__{k}"] = v
    df_row = pd.DataFrame([row])
    if os.path.exists(exp_path):
        try:
            df_row.to_csv(exp_path, mode="a", header=False, index=False)
        except Exception:
            pass
    else:
        df_row.to_csv(exp_path, index=False)


def main() -> None:
    args = parse_args()

    outputs_dir = os.path.join("outputs")
    ensure_directories(outputs_dir)
    setup_logging(outputs_dir)

    np.random.seed(args.seed)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    logging.info("[1/6] Loading dataset...")
    input_path = resolve_input_path()
    df = load_dataset(input_path)
    logging.info("Loaded %s rows.", f"{len(df):,}")

    logging.info("[2/6] Running EDA and saving plots...")
    run_eda_plots(df, os.path.join(outputs_dir, "plots"))
    logging.info("EDA plots saved.")

    logging.info("[3/6] Preprocessing and splitting data (strategy=%s)...", args.split_strategy)
    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        train_indices,
        test_indices,
        meta_columns,
        meta_df,
    ) = preprocess_data(df, split_strategy=args.split_strategy, random_state=args.seed)
    logging.info(
        "Train: %s rows | Test: %s rows | Features: %s",
        f"{len(X_train):,}",
        f"{len(X_test):,}",
        X_train.shape[1],
    )

    logging.info("[4/6] Training model and evaluating...")
    pipeline, metrics, fi_df, best_params, cm, cr, cv_results_df, perm_df = train_and_evaluate(
        X_train, X_test, y_train, y_test, preprocessor, os.path.join(outputs_dir, "plots"),
        tune=args.tune, cv_folds=args.cv_folds, threshold=args.threshold, random_state=args.seed, model_name=args.model
    )
    for k, v in metrics.items():
        logging.info("%s: %s", k, v)
    if best_params is not None:
        logging.info("Best params: %s", best_params)

    logging.info("[5/6] Saving artifacts (model, metrics, feature importances, reports)...")
    model_path = os.path.join(outputs_dir, "model.joblib")
    joblib.dump(pipeline, model_path)
    metrics_payload = {
        "run_started_at": datetime.now().isoformat(),
        "split_strategy": args.split_strategy,
        "threshold": args.threshold,
        "seed": args.seed,
        "model": args.model,
        **metrics,
    }
    if best_params is not None:
        metrics_payload["best_params"] = best_params
    with open(os.path.join(outputs_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Save confusion matrix and classification report
    pd.DataFrame(cm, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"]).to_csv(
        os.path.join(outputs_dir, "confusion_matrix.csv"), index=True
    )
    pd.DataFrame(cr).to_csv(os.path.join(outputs_dir, "classification_report.csv"))

    if fi_df is not None:
        fi_df.sort_values("importance", ascending=False).to_csv(
            os.path.join(outputs_dir, "feature_importance.csv"), index=False
        )

    if perm_df is not None:
        perm_df.to_csv(os.path.join(outputs_dir, "permutation_importance.csv"), index=False)

    if cv_results_df is not None:
        cv_results_df.to_csv(os.path.join(outputs_dir, "cv_results.csv"), index=False)

    # Run metadata
    run_meta = {
        "run_id": run_id,
        "input_path": input_path,
        "n_rows": int(len(df)),
        "n_features": int(X_train.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "outputs_dir": outputs_dir,
        "plots_dir": os.path.join(outputs_dir, "plots"),
    }
    with open(os.path.join(outputs_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    logging.info("[6/6] Generating predictions CSV for Power BI...")
    pred_csv_path = generate_predictions_csv(
        pipeline, X_test, y_test, meta_df.loc[test_indices].copy(), outputs_dir, threshold=args.threshold
    )
    logging.info("Predictions saved to: %s", pred_csv_path)

    # Archive this run
    archive_run(outputs_dir, run_id)
    append_experiment_row(outputs_dir, args, metrics, best_params, run_id)

    logging.info("Artifacts saved: model.joblib, metrics.json, plots, reports, permutation/feature importance (if available)")
    print("Import outputs/prediction_results.csv into Power BI to build your dashboard.")


if __name__ == "__main__":
    main()
