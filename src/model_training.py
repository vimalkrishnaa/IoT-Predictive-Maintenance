import os
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    classification_report,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance

try:
    import shap  # type: ignore
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False


def _save_fig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _get_feature_names_from_preprocessor(preprocessor, feature_columns: List[str] | None = None):
    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return np.array(feature_columns) if feature_columns is not None else None


def _build_model(model_name: str, random_state: int) -> object:
    name = (model_name or "rf").lower()
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
            max_depth=None,
            n_jobs=-1,
        )
    if name == "gb":
        return GradientBoostingClassifier(random_state=random_state)
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "svc":
        return SVC(probability=True, class_weight="balanced", random_state=random_state)
    return RandomForestClassifier(
        n_estimators=300,
        random_state=random_state,
        class_weight="balanced",
        max_depth=None,
        n_jobs=-1,
    )


def _param_grid_for(model_name: str) -> Dict[str, List[object]]:
    name = (model_name or "rf").lower()
    if name == "rf":
        return {
            "model__n_estimators": [200, 300, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        }
    if name == "gb":
        return {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        }
    if name == "logreg":
        return {
            "model__C": [0.5, 1.0, 2.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        }
    if name == "svc":
        return {
            "model__C": [0.5, 1.0, 2.0],
            "model__kernel": ["rbf", "linear"],
            "model__gamma": ["scale", "auto"],
        }
    return {}


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor,
    plots_dir: str,
    tune: bool = False,
    cv_folds: int = 3,
    threshold: float = 0.5,
    random_state: int = 42,
    model_name: str = "rf",
) -> Tuple[Pipeline, Dict[str, float], Optional[pd.DataFrame], Optional[Dict[str, object]], np.ndarray, Dict[str, dict], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    os.makedirs(plots_dir, exist_ok=True)

    base_model = _build_model(model_name, random_state)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", base_model)])

    best_params: Optional[Dict[str, object]] = None
    cv_results_df: Optional[pd.DataFrame] = None
    if tune:
        print("Tuning hyperparameters with GridSearchCV...")
        param_grid = _param_grid_for(model_name)
        if not param_grid:
            print("No param grid for model; skipping tuning.")
            pipeline.fit(X_train, y_train)
        else:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="f1",
                n_jobs=-1,
                cv=cv_folds,
                verbose=0,
            )
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            best_params = search.best_params_
            cv_results_df = pd.DataFrame(search.cv_results_)
            print("Best params:", best_params)
    else:
        pipeline.fit(X_train, y_train)

    # Probabilities and thresholding
    y_prob = None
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

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else float("nan")

    plt.figure(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    _save_fig(os.path.join(plots_dir, "confusion_matrix.png"))

    try:
        plt.figure(figsize=(5, 5))
        RocCurveDisplay.from_predictions(y_test, y_prob)
        plt.title("ROC Curve")
        _save_fig(os.path.join(plots_dir, "roc_curve.png"))
    except Exception:
        pass

    fi_df: Optional[pd.DataFrame] = None
    try:
        model_step = pipeline.named_steps.get("model")
        pre = pipeline.named_steps.get("preprocessor")
        if hasattr(model_step, "feature_importances_"):
            feat_names = _get_feature_names_from_preprocessor(pre, list(X_train.columns))
            importances = model_step.feature_importances_
            if feat_names is not None and len(importances) == len(importances):
                fi_df = pd.DataFrame({"feature": feat_names, "importance": importances})
                fi_top = fi_df.sort_values("importance", ascending=False).head(25)
                plt.figure(figsize=(8, 6))
                sns.barplot(y="feature", x="importance", data=fi_top)
                plt.title("Top Feature Importances")
                _save_fig(os.path.join(plots_dir, "feature_importance.png"))
    except Exception:
        pass

    # Permutation importance (on transformed features)
    perm_df: Optional[pd.DataFrame] = None
    try:
        perm = permutation_importance(
            pipeline, X_test, y_test, n_repeats=10, random_state=random_state, scoring="f1"
        )
        feat_names = _get_feature_names_from_preprocessor(pipeline.named_steps.get("preprocessor"), list(X_train.columns))
        perm_df = pd.DataFrame({
            "feature": feat_names[: len(perm.importances_mean)],
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }).sort_values("importance_mean", ascending=False)
        perm_top = perm_df.head(25)
        plt.figure(figsize=(8, 6))
        sns.barplot(y="feature", x="importance_mean", data=perm_top)
        plt.title("Top Permutation Importances")
        _save_fig(os.path.join(plots_dir, "permutation_importance.png"))
    except Exception:
        pass

    # SHAP for tree-based models
    try:
        model_step = pipeline.named_steps.get("model")
        pre = pipeline.named_steps.get("preprocessor")
        if _HAS_SHAP and isinstance(model_step, (RandomForestClassifier, GradientBoostingClassifier)):
            X_test_trans = pre.transform(X_test)
            explainer = shap.TreeExplainer(model_step)
            shap_values = explainer.shap_values(X_test_trans)
            # Handle binary/classwise outputs
            shap_vals = shap_values[1] if isinstance(shap_values, list) and len(shap_values) > 1 else shap_values
            shap.summary_plot(shap_vals, X_test_trans, show=False)
            _save_fig(os.path.join(plots_dir, "shap_summary.png"))
            # Save mean absolute SHAP values
            feat_names = _get_feature_names_from_preprocessor(pre, list(X_train.columns))
            if hasattr(shap_vals, "mean"):
                mean_abs = np.abs(shap_vals).mean(axis=0)
                df_shap = pd.DataFrame({"feature": feat_names[: len(mean_abs)], "mean_abs_shap": mean_abs})
                df_shap.sort_values("mean_abs_shap", ascending=False).to_csv(
                    os.path.join(os.path.dirname(plots_dir), "shap_importance.csv"), index=False
                )
    except Exception:
        pass

    metrics = {
        "Accuracy": round(float(accuracy), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1": round(float(f1), 4),
        "ROC_AUC": round(float(roc_auc), 4) if not np.isnan(roc_auc) else float("nan"),
    }

    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred, output_dict=True)

    return pipeline, metrics, fi_df, best_params, cm, cr, cv_results_df, perm_df
