"""Train and tune Module 4 classifiers with nested MLflow runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.governance.audit_logger import audited
from src.models.config_models import (
    CV_FOLDS,
    DATA_PATH,
    FEATURE_SPEC_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    SCORING,
    SEED,
)
from src.models.data_loader import load_modeling_data
from src.models.preprocessing import build_preprocessor
from src.models.split import make_split


def candidate_definitions() -> dict[str, tuple[BaseEstimator, dict[str, Any], dict[str, Any]]]:
    """Return coarse search distributions and small grid refinements."""
    return {
        "logistic_regression": (
            LogisticRegression(
                class_weight="balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=SEED,
            ),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__penalty": ["l1", "l2"],
            },
            {
                "classifier__C": [0.01, 0.1, 1.0],
                "classifier__penalty": ["l1", "l2"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            {
                "classifier__n_estimators": [150, 300, 500],
                "classifier__max_depth": [4, 8, 12, None],
                "classifier__min_samples_leaf": [1, 3, 8],
                "classifier__max_features": ["sqrt", 0.5],
            },
            {
                "classifier__n_estimators": [300, 500],
                "classifier__max_depth": [8, 12],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "gradient_boosting_xgboost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=SEED,
                scale_pos_weight=10,
                tree_method="hist",
            ),
            {
                "classifier__n_estimators": [150, 300, 500],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.03, 0.1, 0.2],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
            },
            {
                "classifier__n_estimators": [300, 500],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.1],
            },
        ),
    }


def build_training_pipeline(
    preprocessor: BaseEstimator,
    classifier: BaseEstimator,
    imbalance_method: str,
) -> Pipeline | ImbPipeline:
    """Build a training pipeline with SMOTE kept inside CV folds."""
    classifier = clone(classifier)
    if imbalance_method == "smote":
        classifier_params = classifier.get_params(deep=False)
        if "class_weight" in classifier_params:
            classifier.set_params(class_weight=None)
        if "scale_pos_weight" in classifier_params:
            classifier.set_params(scale_pos_weight=1.0)
        return ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=SEED)),
                ("classifier", classifier),
            ]
        )
    if imbalance_method not in {"class_weight", "scale_pos_weight"}:
        raise ValueError(f"Unsupported imbalance method: {imbalance_method}")
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validation_metrics(y_true: pd.Series, probabilities: Any) -> dict[str, float]:
    """Compute validation metrics without touching the test set."""
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
    }


def _git_hash() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def _data_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mlflow_input_example(frame: pd.DataFrame, rows: int = 20) -> pd.DataFrame:
    """Use nullable-safe numeric types in the MLflow model signature."""
    example = frame.head(rows).copy()
    integer_columns = [
        column
        for column in example.columns
        if pd.api.types.is_integer_dtype(example[column].dtype)
    ]
    return example.astype({column: "float64" for column in integer_columns})


def _completed_result(
    runs: pd.DataFrame,
    family: str,
    protected_in_features: bool,
    imbalance_method: str,
) -> dict[str, Any] | None:
    """Return a previously completed model result for a configuration."""
    if runs.empty:
        return None
    matches = runs.loc[
        (runs["status"] == "FINISHED")
        & (runs.get("tags.model_family") == family)
        & (
            runs.get("tags.protected_in_features")
            == str(protected_in_features).lower()
        )
        & runs["metrics.pr_auc"].notna()
        & (
            runs.get("tags.imbalance_method")
            == imbalance_method
        )
    ]
    if matches.empty:
        return None
    run = matches.sort_values("start_time", ascending=False).iloc[0]
    return {
        "model": family,
        "protected_in_features": protected_in_features,
        "imbalance_method": imbalance_method,
        "mlflow_run_id": run["run_id"],
        **{
            metric: float(run[f"metrics.{metric}"])
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier")
        },
        "best_params": json.dumps(
            {
                key.removeprefix("params."): value
                for key, value in run.items()
                if key.startswith("params.classifier__")
            },
            sort_keys=True,
        ),
    }


def train_candidate(
    family: str,
    classifier: BaseEstimator,
    coarse_params: dict[str, Any],
    grid_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    protected_in_features: bool,
    imbalance_method: str,
) -> tuple[Pipeline | ImbPipeline, dict[str, float], dict[str, Any], dict[str, float]]:
    """Run randomized search, a small grid refinement, and validation logging."""
    preprocessor = build_preprocessor(FEATURE_SPEC_PATH, list(X_train.columns), protected_in_features)
    pipeline = build_training_pipeline(preprocessor, classifier, imbalance_method)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    coarse = RandomizedSearchCV(
        pipeline,
        coarse_params,
        n_iter=4,
        scoring=SCORING,
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    coarse.fit(X_train, y_train)
    for candidate_index, params in enumerate(coarse.cv_results_["params"]):
        with mlflow.start_run(run_name=f"random_search_{candidate_index}", nested=True):
            mlflow.set_tags(
                {
                    "stage": "coarse_search",
                    "model_family": family,
                    "protected_in_features": str(protected_in_features).lower(),
                    "imbalance_method": imbalance_method,
                }
            )
            mlflow.log_params(params)
            mlflow.log_metrics(
                {
                    "cv_mean_average_precision": float(
                        coarse.cv_results_["mean_test_score"][candidate_index]
                    ),
                    "cv_std_average_precision": float(
                        coarse.cv_results_["std_test_score"][candidate_index]
                    ),
                }
            )

    grid = GridSearchCV(
        coarse.best_estimator_,
        grid_params,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    for candidate_index, params in enumerate(grid.cv_results_["params"]):
        with mlflow.start_run(run_name=f"grid_search_{candidate_index}", nested=True):
            mlflow.set_tags(
                {
                    "stage": "grid_search",
                    "model_family": family,
                    "protected_in_features": str(protected_in_features).lower(),
                    "imbalance_method": imbalance_method,
                }
            )
            mlflow.log_params(params)
            mlflow.log_metrics(
                {
                    "cv_mean_average_precision": float(
                        grid.cv_results_["mean_test_score"][candidate_index]
                    ),
                    "cv_std_average_precision": float(
                        grid.cv_results_["std_test_score"][candidate_index]
                    ),
                }
            )
    probabilities = grid.predict_proba(X_validation)[:, 1]
    metrics = validation_metrics(y_validation, probabilities)
    cv_summary = {
        "cv_mean_average_precision": float(
            grid.cv_results_["mean_test_score"][
                grid.cv_results_["rank_test_score"].argmin()
            ]
        ),
        "cv_std_average_precision": float(
            grid.cv_results_["std_test_score"][grid.cv_results_["rank_test_score"].argmin()]
        ),
    }
    return grid.best_estimator_, metrics, grid.best_params_, cv_summary


@audited("MODEL_TUNE", "processed_module3", "mlflow_refined_model_runs")
def run_logistic_refinement() -> pd.DataFrame:
    """Refine the two Logistic Regression imbalance strategies using train-only CV."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    git_hash = _git_hash()
    data_hash = _data_hash(DATA_PATH)
    X, y, _ = load_modeling_data(DATA_PATH, FEATURE_SPEC_PATH, protected_in_features=False)
    train_idx, validation_idx, test_idx, _ = make_split(X, y)
    del test_idx
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
    preprocessor = build_preprocessor(FEATURE_SPEC_PATH, list(X.columns), False)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search_params = {
        "classifier__C": [0.003, 0.01, 0.03],
        "classifier__penalty": ["l1", "l2"],
    }
    results: list[dict[str, Any]] = []
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    for imbalance_method in ("class_weight", "smote"):
        classifier = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=SEED,
        )
        pipeline = build_training_pipeline(preprocessor, classifier, imbalance_method)
        with mlflow.start_run(
            run_name=f"logistic_regression_refined_{imbalance_method}"
        ) as parent:
            mlflow.set_tags(
                {
                    "stage": "stage2_refinement",
                    "model_family": "logistic_regression",
                    "protected_in_features": "false",
                    "imbalance_method": imbalance_method,
                    "git_commit": git_hash,
                    "data_sha256": data_hash,
                }
            )
            mlflow.log_params(
                {
                    "seed": SEED,
                    "cv_folds": CV_FOLDS,
                    "scoring": SCORING,
                    "protected_in_features": False,
                    "imbalance_method": imbalance_method,
                    "refinement": "C around previous CV-selected 0.01; both penalties",
                }
            )
            search = GridSearchCV(
                pipeline,
                search_params,
                scoring=SCORING,
                cv=cv,
                n_jobs=1,
                refit=True,
                return_train_score=False,
            )
            search.fit(X_train, y_train)

            for candidate_index, params in enumerate(search.cv_results_["params"]):
                with mlflow.start_run(
                    run_name=f"refinement_candidate_{candidate_index}",
                    nested=True,
                ):
                    mlflow.set_tags(
                        {
                            "stage": "stage2_refinement_candidate",
                            "model_family": "logistic_regression",
                            "protected_in_features": "false",
                            "imbalance_method": imbalance_method,
                        }
                    )
                    mlflow.log_params(params)
                    mlflow.log_metrics(
                        {
                            "cv_mean_average_precision": float(
                                search.cv_results_["mean_test_score"][candidate_index]
                            ),
                            "cv_std_average_precision": float(
                                search.cv_results_["std_test_score"][candidate_index]
                            ),
                        }
                    )

            best_model = search.best_estimator_
            probabilities = best_model.predict_proba(X_validation)[:, 1]
            metrics = validation_metrics(y_validation, probabilities)
            best_index = int(search.best_index_)
            cv_metrics = {
                "cv_mean_average_precision": float(
                    search.cv_results_["mean_test_score"][best_index]
                ),
                "cv_std_average_precision": float(
                    search.cv_results_["std_test_score"][best_index]
                ),
            }
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics({**metrics, **cv_metrics})

            input_example = _mlflow_input_example(X_validation)
            mlflow.sklearn.log_model(
                best_model,
                artifact_path="model",
                input_example=input_example.head(5),
                signature=infer_signature(
                    input_example,
                    best_model.predict_proba(input_example),
                ),
            )

            predictions = (probabilities >= 0.5).astype(int)
            confusion_path = FIGURES_DIR / (
                f"confusion_matrix_logistic_regression_refined_{imbalance_method}.png"
            )
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                y_validation,
                predictions,
                ax=ax,
                colorbar=False,
            )
            fig.tight_layout()
            fig.savefig(confusion_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(confusion_path), artifact_path="evaluation")

            roc_path = FIGURES_DIR / (
                f"roc_curve_logistic_regression_refined_{imbalance_method}.png"
            )
            fig, ax = plt.subplots(figsize=(6, 5))
            RocCurveDisplay.from_predictions(y_validation, probabilities, ax=ax)
            fig.tight_layout()
            fig.savefig(roc_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(roc_path), artifact_path="evaluation")

            results.append(
                {
                    "model": "logistic_regression",
                    "protected_in_features": False,
                    "imbalance_method": imbalance_method,
                    "training_stage": "stage2_refinement",
                    "mlflow_run_id": parent.info.run_id,
                    **metrics,
                    **cv_metrics,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                }
            )

    comparison_path = METRICS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        existing = pd.read_csv(comparison_path)
        if "training_stage" in existing:
            existing = existing.loc[existing["training_stage"] != "stage2_refinement"]
        comparison = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
    else:
        comparison = pd.DataFrame(results)
    comparison.to_csv(comparison_path, index=False)
    return pd.DataFrame(results)


@audited("MODEL_TRAIN", "processed_module3", "mlflow_model_runs")
def run_training() -> pd.DataFrame:
    """Train both protected-feature configurations and return validation results."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    git_hash = _git_hash()
    data_hash = _data_hash(DATA_PATH)
    results: list[dict[str, Any]] = []
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {MLFLOW_EXPERIMENT}")
    prior_runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

    for protected_in_features in (False, True):
        X, y, _ = load_modeling_data(DATA_PATH, FEATURE_SPEC_PATH, protected_in_features)
        train_idx, validation_idx, test_idx, _ = make_split(X, y)
        del test_idx

        for family, (classifier, coarse_params, grid_params) in candidate_definitions().items():
            native_method = (
                "scale_pos_weight"
                if family == "gradient_boosting_xgboost"
                else "class_weight"
            )
            for imbalance_method in (native_method, "smote"):
                completed = _completed_result(
                    prior_runs,
                    family,
                    protected_in_features,
                    imbalance_method,
                )
                if completed is not None:
                    results.append(completed)
                    continue
                with mlflow.start_run(
                    run_name=f"{family}_{imbalance_method}_protected_{protected_in_features}"
                ) as parent:
                    mlflow.set_tags(
                        {
                            "stage": "tuning",
                            "model_family": family,
                            "protected_in_features": str(protected_in_features).lower(),
                            "git_commit": git_hash,
                            "data_sha256": data_hash,
                            "imbalance_method": imbalance_method,
                        }
                    )
                    mlflow.log_params(
                        {
                            "seed": SEED,
                            "cv_folds": CV_FOLDS,
                            "scoring": SCORING,
                            "protected_in_features": protected_in_features,
                            "imbalance_method": imbalance_method,
                        }
                    )
                    fitted, metrics, best_params, cv_summary = train_candidate(
                        family,
                        classifier,
                        coarse_params,
                        grid_params,
                        X.iloc[train_idx],
                        y.iloc[train_idx],
                        X.iloc[validation_idx],
                        y.iloc[validation_idx],
                        protected_in_features,
                        imbalance_method,
                    )
                    mlflow.log_params(best_params)
                    mlflow.log_metrics(metrics)
                    mlflow.log_metrics(cv_summary)
                    input_example = _mlflow_input_example(X.iloc[validation_idx])
                    mlflow.sklearn.log_model(
                        fitted,
                        artifact_path="model",
                        input_example=input_example.head(5),
                        signature=infer_signature(
                            input_example,
                            fitted.predict_proba(input_example),
                        ),
                    )
                    probabilities = fitted.predict_proba(X.iloc[validation_idx])[:, 1]
                    predictions = (probabilities >= 0.5).astype(int)
                    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

                    confusion_path = (
                        FIGURES_DIR
                        / f"confusion_matrix_{family}_{imbalance_method}_protected_{protected_in_features}.png"
                    )
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ConfusionMatrixDisplay.from_predictions(
                        y.iloc[validation_idx],
                        predictions,
                        ax=ax,
                        colorbar=False,
                    )
                    fig.tight_layout()
                    fig.savefig(confusion_path, dpi=150)
                    plt.close(fig)
                    mlflow.log_artifact(str(confusion_path), artifact_path="evaluation")

                    roc_path = (
                        FIGURES_DIR
                        / f"roc_curve_{family}_{imbalance_method}_protected_{protected_in_features}.png"
                    )
                    fig, ax = plt.subplots(figsize=(6, 5))
                    RocCurveDisplay.from_predictions(
                        y.iloc[validation_idx],
                        probabilities,
                        ax=ax,
                    )
                    fig.tight_layout()
                    fig.savefig(roc_path, dpi=150)
                    plt.close(fig)
                    mlflow.log_artifact(str(roc_path), artifact_path="evaluation")

                    results.append(
                        {
                            "model": family,
                            "protected_in_features": protected_in_features,
                            "imbalance_method": imbalance_method,
                            "mlflow_run_id": parent.info.run_id,
                            **metrics,
                            "cv_mean_average_precision": cv_summary["cv_mean_average_precision"],
                            "cv_std_average_precision": cv_summary["cv_std_average_precision"],
                            "best_params": json.dumps(best_params, sort_keys=True),
                        }
                    )
                    pd.DataFrame(results).to_csv(
                        METRICS_DIR / "model_comparison.csv",
                        index=False,
                    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(results)
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    return comparison


if __name__ == "__main__":
    print(run_training().to_string(index=False))
