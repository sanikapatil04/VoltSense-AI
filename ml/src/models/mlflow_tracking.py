"""
MLflow experiment tracking for VoltSense AI.

Tracks:
- Model parameters and hyperparameters.
- Training configuration from YAML.
- Evaluation metrics (from actual LOCO results).
- Model artifacts (pickle, ONNX).
- Plots.
- Git commit hash (when available).
- DVC dataset version (when .dvc files present).

All logged metrics come from the evaluator — never hardcoded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn

from ml.src.evaluation.metrics import ModelEvalResult

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _git_commit_hash() -> str:
    """Return current git commit hash, or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _dvc_hash(dvc_file: str | Path) -> str:
    """Return MD5 hash of a DVC lock file for dataset version tracking."""
    p = Path(dvc_file)
    if p.exists():
        return hashlib.md5(p.read_bytes()).hexdigest()[:12]
    return "no_dvc_lock"


def _flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten a nested dict for MLflow param logging."""
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


# ── Experiment setup ──────────────────────────────────────────────────────────


def setup_mlflow(config: dict[str, Any]) -> str:
    """Configure MLflow tracking URI and experiment.

    Parameters
    ----------
    config:
        Model config dict. Uses ``config["mlflow"]`` section.

    Returns
    -------
    str
        Active experiment ID.
    """
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "mlruns")
    experiment_name = mlflow_cfg.get("experiment_name", "voltsense-battery-health")

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        exp_id = mlflow.create_experiment(experiment_name)
        logger.info("Created MLflow experiment: %s (id=%s)", experiment_name, exp_id)
    else:
        exp_id = experiment.experiment_id
        logger.info("Using existing MLflow experiment: %s (id=%s)", experiment_name, exp_id)

    mlflow.set_experiment(experiment_name)
    return exp_id


# ── Run logging ───────────────────────────────────────────────────────────────


def log_model_run(
    model_name: str,
    target: str,
    eval_result: ModelEvalResult,
    config: dict[str, Any],
    model_path: str | Path | None = None,
    artifact_paths: list[str | Path] | None = None,
    extra_params: dict[str, Any] | None = None,
) -> str:
    """Log a complete model training + evaluation run to MLflow.

    Parameters
    ----------
    model_name:
        Human-readable model identifier.
    target:
        ``"soh"`` or ``"rul"``.
    eval_result:
        Aggregated ModelEvalResult from LOCO evaluation.
    config:
        Full model configuration dict.
    model_path:
        Path to saved model artifact (pickle or ONNX).
    artifact_paths:
        Additional files to log (plots, reports).
    extra_params:
        Any additional parameters to log.

    Returns
    -------
    str
        MLflow run ID.
    """
    setup_mlflow(config)

    with mlflow.start_run(run_name=f"{model_name}_{target}") as run:
        run_id = run.info.run_id

        # ── Parameters ────────────────────────────────────────────────────
        flat_config = _flatten_dict(config)
        # Only log scalar values as params (MLflow doesn't accept lists/dicts)
        params = {
            k: str(v)[:250]  # MLflow param max length
            for k, v in flat_config.items()
            if not isinstance(v, (list, dict))
        }
        params["model_name"] = model_name
        params["target"] = target
        params["git_commit"] = _git_commit_hash()
        params["dvc_dataset_hash"] = _dvc_hash("dvc.lock")

        if extra_params:
            params.update({k: str(v)[:250] for k, v in extra_params.items()})

        mlflow.log_params(params)

        # ── Metrics ───────────────────────────────────────────────────────
        metrics: dict[str, float] = {}
        if not _isnan(eval_result.mean_mae):
            metrics["loco_mean_mae"] = eval_result.mean_mae
        if not _isnan(eval_result.std_mae):
            metrics["loco_std_mae"] = eval_result.std_mae
        if not _isnan(eval_result.mean_rmse):
            metrics["loco_mean_rmse"] = eval_result.mean_rmse
        if not _isnan(eval_result.std_rmse):
            metrics["loco_std_rmse"] = eval_result.std_rmse
        if not _isnan(eval_result.mean_mape):
            metrics["loco_mean_mape"] = eval_result.mean_mape
        if not _isnan(eval_result.mean_relative_accuracy):
            metrics["loco_mean_relative_accuracy"] = eval_result.mean_relative_accuracy

        # Per-fold metrics
        for fr in eval_result.fold_results:
            prefix = f"fold_{fr.fold}_{fr.test_cell_id}"
            if not _isnan(fr.mae_val):
                metrics[f"{prefix}_mae"] = fr.mae_val
            if not _isnan(fr.rmse_val):
                metrics[f"{prefix}_rmse"] = fr.rmse_val

        mlflow.log_metrics(metrics)

        # ── Tags ──────────────────────────────────────────────────────────
        mlflow.set_tags({
            "validation_strategy": "LOCO",
            "dataset": "NASA_PCoE",
            "scope": "individual_battery_cell",
            "result_type": "experimental",
        })

        # ── Model artifact ────────────────────────────────────────────────
        if model_path is not None:
            model_path = Path(model_path)
            if model_path.exists():
                mlflow.log_artifact(str(model_path), artifact_path="model")
                logger.info("Logged model artifact: %s", model_path)

        # ── Additional artifacts (plots, reports) ─────────────────────────
        if artifact_paths:
            for ap in artifact_paths:
                ap = Path(ap)
                if ap.exists():
                    mlflow.log_artifact(str(ap), artifact_path="artifacts")

        # ── Summary JSON ──────────────────────────────────────────────────
        summary = eval_result.summary_dict()
        summary["git_commit"] = params["git_commit"]
        summary_json = json.dumps(summary, indent=2, default=str)
        mlflow.log_text(summary_json, f"eval_summary_{model_name}_{target}.json")

        logger.info("MLflow run logged: run_id=%s, model=%s", run_id, model_name)

    return run_id


def register_best_model(
    model_name: str,
    run_id: str,
    artifact_path: str = "model",
    registered_name: str = "voltsense-soh-predictor",
) -> None:
    """Register the best model in the MLflow Model Registry.

    Parameters
    ----------
    model_name:
        Human-readable identifier.
    run_id:
        MLflow run ID containing the model artifact.
    artifact_path:
        Artifact sub-path within the run.
    registered_name:
        Registry model name.
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"
    try:
        mv = mlflow.register_model(model_uri=model_uri, name=registered_name)
        logger.info(
            "Registered model '%s' version %s from run %s",
            registered_name, mv.version, run_id,
        )
    except Exception as exc:
        logger.warning("Model registration failed (non-critical): %s", exc)


def _isnan(x: float) -> bool:
    import math
    try:
        return math.isnan(x)
    except (TypeError, ValueError):
        return True
