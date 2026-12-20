"""
Training orchestration for all VoltSense AI models.

Workflow per model:
1. Load processed feature DataFrame.
2. Run LOCO evaluation (train+evaluate per fold).
3. Fit a final model on all available cells.
4. Save model artifact.
5. Log to MLflow.
6. Generate plots.

The final model (trained on all cells) is what gets exported to ONNX.
Evaluation metrics come exclusively from LOCO cross-validation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.src.evaluation.evaluator import run_loco_evaluation, run_lstm_loco_evaluation
from ml.src.evaluation.metrics import ModelEvalResult, compare_models
from ml.src.evaluation.plots import (
    plot_actual_vs_predicted,
    plot_error_vs_cycle,
    plot_lstm_loss_curves,
    plot_model_comparison,
    plot_per_cell_heatmap,
    plot_residuals,
)
from ml.src.models.baseline import LastObservedBaseline, LinearExtrapolationBaseline
from ml.src.models.feature_prep import FeaturePreprocessor, resolve_feature_columns
from ml.src.models.tree_model import BatteryGBRegressor

logger = logging.getLogger(__name__)


def _load_features(config: dict[str, Any]) -> pd.DataFrame:
    """Load the processed feature DataFrame."""
    artefacts = config.get("artefacts", {})
    processed_dir = Path("data/processed")
    features_path = processed_dir / "cycle_features.parquet"
    discharge_path = processed_dir / "discharge_cycles.parquet"

    # Prefer cycle_features.parquet; fall back to discharge_cycles.parquet
    if features_path.exists():
        df = pd.read_parquet(features_path)
        logger.info("Loaded cycle_features: %d rows", len(df))
    elif discharge_path.exists():
        df = pd.read_parquet(discharge_path)
        logger.info("Loaded discharge_cycles: %d rows", len(df))
    else:
        raise FileNotFoundError(
            "No processed data found. Run the ingestion pipeline first:\n"
            "  python -m ml.src.data.cli ingest"
        )
    return df


def train_baselines(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[ModelEvalResult, ModelEvalResult]:
    """Train and evaluate both naive baselines.

    Returns
    -------
    (loco_persistence, loco_linear) : tuple[ModelEvalResult, ModelEvalResult]
    """
    target_col = config.get("target_soh", "soh_pct")

    def _train_persistence(X_tr, y_tr, X_val, y_val):
        # Persistence doesn't use X — it needs the raw df in the fold
        # We pass a placeholder; predict_fn handles alignment
        return _PersistencePlaceholder()

    # We use a custom evaluator call for baselines
    from ml.src.evaluation.validation_splits import (  # noqa: PLC0415
        check_no_cell_leakage, leave_one_cell_out,
    )
    from ml.src.evaluation.metrics import (  # noqa: PLC0415
        FoldResult, aggregate_results, compute_fold_result,
    )

    valid_df = df.dropna(subset=[target_col]).copy()
    splits = leave_one_cell_out(valid_df)

    persistence_folds: list[FoldResult] = []
    linear_folds: list[FoldResult] = []

    for split in splits:
        check_no_cell_leakage(valid_df, split)
        train_df = valid_df.iloc[split.train_indices].copy()
        test_df = valid_df.iloc[split.test_indices].copy()

        y_true = test_df[target_col].to_numpy(dtype=np.float64)
        cycles = test_df["cycle_index"].to_numpy()

        # Persistence
        pers = LastObservedBaseline().fit(train_df)
        y_pred_pers = pers.predict(test_df)
        persistence_folds.append(compute_fold_result(
            "persistence_baseline", "soh", split.fold,
            split.test_cell_id, y_true, y_pred_pers, cycles,
        ))

        # Linear extrapolation
        lin = LinearExtrapolationBaseline().fit(train_df)
        y_pred_lin = lin.predict(test_df)
        linear_folds.append(compute_fold_result(
            "linear_extrapolation_baseline", "soh", split.fold,
            split.test_cell_id, y_true, y_pred_lin, cycles,
        ))

    result_pers = aggregate_results(persistence_folds)
    result_lin = aggregate_results(linear_folds)
    logger.info("Baseline LOCO results: %s | %s", result_pers, result_lin)
    return result_pers, result_lin


class _PersistencePlaceholder:
    pass


def train_gb_soh(
    df: pd.DataFrame,
    config: dict[str, Any],
    save_dir: Path,
) -> tuple[ModelEvalResult, BatteryGBRegressor]:
    """Train and evaluate GradientBoosting for SOH."""
    target_col = config.get("target_soh", "soh_pct")
    feature_cols = resolve_feature_columns(df, config)

    def train_fn(X_tr, y_tr, X_val, y_val):
        model = BatteryGBRegressor(
            target="soh", config=config, feature_cols=feature_cols
        )
        model.fit(X_tr, y_tr, X_val, y_val)
        return model

    def predict_fn(model, X):
        return model.predict(X)

    eval_result = run_loco_evaluation(
        df=df,
        model_name="gb_soh",
        target=target_col,
        train_fn=train_fn,
        predict_fn=predict_fn,
        config=config,
    )

    # Train final model on all available data
    valid_df = df.dropna(subset=[target_col]).copy()
    prep = FeaturePreprocessor(feature_cols=feature_cols)
    X_all = prep.fit_transform(valid_df)
    y_all = valid_df[target_col].to_numpy(dtype=np.float64)
    final_model = BatteryGBRegressor(
        target="soh", config=config, feature_cols=feature_cols
    )
    final_model.fit(X_all, y_all)
    final_model.feature_medians = dict(prep._medians)

    save_path = save_dir / "gb_soh.pkl"
    final_model.save(save_path)
    logger.info("Saved final GB SOH model: %s", save_path)

    return eval_result, final_model


def train_gb_rul(
    df: pd.DataFrame,
    config: dict[str, Any],
    save_dir: Path,
) -> tuple[ModelEvalResult | None, BatteryGBRegressor | None]:
    """Train and evaluate GradientBoosting for RUL (non-censored cells only)."""
    target_col = config.get("target_rul", "rul_cycles")
    feature_cols = resolve_feature_columns(df, config)

    # Only train if at least 2 cells have non-censored RUL labels
    if "is_censored" in df.columns:
        non_censored = df[~df["is_censored"].astype(bool)]
    else:
        non_censored = df.dropna(subset=[target_col])

    n_cells_with_rul = non_censored["cell_id"].nunique() if len(non_censored) > 0 else 0
    if n_cells_with_rul < 2:
        logger.warning(
            "RUL training skipped: only %d cell(s) with non-censored RUL labels "
            "(need ≥ 2 for LOCO). RUL labels are CENSORED for cells that never "
            "reached EOL in the observed data.", n_cells_with_rul
        )
        return None, None

    def train_fn(X_tr, y_tr, X_val, y_val):
        model = BatteryGBRegressor(
            target="rul", config=config, feature_cols=feature_cols
        )
        model.fit(X_tr, y_tr, X_val, y_val)
        return model

    def predict_fn(model, X):
        return model.predict(X)

    eval_result = run_loco_evaluation(
        df=non_censored,
        model_name="gb_rul",
        target=target_col,
        train_fn=train_fn,
        predict_fn=predict_fn,
        config=config,
    )

    # Final model on all non-censored data
    prep = FeaturePreprocessor(feature_cols=feature_cols)
    X_all = prep.fit_transform(non_censored)
    y_all = non_censored[target_col].to_numpy(dtype=np.float64)
    final_model = BatteryGBRegressor(
        target="rul", config=config, feature_cols=feature_cols
    )
    final_model.fit(X_all, y_all)
    final_model.feature_medians = dict(prep._medians)
    save_path = save_dir / "gb_rul.pkl"
    final_model.save(save_path)

    return eval_result, final_model


def train_lstm_soh(
    df: pd.DataFrame,
    config: dict[str, Any],
    save_dir: Path,
) -> tuple[ModelEvalResult, Any]:
    """Train and evaluate LSTM for SOH."""
    from ml.src.models.lstm_model import BatteryLSTMRegressor  # noqa: PLC0415
    from ml.src.models.feature_prep import FeaturePreprocessor, build_sequences  # noqa: PLC0415

    target_col = config.get("target_soh", "soh_pct")
    feature_cols = resolve_feature_columns(df, config)
    seq_len = config.get("lstm", {}).get("sequence_length", 30)

    eval_result = run_lstm_loco_evaluation(
        df=df,
        model_name="lstm_soh",
        target=target_col,
        config=config,
    )

    # Train final model on all data
    valid_df = df.dropna(subset=[target_col]).copy()
    prep = FeaturePreprocessor(feature_cols=feature_cols, scale=True)
    X_flat = prep.fit_transform(valid_df)
    y_flat = valid_df[target_col].to_numpy(dtype=np.float32)
    cells = valid_df["cell_id"].to_numpy()
    X_seq, y_seq, _ = build_sequences(X_flat, y_flat, cells, seq_len)

    if len(X_seq) == 0:
        logger.warning("No sequences for final LSTM training — skipping save")
        return eval_result, None

    n_features = X_seq.shape[2]
    final_lstm = BatteryLSTMRegressor(
        target="soh", config=config, n_features=n_features
    )
    final_lstm.feature_cols = feature_cols
    final_lstm.fit(X_seq, y_seq)

    save_path = save_dir / "lstm_soh.pkl"
    final_lstm.save(save_path)
    logger.info("Saved final LSTM SOH model: %s", save_path)

    return eval_result, final_lstm


def run_full_training(
    config: dict[str, Any],
    plots_dir: Path | None = None,
    save_dir: Path | None = None,
    enable_mlflow: bool = True,
    enable_shap: bool = True,
    enable_onnx: bool = True,
) -> dict[str, Any]:
    """Run complete training pipeline and return all results.

    Parameters
    ----------
    config:
        Model configuration dict.
    plots_dir:
        Output directory for plots.
    save_dir:
        Directory for saved model artifacts.
    enable_mlflow:
        Log results to MLflow.
    enable_shap:
        Generate SHAP explanations.
    enable_onnx:
        Export best model to ONNX and benchmark.

    Returns
    -------
    dict
        All eval results, model objects, and report paths.
    """
    artefacts = config.get("artefacts", {})
    plots_dir = Path(plots_dir or artefacts.get("plots_dir", "docs/plots"))
    save_dir = Path(save_dir or artefacts.get("model_dir", "ml/models/saved"))
    save_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = _load_features(config)
    all_eval_results: list[ModelEvalResult] = []
    output: dict[str, Any] = {"config": config}

    # ── Baselines ──────────────────────────────────────────────────────────
    logger.info("=== Training: Baselines ===")
    result_pers, result_lin = train_baselines(df, config)
    all_eval_results.extend([result_pers, result_lin])

    # Plots for baselines
    for r in [result_pers, result_lin]:
        plot_actual_vs_predicted(
            r.fold_results, target_label="SOH (%)", plots_dir=plots_dir,
            filename_prefix=f"avp_{r.model_name}"
        )
        plot_residuals(
            r.fold_results, plots_dir=plots_dir,
            filename_prefix=f"res_{r.model_name}"
        )

    # ── Gradient Boosting SOH ──────────────────────────────────────────────
    logger.info("=== Training: GradientBoosting SOH ===")
    result_gb_soh, gb_soh_model = train_gb_soh(df, config, save_dir)
    all_eval_results.append(result_gb_soh)
    output["gb_soh"] = gb_soh_model

    plot_actual_vs_predicted(result_gb_soh.fold_results, plots_dir=plots_dir,
                             filename_prefix="avp_gb_soh")
    plot_residuals(result_gb_soh.fold_results, plots_dir=plots_dir,
                   filename_prefix="res_gb_soh")
    plot_error_vs_cycle(result_gb_soh.fold_results, plots_dir=plots_dir,
                        filename_prefix="err_gb_soh")

    # ── Gradient Boosting RUL ──────────────────────────────────────────────
    logger.info("=== Training: GradientBoosting RUL ===")
    result_gb_rul, gb_rul_model = train_gb_rul(df, config, save_dir)
    if result_gb_rul is not None:
        all_eval_results.append(result_gb_rul)
        output["gb_rul"] = gb_rul_model

    # ── LSTM SOH ───────────────────────────────────────────────────────────
    logger.info("=== Training: LSTM SOH ===")
    try:
        result_lstm_soh, lstm_soh_model = train_lstm_soh(df, config, save_dir)
        all_eval_results.append(result_lstm_soh)
        output["lstm_soh"] = lstm_soh_model
        if lstm_soh_model is not None:
            plot_lstm_loss_curves(
                lstm_soh_model.train_losses,
                lstm_soh_model.val_losses,
                model_name="LSTM_SOH",
                plots_dir=plots_dir,
            )
        plot_actual_vs_predicted(result_lstm_soh.fold_results, plots_dir=plots_dir,
                                 filename_prefix="avp_lstm_soh")
    except Exception as exc:
        logger.warning("LSTM training failed: %s", exc)

    # ── Comparison ─────────────────────────────────────────────────────────
    soh_results = [r for r in all_eval_results if r.target == "soh"]
    if len(soh_results) >= 2:
        plot_model_comparison(soh_results, plots_dir=plots_dir,
                              filename="model_comparison_soh_rmse.png")
        plot_model_comparison(soh_results, metric="mean_mae",
                              metric_label="Mean MAE (LOCO)",
                              plots_dir=plots_dir,
                              filename="model_comparison_soh_mae.png")
        plot_per_cell_heatmap(soh_results, plots_dir=plots_dir)

    comparison_df = compare_models(all_eval_results)
    output["comparison_df"] = comparison_df
    output["all_eval_results"] = all_eval_results

    # Save comparison table
    comparison_path = Path(artefacts.get("report_dir", "docs")) / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Saved model comparison: %s", comparison_path)

    # ── SHAP ───────────────────────────────────────────────────────────────
    if enable_shap and gb_soh_model is not None:
        try:
            from ml.src.models.explainability import generate_shap_report  # noqa: PLC0415
            feature_cols = resolve_feature_columns(df, config)
            valid_df = df.dropna(subset=["soh_pct"])
            prep = FeaturePreprocessor(feature_cols=feature_cols)
            X_all = prep.fit_transform(valid_df)
            shap_report = generate_shap_report(
                gb_soh_model, X_all, feature_cols, "GB_SOH", plots_dir
            )
            output["shap_report"] = shap_report
            logger.info("SHAP report generated.")
        except ImportError as exc:
            logger.info("SHAP not available: %s", exc)
        except Exception as exc:
            logger.warning("SHAP report failed: %s", exc)

    # ── ONNX ───────────────────────────────────────────────────────────────
    if enable_onnx:
        _run_onnx_export(output, config, plots_dir)

    # ── MLflow ────────────────────────────────────────────────────────────
    if enable_mlflow:
        _log_all_to_mlflow(all_eval_results, config, output, comparison_path)

    _print_summary(all_eval_results)
    return output


def _run_onnx_export(output: dict, config: dict, plots_dir: Path) -> None:
    """Export best available model to ONNX and benchmark."""
    from ml.src.models.onnx_export import (  # noqa: PLC0415
        benchmark_onnx, export_lstm_to_onnx, run_onnx_inference, save_benchmark_report,
    )

    onnx_dir = Path(config.get("onnx", {}).get("output_dir", "ml/models/onnx"))
    onnx_dir.mkdir(parents=True, exist_ok=True)

    lstm_model = output.get("lstm_soh")
    if lstm_model is None:
        logger.info("No LSTM model available for ONNX export — skipping")
        return

    df = _load_features(config)
    target_col = "soh_pct"
    feature_cols = resolve_feature_columns(df, config)
    seq_len = config.get("lstm", {}).get("sequence_length", 30)

    from ml.src.models.feature_prep import FeaturePreprocessor, build_sequences  # noqa: PLC0415

    valid_df = df.dropna(subset=[target_col])
    prep = FeaturePreprocessor(feature_cols=feature_cols, scale=True)
    X_flat = prep.fit_transform(valid_df)
    y_flat = valid_df[target_col].to_numpy(dtype=np.float32)
    cells = valid_df["cell_id"].to_numpy()
    X_seq, y_seq, _ = build_sequences(X_flat, y_flat, cells, seq_len)

    if len(X_seq) == 0:
        logger.warning("No sequences for ONNX export — skipping")
        return

    n_features = X_seq.shape[2]
    onnx_path = onnx_dir / "lstm_soh.onnx"

    try:
        export_lstm_to_onnx(lstm_model, onnx_path, seq_len, n_features)
        original_preds = lstm_model.predict(X_seq)
        benchmark = benchmark_onnx(onnx_path, X_seq, original_preds)
        save_benchmark_report(
            benchmark,
            output_path="docs/edge_benchmark.md",
            model_name="LSTM_SOH",
            target="SOH (%)",
        )
        output["onnx_benchmark"] = benchmark
        logger.info("ONNX export and benchmark complete.")
    except Exception as exc:
        logger.warning("ONNX export failed: %s", exc)


def _log_all_to_mlflow(
    all_eval_results: list[ModelEvalResult],
    config: dict,
    output: dict,
    comparison_path: Path,
) -> None:
    """Log all models to MLflow."""
    try:
        from ml.src.models.mlflow_tracking import log_model_run, register_best_model  # noqa: PLC0415
        artefacts = config.get("artefacts", {})
        save_dir = Path(artefacts.get("model_dir", "ml/models/saved"))

        run_ids: dict[str, str] = {}
        for er in all_eval_results:
            model_path = save_dir / f"{er.model_name}.pkl"
            run_id = log_model_run(
                model_name=er.model_name,
                target=er.target,
                eval_result=er,
                config=config,
                model_path=model_path if model_path.exists() else None,
                artifact_paths=[comparison_path],
            )
            run_ids[er.model_name] = run_id

        # Register best SOH model
        soh_results = [r for r in all_eval_results if r.target == "soh"
                       and not np.isnan(r.mean_rmse)]
        if soh_results:
            best = min(soh_results, key=lambda r: r.mean_rmse)
            if best.model_name in run_ids:
                register_best_model(
                    model_name=best.model_name,
                    run_id=run_ids[best.model_name],
                )
    except Exception as exc:
        logger.warning("MLflow logging failed (non-critical): %s", exc)


def _print_summary(all_eval_results: list[ModelEvalResult]) -> None:
    """Print a human-readable results summary."""
    print("\n" + "=" * 65)
    print("VoltSense AI — Model Evaluation Summary (LOCO)")
    print("=" * 65)
    print(f"{'Model':<35} {'Target':<6} {'MAE':>8} {'RMSE':>8} {'MAPE':>8}")
    print("-" * 65)
    for r in all_eval_results:
        mape_str = f"{r.mean_mape:.2f}%" if not np.isnan(r.mean_mape) else "  N/A"
        print(
            f"{r.model_name:<35} {r.target:<6} "
            f"{r.mean_mae:>8.4f} {r.mean_rmse:>8.4f} {mape_str:>8}"
        )
    print("=" * 65)
    soh_results = [r for r in all_eval_results if r.target == "soh"
                   and not np.isnan(r.mean_rmse)]
    if soh_results:
        best = min(soh_results, key=lambda r: r.mean_rmse)
        print(f"\nBest SOH model (lowest RMSE): {best.model_name} "
              f"(RMSE={best.mean_rmse:.4f})")
    print("=" * 65 + "\n")
