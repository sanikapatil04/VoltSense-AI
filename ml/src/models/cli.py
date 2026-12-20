"""
ML pipeline command-line interface.

Commands:
  train       Run full training pipeline (all models).
  evaluate    Evaluate a saved model on LOCO splits.
  compare     Generate model comparison charts from saved results.
  explain     Generate SHAP explanations for the GB model.
  export-onnx Export best model to ONNX.
  benchmark   Run ONNX CPU inference benchmark.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def _load_config(config_path: str) -> dict:
    p = Path(config_path)
    if not p.exists():
        click.echo(f"Config not found: {p}", err=True)
        sys.exit(1)
    with open(p) as f:
        return yaml.safe_load(f) or {}


@click.group()
def main() -> None:
    """VoltSense AI — ML pipeline CLI."""


@main.command()
@click.option("--config", default="ml/configs/model.yaml", show_default=True)
@click.option("--no-mlflow", is_flag=True, help="Disable MLflow logging.")
@click.option("--no-shap", is_flag=True, help="Disable SHAP explanations.")
@click.option("--no-onnx", is_flag=True, help="Disable ONNX export.")
@click.option("--plots-dir", default=None, help="Override plots output directory.")
@click.option("--save-dir", default=None, help="Override model save directory.")
def train(config, no_mlflow, no_shap, no_onnx, plots_dir, save_dir) -> None:
    """Run the full training pipeline (all models, LOCO evaluation)."""
    from ml.src.models.train import run_full_training  # noqa: PLC0415

    cfg = _load_config(config)
    try:
        run_full_training(
            config=cfg,
            plots_dir=plots_dir,
            save_dir=save_dir,
            enable_mlflow=not no_mlflow,
            enable_shap=not no_shap,
            enable_onnx=not no_onnx,
        )
        click.echo("\n✓ Training complete. Check docs/plots/ and mlruns/.")
    except FileNotFoundError as exc:
        click.echo(f"\n✗ {exc}", err=True)
        sys.exit(1)


@main.command()
@click.option("--config", default="ml/configs/model.yaml", show_default=True)
@click.option("--model", "model_name",
              type=click.Choice(["gb_soh", "gb_rul", "lstm_soh", "all"]),
              default="all", show_default=True)
def evaluate(config, model_name) -> None:
    """Re-run LOCO evaluation for a specific model."""
    from ml.src.models.train import (  # noqa: PLC0415
        _load_features, train_gb_soh, train_gb_rul, train_lstm_soh, train_baselines,
    )

    cfg = _load_config(config)
    save_dir = Path(cfg.get("artefacts", {}).get("model_dir", "ml/models/saved"))
    save_dir.mkdir(parents=True, exist_ok=True)
    df = _load_features(cfg)

    if model_name in ("gb_soh", "all"):
        result, _ = train_gb_soh(df, cfg, save_dir)
        click.echo(f"GB SOH — RMSE: {result.mean_rmse:.4f} ± {result.std_rmse:.4f}")

    if model_name in ("gb_rul", "all"):
        result, _ = train_gb_rul(df, cfg, save_dir)
        if result:
            click.echo(f"GB RUL — RMSE: {result.mean_rmse:.4f} ± {result.std_rmse:.4f}")
        else:
            click.echo("GB RUL — skipped (insufficient non-censored cells)")

    if model_name in ("lstm_soh", "all"):
        result, _ = train_lstm_soh(df, cfg, save_dir)
        click.echo(f"LSTM SOH — RMSE: {result.mean_rmse:.4f} ± {result.std_rmse:.4f}")


@main.command()
@click.option("--config", default="ml/configs/model.yaml", show_default=True)
def explain(config) -> None:
    """Generate SHAP explanations for the gradient-boosting SOH model."""
    from ml.src.models.explainability import generate_shap_report  # noqa: PLC0415
    from ml.src.models.feature_prep import FeaturePreprocessor, resolve_feature_columns  # noqa: PLC0415
    from ml.src.models.tree_model import BatteryGBRegressor  # noqa: PLC0415
    from ml.src.models.train import _load_features  # noqa: PLC0415

    cfg = _load_config(config)
    df = _load_features(cfg)
    model_path = Path(cfg.get("artefacts", {}).get("model_dir", "ml/models/saved")) / "gb_soh.pkl"

    if not model_path.exists():
        click.echo(f"Model not found: {model_path}. Run 'train' first.", err=True)
        sys.exit(1)

    model = BatteryGBRegressor.load(model_path)
    feature_cols = resolve_feature_columns(df, cfg)
    prep = FeaturePreprocessor(feature_cols=feature_cols)
    X = prep.fit_transform(df.dropna(subset=["soh_pct"]))

    plots_dir = cfg.get("artefacts", {}).get("plots_dir", "docs/plots")
    report = generate_shap_report(model, X, feature_cols, "GB_SOH", plots_dir)
    click.echo("SHAP contributions (top features):")
    print(report["contributions_df"].head(10).to_string(index=False))


@main.command("export-onnx")
@click.option("--config", default="ml/configs/model.yaml", show_default=True)
def export_onnx(config) -> None:
    """Export the LSTM SOH model to ONNX format."""
    from ml.src.models.lstm_model import BatteryLSTMRegressor  # noqa: PLC0415
    from ml.src.models.onnx_export import export_lstm_to_onnx  # noqa: PLC0415

    cfg = _load_config(config)
    model_path = Path(cfg.get("artefacts", {}).get("model_dir", "ml/models/saved")) / "lstm_soh.pkl"
    if not model_path.exists():
        click.echo(f"LSTM model not found: {model_path}. Run 'train' first.", err=True)
        sys.exit(1)

    lstm = BatteryLSTMRegressor.load(model_path)
    seq_len = cfg.get("lstm", {}).get("sequence_length", 30)
    onnx_path = Path(cfg.get("onnx", {}).get("output_dir", "ml/models/onnx")) / "lstm_soh.onnx"
    out = export_lstm_to_onnx(lstm, onnx_path, seq_len, lstm.n_features)
    click.echo(f"✓ Exported ONNX model: {out} ({out.stat().st_size / 1024:.1f} KB)")


@main.command()
@click.option("--config", default="ml/configs/model.yaml", show_default=True)
def benchmark(config) -> None:
    """Run ONNX Runtime CPU inference benchmark."""
    from ml.src.models.lstm_model import BatteryLSTMRegressor  # noqa: PLC0415
    from ml.src.models.onnx_export import (  # noqa: PLC0415
        benchmark_onnx, run_onnx_inference, save_benchmark_report,
    )
    from ml.src.models.train import _load_features  # noqa: PLC0415
    from ml.src.models.feature_prep import FeaturePreprocessor, build_sequences, resolve_feature_columns  # noqa: PLC0415

    cfg = _load_config(config)
    model_path = Path(cfg.get("artefacts", {}).get("model_dir", "ml/models/saved")) / "lstm_soh.pkl"
    onnx_path = Path(cfg.get("onnx", {}).get("output_dir", "ml/models/onnx")) / "lstm_soh.onnx"

    for p in [model_path, onnx_path]:
        if not p.exists():
            click.echo(f"File not found: {p}. Run 'train' and 'export-onnx' first.", err=True)
            sys.exit(1)

    lstm = BatteryLSTMRegressor.load(model_path)
    df = _load_features(cfg)
    feature_cols = resolve_feature_columns(df, cfg)
    seq_len = cfg.get("lstm", {}).get("sequence_length", 30)
    prep = FeaturePreprocessor(feature_cols=feature_cols, scale=True)
    X_flat = prep.fit_transform(df.dropna(subset=["soh_pct"]))
    y_flat = df.dropna(subset=["soh_pct"])["soh_pct"].to_numpy(dtype=np.float32)
    cells = df.dropna(subset=["soh_pct"])["cell_id"].to_numpy()
    import numpy as np  # noqa: PLC0415
    X_seq, y_seq, _ = build_sequences(X_flat, y_flat, cells, seq_len)

    orig_preds = lstm.predict(X_seq)
    report = benchmark_onnx(onnx_path, X_seq, orig_preds)
    save_benchmark_report(report, model_name="LSTM_SOH", target="SOH (%)")
    click.echo(f"\nONNX Benchmark:")
    click.echo(f"  Size         : {report['model_size_kb']:.1f} KB")
    click.echo(f"  Mean latency : {report['mean_latency_ms']:.2f} ms")
    click.echo(f"  MAE vs orig  : {report['mae_vs_original']:.6f}")


if __name__ == "__main__":
    main()
