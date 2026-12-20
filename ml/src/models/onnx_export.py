"""
ONNX export and CPU inference benchmarking.

Exports the best-performing LSTM to ONNX format and benchmarks it
against the original PyTorch model.

Scope: software-level edge inference demonstration.
This is NOT a real automotive ECU or BMS deployment benchmark.
Labelled explicitly as a software simulation (PROJECT_RULE 5/6).

Requires: onnxruntime (already installed), torch.onnx (bundled with PyTorch).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except Exception:
    ort = None  # type: ignore
    _ORT_AVAILABLE = False
    logger.warning("onnxruntime not available — ONNX benchmarking unavailable.")


def export_lstm_to_onnx(
    lstm_wrapper: Any,
    output_path: str | Path,
    sequence_length: int,
    n_features: int,
    opset_version: int = 17,
) -> Path:
    """Export a trained BatteryLSTMRegressor to ONNX.

    Parameters
    ----------
    lstm_wrapper:
        Fitted ``BatteryLSTMRegressor`` instance.
    output_path:
        Path for the .onnx file.
    sequence_length:
        Input window length.
    n_features:
        Number of input features.
    opset_version:
        ONNX opset version.

    Returns
    -------
    Path
        Absolute path to the exported ONNX file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    return lstm_wrapper.export_to_onnx(output_path, sequence_length)


def export_sklearn_to_onnx(
    gb_wrapper: Any,
    output_path: str | Path,
    n_features: int,
) -> Path:
    """Export a sklearn GradientBoostingRegressor to ONNX via skl2onnx.

    Falls back gracefully if skl2onnx is not installed.

    Parameters
    ----------
    gb_wrapper:
        Fitted ``BatteryGBRegressor`` instance (sklearn backend).
    output_path:
        Path for the .onnx file.
    n_features:
        Number of input features.

    Returns
    -------
    Path
        Path to the exported ONNX file.

    Raises
    ------
    ImportError
        If skl2onnx is not available.
    """
    try:
        from skl2onnx import convert_sklearn  # noqa: PLC0415
        from skl2onnx.common.data_types import FloatTensorType  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "skl2onnx is required to export sklearn models to ONNX. "
            "Install with: pip install skl2onnx\n"
            f"Error: {exc}"
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    estimator = gb_wrapper.get_booster()
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(estimator, initial_types=initial_type)

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    logger.info("Exported sklearn model to ONNX: %s", output_path)
    return output_path


def run_onnx_inference(
    onnx_path: str | Path,
    X: np.ndarray,
    input_name: str = "input",
) -> np.ndarray:
    """Run inference with an ONNX model using ONNX Runtime.

    Parameters
    ----------
    onnx_path:
        Path to the .onnx file.
    X:
        Input array. For LSTM: shape (n, seq_len, n_features), float32.
        For sklearn: shape (n, n_features), float32.
    input_name:
        ONNX model input node name.

    Returns
    -------
    np.ndarray
        Predictions.
    """
    if not _ORT_AVAILABLE:
        raise ImportError("onnxruntime is required. Install with: pip install onnxruntime")

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    actual_input_name = sess.get_inputs()[0].name
    result = sess.run(None, {actual_input_name: X.astype(np.float32)})
    preds = np.array(result[0]).flatten()
    return preds.astype(np.float64)


def benchmark_onnx(
    onnx_path: str | Path,
    X: np.ndarray,
    original_preds: np.ndarray,
    n_warmup: int = 5,
    n_runs: int = 50,
    input_name: str = "input",
) -> dict[str, Any]:
    """Benchmark ONNX Runtime CPU inference and compare to original predictions.

    Parameters
    ----------
    onnx_path:
        Path to the .onnx file.
    X:
        Input array (same as used for original_preds).
    original_preds:
        Predictions from the original PyTorch/sklearn model.
    n_warmup:
        Number of warmup passes (not timed).
    n_runs:
        Number of timed inference passes.
    input_name:
        ONNX input node name.

    Returns
    -------
    dict
        Benchmark results with keys:
        - ``model_size_kb``: ONNX file size in KB.
        - ``mean_latency_ms``: Mean CPU inference latency in milliseconds.
        - ``std_latency_ms``: Standard deviation of latency.
        - ``p99_latency_ms``: 99th percentile latency.
        - ``mae_vs_original``: MAE between ONNX and original predictions.
        - ``max_abs_diff``: Maximum absolute difference.
        - ``n_samples``: Number of inference samples.
    """
    if not _ORT_AVAILABLE:
        raise ImportError("onnxruntime is required.")

    onnx_path = Path(onnx_path)
    model_size_kb = onnx_path.stat().st_size / 1024.0

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    actual_input_name = sess.get_inputs()[0].name
    X_f32 = X.astype(np.float32)

    # Warmup
    for _ in range(n_warmup):
        _ = sess.run(None, {actual_input_name: X_f32})

    # Timed runs
    latencies: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = sess.run(None, {actual_input_name: X_f32})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    onnx_preds = np.array(result[0]).flatten().astype(np.float64)

    # Accuracy vs original
    min_len = min(len(onnx_preds), len(original_preds))
    abs_diff = np.abs(onnx_preds[:min_len] - original_preds[:min_len])
    mae_diff = float(np.mean(abs_diff))
    max_diff = float(np.max(abs_diff))

    report = {
        "model_size_kb": round(model_size_kb, 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 4),
        "std_latency_ms": round(float(np.std(latencies)), 4),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 4),
        "mae_vs_original": round(mae_diff, 6),
        "max_abs_diff": round(max_diff, 6),
        "n_samples": len(X),
        "n_timed_runs": n_runs,
        "scope": "SOFTWARE_LEVEL_DEMO — not a real automotive ECU benchmark",
    }

    logger.info(
        "ONNX benchmark: size=%.1f KB, mean_latency=%.2f ms, "
        "MAE_vs_original=%.6f",
        model_size_kb, report["mean_latency_ms"], mae_diff,
    )
    return report


def save_benchmark_report(
    report: dict[str, Any],
    output_path: str | Path = "docs/edge_benchmark.md",
    model_name: str = "LSTM",
    target: str = "SOH",
) -> Path:
    """Write the edge benchmark report to Markdown.

    Parameters
    ----------
    report:
        Dict from :func:`benchmark_onnx`.
    output_path:
        Output Markdown file path.
    model_name:
        Model name for the report header.
    target:
        Target variable name.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    md = f"""# VoltSense AI — Edge Inference Benchmark

**Model:** {model_name}  
**Target:** {target}  
**Scope:** {report.get('scope', 'SOFTWARE_LEVEL_DEMO')}

> ⚠️ This is a **software-level demonstration** of ONNX edge inference.
> It is NOT a real automotive ECU or BMS deployment benchmark.
> Latency values are CPU-bound Python measurements, not embedded MCU measurements.

---

## Model Size

| Metric | Value |
|--------|-------|
| ONNX model size | **{report['model_size_kb']:.1f} KB** |

## CPU Inference Latency

Measured on CPU using ONNX Runtime `{ort.__version__ if (_ORT_AVAILABLE and ort is not None) else "N/A"}`.  
n_samples = {report['n_samples']}, n_timed_runs = {report['n_timed_runs']}.

| Metric | Value |
|--------|-------|
| Mean latency | **{report['mean_latency_ms']:.2f} ms** |
| Std deviation | {report['std_latency_ms']:.2f} ms |
| p99 latency | {report['p99_latency_ms']:.2f} ms |

## Prediction Accuracy vs Original Model

| Metric | Value |
|--------|-------|
| MAE (ONNX vs Original) | {report['mae_vs_original']:.6f} |
| Max absolute difference | {report['max_abs_diff']:.6f} |

An MAE < 0.01 indicates the ONNX export is numerically equivalent to the original model.

---

*Generated by VoltSense AI pipeline — results are from actual benchmark runs.*
"""

    output_path.write_text(md)
    logger.info("Saved edge benchmark report: %s", output_path)
    return output_path
