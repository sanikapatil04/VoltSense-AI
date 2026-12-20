"""
NASA PCoE Li-ion Battery Aging Dataset — MATLAB .mat file loader.

Supports both legacy MATLAB v5 format (scipy.io.loadmat) and
HDF5-based MATLAB v7.3 format (mat73 / h5py).

Dataset source:
  https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
  Direct dataset: "Battery Data Set" (B0005, B0006, B0007, B0018)

Usage::

    from ml.src.data.loader import NASABatteryLoader
    loader = NASABatteryLoader(raw_data_dir="data/raw/nasa")
    df = loader.load_cell("B0005")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_mat_file(path: Path) -> dict[str, Any]:
    """Load a MATLAB .mat file, auto-detecting format version.

    Parameters
    ----------
    path:
        Absolute path to the .mat file.

    Returns
    -------
    dict
        Raw MATLAB workspace dictionary.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    RuntimeError
        If the file cannot be parsed by either backend.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"MAT file not found: {path}\n"
            "Run the download instructions in docs/dataset_download.md first."
        )

    # Try legacy format first (most NASA battery files are v5)
    try:
        import scipy.io  # noqa: PLC0415

        mat = scipy.io.loadmat(str(path), simplify_cells=True)
        logger.debug("Loaded %s with scipy.io (MATLAB v5)", path.name)
        return mat
    except Exception as exc_scipy:
        logger.debug("scipy.io failed for %s: %s — trying mat73", path.name, exc_scipy)

    # Fall back to HDF5-based v7.3
    try:
        import mat73  # noqa: PLC0415

        mat = mat73.loadmat(str(path))
        logger.debug("Loaded %s with mat73 (MATLAB v7.3/HDF5)", path.name)
        return mat
    except Exception as exc_mat73:
        raise RuntimeError(
            f"Could not load {path} with scipy.io or mat73.\n"
            f"scipy.io error : {exc_scipy}\n"
            f"mat73 error    : {exc_mat73}"
        ) from exc_mat73


def _safe_scalar(value: Any) -> float | None:
    """Extract a scalar from a numpy array or return as-is."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        arr = value.flatten()
        return float(arr[0]) if arr.size > 0 else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_array(value: Any) -> np.ndarray:
    """Ensure the value is a 1-D numpy array of float64."""
    if value is None:
        return np.array([], dtype=np.float64)
    if isinstance(value, np.ndarray):
        return value.flatten().astype(np.float64)
    if isinstance(value, (list, tuple)):
        return np.array(value, dtype=np.float64).flatten()
    try:
        return np.array([float(value)], dtype=np.float64)
    except (TypeError, ValueError):
        return np.array([], dtype=np.float64)


# ── Cycle parser ─────────────────────────────────────────────────────────────


def _parse_cycle(
    cycle_data: Any, cycle_index: int, cell_id: str
) -> dict[str, Any] | None:
    """Parse a single cycle struct from the NASA MATLAB workspace.

    Parameters
    ----------
    cycle_data:
        The raw cycle entry from the MATLAB workspace.
    cycle_index:
        Zero-based index of the cycle in the cell data array.
    cell_id:
        Battery cell identifier string (e.g. "B0005").

    Returns
    -------
    dict or None
        Parsed cycle record, or *None* if the cycle type is unrecognised.
    """
    if isinstance(cycle_data, dict):
        cycle_type_raw = cycle_data.get("type", "")
        ambient_temp = _safe_scalar(cycle_data.get("ambient_temperature"))
        data = cycle_data.get("data", {})
    else:
        # Struct-like object from scipy
        try:
            cycle_type_raw = str(cycle_data.type).strip()
            ambient_temp = _safe_scalar(getattr(cycle_data, "ambient_temperature", None))
            data = getattr(cycle_data, "data", {})
        except AttributeError:
            logger.warning("Unrecognised cycle structure at index %d", cycle_index)
            return None

    cycle_type = str(cycle_type_raw).strip().lower()
    if cycle_type not in {"charge", "discharge", "impedance"}:
        logger.warning(
            "Cell %s cycle %d has unknown type '%s' — skipping",
            cell_id,
            cycle_index,
            cycle_type,
        )
        return None

    record: dict[str, Any] = {
        "cell_id": cell_id,
        "cycle_index": cycle_index,
        "cycle_type": cycle_type,
        "ambient_temperature_c": ambient_temp,
    }

    if isinstance(data, dict):
        voltage = _safe_array(data.get("Voltage_measured"))
        current = _safe_array(data.get("Current_measured"))
        temperature = _safe_array(data.get("Temperature_measured"))
        time = _safe_array(data.get("Time"))
        voltage_charge = _safe_array(data.get("Voltage_charge"))
        current_charge = _safe_array(data.get("Current_charge"))
        capacity = _safe_scalar(data.get("Capacity"))
        # Impedance channels
        re = _safe_scalar(data.get("Re"))
        rct = _safe_scalar(data.get("Rct"))
    else:
        voltage = _safe_array(getattr(data, "Voltage_measured", None))
        current = _safe_array(getattr(data, "Current_measured", None))
        temperature = _safe_array(getattr(data, "Temperature_measured", None))
        time = _safe_array(getattr(data, "Time", None))
        voltage_charge = _safe_array(getattr(data, "Voltage_charge", None))
        current_charge = _safe_array(getattr(data, "Current_charge", None))
        capacity = _safe_scalar(getattr(data, "Capacity", None))
        re = _safe_scalar(getattr(data, "Re", None))
        rct = _safe_scalar(getattr(data, "Rct", None))

    record.update(
        {
            "voltage": voltage,
            "current": current,
            "temperature": temperature,
            "time": time,
            "voltage_charge": voltage_charge,
            "current_charge": current_charge,
            "capacity_ah": capacity,
            "impedance_re_ohm": re,
            "impedance_rct_ohm": rct,
            "n_samples": len(voltage) if len(voltage) > 0 else len(time),
        }
    )

    return record


# ── Main loader ───────────────────────────────────────────────────────────────


class NASABatteryLoader:
    """Load and parse NASA PCoE Li-ion battery aging .mat files.

    Parameters
    ----------
    raw_data_dir:
        Directory containing the downloaded .mat files.
    """

    KNOWN_CELLS: tuple[str, ...] = ("B0005", "B0006", "B0007", "B0018")

    def __init__(self, raw_data_dir: str | Path = "data/raw/nasa") -> None:
        self.raw_data_dir = Path(raw_data_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def available_cells(self) -> list[str]:
        """Return cell IDs for which a .mat file exists in raw_data_dir."""
        found = []
        for cell_id in self.KNOWN_CELLS:
            mat_path = self._mat_path(cell_id)
            if mat_path.exists():
                found.append(cell_id)
        return found

    def load_cell(self, cell_id: str) -> list[dict[str, Any]]:
        """Load all cycles for one battery cell.

        Parameters
        ----------
        cell_id:
            e.g. ``"B0005"``.

        Returns
        -------
        list[dict]
            One dict per cycle with keys defined in :func:`_parse_cycle`.
        """
        mat_path = self._mat_path(cell_id)
        logger.info("Loading cell %s from %s", cell_id, mat_path)
        mat = _load_mat_file(mat_path)

        # Navigate to the cycle array inside the MATLAB workspace
        # NASA structure: mat[cell_id]['cycle'] or mat['B0005']['cycle']
        try:
            cell_data = mat.get(cell_id) or mat.get(cell_id.upper())
            if cell_data is None:
                # Some versions use a different top-level key
                # Try stripping the 'B' prefix
                for key in mat:
                    if key.startswith(("B", "b")) and key.upper() == cell_id.upper():
                        cell_data = mat[key]
                        break
            if cell_data is None:
                raise KeyError(
                    f"Key '{cell_id}' not found in MAT file. "
                    f"Available keys: {list(mat.keys())}"
                )

            if isinstance(cell_data, dict):
                cycles_raw = cell_data.get("cycle", [])
            else:
                cycles_raw = getattr(cell_data, "cycle", [])

        except (KeyError, AttributeError) as exc:
            raise RuntimeError(
                f"Cannot navigate MATLAB structure for cell {cell_id}: {exc}"
            ) from exc

        if not hasattr(cycles_raw, "__len__") or len(cycles_raw) == 0:
            raise RuntimeError(
                f"No cycles found for cell {cell_id}. "
                "File may be corrupt or use an unexpected structure."
            )

        records: list[dict[str, Any]] = []
        for i, cycle_raw in enumerate(cycles_raw):
            parsed = _parse_cycle(cycle_raw, cycle_index=i, cell_id=cell_id)
            if parsed is not None:
                records.append(parsed)

        logger.info(
            "Cell %s: parsed %d cycles (%d total in file)",
            cell_id,
            len(records),
            len(cycles_raw),
        )
        return records

    def load_all_available(self) -> dict[str, list[dict[str, Any]]]:
        """Load all cells for which a .mat file is present.

        Returns
        -------
        dict[str, list[dict]]
            Mapping from cell_id to list of cycle records.
        """
        result: dict[str, list[dict[str, Any]]] = {}
        available = self.available_cells()
        if not available:
            raise FileNotFoundError(
                f"No NASA battery .mat files found in {self.raw_data_dir}.\n"
                "See docs/dataset_download.md for download instructions."
            )
        for cell_id in available:
            result[cell_id] = self.load_cell(cell_id)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _mat_path(self, cell_id: str) -> Path:
        return self.raw_data_dir / f"{cell_id}.mat"
