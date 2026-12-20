"""
Dataset validation for NASA battery .mat files.

Checks that downloaded files are present, non-empty,
parseable, and structurally correct before ingestion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

EXPECTED_CELLS = ("B0005", "B0006", "B0007", "B0018")
MIN_FILE_SIZE_BYTES = 1_000  # < 1 KB almost certainly corrupt


@dataclass
class FileValidationResult:
    """Result of validating one .mat file."""

    cell_id: str
    path: Path
    exists: bool
    size_bytes: int
    parseable: bool
    n_cycles: int
    has_discharge: bool
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.exists and self.parseable and len(self.issues) == 0


def validate_nasa_files(
    raw_data_dir: str | Path,
    cell_ids: tuple[str, ...] | list[str] = EXPECTED_CELLS,
) -> list[FileValidationResult]:
    """Validate NASA battery .mat files in *raw_data_dir*.

    Parameters
    ----------
    raw_data_dir:
        Directory expected to contain ``{cell_id}.mat`` files.
    cell_ids:
        Cell identifiers to check.

    Returns
    -------
    list[FileValidationResult]
    """
    from ml.src.data.loader import NASABatteryLoader  # noqa: PLC0415

    raw_data_dir = Path(raw_data_dir)
    loader = NASABatteryLoader(raw_data_dir=raw_data_dir)
    results: list[FileValidationResult] = []

    for cell_id in cell_ids:
        mat_path = raw_data_dir / f"{cell_id}.mat"
        issues: list[str] = []

        exists = mat_path.exists()
        size_bytes = mat_path.stat().st_size if exists else 0
        parseable = False
        n_cycles = 0
        has_discharge = False

        if not exists:
            issues.append(
                f"File not found: {mat_path}. "
                "See docs/dataset_download.md for download instructions."
            )
        elif size_bytes < MIN_FILE_SIZE_BYTES:
            issues.append(f"File too small ({size_bytes} bytes) — likely corrupt.")
        else:
            try:
                records = loader.load_cell(cell_id)
                parseable = True
                n_cycles = len(records)
                has_discharge = any(r["cycle_type"] == "discharge" for r in records)

                if n_cycles == 0:
                    issues.append("No cycles found after parsing.")
                if not has_discharge:
                    issues.append("No discharge cycles found.")

            except Exception as exc:
                issues.append(f"Parse error: {exc}")

        result = FileValidationResult(
            cell_id=cell_id,
            path=mat_path,
            exists=exists,
            size_bytes=size_bytes,
            parseable=parseable,
            n_cycles=n_cycles,
            has_discharge=has_discharge,
            issues=issues,
        )
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        logger.info(
            "[%s] Cell %s: exists=%s, size=%d B, cycles=%d, discharge=%s",
            status,
            cell_id,
            exists,
            size_bytes,
            n_cycles,
            has_discharge,
        )
        for issue in issues:
            logger.warning("  Issue: %s", issue)

    return results


def print_validation_report(results: list[FileValidationResult]) -> None:
    """Print a human-readable validation report to stdout."""
    print("\n" + "=" * 60)
    print("NASA Battery Dataset Validation Report")
    print("=" * 60)
    for r in results:
        status = "✓ PASS" if r.passed else "✗ FAIL"
        print(f"\n  {status}  Cell {r.cell_id}")
        print(f"           Path  : {r.path}")
        print(f"           Size  : {r.size_bytes:,} bytes")
        print(f"           Cycles: {r.n_cycles}")
        if r.issues:
            for issue in r.issues:
                print(f"           Issue : {issue}")

    n_pass = sum(r.passed for r in results)
    print(f"\nSummary: {n_pass}/{len(results)} cells passed.")
    print("=" * 60 + "\n")
