"""
Command-line interface for the VoltSense data pipeline.

Usage::

    python -m ml.src.data.cli ingest --raw-data-dir data/raw/nasa
    python -m ml.src.data.cli validate --raw-data-dir data/raw/nasa
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


@click.group()
def main() -> None:
    """VoltSense AI data pipeline CLI."""


@main.command()
@click.option(
    "--raw-data-dir",
    default="data/raw/nasa",
    show_default=True,
    help="Directory containing NASA .mat files.",
)
@click.option(
    "--processed-dir",
    default="data/processed",
    show_default=True,
    help="Output directory for processed Parquet files.",
)
@click.option(
    "--interim-dir",
    default="data/interim",
    show_default=True,
    help="Output directory for interim Parquet files.",
)
@click.option(
    "--config",
    default="ml/configs/dataset.yaml",
    show_default=True,
    help="Path to dataset configuration YAML.",
)
def ingest(
    raw_data_dir: str,
    processed_dir: str,
    interim_dir: str,
    config: str,
) -> None:
    """Run the full ingestion and preprocessing pipeline."""
    from ml.src.data.pipeline import run_ingestion_pipeline  # noqa: PLC0415

    try:
        result = run_ingestion_pipeline(
            raw_data_dir=raw_data_dir,
            processed_dir=processed_dir,
            interim_dir=interim_dir,
            config_path=config,
        )
        click.echo(f"\n✓ Ingestion complete.")
        click.echo(f"  Discharge cycles : {len(result['summary'])}")
        click.echo(f"  Feature rows     : {len(result['features'])}")
    except FileNotFoundError as exc:
        click.echo(f"\n✗ {exc}", err=True)
        sys.exit(1)


@main.command()
@click.option(
    "--raw-data-dir",
    default="data/raw/nasa",
    show_default=True,
    help="Directory containing NASA .mat files.",
)
def validate(raw_data_dir: str) -> None:
    """Validate downloaded NASA .mat files."""
    from ml.src.data.validation import (  # noqa: PLC0415
        print_validation_report,
        validate_nasa_files,
    )

    results = validate_nasa_files(raw_data_dir=raw_data_dir)
    print_validation_report(results)
    if not all(r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
