"""
Cell-wise validation splits for battery health models.

Rules enforced
--------------
1. Leave-One-Cell-Out (LOCO): one cell is held out as the test set;
   all remaining cells form the training set.
2. Grouped K-Fold: cells are grouped; a full cell group is held out
   per fold — never individual cycles from mixed cells.
3. Data leakage check: the same cell ID must not appear in both
   train and test.

These splits respect PROJECT_RULE 3 and 4.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Split dataclasses ─────────────────────────────────────────────────────────


@dataclass
class CellSplit:
    """One train / test split at the cell level.

    Attributes
    ----------
    fold:
        Fold index (0-based).
    test_cell_id:
        Cell held out for evaluation.
    train_cell_ids:
        Cells used for training.
    train_indices:
        Row indices in the original DataFrame for training.
    test_indices:
        Row indices in the original DataFrame for testing.
    """

    fold: int
    test_cell_id: str
    train_cell_ids: list[str]
    train_indices: np.ndarray
    test_indices: np.ndarray


# ── Leave-One-Cell-Out ────────────────────────────────────────────────────────


def leave_one_cell_out(df: pd.DataFrame, cell_col: str = "cell_id") -> list[CellSplit]:
    """Generate Leave-One-Cell-Out splits.

    Parameters
    ----------
    df:
        Feature DataFrame. Must contain a cell identifier column.
    cell_col:
        Name of the cell identifier column.

    Returns
    -------
    list[CellSplit]
        One split per unique cell.

    Raises
    ------
    ValueError
        If fewer than 2 unique cells are present.
    """
    _require_column(df, cell_col)
    cells = sorted(df[cell_col].astype(str).unique())

    if len(cells) < 2:
        raise ValueError(
            f"LOCO requires ≥ 2 unique cells; found {len(cells)}: {cells}"
        )

    splits: list[CellSplit] = []
    for fold, test_cell in enumerate(cells):
        train_cells = [c for c in cells if c != test_cell]
        train_mask = df[cell_col].astype(str) != test_cell
        test_mask = df[cell_col].astype(str) == test_cell

        split = CellSplit(
            fold=fold,
            test_cell_id=test_cell,
            train_cell_ids=train_cells,
            train_indices=np.where(train_mask)[0],
            test_indices=np.where(test_mask)[0],
        )
        splits.append(split)
        logger.debug(
            "LOCO fold %d: test=%s, train=%s, train_rows=%d, test_rows=%d",
            fold,
            test_cell,
            train_cells,
            len(split.train_indices),
            len(split.test_indices),
        )

    logger.info("Generated %d LOCO splits from %d cells", len(splits), len(cells))
    return splits


# ── Grouped K-Fold ────────────────────────────────────────────────────────────


def grouped_k_fold(
    df: pd.DataFrame,
    n_splits: int = 5,
    cell_col: str = "cell_id",
    random_state: int = 42,
) -> list[CellSplit]:
    """Group K-Fold cross-validation at the cell level.

    Cells are assigned to folds as complete groups. No individual cycle
    from a cell is split across train and test.

    Parameters
    ----------
    df:
        Feature DataFrame.
    n_splits:
        Number of folds. Must be ≤ number of unique cells.
    cell_col:
        Name of the cell identifier column.
    random_state:
        Random seed for reproducible fold assignment.

    Returns
    -------
    list[CellSplit]
        One split per fold.

    Raises
    ------
    ValueError
        If n_splits > number of unique cells.
    """
    _require_column(df, cell_col)
    cells = sorted(df[cell_col].astype(str).unique())

    if n_splits > len(cells):
        raise ValueError(
            f"n_splits={n_splits} > n_cells={len(cells)}. "
            "Reduce n_splits or use leave_one_cell_out."
        )

    rng = np.random.default_rng(random_state)
    shuffled_cells = cells.copy()
    rng.shuffle(shuffled_cells)

    # Assign cells to folds as evenly as possible
    cell_folds: dict[str, int] = {}
    for i, cell in enumerate(shuffled_cells):
        cell_folds[cell] = i % n_splits

    splits: list[CellSplit] = []
    for fold in range(n_splits):
        test_cells = [c for c, f in cell_folds.items() if f == fold]
        train_cells = [c for c, f in cell_folds.items() if f != fold]

        test_mask = df[cell_col].astype(str).isin(test_cells)
        train_mask = ~test_mask

        split = CellSplit(
            fold=fold,
            test_cell_id=",".join(sorted(test_cells)),
            train_cell_ids=sorted(train_cells),
            train_indices=np.where(train_mask)[0],
            test_indices=np.where(test_mask)[0],
        )
        splits.append(split)
        logger.debug(
            "GroupedKFold fold %d: test_cells=%s, train_rows=%d, test_rows=%d",
            fold,
            test_cells,
            len(split.train_indices),
            len(split.test_indices),
        )

    logger.info(
        "Generated %d Grouped-K-Fold splits (k=%d) from %d cells",
        len(splits),
        n_splits,
        len(cells),
    )
    return splits


# ── Leakage check ─────────────────────────────────────────────────────────────


def check_no_cell_leakage(
    df: pd.DataFrame,
    split: CellSplit,
    cell_col: str = "cell_id",
) -> bool:
    """Assert that no cell appears in both train and test sets.

    Parameters
    ----------
    df:
        The original DataFrame the split was derived from.
    split:
        A :class:`CellSplit` to verify.
    cell_col:
        Name of the cell identifier column.

    Returns
    -------
    bool
        True if no leakage is found.

    Raises
    ------
    AssertionError
        If any cell appears in both train and test.
    """
    train_cells = set(df.iloc[split.train_indices][cell_col].astype(str).unique())
    test_cells = set(df.iloc[split.test_indices][cell_col].astype(str).unique())
    overlap = train_cells & test_cells

    if overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED in fold {split.fold}: "
            f"cell(s) {overlap} appear in both train and test sets."
        )

    logger.debug(
        "Fold %d leakage check PASSED: train_cells=%s, test_cells=%s",
        split.fold,
        sorted(train_cells),
        sorted(test_cells),
    )
    return True


def check_all_splits_no_leakage(
    df: pd.DataFrame,
    splits: list[CellSplit],
    cell_col: str = "cell_id",
) -> bool:
    """Run :func:`check_no_cell_leakage` on every split.

    Returns
    -------
    bool
        True if all splits pass.
    """
    for split in splits:
        check_no_cell_leakage(df, split, cell_col)
    logger.info("All %d splits passed leakage check", len(splits))
    return True


# ── Utilities ─────────────────────────────────────────────────────────────────


def _require_column(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise ValueError(f"DataFrame missing required column: '{col}'")
