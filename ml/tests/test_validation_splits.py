"""
Tests for cell-wise validation splits.

Proves that the same battery cell never appears in both
training and testing. See PROJECT_RULES.md Rule 3 and 4.

Data in these tests is SYNTHETIC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.evaluation.validation_splits import (
    CellSplit,
    check_all_splits_no_leakage,
    check_no_cell_leakage,
    grouped_k_fold,
    leave_one_cell_out,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


def make_multi_cell_df(cell_ids: list[str], cycles_per_cell: int = 50) -> pd.DataFrame:
    """SYNTHETIC multi-cell feature DataFrame."""
    frames = []
    for cell_id in cell_ids:
        frame = pd.DataFrame(
            {
                "cell_id": cell_id,
                "cycle_index": np.arange(cycles_per_cell),
                "capacity_ah": np.random.default_rng(42).uniform(1.5, 2.0, cycles_per_cell),
                "soh_pct": np.random.default_rng(42).uniform(70.0, 100.0, cycles_per_cell),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


FOUR_CELLS = ["B0005", "B0006", "B0007", "B0018"]


# ── LOCO tests ────────────────────────────────────────────────────────────────


class TestLeaveOneCellOut:
    def test_number_of_splits(self) -> None:
        """LOCO should produce exactly one split per cell."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        assert len(splits) == len(FOUR_CELLS)

    def test_each_cell_is_test_exactly_once(self) -> None:
        """Every cell must appear as the test cell exactly once."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        test_cells = [s.test_cell_id for s in splits]
        assert sorted(test_cells) == sorted(FOUR_CELLS)

    def test_no_leakage_in_all_splits(self) -> None:
        """No cell should appear in both train and test for any fold."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        result = check_all_splits_no_leakage(df, splits)
        assert result is True

    def test_train_test_indices_are_disjoint(self) -> None:
        """Train and test index arrays must be non-overlapping."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        for split in splits:
            overlap = set(split.train_indices) & set(split.test_indices)
            assert len(overlap) == 0, (
                f"Fold {split.fold}: {len(overlap)} rows appear in both train and test"
            )

    def test_train_plus_test_covers_all_rows(self) -> None:
        """Union of train and test indices must cover all rows."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        for split in splits:
            all_indices = set(split.train_indices) | set(split.test_indices)
            assert len(all_indices) == len(df), (
                f"Fold {split.fold}: train∪test has {len(all_indices)} rows, "
                f"expected {len(df)}"
            )

    def test_test_cell_in_test_only(self) -> None:
        """The test cell must not appear in the training set."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = leave_one_cell_out(df)
        for split in splits:
            train_cells = set(df.iloc[split.train_indices]["cell_id"])
            assert split.test_cell_id not in train_cells, (
                f"Fold {split.fold}: test cell {split.test_cell_id} found in train set"
            )

    def test_requires_at_least_two_cells(self) -> None:
        """LOCO must raise ValueError with fewer than 2 cells."""
        df = make_multi_cell_df(["B0005"])
        with pytest.raises(ValueError, match="≥ 2"):
            leave_one_cell_out(df)

    def test_single_cell_always_in_test(self) -> None:
        """With 2 cells, each fold's test set should contain exactly 1 cell's rows."""
        df = make_multi_cell_df(["B0005", "B0006"], cycles_per_cell=30)
        splits = leave_one_cell_out(df)
        for split in splits:
            test_cells = df.iloc[split.test_indices]["cell_id"].unique()
            assert len(test_cells) == 1, (
                f"Fold {split.fold}: expected 1 test cell, got {test_cells}"
            )


# ── Grouped K-Fold tests ──────────────────────────────────────────────────────


class TestGroupedKFold:
    def test_number_of_splits(self) -> None:
        df = make_multi_cell_df(FOUR_CELLS)
        splits = grouped_k_fold(df, n_splits=4)
        assert len(splits) == 4

    def test_no_leakage(self) -> None:
        """No cell appears in both train and test for any fold."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = grouped_k_fold(df, n_splits=2)
        result = check_all_splits_no_leakage(df, splits)
        assert result is True

    def test_raises_when_k_exceeds_cells(self) -> None:
        """n_splits > n_cells should raise ValueError."""
        df = make_multi_cell_df(["B0005", "B0006"])
        with pytest.raises(ValueError, match="n_splits"):
            grouped_k_fold(df, n_splits=5)

    def test_reproducible_with_same_seed(self) -> None:
        """Same random_state must produce identical splits."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits_a = grouped_k_fold(df, n_splits=2, random_state=42)
        splits_b = grouped_k_fold(df, n_splits=2, random_state=42)
        for a, b in zip(splits_a, splits_b):
            np.testing.assert_array_equal(a.train_indices, b.train_indices)
            np.testing.assert_array_equal(a.test_indices, b.test_indices)

    def test_all_data_covered(self) -> None:
        """Every row must appear in at least one test fold."""
        df = make_multi_cell_df(FOUR_CELLS)
        splits = grouped_k_fold(df, n_splits=4)
        all_test = set()
        for split in splits:
            all_test |= set(split.test_indices)
        assert all_test == set(range(len(df))), "Not all rows appear in a test fold"


# ── Leakage detection ─────────────────────────────────────────────────────────


class TestLeakageDetection:
    def test_raises_on_injected_leakage(self) -> None:
        """check_no_cell_leakage must detect artificially injected leakage."""
        df = make_multi_cell_df(FOUR_CELLS, cycles_per_cell=20)
        splits = leave_one_cell_out(df)
        # Corrupt the first split by moving a train index into the test set
        bad_split = CellSplit(
            fold=0,
            test_cell_id=splits[0].test_cell_id,
            train_cell_ids=splits[0].train_cell_ids,
            train_indices=np.concatenate([
                splits[0].train_indices,
                splits[0].test_indices[:5],  # intentional leakage
            ]),
            test_indices=splits[0].test_indices,
        )
        with pytest.raises(AssertionError, match="DATA LEAKAGE"):
            check_no_cell_leakage(df, bad_split)
