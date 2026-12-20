"""
PyTorch LSTM for sequential battery SOH / RUL prediction.

Architecture:
  - Input: sliding window of cycle-level features
    (sequence_length × n_features)
  - Two-layer LSTM with dropout between layers
  - Linear projection head → scalar prediction
  - Trained with MSE loss

Design decisions:
  - Fixed random seed for reproducibility (PROJECT_RULE 2).
  - Early stopping on validation loss to control overfitting
    (critical: only 3–4 independent cells available, PROJECT_RULE 3).
  - Regularisation: L2 weight decay + LSTM dropout.
  - Gradient clipping to prevent exploding gradients.
  - Target scaling: predict normalised target, inverse-transform output.
  - RUL prediction only on non-censored samples (PROJECT_RULE 1).

This module does NOT assume LSTM outperforms the gradient-boosting model.
Comparative evaluation is left to the evaluation module.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# ── Reproducibility ───────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Model architecture ────────────────────────────────────────────────────────


class LSTMRegressor(nn.Module):
    """Two-layer LSTM with a linear regression head.

    Parameters
    ----------
    input_size:
        Number of features per time step.
    hidden_size:
        Number of LSTM hidden units.
    num_layers:
        Number of stacked LSTM layers.
    dropout:
        Dropout probability between LSTM layers (applied when num_layers > 1).
    output_size:
        Number of output values (1 for SOH or RUL).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Dropout only applied between layers
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        # Additional dropout before the head
        self.head_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Input tensor, shape (batch, seq_len, input_size).

        Returns
        -------
        torch.Tensor, shape (batch, 1)
        """
        # Use only the last hidden state
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]        # (batch, hidden_size)
        last_hidden = self.head_dropout(last_hidden)
        return self.head(last_hidden)      # (batch, 1)


# ── Training wrapper ──────────────────────────────────────────────────────────


class BatteryLSTMRegressor:
    """Training and inference wrapper for the LSTM battery health predictor.

    Parameters
    ----------
    target:
        ``"soh"`` or ``"rul"``.
    config:
        Model configuration dict (from ``model.yaml``).
    n_features:
        Number of input features.
    """

    def __init__(
        self,
        target: str = "soh",
        config: dict[str, Any] | None = None,
        n_features: int = 11,
    ) -> None:
        self.target = target
        self.config = config or {}
        self.n_features = n_features

        lstm_cfg = self.config.get("lstm", {})
        self.hidden_size: int = lstm_cfg.get("hidden_size", 64)
        self.num_layers: int = lstm_cfg.get("num_layers", 2)
        self.dropout: float = lstm_cfg.get("dropout", 0.3)
        self.batch_size: int = lstm_cfg.get("batch_size", 32)
        self.max_epochs: int = lstm_cfg.get("max_epochs", 150)
        self.lr: float = lstm_cfg.get("learning_rate", 0.001)
        self.weight_decay: float = lstm_cfg.get("weight_decay", 0.0001)
        self.patience: int = lstm_cfg.get("patience", 20)
        self.seed: int = lstm_cfg.get("random_seed", self.config.get("random_seed", 42))
        self.clip_grad_norm: float = lstm_cfg.get("clip_grad_norm", 1.0)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: LSTMRegressor | None = None
        self._target_mean: float = 0.0
        self._target_std: float = 1.0
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self._fitted = False
        self.feature_cols: list[str] = []

    def fit(
        self,
        X_seq: np.ndarray,
        y_seq: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "BatteryLSTMRegressor":
        """Train the LSTM on sequence data.

        Parameters
        ----------
        X_seq:
            Training sequences, shape (n_sequences, seq_len, n_features).
        y_seq:
            Training targets, shape (n_sequences,).
        X_val:
            Validation sequences, shape (n_val, seq_len, n_features).
        y_val:
            Validation targets, shape (n_val,).
        """
        set_seed(self.seed)

        if len(X_seq) == 0:
            raise ValueError("No training sequences provided.")

        # Normalise targets
        self._target_mean = float(np.nanmean(y_seq))
        self._target_std = float(np.nanstd(y_seq)) or 1.0
        y_norm = (y_seq - self._target_mean) / self._target_std

        # Build model
        n_features = X_seq.shape[2]
        self._model = LSTMRegressor(
            input_size=n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimiser = torch.optim.Adam(
            self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, mode="min", factor=0.5, patience=10, verbose=False
        )

        # DataLoader
        X_t = torch.tensor(X_seq, dtype=torch.float32)
        y_t = torch.tensor(y_norm, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True
        )

        # Validation tensors
        has_val = X_val is not None and len(X_val) > 0
        if has_val:
            y_val_norm = (y_val - self._target_mean) / self._target_std
            X_val_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val_t = torch.tensor(y_val_norm, dtype=torch.float32).to(self.device)

        best_val_loss = float("inf")
        no_improve = 0
        best_state: dict | None = None

        for epoch in range(self.max_epochs):
            # Train
            self._model.train()
            epoch_loss = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimiser.zero_grad()
                pred = self._model(Xb).squeeze(1)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), self.clip_grad_norm)
                optimiser.step()
                epoch_loss += loss.item() * len(Xb)
            train_loss = epoch_loss / len(X_seq)
            self.train_losses.append(train_loss)

            # Validate
            if has_val:
                self._model.eval()
                with torch.no_grad():
                    val_pred = self._model(X_val_t).squeeze(1)
                    val_loss = criterion(val_pred, y_val_t).item()
                self.val_losses.append(val_loss)
                scheduler.step(val_loss)

                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    no_improve = 0
                    best_state = {k: v.cpu().clone() for k, v in self._model.state_dict().items()}
                else:
                    no_improve += 1

                if no_improve >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d (best val_loss=%.5f)",
                        epoch + 1, best_val_loss,
                    )
                    break

                if (epoch + 1) % 20 == 0:
                    logger.debug(
                        "Epoch %d/%d  train_loss=%.5f  val_loss=%.5f",
                        epoch + 1, self.max_epochs, train_loss, val_loss,
                    )
            else:
                if (epoch + 1) % 20 == 0:
                    logger.debug(
                        "Epoch %d/%d  train_loss=%.5f",
                        epoch + 1, self.max_epochs, train_loss,
                    )

        # Restore best weights
        if best_state is not None:
            self._model.load_state_dict(best_state)
            logger.info("Restored best model weights (val_loss=%.5f)", best_val_loss)

        self._fitted = True
        logger.info(
            "LSTM[%s] trained for %d epochs, train_loss=%.5f",
            self.target, len(self.train_losses), self.train_losses[-1],
        )
        return self

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        """Predict SOH (%) or RUL (cycles) from sequence data.

        Parameters
        ----------
        X_seq:
            Sequences, shape (n, seq_len, n_features).

        Returns
        -------
        np.ndarray, shape (n,)
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("Call fit() before predict().")
        self._model.eval()
        X_t = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            pred_norm = self._model(X_t).squeeze(1).cpu().numpy()
        preds = pred_norm * self._target_std + self._target_mean
        if self.target == "soh":
            preds = np.clip(preds, 0, 110)
        else:
            preds = np.clip(preds, 0, None)
        return preds.astype(np.float64)

    def export_to_onnx(self, path: str | Path, sequence_length: int) -> Path:
        """Export the trained LSTM to ONNX format.

        Parameters
        ----------
        path:
            Output .onnx file path.
        sequence_length:
            Number of time steps per input sequence.

        Returns
        -------
        Path
            Resolved path to the exported file.
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("Call fit() before export_to_onnx().")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self._model.eval()
        dummy = torch.zeros(
            1, sequence_length, self.n_features, dtype=torch.float32
        ).to(self.device)

        torch.onnx.export(
            self._model,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        logger.info("Exported LSTM to ONNX: %s", path)
        return path

    def save(self, path: str | Path) -> None:
        """Pickle the wrapper (model weights + scaler params)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Move model to CPU before pickling
        if self._model is not None:
            self._model.cpu()
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved BatteryLSTMRegressor to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "BatteryLSTMRegressor":
        """Load a pickled wrapper."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Loaded BatteryLSTMRegressor from %s", path)
        return obj

    def __repr__(self) -> str:
        return (
            f"BatteryLSTMRegressor(target={self.target!r}, "
            f"hidden={self.hidden_size}, layers={self.num_layers}, "
            f"fitted={self._fitted})"
        )
