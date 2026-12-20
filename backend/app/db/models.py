"""
SQLAlchemy ORM models for VoltSense AI.

Tables
------
- battery_cells     : Registered battery cells / data sources
- cycles            : Per-cycle raw measurements summary
- cycle_features    : Engineered features per discharge cycle
- model_runs        : ML training run metadata
- predictions       : Per-cycle SOH/RUL predictions from a model run
- simulation_runs   : Degradation simulation run metadata
- recommendations   : Charging recommendations per battery cell
"""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    Integer,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Shared declarative base."""


# ── Enums ─────────────────────────────────────────────────────────────────────


class DataSourceEnum(str, enum.Enum):
    nasa = "nasa"
    calce = "calce"
    synthetic = "synthetic"
    other = "other"


class CycleTypeEnum(str, enum.Enum):
    charge = "charge"
    discharge = "discharge"
    impedance = "impedance"


class ModelTypeEnum(str, enum.Enum):
    soh = "soh"
    rul = "rul"
    combined = "combined"


# ── battery_cells ─────────────────────────────────────────────────────────────


class BatteryCell(Base):
    """Represents one physical (or synthetic) battery cell."""

    __tablename__ = "battery_cells"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cell_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    data_source: Mapped[DataSourceEnum] = mapped_column(
        Enum(DataSourceEnum), nullable=False
    )
    nominal_capacity_ah: Mapped[float | None] = mapped_column(Float)
    chemistry: Mapped[str | None] = mapped_column(String(64))  # e.g. "LiCoO2"
    notes: Mapped[str | None] = mapped_column(Text)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    # Relationships
    cycles: Mapped[list["Cycle"]] = relationship("Cycle", back_populates="cell",
                                                  cascade="all, delete-orphan")
    recommendations: Mapped[list["Recommendation"]] = relationship(
        "Recommendation", back_populates="cell", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<BatteryCell {self.cell_id} source={self.data_source}>"


# ── cycles ────────────────────────────────────────────────────────────────────


class Cycle(Base):
    """Per-cycle raw measurements summary (one row per cycle)."""

    __tablename__ = "cycles"
    __table_args__ = (
        UniqueConstraint("cell_id", "cycle_index", name="uq_cycles_cell_cycle"),
        Index("ix_cycles_cell_id_type", "cell_id", "cycle_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cell_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("battery_cells.cell_id", ondelete="CASCADE"),
        nullable=False, index=True
    )
    cycle_index: Mapped[int] = mapped_column(Integer, nullable=False)
    cycle_type: Mapped[CycleTypeEnum] = mapped_column(Enum(CycleTypeEnum), nullable=False)
    ambient_temperature_c: Mapped[float | None] = mapped_column(Float)
    capacity_ah: Mapped[float | None] = mapped_column(Float)
    impedance_re_ohm: Mapped[float | None] = mapped_column(Float)
    impedance_rct_ohm: Mapped[float | None] = mapped_column(Float)
    discharge_duration_s: Mapped[float | None] = mapped_column(Float)
    charge_duration_s: Mapped[float | None] = mapped_column(Float)
    mean_voltage_v: Mapped[float | None] = mapped_column(Float)
    min_voltage_v: Mapped[float | None] = mapped_column(Float)
    max_voltage_v: Mapped[float | None] = mapped_column(Float)
    mean_temperature_c: Mapped[float | None] = mapped_column(Float)
    soh_pct: Mapped[float | None] = mapped_column(Float)
    rul_cycles: Mapped[float | None] = mapped_column(Float)
    is_censored: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    cell: Mapped["BatteryCell"] = relationship("BatteryCell", back_populates="cycles")
    features: Mapped[list["CycleFeature"]] = relationship(
        "CycleFeature", back_populates="cycle", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Cycle cell={self.cell_id} idx={self.cycle_index} type={self.cycle_type}>"


# ── cycle_features ────────────────────────────────────────────────────────────


class CycleFeature(Base):
    """Engineered features for one discharge cycle."""

    __tablename__ = "cycle_features"
    __table_args__ = (
        UniqueConstraint("cell_id", "cycle_index", name="uq_features_cell_cycle"),
        Index("ix_features_cell_id", "cell_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cell_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("battery_cells.cell_id", ondelete="CASCADE"),
        nullable=False
    )
    cycle_index: Mapped[int] = mapped_column(
        Integer, ForeignKey("cycles.id", ondelete="CASCADE"), nullable=False
    )
    # Scalar features
    discharge_duration_s: Mapped[float | None] = mapped_column(Float)
    mean_temperature_c: Mapped[float | None] = mapped_column(Float)
    min_temperature_c: Mapped[float | None] = mapped_column(Float)
    max_temperature_c: Mapped[float | None] = mapped_column(Float)
    voltage_drop_v: Mapped[float | None] = mapped_column(Float)
    voltage_drop_slope_v_per_s: Mapped[float | None] = mapped_column(Float)
    mean_current_a: Mapped[float | None] = mapped_column(Float)
    capacity_ah: Mapped[float | None] = mapped_column(Float)
    impedance_re_ohm: Mapped[float | None] = mapped_column(Float)
    impedance_rct_ohm: Mapped[float | None] = mapped_column(Float)
    # ICA features
    ica_peak_dqdv: Mapped[float | None] = mapped_column(Float)
    ica_valley_dqdv: Mapped[float | None] = mapped_column(Float)
    ica_peak_voltage_v: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    cycle: Mapped["Cycle"] = relationship("Cycle", back_populates="features")

    def __repr__(self) -> str:
        return f"<CycleFeature cell={self.cell_id} cycle={self.cycle_index}>"


# ── model_runs ────────────────────────────────────────────────────────────────


class ModelRun(Base):
    """Metadata for one ML training/evaluation run."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_type: Mapped[ModelTypeEnum] = mapped_column(Enum(ModelTypeEnum), nullable=False)
    model_architecture: Mapped[str | None] = mapped_column(String(128))
    training_cell_ids: Mapped[str | None] = mapped_column(Text)  # JSON list
    test_cell_id: Mapped[str | None] = mapped_column(String(64))
    validation_strategy: Mapped[str | None] = mapped_column(String(64))  # e.g. "LOCO"
    # Metrics — only populated after evaluation on held-out test cells
    # (never estimated or fabricated — see PROJECT_RULES.md)
    rmse: Mapped[float | None] = mapped_column(Float)
    mae: Mapped[float | None] = mapped_column(Float)
    r2: Mapped[float | None] = mapped_column(Float)
    hyperparameters: Mapped[str | None] = mapped_column(Text)  # JSON
    artifact_path: Mapped[str | None] = mapped_column(String(512))
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        "Prediction", back_populates="model_run", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<ModelRun {self.run_name} type={self.model_type}>"


# ── predictions ───────────────────────────────────────────────────────────────


class Prediction(Base):
    """Per-cycle model predictions."""

    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_model_cell", "model_run_id", "cell_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False
    )
    cell_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    cycle_index: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_soh_pct: Mapped[float | None] = mapped_column(Float)
    predicted_rul_cycles: Mapped[float | None] = mapped_column(Float)
    actual_soh_pct: Mapped[float | None] = mapped_column(Float)
    actual_rul_cycles: Mapped[float | None] = mapped_column(Float)
    is_censored: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    model_run: Mapped["ModelRun"] = relationship("ModelRun", back_populates="predictions")

    def __repr__(self) -> str:
        return (
            f"<Prediction run={self.model_run_id} cell={self.cell_id} "
            f"cycle={self.cycle_index}>"
        )


# ── simulation_runs ───────────────────────────────────────────────────────────


class SimulationRun(Base):
    """Metadata for a degradation simulation run."""

    __tablename__ = "simulation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False)
    # Input parameters (stored as JSON)
    parameters: Mapped[str | None] = mapped_column(Text)
    n_cycles_simulated: Mapped[int | None] = mapped_column(Integer)
    result_summary: Mapped[str | None] = mapped_column(Text)  # JSON
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<SimulationRun {self.run_name}>"


# ── recommendations ───────────────────────────────────────────────────────────


class Recommendation(Base):
    """Intelligent charging recommendations for a battery cell."""

    __tablename__ = "recommendations"
    __table_args__ = (
        Index("ix_recommendations_cell_id", "cell_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cell_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("battery_cells.cell_id", ondelete="CASCADE"),
        nullable=False
    )
    cycle_index: Mapped[int] = mapped_column(Integer, nullable=False)
    current_soh_pct: Mapped[float | None] = mapped_column(Float)
    recommended_charge_rate_c: Mapped[float | None] = mapped_column(Float)
    recommended_max_voltage_v: Mapped[float | None] = mapped_column(Float)
    recommended_min_voltage_v: Mapped[float | None] = mapped_column(Float)
    recommendation_text: Mapped[str | None] = mapped_column(Text)
    rationale: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    cell: Mapped["BatteryCell"] = relationship("BatteryCell", back_populates="recommendations")

    def __repr__(self) -> str:
        return f"<Recommendation cell={self.cell_id} cycle={self.cycle_index}>"
