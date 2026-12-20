"""Initial schema: all VoltSense AI tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-11

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── Enums ─────────────────────────────────────────────────────────────
    data_source_enum = postgresql.ENUM(
        "nasa", "calce", "synthetic", "other",
        name="datasourceenum", create_type=True
    )
    cycle_type_enum = postgresql.ENUM(
        "charge", "discharge", "impedance",
        name="cycletypeenum", create_type=True
    )
    model_type_enum = postgresql.ENUM(
        "soh", "rul", "combined",
        name="modeltypeenum", create_type=True
    )

    data_source_enum.create(op.get_bind(), checkfirst=True)
    cycle_type_enum.create(op.get_bind(), checkfirst=True)
    model_type_enum.create(op.get_bind(), checkfirst=True)

    # ── battery_cells ─────────────────────────────────────────────────────
    op.create_table(
        "battery_cells",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cell_id", sa.String(length=64), nullable=False),
        sa.Column("data_source", sa.Enum("nasa", "calce", "synthetic", "other",
                                          name="datasourceenum"), nullable=False),
        sa.Column("nominal_capacity_ah", sa.Float(), nullable=True),
        sa.Column("chemistry", sa.String(length=64), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cell_id"),
    )
    op.create_index("ix_battery_cells_cell_id", "battery_cells", ["cell_id"])

    # ── cycles ────────────────────────────────────────────────────────────
    op.create_table(
        "cycles",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cell_id", sa.String(length=64), nullable=False),
        sa.Column("cycle_index", sa.Integer(), nullable=False),
        sa.Column("cycle_type", sa.Enum("charge", "discharge", "impedance",
                                         name="cycletypeenum"), nullable=False),
        sa.Column("ambient_temperature_c", sa.Float(), nullable=True),
        sa.Column("capacity_ah", sa.Float(), nullable=True),
        sa.Column("impedance_re_ohm", sa.Float(), nullable=True),
        sa.Column("impedance_rct_ohm", sa.Float(), nullable=True),
        sa.Column("discharge_duration_s", sa.Float(), nullable=True),
        sa.Column("charge_duration_s", sa.Float(), nullable=True),
        sa.Column("mean_voltage_v", sa.Float(), nullable=True),
        sa.Column("min_voltage_v", sa.Float(), nullable=True),
        sa.Column("max_voltage_v", sa.Float(), nullable=True),
        sa.Column("mean_temperature_c", sa.Float(), nullable=True),
        sa.Column("soh_pct", sa.Float(), nullable=True),
        sa.Column("rul_cycles", sa.Float(), nullable=True),
        sa.Column("is_censored", sa.Boolean(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["cell_id"], ["battery_cells.cell_id"],
                                 ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cell_id", "cycle_index", name="uq_cycles_cell_cycle"),
    )
    op.create_index("ix_cycles_cell_id", "cycles", ["cell_id"])
    op.create_index("ix_cycles_cell_id_type", "cycles", ["cell_id", "cycle_type"])

    # ── cycle_features ────────────────────────────────────────────────────
    op.create_table(
        "cycle_features",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cell_id", sa.String(length=64), nullable=False),
        sa.Column("cycle_index", sa.Integer(), nullable=False),
        sa.Column("discharge_duration_s", sa.Float(), nullable=True),
        sa.Column("mean_temperature_c", sa.Float(), nullable=True),
        sa.Column("min_temperature_c", sa.Float(), nullable=True),
        sa.Column("max_temperature_c", sa.Float(), nullable=True),
        sa.Column("voltage_drop_v", sa.Float(), nullable=True),
        sa.Column("voltage_drop_slope_v_per_s", sa.Float(), nullable=True),
        sa.Column("mean_current_a", sa.Float(), nullable=True),
        sa.Column("capacity_ah", sa.Float(), nullable=True),
        sa.Column("impedance_re_ohm", sa.Float(), nullable=True),
        sa.Column("impedance_rct_ohm", sa.Float(), nullable=True),
        sa.Column("ica_peak_dqdv", sa.Float(), nullable=True),
        sa.Column("ica_valley_dqdv", sa.Float(), nullable=True),
        sa.Column("ica_peak_voltage_v", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["cell_id"], ["battery_cells.cell_id"],
                                 ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("cell_id", "cycle_index", name="uq_features_cell_cycle"),
    )
    op.create_index("ix_features_cell_id", "cycle_features", ["cell_id"])

    # ── model_runs ────────────────────────────────────────────────────────
    op.create_table(
        "model_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_name", sa.String(length=128), nullable=False),
        sa.Column("model_type", sa.Enum("soh", "rul", "combined",
                                         name="modeltypeenum"), nullable=False),
        sa.Column("model_architecture", sa.String(length=128), nullable=True),
        sa.Column("training_cell_ids", sa.Text(), nullable=True),
        sa.Column("test_cell_id", sa.String(length=64), nullable=True),
        sa.Column("validation_strategy", sa.String(length=64), nullable=True),
        sa.Column("rmse", sa.Float(), nullable=True),
        sa.Column("mae", sa.Float(), nullable=True),
        sa.Column("r2", sa.Float(), nullable=True),
        sa.Column("hyperparameters", sa.Text(), nullable=True),
        sa.Column("artifact_path", sa.String(length=512), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── predictions ───────────────────────────────────────────────────────
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_run_id", sa.Integer(), nullable=False),
        sa.Column("cell_id", sa.String(length=64), nullable=False),
        sa.Column("cycle_index", sa.Integer(), nullable=False),
        sa.Column("predicted_soh_pct", sa.Float(), nullable=True),
        sa.Column("predicted_rul_cycles", sa.Float(), nullable=True),
        sa.Column("actual_soh_pct", sa.Float(), nullable=True),
        sa.Column("actual_rul_cycles", sa.Float(), nullable=True),
        sa.Column("is_censored", sa.Boolean(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["model_run_id"], ["model_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_predictions_cell_id", "predictions", ["cell_id"])
    op.create_index("ix_predictions_model_cell", "predictions",
                    ["model_run_id", "cell_id"])

    # ── simulation_runs ───────────────────────────────────────────────────
    op.create_table(
        "simulation_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_name", sa.String(length=128), nullable=False),
        sa.Column("parameters", sa.Text(), nullable=True),
        sa.Column("n_cycles_simulated", sa.Integer(), nullable=True),
        sa.Column("result_summary", sa.Text(), nullable=True),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── recommendations ───────────────────────────────────────────────────
    op.create_table(
        "recommendations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cell_id", sa.String(length=64), nullable=False),
        sa.Column("cycle_index", sa.Integer(), nullable=False),
        sa.Column("current_soh_pct", sa.Float(), nullable=True),
        sa.Column("recommended_charge_rate_c", sa.Float(), nullable=True),
        sa.Column("recommended_max_voltage_v", sa.Float(), nullable=True),
        sa.Column("recommended_min_voltage_v", sa.Float(), nullable=True),
        sa.Column("recommendation_text", sa.Text(), nullable=True),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["cell_id"], ["battery_cells.cell_id"],
                                 ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_recommendations_cell_id", "recommendations", ["cell_id"])


def downgrade() -> None:
    op.drop_table("recommendations")
    op.drop_table("simulation_runs")
    op.drop_table("predictions")
    op.drop_table("model_runs")
    op.drop_table("cycle_features")
    op.drop_table("cycles")
    op.drop_table("battery_cells")

    op.execute("DROP TYPE IF EXISTS modeltypeenum")
    op.execute("DROP TYPE IF EXISTS cycletypeenum")
    op.execute("DROP TYPE IF EXISTS datasourceenum")
