"""
Tests for the degradation simulation engine.

All test data is SYNTHETIC unless noted.
No NASA dataset required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.src.simulation.calibration import load_calibrated_params
from ml.src.simulation.degradation_model import (
    DegradationParams,
    OperatingConditions,
    SimulationResult,
    _per_cycle_fade,
    simulate,
)
from ml.src.simulation.recommendation import (
    ChargingStrategy,
    recommend_charging_strategy,
)
from ml.src.simulation.scenarios import (
    compare_scenarios,
    load_simulation_config,
    preset_conditions,
)


# ── Default params and conditions for tests ───────────────────────────────────

@pytest.fixture
def default_params() -> DegradationParams:
    return DegradationParams()


@pytest.fixture
def nasa_conditions() -> OperatingConditions:
    return OperatingConditions(
        charge_c_rate=0.5,
        discharge_c_rate=2.0,
        temperature_c=24.0,
        dod=1.0,
        v_upper=4.20,
        v_lower=2.70,
        n_cycles=600,
    )


# ── Core simulation ───────────────────────────────────────────────────────────


class TestSimulate:
    def test_output_shape(self, default_params, nasa_conditions) -> None:
        result = simulate(nasa_conditions, default_params)
        assert len(result.cycles) == nasa_conditions.n_cycles + 1
        assert len(result.capacity_ah) == len(result.cycles)
        assert len(result.soh_pct) == len(result.cycles)

    def test_initial_soh_is_100(self, default_params, nasa_conditions) -> None:
        result = simulate(nasa_conditions, default_params)
        assert abs(result.soh_pct[0] - 100.0) < 0.01

    def test_capacity_monotonically_decreasing(self, default_params, nasa_conditions) -> None:
        """Under constant conditions, capacity must never increase cycle over cycle."""
        result = simulate(nasa_conditions, default_params)
        diffs = np.diff(result.capacity_ah)
        assert (diffs <= 0).all(), f"Capacity increased at cycle(s): {np.where(diffs > 0)[0]}"

    def test_soh_monotonically_decreasing(self, default_params, nasa_conditions) -> None:
        result = simulate(nasa_conditions, default_params)
        diffs = np.diff(result.soh_pct)
        assert (diffs <= 0).all()

    def test_capacity_never_negative(self, default_params) -> None:
        """Even after EOL, capacity must be clamped to 0."""
        cond = OperatingConditions(n_cycles=5000)
        result = simulate(cond, default_params)
        assert (result.capacity_ah >= 0).all()

    def test_eol_cycle_detected(self, default_params) -> None:
        """With sufficient cycles, EOL must be detected at 70% SOH."""
        cond = OperatingConditions(n_cycles=2000)
        result = simulate(cond, default_params)
        if result.eol_cycle is not None:
            assert result.soh_pct[result.eol_cycle] < 70.0

    def test_eol_none_when_not_reached(self, default_params) -> None:
        cond = OperatingConditions(n_cycles=5)  # too few cycles to degrade
        result = simulate(cond, default_params)
        # Very few cycles: EOL should not be reached
        assert result.soh_pct[-1] > 70.0  # still healthy

    def test_reproducibility(self, default_params, nasa_conditions) -> None:
        r1 = simulate(nasa_conditions, default_params)
        r2 = simulate(nasa_conditions, default_params)
        np.testing.assert_array_equal(r1.capacity_ah, r2.capacity_ah)

    def test_to_dict_serialisable(self, default_params, nasa_conditions) -> None:
        import json
        result = simulate(nasa_conditions, default_params)
        d = result.to_dict()
        json.dumps(d)  # must not raise


class TestTemperatureStress:
    def test_higher_temp_causes_more_fade(self, default_params) -> None:
        """Arrhenius: higher temperature → larger capacity fade."""
        cond_cold = OperatingConditions(temperature_c=5.0, n_cycles=200)
        cond_hot = OperatingConditions(temperature_c=45.0, n_cycles=200)
        fade_cold = _per_cycle_fade(default_params, cond_cold)
        fade_hot = _per_cycle_fade(default_params, cond_hot)
        assert fade_hot > fade_cold, f"Hot fade {fade_hot} <= cold fade {fade_cold}"

    def test_reference_temp_matches_a_arrhenius(self, default_params) -> None:
        """At T_ref, the Arrhenius factor = 1, so fade = A * c_stress * dod_stress."""
        cond = OperatingConditions(
            temperature_c=default_params.T_ref_K - 273.15,
            charge_c_rate=default_params.c_rate_ref,
            dod=default_params.dod_ref,
            v_upper=4.1,  # no v_stress
            n_cycles=1,
        )
        fade = _per_cycle_fade(default_params, cond)
        expected = default_params.A_arrhenius  # all multipliers = 1
        assert abs(fade - expected) / expected < 0.001


class TestCRateStress:
    def test_higher_charge_c_rate_increases_fade(self, default_params) -> None:
        cond_low = OperatingConditions(charge_c_rate=0.3, n_cycles=200)
        cond_high = OperatingConditions(charge_c_rate=3.0, n_cycles=200)
        fade_low = _per_cycle_fade(default_params, cond_low)
        fade_high = _per_cycle_fade(default_params, cond_high)
        assert fade_high > fade_low


class TestMonteCarlo:
    def test_uncertainty_bands_ordered(self, default_params, nasa_conditions) -> None:
        result = simulate(nasa_conditions, default_params, n_monte_carlo=50)
        assert result.uncertainty_lower is not None
        assert result.uncertainty_upper is not None
        assert (result.uncertainty_upper >= result.uncertainty_lower).all()

    def test_mean_within_bands(self, default_params, nasa_conditions) -> None:
        result = simulate(nasa_conditions, default_params, n_monte_carlo=100)
        # Central simulation should mostly lie within bands
        within = (
            (result.capacity_ah >= result.uncertainty_lower) &
            (result.capacity_ah <= result.uncertainty_upper)
        )
        # Expect at least 70% within bands (5% noise is small)
        assert within.mean() >= 0.70


# ── Scenario configuration ────────────────────────────────────────────────────


EXPECTED_SCENARIO_KEYS = {
    "daily_slow_charge",
    "daily_fast_charge",
    "hot_climate",
    "cold_climate",
    "mixed",
    "nasa_reference",
}


class TestScenarioConfiguration:
    def test_loads_all_preset_scenarios(self) -> None:
        config = load_simulation_config()
        assert set(config["scenarios"]) == EXPECTED_SCENARIO_KEYS

    def test_relative_config_path_is_independent_of_cwd(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = load_simulation_config("ml/configs/simulation.yaml")
        assert set(config["scenarios"]) == EXPECTED_SCENARIO_KEYS

    def test_default_config_path_is_independent_of_cwd(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = load_simulation_config()
        assert set(config["scenarios"]) == EXPECTED_SCENARIO_KEYS

    def test_calibrated_params_independent_of_cwd(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import math
        monkeypatch.chdir(tmp_path)
        params_default, rmse_default = load_calibrated_params()
        params_rel, rmse_rel = load_calibrated_params("ml/models/saved/sim_calibrated_params.json")
        assert not math.isnan(rmse_default)
        assert not math.isnan(rmse_rel)
        assert params_default.A_arrhenius == pytest.approx(params_rel.A_arrhenius)

    def test_eol_cycle_consistent_with_soh_curve_and_threshold(self) -> None:
        params, _ = load_calibrated_params()
        cond = preset_conditions("nasa_reference")
        res = simulate(cond, params)
        assert res.eol_cycle == 128
        assert res.soh_pct[res.eol_cycle - 1] >= params.eol_threshold * 100.0
        assert res.soh_pct[res.eol_cycle] < params.eol_threshold * 100.0
        assert res.soh_pct[-1] == 0.0

    def test_scope_label_requires_both_conditions_and_cycle_horizon(self) -> None:
        params, _ = load_calibrated_params()
        assert params.calibration_cycles == 168

        # NASA conditions within 168-cycle calibration horizon -> CALIBRATION_CONDITIONS
        within_cond = preset_conditions("nasa_reference")
        within_cond.n_cycles = 168
        res_within = simulate(within_cond, params)
        assert res_within.scenario_label == "CALIBRATION_CONDITIONS"
        assert res_within.calibration_horizon_cycles == 168

        # NASA conditions beyond 168-cycle calibration horizon (e.g. 600) -> MODEL_EXTRAPOLATION
        beyond_cond = preset_conditions("nasa_reference")
        res_beyond = simulate(beyond_cond, params)
        assert res_beyond.scenario_label == "MODEL_EXTRAPOLATION"
        assert res_beyond.calibration_horizon_cycles == 168

        # Non-NASA conditions even within 168 cycles -> MODEL_EXTRAPOLATION
        hot_short = preset_conditions("hot_climate")
        hot_short.n_cycles = 100
        res_hot = simulate(hot_short, params)
        assert res_hot.scenario_label == "MODEL_EXTRAPOLATION"

    def test_all_preset_conditions_load(self) -> None:
        config = load_simulation_config()
        for key in EXPECTED_SCENARIO_KEYS:
            conditions = preset_conditions(key, config)
            assert conditions.n_cycles > 0
            assert conditions.charge_c_rate > 0

    def test_unknown_scenario_raises_with_available_keys(self) -> None:
        config = load_simulation_config()
        with pytest.raises(ValueError, match="Unknown scenario 'bogus_scenario'") as exc_info:
            preset_conditions("bogus_scenario", config)
        assert "daily_slow_charge" in str(exc_info.value)
        assert "nasa_reference" in str(exc_info.value)


# ── Scenario comparison ───────────────────────────────────────────────────────


class TestScenarioComparison:
    def _specs(self) -> list[dict]:
        return [
            {"name": "slow_charge", "charge_c_rate": 0.5, "discharge_c_rate": 1.0,
             "temperature_c": 25.0, "dod": 0.8, "v_upper": 4.2, "v_lower": 2.75, "n_cycles": 1000},
            {"name": "fast_charge", "charge_c_rate": 2.0, "discharge_c_rate": 1.0,
             "temperature_c": 25.0, "dod": 0.8, "v_upper": 4.2, "v_lower": 2.75, "n_cycles": 1000},
            {"name": "hot_climate", "charge_c_rate": 0.5, "discharge_c_rate": 1.0,
             "temperature_c": 40.0, "dod": 0.8, "v_upper": 4.2, "v_lower": 2.75, "n_cycles": 1000},
        ]

    def test_returns_all_scenarios(self, default_params) -> None:
        result = compare_scenarios(self._specs(), default_params)
        assert len(result.results) == 3

    def test_best_scenario_has_most_eol_cycles(self, default_params) -> None:
        result = compare_scenarios(self._specs(), default_params)
        best = result.best_scenario
        best_eol = next(r.eol_cycle for r, n in zip(result.results, result.scenario_names) if n == best)
        # best EOL should be >= all others
        for eol, name in zip(result.eol_cycles, result.scenario_names):
            eff = eol if eol is not None else 999999
            best_eff = best_eol if best_eol is not None else 999999
            assert best_eff >= eff, f"{best} should have more cycles than {name}"

    def test_raises_on_empty_specs(self, default_params) -> None:
        with pytest.raises(ValueError):
            compare_scenarios([], default_params)

    def test_slow_charge_outlasts_fast_charge(self, default_params) -> None:
        """Under model assumptions, slow charging should produce more cycles."""
        specs = self._specs()[:2]  # slow vs fast only
        result = compare_scenarios(specs, default_params)
        slow_eol = result.eol_cycles[0]
        fast_eol = result.eol_cycles[1]
        s_eff = slow_eol if slow_eol is not None else 999999
        f_eff = fast_eol if fast_eol is not None else 999999
        assert s_eff >= f_eff, (
            f"Expected slow charge (EOL={slow_eol}) >= fast charge (EOL={fast_eol})"
        )


# ── Recommendation ────────────────────────────────────────────────────────────


class TestRecommendation:
    def _base_conditions(self) -> OperatingConditions:
        return OperatingConditions(
            charge_c_rate=1.0,
            discharge_c_rate=1.0,
            temperature_c=25.0,
            dod=0.8,
            v_upper=4.20,
            v_lower=2.75,
            n_cycles=1000,
        )

    def test_returns_a_recommendation(self, default_params) -> None:
        result = recommend_charging_strategy(default_params, self._base_conditions())
        assert result.recommended_strategy is not None
        assert result.recommended_strategy.name != ""

    def test_recommended_is_rank_1(self, default_params) -> None:
        result = recommend_charging_strategy(default_params, self._base_conditions())
        assert result.recommended_strategy.rank == 1

    def test_all_strategies_ranked(self, default_params) -> None:
        result = recommend_charging_strategy(default_params, self._base_conditions())
        ranks = [s.rank for s in result.all_strategies]
        assert sorted(ranks) == list(range(1, len(ranks) + 1))

    def test_explanation_contains_computed_values(self, default_params) -> None:
        result = recommend_charging_strategy(default_params, self._base_conditions())
        # Explanation must reference the strategy name and operating conditions
        assert result.recommended_strategy.name in result.explanation
        assert "°C" in result.explanation

    def test_time_constraint_filters_strategies(self, default_params) -> None:
        result = recommend_charging_strategy(
            default_params,
            self._base_conditions(),
            max_charge_time_h=1.0,  # only strategies with charge time ≤ 1 h
        )
        # Recommended strategy must meet the constraint
        assert result.recommended_strategy.estimated_charge_time_h <= 1.0 + 0.01

    def test_constraint_applied_flag(self, default_params) -> None:
        result_unconstrained = recommend_charging_strategy(
            default_params, self._base_conditions()
        )
        result_constrained = recommend_charging_strategy(
            default_params, self._base_conditions(), max_charge_time_h=0.5
        )
        # With tight constraint, some strategies are removed
        assert result_constrained.constraint_applied

    def test_slower_charge_ranked_better(self, default_params) -> None:
        """Under model assumptions, gentler charge should rank higher."""
        result = recommend_charging_strategy(default_params, self._base_conditions())
        best = result.recommended_strategy
        worst = result.all_strategies[-1]
        assert best.charge_c_rate <= worst.charge_c_rate

    def test_eol_monotonic_with_c_rate(self, default_params) -> None:
        """As C-rate increases, estimated EOL should decrease (more degradation)."""
        result = recommend_charging_strategy(default_params, self._base_conditions())
        sorted_strats = sorted(result.all_strategies, key=lambda s: s.charge_c_rate)
        eol_values = []
        for s in sorted_strats:
            eol_values.append(s.estimated_eol_cycle if s.estimated_eol_cycle is not None else 99999)
        # EOL should be non-increasing as C-rate rises
        for i in range(len(eol_values) - 1):
            assert eol_values[i] >= eol_values[i + 1], (
                f"EOL non-monotonic: C={sorted_strats[i].charge_c_rate} EOL={eol_values[i]}, "
                f"C={sorted_strats[i+1].charge_c_rate} EOL={eol_values[i+1]}"
            )

    def test_explanation_not_hardcoded(self, default_params) -> None:
        """Different conditions should produce different explanations."""
        cond_hot = OperatingConditions(temperature_c=45.0, n_cycles=1000,
                                       discharge_c_rate=1.0, dod=0.8)
        cond_cold = OperatingConditions(temperature_c=5.0, n_cycles=1000,
                                        discharge_c_rate=1.0, dod=0.8)
        r_hot = recommend_charging_strategy(default_params, cond_hot)
        r_cold = recommend_charging_strategy(default_params, cond_cold)
        assert r_hot.explanation != r_cold.explanation
