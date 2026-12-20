# VoltSense AI — ml.src.simulation package
from ml.src.simulation.degradation_model import (
    DegradationParams,
    OperatingConditions,
    SimulationResult,
    simulate,
)
from ml.src.simulation.calibration import (
    calibrate,
    load_calibrated_params,
)
from ml.src.simulation.scenarios import (
    compare_scenarios,
    preset_conditions,
    run_scenario,
)
from ml.src.simulation.recommendation import (
    recommend_charging_strategy,
    RecommendationResult,
)
