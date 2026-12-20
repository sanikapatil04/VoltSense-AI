// Typed API contracts — mirrors backend Pydantic schemas

export interface HealthResponse {
  status: string
  version: string
  db_connected: boolean
  soh_model_loaded: boolean
  rul_model_loaded: boolean
  simulation_ready: boolean
}

export interface MetricsResponse {
  n_cells: number
  n_cycles_total: number
  n_predictions_total: number
  n_simulation_runs: number
  n_recommendations: number
}

export interface BatteryCellResponse {
  cell_id: string
  data_source: string
  nominal_capacity_ah: number | null
  chemistry: string | null
  is_synthetic: boolean
  n_cycles: number | null
}

export interface CycleSummaryResponse {
  cell_id: string
  cycle_index: number
  cycle_type: string
  capacity_ah: number | null
  soh_pct: number | null
  rul_cycles: number | null
  is_censored: boolean | null
  ambient_temperature_c: number | null
}

export interface SOHPredictionResponse {
  request_id: string
  cell_id: string
  cycle_index: number
  predicted_soh_pct: number
  model_used: string
  result_type: string
  scope: string
  imputed_features: string[]
  feature_quality: 'full' | 'partial' | 'basic'
  warning?: string | null
}

export type RulStatus = 'labelled' | 'censored' | 'unknown_cell'

export interface RULPredictionResponse {
  request_id: string
  cell_id: string
  cycle_index: number
  predicted_rul_cycles: number | null
  is_censored: boolean
  input_cell_is_censored: boolean
  rul_status: RulStatus
  model_used: string
  result_type: string
  scope: string
  imputed_features: string[]
  feature_quality: 'full' | 'partial' | 'basic' | 'n/a'
  eol_threshold_pct: number
  warning?: string | null
}

export interface SimulateRequest {
  scenario: string
  charge_c_rate?: number
  discharge_c_rate?: number
  temperature_c?: number
  dod?: number
  v_upper?: number
  v_lower?: number
  n_cycles?: number
  include_uncertainty?: boolean
  n_monte_carlo?: number
}

export interface SimulationResponse {
  request_id: string
  scenario_label: string
  n_cycles: number
  eol_cycle: number | null
  final_soh_pct: number
  cycles: number[]
  capacity_ah: number[]
  soh_pct: number[]
  uncertainty_lower?: number[]
  uncertainty_upper?: number[]
  conditions: Record<string, number>
  calibration_horizon_cycles?: number | null
  result_type: string
  scope_note: string
}

export interface StrategyResponse {
  name: string
  charge_c_rate: number
  estimated_charge_time_h: number
  estimated_eol_cycle: number | null
  final_soh_pct: number
  scenario_label: string
  rank: number
}

export interface RecommendationResponse {
  request_id: string
  recommended_strategy: StrategyResponse
  all_strategies: StrategyResponse[]
  explanation: string
  constraint_applied: boolean
  current_soh_pct: number | null
  result_type: string
  scope_note: string
}

export interface SimulationRunSummary {
  id: number
  run_name: string
  n_cycles_simulated: number | null
  is_synthetic: boolean
  created_at: string
}

export interface ApiError {
  error: string
  detail?: string
  request_id?: string
}
