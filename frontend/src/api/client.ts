/**
 * Typed API client — all backend calls go through here.
 * Uses Axios with base URL from VITE_API_BASE_URL env var (default: /api).
 * Never returns fabricated data — all responses are from the backend.
 */

import axios, { AxiosError } from 'axios'
import type {
  BatteryCellResponse,
  CycleSummaryResponse,
  HealthResponse,
  MetricsResponse,
  RecommendationResponse,
  SimulateRequest,
  SimulationResponse,
  SimulationRunSummary,
  SOHPredictionResponse,
  RULPredictionResponse,
} from '../types/api'

const BASE_URL = (import.meta as unknown as { env: Record<string, string> }).env?.VITE_API_BASE_URL ?? '/api'

export const http = axios.create({
  baseURL: BASE_URL,
  timeout: 30_000,
  headers: { 'Content-Type': 'application/json' },
})

// ── Health & Metrics ─────────────────────────────────────────────────────────

export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await http.get<HealthResponse>('/health')
  return data
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const { data } = await http.get<MetricsResponse>('/metrics')
  return data
}

// ── Cells ────────────────────────────────────────────────────────────────────

export async function fetchCells(): Promise<BatteryCellResponse[]> {
  const { data } = await http.get<BatteryCellResponse[]>('/cells')
  return data
}

export async function fetchCellCycles(
  cellId: string,
  limit = 700
): Promise<CycleSummaryResponse[]> {
  const { data } = await http.get<CycleSummaryResponse[]>(
    `/cells/${encodeURIComponent(cellId)}/cycles`,
    { params: { limit } }
  )
  return data
}

// ── Predictions ──────────────────────────────────────────────────────────────

export async function predictSOH(
  features: Record<string, unknown>
): Promise<SOHPredictionResponse> {
  const { data } = await http.post<SOHPredictionResponse>('/predict/soh', {
    features,
  })
  return data
}

export async function predictRUL(
  features: Record<string, unknown>
): Promise<RULPredictionResponse> {
  const { data } = await http.post<RULPredictionResponse>('/predict/rul', {
    features,
  })
  return data
}

// ── Simulation ────────────────────────────────────────────────────────────────

export async function runSimulation(
  req: SimulateRequest
): Promise<SimulationResponse> {
  const { data } = await http.post<SimulationResponse>('/simulate', req)
  return data
}

// ── Recommendation ────────────────────────────────────────────────────────────

export async function fetchRecommendation(params: {
  temperature_c: number
  discharge_c_rate: number
  dod: number
  v_upper: number
  v_lower: number
  n_cycles_to_simulate: number
  max_charge_time_h?: number
  current_soh_pct?: number
}): Promise<RecommendationResponse> {
  const { data } = await http.post<RecommendationResponse>('/recommend', params)
  return data
}

// ── Runs ──────────────────────────────────────────────────────────────────────

export async function fetchRuns(limit = 20): Promise<SimulationRunSummary[]> {
  const { data } = await http.get<SimulationRunSummary[]>('/runs', {
    params: { limit },
  })
  return data
}

// ── Error helper ──────────────────────────────────────────────────────────────

export function extractErrorMessage(err: unknown): string {
  if (err instanceof AxiosError) {
    const data = err.response?.data
    if (data?.detail) return String(data.detail)
    if (data?.error) return String(data.error)
    if (err.response?.status === 503) return 'Model not loaded. Run the training pipeline first.'
    if (err.response?.status === 404) return 'Resource not found.'
    return err.message
  }
  if (err instanceof Error) return err.message
  return 'An unexpected error occurred.'
}
