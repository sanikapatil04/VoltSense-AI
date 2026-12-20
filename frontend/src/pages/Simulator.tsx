/**
 * PAGE 3 — Battery Simulator
 * Semi-empirical degradation simulation connected to real backend API.
 */

import { useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, Legend,
} from 'recharts'
import { runSimulation } from '../api/client'
import { extractErrorMessage } from '../api/client'
import {
  Card, Stat, Slider, Button, Badge, ErrorBanner, Skeleton,
  Callout, SectionHeader,
} from '../components/ui'
import type { SimulationResponse } from '../types/api'

const PRESETS = [
  { key: 'daily_slow_charge', label: 'Daily Slow Charge' },
  { key: 'daily_fast_charge', label: 'Daily Fast Charge' },
  { key: 'hot_climate',       label: 'Hot Climate' },
  { key: 'cold_climate',      label: 'Cold Climate' },
  { key: 'mixed',             label: 'Mixed Conditions' },
  { key: 'nasa_reference',    label: 'NASA Reference' },
]

export default function Simulator() {
  const [chargeCRate, setChargeCRate] = useState(0.5)
  const [dischargeCRate, setDischargeCRate] = useState(2.0)
  const [temperature, setTemperature] = useState(24)
  const [dod, setDod] = useState(1.0)
  const [vUpper, setVUpper] = useState(4.20)
  const [nCycles, setNCycles] = useState(600)
  const [includeUnc, setIncludeUnc] = useState(false)

  const [result, setResult] = useState<SimulationResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleRunCustom() {
    setLoading(true); setError(null)
    try {
      const r = await runSimulation({
        scenario: 'custom',
        charge_c_rate: chargeCRate,
        discharge_c_rate: dischargeCRate,
        temperature_c: temperature,
        dod,
        v_upper: vUpper,
        v_lower: 2.70,
        n_cycles: nCycles,
        include_uncertainty: includeUnc,
        n_monte_carlo: includeUnc ? 200 : 0,
      })
      setResult(r)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  async function handlePreset(key: string) {
    setLoading(true); setError(null)
    try {
      const r = await runSimulation({ scenario: key, include_uncertainty: false })
      setResult(r)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  const chartData = result?.cycles.map((c, i) => ({
    cycle: c,
    soh: +result.soh_pct[i].toFixed(2),
    capacity: +result.capacity_ah[i].toFixed(4),
    lower: result.uncertainty_lower ? +result.uncertainty_lower[i].toFixed(4) : undefined,
    upper: result.uncertainty_upper ? +result.uncertainty_upper[i].toFixed(4) : undefined,
  }))

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <SectionHeader
        title="Battery Degradation Simulator"
        description="Semi-empirical Arrhenius + power-law model calibrated against NASA B0005/B0006/B0007."
      />

      {/* Presets */}
      <Card title="Preset Scenarios">
        <div className="flex flex-wrap gap-2">
          {PRESETS.map(p => (
            <Button key={p.key} variant="secondary" size="sm" onClick={() => handlePreset(p.key)}>
              {p.label}
            </Button>
          ))}
        </div>
      </Card>

      {/* Controls */}
      <Card title="Custom Simulation Parameters">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
          <Slider label="Charging C-rate" value={chargeCRate} min={0.1} max={5} step={0.1} unit="C" onChange={setChargeCRate} />
          <Slider label="Discharging C-rate" value={dischargeCRate} min={0.1} max={5} step={0.1} unit="C" onChange={setDischargeCRate} />
          <Slider label="Ambient temperature" value={temperature} min={-20} max={60} step={1} unit="°C" onChange={setTemperature} />
          <Slider label="Depth of Discharge" value={dod} min={0.1} max={1} step={0.05} unit="" onChange={setDod} />
          <Slider label="Upper voltage cutoff" value={vUpper} min={3.5} max={4.4} step={0.05} unit=" V" onChange={setVUpper} />
          <Slider label="Simulation cycles" value={nCycles} min={50} max={2000} step={50} onChange={setNCycles} />
        </div>
        <div className="mt-4 flex items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={includeUnc}
              onChange={e => setIncludeUnc(e.target.checked)}
              className="accent-brand-500"
            />
            Include uncertainty bands (Monte-Carlo, slow)
          </label>
          <Button onClick={handleRunCustom} disabled={loading}>
            {loading ? 'Simulating…' : 'Run Simulation'}
          </Button>
        </div>
        {error && <ErrorBanner message={error} className="mt-3" />}
      </Card>

      {/* Results */}
      {loading && <Skeleton className="h-64 rounded-xl" />}
      {result && !loading && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <Card><Stat label="EOL Cycle" value={result.eol_cycle ?? '> ' + result.n_cycles} sub="at 70% SOH" /></Card>
            <Card><Stat label="Final SOH" value={result.final_soh_pct.toFixed(1)} unit="%" sub="end of simulation" /></Card>
            <Card><Stat label="Cycles simulated" value={result.n_cycles} /></Card>
            <Card>
              <div className="flex flex-col gap-1">
                <span className="text-xs uppercase tracking-wide text-slate-500">Scope</span>
                <Badge
                  text={result.scenario_label}
                  variant={result.scenario_label === 'CALIBRATION_CONDITIONS' ? 'green' : 'amber'}
                />
              </div>
            </Card>
          </div>

          {result.scenario_label === 'MODEL_EXTRAPOLATION' && (
            <Callout variant="warning">
              <strong>MODEL EXTRAPOLATION</strong> — {result.scope_note}
            </Callout>
          )}

          <Card
            title="Simulated SOH Curve"
            badge={{ text: result.scenario_label, variant: result.scenario_label === 'CALIBRATION_CONDITIONS' ? 'ok' : 'warn' }}
          >
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="cycle" tick={{ fontSize: 11 }} label={{ value: 'Cycle', position: 'insideBottom', offset: -2 }} />
                <YAxis domain={[0, 105]} tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: number, name: string) => [`${v.toFixed(2)}${name === 'soh' ? '%' : ' Ah'}`, name]} />
                <Legend />
                <ReferenceLine y={70} stroke="#f59e0b" strokeDasharray="5 5" label={{ value: 'EOL 70%', fill: '#f59e0b', fontSize: 11 }} />
                <Line type="monotone" dataKey="soh" name="SOH (%)" stroke="#2a9994" dot={false} strokeWidth={2} />
                {result.uncertainty_lower && (
                  <Line type="monotone" dataKey="lower" name="Lower 10th pct" stroke="#94a3b8" dot={false} strokeDasharray="4 4" strokeWidth={1} />
                )}
                {result.uncertainty_upper && (
                  <Line type="monotone" dataKey="upper" name="Upper 90th pct" stroke="#94a3b8" dot={false} strokeDasharray="4 4" strokeWidth={1} />
                )}
              </LineChart>
            </ResponsiveContainer>
          </Card>

          <Card
            title="Simulated Capacity Curve"
            badge={{ text: result.scenario_label, variant: result.scenario_label === 'CALIBRATION_CONDITIONS' ? 'ok' : 'warn' }}
          >
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="cycle" tick={{ fontSize: 11 }} />
                <YAxis tickFormatter={v => `${v} Ah`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: number) => [`${v.toFixed(4)} Ah`, 'Capacity']} />
                <Line type="monotone" dataKey="capacity" name="Capacity (Ah)" stroke="#6366f1" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </Card>
        </>
      )}
    </div>
  )
}
