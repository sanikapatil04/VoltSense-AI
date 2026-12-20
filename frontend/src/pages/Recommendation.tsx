/**
 * PAGE 4 — Charging Recommendation
 * All recommendations computed from the backend simulation engine.
 */

import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { fetchRecommendation, extractErrorMessage } from '../api/client'
import {
  Card, Stat, Slider, Button, Badge, ErrorBanner, Callout, SectionHeader,
} from '../components/ui'
import type { RecommendationResponse } from '../types/api'

const STRATEGY_COLORS = ['#2a9994', '#43b5ae', '#72cec8', '#94a3b8', '#cbd5e1']

export default function Recommendation() {
  const [temperature, setTemperature] = useState(25)
  const [dischargeCRate, setDischargeCRate] = useState(1.0)
  const [dod, setDod] = useState(0.8)
  const [maxChargeTime, setMaxChargeTime] = useState(2.0)
  const [currentSOH, setCurrentSOH] = useState(90)
  const [nCycles, setNCycles] = useState(1000)

  const [result, setResult] = useState<RecommendationResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleFetch() {
    setLoading(true); setError(null)
    try {
      const r = await fetchRecommendation({
        temperature_c: temperature,
        discharge_c_rate: dischargeCRate,
        dod,
        v_upper: 4.20,
        v_lower: 2.75,
        n_cycles_to_simulate: nCycles,
        max_charge_time_h: maxChargeTime > 0 ? maxChargeTime : undefined,
        current_soh_pct: currentSOH,
      })
      setResult(r)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  const chartData = result?.all_strategies.map(s => ({
    name: s.name.replace('_', '\n'),
    eol: s.estimated_eol_cycle ?? nCycles,
    chargeTime: +s.estimated_charge_time_h.toFixed(2),
    rank: s.rank,
  })) ?? []

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <SectionHeader
        title="Intelligent Charging Recommendations"
        description="Strategies ranked by estimated cycle life under calibrated simulation assumptions."
      />

      <Callout variant="warning">
        All recommendations are based on simulated estimates from a semi-empirical model — not validated
        experimental data. Results labelled MODEL_EXTRAPOLATION are outside the calibration scope.
        Do not interpret as proven real-world improvements.
      </Callout>

      {/* Parameters */}
      <Card title="Operating Conditions">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
          <Slider label="Ambient temperature" value={temperature} min={-20} max={60} step={1} unit="°C" onChange={setTemperature} />
          <Slider label="Discharge C-rate" value={dischargeCRate} min={0.1} max={5} step={0.1} unit="C" onChange={setDischargeCRate} />
          <Slider label="Depth of Discharge" value={dod} min={0.1} max={1} step={0.05} onChange={setDod} />
          <Slider label="Max acceptable charge time" value={maxChargeTime} min={0.25} max={10} step={0.25} unit=" h" onChange={setMaxChargeTime} />
          <Slider label="Current SOH" value={currentSOH} min={50} max={100} step={1} unit="%" onChange={setCurrentSOH} />
          <Slider label="Cycles to simulate" value={nCycles} min={100} max={5000} step={100} onChange={setNCycles} />
        </div>
        <div className="mt-4">
          <Button onClick={handleFetch} disabled={loading}>
            {loading ? 'Computing…' : 'Get Recommendations'}
          </Button>
        </div>
        {error && <ErrorBanner message={error} className="mt-3" />}
      </Card>

      {result && !loading && (
        <>
          {/* Best strategy */}
          <Card
            title="Recommended Strategy"
            badge={{ text: result.recommended_strategy.scenario_label, variant: 'ok' }}
          >
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-4">
              <Stat
                label="Strategy"
                value={result.recommended_strategy.name.replace(/_/g, ' ')}
              />
              <Stat
                label="Charge Rate"
                value={result.recommended_strategy.charge_c_rate}
                unit="C"
              />
              <Stat
                label="Est. EOL Cycle"
                value={result.recommended_strategy.estimated_eol_cycle ?? `> ${nCycles}`}
              />
              <Stat
                label="Est. Charge Time"
                value={result.recommended_strategy.estimated_charge_time_h.toFixed(2)}
                unit=" h"
                sub="idealised CC approximation"
              />
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-slate-800/50 p-4 text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
              {result.explanation}
            </div>
            {result.constraint_applied && (
              <Badge text="Time constraint applied" variant="amber" />
            )}
          </Card>

          {/* EOL comparison bar chart */}
          <Card title="Estimated Cycle Life by Strategy" badge={{ text: 'MODEL SIMULATION', variant: 'info' }}>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={chartData} margin={{ top: 4, right: 8, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-10} />
                <YAxis tickFormatter={v => `${v}`} tick={{ fontSize: 11 }} label={{ value: 'Est. EOL Cycle', angle: -90, position: 'insideLeft', offset: 10, fontSize: 11 }} />
                <Tooltip formatter={(v: number) => [`${v} cycles`, 'Est. EOL']} />
                <Bar dataKey="eol" name="Est. EOL cycles" radius={[4, 4, 0, 0]}>
                  {chartData.map((entry, index) => (
                    <Cell key={index} fill={entry.rank === 1 ? '#2a9994' : STRATEGY_COLORS[Math.min(index, 4)]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="text-xs text-slate-400 mt-2">Higher bar = more estimated cycles before EOL = better for battery longevity.</p>
          </Card>

          {/* All strategies table */}
          <Card title="All Evaluated Strategies">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-xs text-slate-500 dark:text-slate-400 border-b border-border dark:border-border-dark">
                    <th className="text-left pb-2 pr-4">Rank</th>
                    <th className="text-left pb-2 pr-4">Strategy</th>
                    <th className="text-right pb-2 pr-4">C-rate</th>
                    <th className="text-right pb-2 pr-4">Charge Time (h)</th>
                    <th className="text-right pb-2 pr-4">Est. EOL Cycle</th>
                    <th className="text-right pb-2">Scope</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border dark:divide-border-dark">
                  {result.all_strategies.map(s => (
                    <tr key={s.name} className={s.rank === 1 ? 'bg-brand-50 dark:bg-brand-950/20' : ''}>
                      <td className="py-2 pr-4 font-mono">{s.rank}</td>
                      <td className="py-2 pr-4 font-medium">{s.name.replace(/_/g, ' ')}</td>
                      <td className="py-2 pr-4 text-right font-mono">{s.charge_c_rate}C</td>
                      <td className="py-2 pr-4 text-right font-mono">{s.estimated_charge_time_h.toFixed(2)} h</td>
                      <td className="py-2 pr-4 text-right font-mono">{s.estimated_eol_cycle ?? `>${nCycles}`}</td>
                      <td className="py-2 text-right">
                        <Badge text={s.scenario_label === 'CALIBRATION_CONDITIONS' ? 'CAL' : 'EXTRAP'} variant={s.scenario_label === 'CALIBRATION_CONDITIONS' ? 'green' : 'amber'} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs text-slate-400 mt-3">
              CAL = within calibration conditions. EXTRAP = model extrapolation outside calibration scope.
            </p>
          </Card>
        </>
      )}
    </div>
  )
}
