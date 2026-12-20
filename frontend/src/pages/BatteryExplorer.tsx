/**
 * PAGE 2 — Battery Explorer
 * Select a cell, view SOH degradation, RUL, cycle slider.
 */

import { useEffect, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, Legend,
} from 'recharts'
import { fetchCells, fetchCellCycles, predictSOH, predictRUL, extractErrorMessage } from '../api/client'
import { useAsync } from '../hooks/useApi'
import {
  Card, Stat, Slider, EmptyState, ErrorBanner, Skeleton, Badge, Callout, SectionHeader,
} from '../components/ui'
import type { RULPredictionResponse, SOHPredictionResponse } from '../types/api'
import {
  formatImputedFeatureCount,
  imputedFeaturesForDisplay,
} from '../utils/imputedFeatures'

export default function BatteryExplorer() {
  const [selectedCell, setSelectedCell] = useState<string>('')
  const [eolThreshold, setEolThreshold] = useState(70)

  const cells = useAsync(fetchCells)
  const cycles = useAsync(
    () => selectedCell ? fetchCellCycles(selectedCell) : Promise.resolve([]),
    [selectedCell]
  )

  // Build chart data from discharge cycles only
  const chartData = (cycles.data ?? [])
    .filter(c => c.cycle_type === 'discharge' && c.soh_pct != null)
    .map(c => ({
      cycle: c.cycle_index,
      soh: c.soh_pct != null ? +c.soh_pct.toFixed(2) : null,
      capacity: c.capacity_ah != null ? +c.capacity_ah.toFixed(4) : null,
      rul: c.rul_cycles,
    }))

  const latestCycle = chartData.at(-1)
  const eolCycle = chartData.find(d => d.soh != null && d.soh < eolThreshold)
  const isCensored = !eolCycle

  // ── ML predictions for the latest observed discharge cycle ──────────────
  // Only fields available in CycleSummaryResponse are sent; the backend
  // median-imputes the rest and reports them via imputed_features /
  // feature_quality — displayed transparently below.
  const latestRaw = (cycles.data ?? [])
    .filter(c => c.cycle_type === 'discharge')
    .at(-1)

  const [sohPred, setSohPred] = useState<SOHPredictionResponse | null>(null)
  const [rulPred, setRulPred] = useState<RULPredictionResponse | null>(null)
  const [predLoading, setPredLoading] = useState(false)
  const [predError, setPredError] = useState<string | null>(null)

  useEffect(() => {
    if (!selectedCell || !latestRaw) {
      setSohPred(null); setRulPred(null); setPredError(null)
      return
    }
    const features = {
      cell_id: latestRaw.cell_id,
      cycle_index: latestRaw.cycle_index,
      capacity_ah: latestRaw.capacity_ah ?? undefined,
      mean_temperature_c: latestRaw.ambient_temperature_c ?? undefined,
    }
    let cancelled = false
    setPredLoading(true); setPredError(null)
    Promise.all([
      predictSOH(features).catch(e => ({ error: extractErrorMessage(e) })),
      predictRUL(features).catch(e => ({ error: extractErrorMessage(e) })),
    ]).then(([soh, rul]) => {
      if (cancelled) return
      if ('error' in soh) setPredError(soh.error as string)
      else setSohPred(soh as SOHPredictionResponse)
      if ('error' in rul) setPredError(prev => prev ?? (rul.error as string))
      else setRulPred(rul as RULPredictionResponse)
      setPredLoading(false)
    })
    return () => { cancelled = true }
  }, [selectedCell, latestRaw?.cell_id, latestRaw?.cycle_index])

  const imputation = imputedFeaturesForDisplay(sohPred, rulPred)

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <SectionHeader
        title="Battery Explorer"
        description="Inspect individual cell degradation. All data is from real NASA experimental measurements."
      />

      {/* Cell selector */}
      <Card title="Select Battery Cell">
        {cells.loading && <Skeleton className="h-10" />}
        {cells.error && <ErrorBanner message={cells.error} onRetry={cells.refetch} />}
        {cells.data && (
          <div className="flex flex-wrap gap-2">
            {cells.data.length === 0 && (
              <EmptyState title="No cells available" description="Run the ingestion pipeline first." />
            )}
            {cells.data.map(cell => (
              <button
                key={cell.cell_id}
                onClick={() => setSelectedCell(cell.cell_id)}
                className={`px-4 py-2 rounded-lg text-sm font-mono font-medium border transition-colors ${
                  selectedCell === cell.cell_id
                    ? 'border-brand-500 bg-brand-50 text-brand-700 dark:bg-brand-950 dark:text-brand-300'
                    : 'border-border dark:border-border-dark text-slate-600 dark:text-slate-300 hover:border-brand-400'
                }`}
              >
                {cell.cell_id}
                {cell.n_cycles && <span className="ml-2 text-xs text-slate-400">({cell.n_cycles})</span>}
              </button>
            ))}
          </div>
        )}
      </Card>

      {selectedCell && (
        <>
          {/* Stats */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <Card>
              <Stat
                label="Current SOH"
                value={latestCycle?.soh?.toFixed(1) ?? '—'}
                unit="%"
                sub="last observed cycle"
              />
            </Card>
            <Card>
              <Stat
                label="EOL Cycle"
                value={eolCycle ? eolCycle.cycle : '—'}
                sub={isCensored ? 'censored — EOL not reached' : `at ${eolThreshold}% SOH`}
              />
            </Card>
            <Card>
              <Stat
                label="Total Cycles"
                value={chartData.length}
                sub="discharge cycles observed"
              />
            </Card>
            <Card>
              <Stat
                label="Final Capacity"
                value={latestCycle?.capacity?.toFixed(3) ?? '—'}
                unit="Ah"
                sub="last discharge cycle"
              />
            </Card>
          </div>

          {isCensored && (
            <Callout variant="note">
              RUL is <strong>censored</strong> for {selectedCell}: this cell never reached the {eolThreshold}% SOH threshold
              in the observed data. Per PROJECT_RULES, no RUL labels are fabricated beyond measured data.
            </Callout>
          )}

          {/* ML predictions for latest observed cycle */}
          <Card
            title="ML Predictions — Latest Observed Cycle"
            subtitle={latestRaw ? `cell ${latestRaw.cell_id}, cycle ${latestRaw.cycle_index}` : undefined}
            badge={{ text: 'MODEL OUTPUT', variant: 'info' }}
          >
            {predLoading && <Skeleton className="h-24" />}
            {predError && <ErrorBanner message={predError} />}
            {!predLoading && !predError && (sohPred || rulPred) && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <Stat
                    label="Predicted SOH"
                    value={sohPred ? sohPred.predicted_soh_pct.toFixed(1) : '—'}
                    unit="%"
                    sub={sohPred ? `quality: ${sohPred.feature_quality}` : undefined}
                  />
                  <div className="flex flex-col gap-1">
                    <span className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Predicted RUL</span>
                    <span className="text-2xl font-semibold text-slate-900 dark:text-white">
                      {rulPred && rulPred.predicted_rul_cycles != null
                        ? `${Math.round(rulPred.predicted_rul_cycles)} cycles`
                        : '—'}
                    </span>
                    {rulPred && (
                      <Badge
                        text={rulPred.rul_status}
                        variant={rulPred.rul_status === 'labelled' ? 'green' : rulPred.rul_status === 'censored' ? 'amber' : 'blue'}
                      />
                    )}
                  </div>
                  <Stat
                    label="Imputed features"
                    value={formatImputedFeatureCount(imputation.count)}
                    sub="filled with training medians"
                  />
                  <Stat
                    label="EOL threshold"
                    value={rulPred ? `${rulPred.eol_threshold_pct}%` : '—'}
                    sub="SOH defining end-of-life"
                  />
                </div>

                {rulPred?.rul_status === 'censored' && (
                  <Callout variant="warning">
                    {rulPred.warning}
                  </Callout>
                )}
                {rulPred?.rul_status === 'unknown_cell' && rulPred.warning && (
                  <Callout variant="note">{rulPred.warning}</Callout>
                )}
                {imputation.count != null && imputation.count > 0 && (
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Partial input: {imputation.count} features
                    were imputed with training-data medians — prediction quality is reduced.
                    Provide full cycle features (time-series, ICA, voltage thresholds) for best accuracy.
                  </p>
                )}
              </div>
            )}
          </Card>

          {/* EOL threshold slider */}
          <Card title="EOL Threshold">
            <Slider
              label="End-of-Life SOH threshold"
              value={eolThreshold}
              min={50}
              max={90}
              step={5}
              unit="%"
              onChange={setEolThreshold}
            />
          </Card>

          {/* SOH chart */}
          <Card
            title="SOH vs Discharge Cycle"
            subtitle="Experimental data — NASA PCoE dataset"
            badge={{ text: 'EXPERIMENTAL', variant: 'info' }}
          >
            {cycles.loading && <Skeleton className="h-64" />}
            {cycles.error && <ErrorBanner message={cycles.error} onRetry={cycles.refetch} />}
            {!cycles.loading && chartData.length === 0 && (
              <EmptyState title="No discharge cycles" description="Data not yet loaded or processed." />
            )}
            {chartData.length > 0 && (
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="cycle" label={{ value: 'Cycle', position: 'insideBottom', offset: -2 }} tick={{ fontSize: 11 }} />
                  <YAxis domain={[50, 105]} tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => [`${v.toFixed(2)}%`, 'SOH']} />
                  <Legend />
                  <ReferenceLine y={eolThreshold} stroke="#f59e0b" strokeDasharray="5 5" label={{ value: `EOL ${eolThreshold}%`, fill: '#f59e0b', fontSize: 11 }} />
                  <Line
                    type="monotone"
                    dataKey="soh"
                    name="SOH (%)"
                    stroke="#2a9994"
                    dot={false}
                    strokeWidth={2}
                    connectNulls
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </Card>

          {/* Capacity chart */}
          <Card
            title="Discharge Capacity vs Cycle"
            subtitle="Experimental — raw capacity measurements (Ah)"
            badge={{ text: 'EXPERIMENTAL', variant: 'info' }}
          >
            {chartData.length > 0 && (
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="cycle" tick={{ fontSize: 11 }} />
                  <YAxis tickFormatter={v => `${v} Ah`} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => [`${v.toFixed(4)} Ah`, 'Capacity']} />
                  <Line type="monotone" dataKey="capacity" name="Capacity (Ah)" stroke="#6366f1" dot={false} strokeWidth={2} connectNulls />
                </LineChart>
              </ResponsiveContainer>
            )}
          </Card>
        </>
      )}

      {!selectedCell && (
        <EmptyState
          title="Select a battery cell above"
          description="Choose from the available NASA PCoE cells to explore its degradation data."
        />
      )}
    </div>
  )
}
