/**
 * PAGE 1 — Overview
 * Project introduction, battery health summary, available cells,
 * model status. All data loaded from backend — nothing hardcoded.
 */

import { fetchCells, fetchHealth, fetchMetrics } from '../api/client'
import { useAsync } from '../hooks/useApi'
import {
  Card, Stat, Badge, EmptyState, ErrorBanner, Skeleton, Callout, SectionHeader, StatusDot,
} from '../components/ui'

export default function Overview() {
  const cells = useAsync(fetchCells)
  const health = useAsync(fetchHealth)
  const metrics = useAsync(fetchMetrics)

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-8">
      <SectionHeader
        title="VoltSense AI"
        description="EV Battery State of Health prediction, degradation simulation and intelligent charging recommendations. NASA PCoE Li-ion dataset."
      />

      {/* System status */}
      <Card title="System Status">
        {health.loading && <Skeleton className="h-20" />}
        {health.error && <ErrorBanner message={health.error} onRetry={health.refetch} />}
        {health.data && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            {[
              { label: 'API', ok: health.data.status !== 'error' },
              { label: 'Database', ok: health.data.db_connected },
              { label: 'SOH Model', ok: health.data.soh_model_loaded },
              { label: 'Simulator', ok: health.data.simulation_ready },
            ].map(({ label, ok }) => (
              <div key={label} className="flex items-center gap-2">
                <StatusDot ok={ok} />
                <span className="text-sm text-slate-600 dark:text-slate-300">{label}</span>
                <Badge text={ok ? 'ready' : 'unavailable'} variant={ok ? 'green' : 'red'} />
              </div>
            ))}
          </div>
        )}
        {!health.data?.soh_model_loaded && !health.loading && (
          <Callout variant="warning" className="mt-3">
            SOH model not loaded. Run: <code className="font-mono text-xs">python -m ml.src.models.cli train</code>
          </Callout>
        )}
      </Card>

      {/* Dataset stats */}
      <Card title="Dataset Statistics" subtitle="NASA PCoE Li-ion Battery Aging Dataset">
        {metrics.loading && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6">
            {[...Array(4)].map((_, i) => <Skeleton key={i} className="h-14" />)}
          </div>
        )}
        {metrics.error && <ErrorBanner message={metrics.error} onRetry={metrics.refetch} />}
        {metrics.data && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6">
            <Stat label="Battery cells" value={metrics.data.n_cells} />
            <Stat label="Total cycles" value={metrics.data.n_cycles_total.toLocaleString()} />
            <Stat label="Predictions" value={metrics.data.n_predictions_total.toLocaleString()} />
            <Stat label="Sim runs" value={metrics.data.n_simulation_runs} />
          </div>
        )}
      </Card>

      {/* Battery cells */}
      <Card title="Registered Battery Cells" subtitle="Source: NASA PCoE LiCoO₂ 18650">
        {cells.loading && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {[...Array(4)].map((_, i) => <Skeleton key={i} className="h-20" />)}
          </div>
        )}
        {cells.error && <ErrorBanner message={cells.error} onRetry={cells.refetch} />}
        {cells.data && cells.data.length === 0 && (
          <EmptyState
            title="No cells found"
            description="Run the ingestion pipeline and seed script to populate cells."
          />
        )}
        {cells.data && cells.data.length > 0 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {cells.data.map((cell) => (
              <div key={cell.cell_id}
                className="rounded-lg border border-border dark:border-border-dark p-4 flex flex-col gap-1 hover:border-brand-400 dark:hover:border-brand-500 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono font-semibold text-slate-900 dark:text-white text-sm">{cell.cell_id}</span>
                  <Badge text={cell.data_source} variant="blue" />
                </div>
                <span className="text-xs text-slate-500 dark:text-slate-400">{cell.chemistry ?? 'LiCoO₂'}</span>
                <span className="text-xs text-slate-400">{cell.n_cycles ?? '—'} cycles recorded</span>
                {cell.nominal_capacity_ah && (
                  <span className="text-xs text-slate-400">{cell.nominal_capacity_ah} Ah nominal</span>
                )}
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Project scope */}
      <Card title="Scope & Methodology">
        <div className="grid sm:grid-cols-2 gap-4 text-sm text-slate-600 dark:text-slate-300">
          <div className="space-y-2">
            <div className="font-medium text-slate-800 dark:text-slate-200">What this project does</div>
            <ul className="space-y-1 text-xs list-disc list-inside text-slate-500 dark:text-slate-400">
              <li>Predicts battery SOH and RUL from cycle features</li>
              <li>Compares GradientBoosting and LSTM models with LOCO validation</li>
              <li>Simulates capacity degradation under configurable conditions</li>
              <li>Recommends charging strategies by estimated cycle life</li>
              <li>Exports models to ONNX for edge inference</li>
            </ul>
          </div>
          <div className="space-y-2">
            <div className="font-medium text-slate-800 dark:text-slate-200">Important limitations</div>
            <ul className="space-y-1 text-xs list-disc list-inside text-slate-500 dark:text-slate-400">
              <li>Results are for individual cells, not EV battery packs</li>
              <li>Dataset: 4 LiCoO₂ cells at ~24 °C laboratory conditions</li>
              <li>Simulation extrapolations are labelled MODEL_EXTRAPOLATION</li>
              <li>Only 4 cells available for LOCO cross-validation</li>
              <li>Not validated for real automotive deployment</li>
            </ul>
          </div>
        </div>
      </Card>
    </div>
  )
}
