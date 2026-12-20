/**
 * PAGE 5 — Model Health
 * Shows model availability, run history, and known limitations.
 * Never displays fabricated model-health metrics.
 */

import { fetchHealth, fetchMetrics, fetchRuns } from '../api/client'
import { useAsync } from '../hooks/useApi'
import { LOCO_METRICS, VALIDATION_CAVEATS } from '../data/validationMetrics'
import {
  Card, Stat, Badge, EmptyState, ErrorBanner, Skeleton,
  Callout, SectionHeader, StatusDot,
} from '../components/ui'

export default function ModelHealth() {
  const health = useAsync(fetchHealth)
  const metrics = useAsync(fetchMetrics)
  const runs = useAsync(() => fetchRuns(10))

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <SectionHeader
        title="Model Health"
        description="Model availability, experiment metadata, and simulation history."
      />

      <Callout variant="note">
        The table below shows <strong>measured LOCO validation metrics</strong> from the last training run
        (docs/model_comparison.csv) — distinct from live API health above. RUL metrics cover only the two
        labelled cells (B0005, B0006); B0007/B0018 are censored.
      </Callout>

      {/* LOCO validation results */}
      <Card title="LOCO Validation Results" subtitle="Leave-one-cell-out — measured, not live">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-xs text-slate-500 dark:text-slate-400 border-b border-border dark:border-border-dark">
                <th className="text-left pb-2 pr-4">Model</th>
                <th className="text-left pb-2 pr-4">Target</th>
                <th className="text-right pb-2 pr-4">Folds</th>
                <th className="text-right pb-2 pr-4">Mean MAE</th>
                <th className="text-right pb-2">Mean RMSE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border dark:divide-border-dark">
              {LOCO_METRICS.map(m => (
                <tr key={m.model}>
                  <td className="py-2 pr-4 font-medium text-slate-800 dark:text-slate-200">{m.model}</td>
                  <td className="py-2 pr-4"><Badge text={m.target.toUpperCase()} variant={m.target === 'soh' ? 'blue' : 'amber'} /></td>
                  <td className="py-2 pr-4 text-right font-mono">{m.nFolds}</td>
                  <td className="py-2 pr-4 text-right font-mono">{m.meanMae.toFixed(2)} {m.unit}</td>
                  <td className="py-2 text-right font-mono">{m.meanRmse.toFixed(2)} {m.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <ul className="mt-4 space-y-1.5">
          {VALIDATION_CAVEATS.map((c, i) => (
            <li key={i} className="flex gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span className="text-amber-500 mt-0.5 shrink-0">⚠</span>{c}
            </li>
          ))}
        </ul>
      </Card>

      {/* Model availability */}
      <Card title="Model Availability">
        {health.loading && <Skeleton className="h-24" />}
        {health.error && <ErrorBanner message={health.error} onRetry={health.refetch} />}
        {health.data && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {[
              { name: 'SOH Model (GradientBoosting/XGBoost)', ok: health.data.soh_model_loaded, cmd: 'python -m ml.src.models.cli train' },
              { name: 'RUL Model', ok: health.data.rul_model_loaded, cmd: 'python -m ml.src.models.cli train' },
              { name: 'Degradation Simulator', ok: health.data.simulation_ready, cmd: 'always available' },
              { name: 'Database', ok: health.data.db_connected, cmd: 'docker compose up postgres' },
            ].map(({ name, ok, cmd }) => (
              <div key={name} className="flex items-start gap-3 p-3 rounded-lg border border-border dark:border-border-dark">
                <StatusDot ok={ok} />
                <div>
                  <div className="text-sm font-medium text-slate-800 dark:text-slate-100">{name}</div>
                  {!ok && (
                    <div className="text-xs text-slate-400 mt-0.5 font-mono">{cmd}</div>
                  )}
                  <Badge text={ok ? 'ready' : 'unavailable'} variant={ok ? 'green' : 'red'} />
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Evaluation methodology */}
      <Card title="Evaluation Methodology">
        <div className="space-y-3 text-sm text-slate-600 dark:text-slate-300">
          <div className="grid sm:grid-cols-2 gap-4">
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-200 mb-1">Validation strategy</div>
              <p className="text-xs text-slate-500">Leave-One-Cell-Out (LOCO) — one cell held out per fold. Never random cycle-level splits (PROJECT_RULE 4).</p>
            </div>
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-200 mb-1">SOH metrics</div>
              <p className="text-xs text-slate-500">MAE, RMSE, MAPE (denominator guard: exclude SOH &lt; 1%).</p>
            </div>
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-200 mb-1">RUL metrics</div>
              <p className="text-xs text-slate-500">MAE, RMSE, Relative Accuracy. Only for cells that reached EOL — no fabricated RUL labels.</p>
            </div>
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-200 mb-1">Model comparison</div>
              <p className="text-xs text-slate-500">Persistence baseline, Linear Extrapolation, GradientBoosting, LSTM compared under identical LOCO conditions.</p>
            </div>
          </div>
        </div>
      </Card>

      {/* Experiment info */}
      <Card title="MLflow Experiment Tracking">
        <div className="text-sm text-slate-600 dark:text-slate-300 space-y-2">
          <p>Experiments are tracked via MLflow at <code className="font-mono text-xs bg-slate-100 dark:bg-slate-800 px-1 rounded">mlruns/</code> (local filesystem).</p>
          <p className="text-xs text-slate-500">Run the MLflow UI with:</p>
          <code className="block text-xs font-mono bg-slate-100 dark:bg-slate-800 px-3 py-2 rounded">mlflow ui --backend-store-uri mlruns</code>
          <p className="text-xs text-slate-400">Then open http://localhost:5000. Experiment: <strong>voltsense-battery-health</strong></p>
        </div>
      </Card>

      {/* ONNX benchmark */}
      <Card title="ONNX Edge Inference">
        <div className="text-sm text-slate-600 dark:text-slate-300 space-y-2">
          <Callout variant="note">
            ONNX export and benchmarking is a software-level demonstration only. Not a real ECU or BMS benchmark.
            CPU latency values are Python-measured, not embedded MCU measurements.
          </Callout>
          <p className="text-xs mt-2">Run after training:</p>
          <code className="block text-xs font-mono bg-slate-100 dark:bg-slate-800 px-3 py-2 rounded">
            python -m ml.src.models.cli export-onnx<br/>
            python -m ml.src.models.cli benchmark
          </code>
          <p className="text-xs text-slate-400">Results saved to <code className="font-mono">docs/edge_benchmark.md</code></p>
        </div>
      </Card>

      {/* Activity */}
      <Card title="Recent Simulation Runs" subtitle="From database">
        {runs.loading && <Skeleton className="h-32" />}
        {runs.error && <ErrorBanner message={runs.error} onRetry={runs.refetch} />}
        {runs.data && runs.data.length === 0 && (
          <EmptyState title="No simulation runs yet" description="Use the Simulator page to run simulations." />
        )}
        {runs.data && runs.data.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-400 border-b border-border dark:border-border-dark">
                  <th className="text-left pb-2 pr-4">ID</th>
                  <th className="text-left pb-2 pr-4">Name</th>
                  <th className="text-right pb-2 pr-4">Cycles</th>
                  <th className="text-right pb-2">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border dark:divide-border-dark">
                {runs.data.map(r => (
                  <tr key={r.id}>
                    <td className="py-1.5 pr-4 font-mono text-slate-500">{r.id}</td>
                    <td className="py-1.5 pr-4 font-mono">{r.run_name}</td>
                    <td className="py-1.5 pr-4 text-right">{r.n_cycles_simulated ?? '—'}</td>
                    <td className="py-1.5 text-right text-slate-400">{new Date(r.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}
