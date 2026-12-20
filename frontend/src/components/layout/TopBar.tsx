import { useEffect, useState } from 'react'
import { fetchHealth } from '../../api/client'
import { StatusDot } from '../ui'
import type { HealthResponse } from '../../types/api'

export function TopBar({ title }: { title: string }) {
  const [health, setHealth] = useState<HealthResponse | null>(null)

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const apiOk = health?.status === 'ok' || health?.status === 'degraded'

  return (
    <header className="h-14 px-6 flex items-center justify-between border-b border-border dark:border-border-dark bg-white dark:bg-surface-dark shrink-0">
      <h1 className="font-semibold text-slate-800 dark:text-slate-100 text-sm">{title}</h1>
      <div className="flex items-center gap-4 text-xs text-slate-500 dark:text-slate-400">
        <div className="flex items-center gap-1.5">
          <StatusDot ok={apiOk} />
          <span>{apiOk ? 'API connected' : 'API unavailable'}</span>
        </div>
        {health && (
          <div className="flex items-center gap-1.5">
            <StatusDot ok={health.soh_model_loaded} />
            <span>SOH model</span>
          </div>
        )}
        {health && (
          <div className="flex items-center gap-1.5">
            <StatusDot ok={health.simulation_ready} />
            <span>Simulator</span>
          </div>
        )}
      </div>
    </header>
  )
}
