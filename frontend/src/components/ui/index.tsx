/**
 * Shared UI primitives — no external component library needed.
 */

import React from 'react'
import { clsx } from 'clsx'

// ── Card ─────────────────────────────────────────────────────────────────────

interface CardProps {
  children: React.ReactNode
  className?: string
  title?: string
  subtitle?: string
  badge?: { text: string; variant?: 'info' | 'warn' | 'ok' | 'err' }
}

export function Card({ children, className, title, subtitle, badge }: CardProps) {
  const badgeColors = {
    info: 'bg-blue-100 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300',
    warn: 'bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300',
    ok:   'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300',
    err:  'bg-red-100 text-red-700 dark:bg-red-900/40 dark:text-red-300',
  }
  return (
    <div className={clsx(
      'rounded-xl border border-border dark:border-border-dark',
      'bg-panel dark:bg-panel-dark p-5 shadow-sm',
      className
    )}>
      {(title || badge) && (
        <div className="flex items-start justify-between mb-4 gap-2">
          <div>
            {title && <h3 className="font-semibold text-sm text-slate-900 dark:text-slate-100">{title}</h3>}
            {subtitle && <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">{subtitle}</p>}
          </div>
          {badge && (
            <span className={clsx('text-xs font-medium px-2 py-0.5 rounded-full whitespace-nowrap', badgeColors[badge.variant ?? 'info'])}>
              {badge.text}
            </span>
          )}
        </div>
      )}
      {children}
    </div>
  )
}

// ── Stat tile ─────────────────────────────────────────────────────────────────

export function Stat({ label, value, unit, sub }: { label: string; value: string | number; unit?: string; sub?: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-xs text-slate-500 dark:text-slate-400 uppercase tracking-wide">{label}</span>
      <span className="text-2xl font-bold text-slate-900 dark:text-white font-mono">
        {value}{unit && <span className="text-sm font-normal ml-1 text-slate-500">{unit}</span>}
      </span>
      {sub && <span className="text-xs text-slate-400">{sub}</span>}
    </div>
  )
}

// ── Badge ─────────────────────────────────────────────────────────────────────

type BadgeVariant = 'default' | 'green' | 'amber' | 'red' | 'blue' | 'purple'
const badgeMap: Record<BadgeVariant, string> = {
  default: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300',
  green:   'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300',
  amber:   'bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300',
  red:     'bg-red-100 text-red-700 dark:bg-red-900/40 dark:text-red-300',
  blue:    'bg-blue-100 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300',
  purple:  'bg-purple-100 text-purple-700 dark:bg-purple-900/40 dark:text-purple-300',
}
export function Badge({ text, variant = 'default', className }: { text: string; variant?: BadgeVariant; className?: string }) {
  return (
    <span className={clsx('inline-flex items-center text-xs font-medium px-2 py-0.5 rounded-full', badgeMap[variant], className)}>
      {text}
    </span>
  )
}

// ── Button ─────────────────────────────────────────────────────────────────────

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost'
  size?: 'sm' | 'md'
}
export function Button({ variant = 'primary', size = 'md', className, children, ...props }: ButtonProps) {
  const base = 'inline-flex items-center justify-center gap-1.5 font-medium rounded-lg transition-colors focus:outline-none focus:ring-2 focus:ring-brand-400 disabled:opacity-50 disabled:cursor-not-allowed'
  const sizes = { sm: 'text-xs px-3 py-1.5', md: 'text-sm px-4 py-2' }
  const variants = {
    primary: 'bg-brand-600 text-white hover:bg-brand-700 dark:bg-brand-500 dark:hover:bg-brand-600',
    secondary: 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700',
    ghost: 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800',
  }
  return (
    <button className={clsx(base, sizes[size], variants[variant], className)} {...props}>
      {children}
    </button>
  )
}

// ── Slider ────────────────────────────────────────────────────────────────────

interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step?: number
  unit?: string
  onChange: (v: number) => void
}
export function Slider({ label, value, min, max, step = 1, unit, onChange }: SliderProps) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between text-xs text-slate-500 dark:text-slate-400">
        <span>{label}</span>
        <span className="font-mono font-medium text-slate-900 dark:text-white">{value}{unit}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-slate-200 dark:bg-slate-700 accent-brand-500"
      />
      <div className="flex justify-between text-xs text-slate-400">
        <span>{min}{unit}</span>
        <span>{max}{unit}</span>
      </div>
    </div>
  )
}

// ── Loading skeleton ──────────────────────────────────────────────────────────

export function Skeleton({ className }: { className?: string }) {
  return (
    <div className={clsx(
      'rounded-md bg-slate-200 dark:bg-slate-700 animate-pulse',
      className
    )} />
  )
}

// ── Error banner ──────────────────────────────────────────────────────────────

export function ErrorBanner({ message, onRetry, className }: { message: string; onRetry?: () => void; className?: string }) {
  return (
    <div className={clsx('rounded-lg border border-red-200 bg-red-50 dark:border-red-800 dark:bg-red-950/30 p-4 flex items-start gap-3', className)}>
      <span className="text-red-500 mt-0.5">⚠</span>
      <div className="flex-1 min-w-0">
        <p className="text-sm text-red-700 dark:text-red-400">{message}</p>
      </div>
      {onRetry && (
        <Button variant="ghost" size="sm" onClick={onRetry} className="text-red-600 hover:bg-red-100 dark:text-red-400">
          Retry
        </Button>
      )}
    </div>
  )
}

// ── Empty state ───────────────────────────────────────────────────────────────

export function EmptyState({ title, description }: { title: string; description?: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-12 text-center gap-2">
      <div className="text-4xl opacity-30">🔋</div>
      <p className="text-sm font-medium text-slate-600 dark:text-slate-400">{title}</p>
      {description && <p className="text-xs text-slate-400 dark:text-slate-500 max-w-sm">{description}</p>}
    </div>
  )
}

// ── Status dot ────────────────────────────────────────────────────────────────

export function StatusDot({ ok }: { ok: boolean }) {
  return (
    <span className={clsx(
      'inline-block w-2 h-2 rounded-full',
      ok ? 'bg-emerald-500' : 'bg-red-500'
    )} />
  )
}

// ── Section header ────────────────────────────────────────────────────────────

export function SectionHeader({ title, description }: { title: string; description?: string }) {
  return (
    <div className="mb-6">
      <h2 className="text-xl font-semibold text-slate-900 dark:text-white">{title}</h2>
      {description && <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">{description}</p>}
    </div>
  )
}

// ── Callout ───────────────────────────────────────────────────────────────────

type CalloutVariant = 'info' | 'warning' | 'note'
export function Callout({ variant = 'info', children, className }: { variant?: CalloutVariant; children: React.ReactNode; className?: string }) {
  const styles: Record<CalloutVariant, string> = {
    info: 'border-blue-200 bg-blue-50 text-blue-800 dark:border-blue-800 dark:bg-blue-950/30 dark:text-blue-300',
    warning: 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-300',
    note: 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800/50 dark:text-slate-300',
  }
  return (
    <div className={clsx('rounded-lg border p-4 text-sm', styles[variant], className)}>
      {children}
    </div>
  )
}
