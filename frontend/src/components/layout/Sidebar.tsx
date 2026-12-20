import { NavLink } from 'react-router-dom'
import { clsx } from 'clsx'

const NAV_ITEMS = [
  { to: '/',           label: 'Overview',         icon: '⬡' },
  { to: '/explorer',   label: 'Battery Explorer',  icon: '🔋' },
  { to: '/simulator',  label: 'Simulator',          icon: '📈' },
  { to: '/recommend',  label: 'Charging Advice',   icon: '⚡' },
  { to: '/model',      label: 'Model Health',      icon: '🧠' },
  { to: '/about',      label: 'About & Limits',    icon: 'ℹ' },
]

interface SidebarProps {
  darkMode: boolean
  onToggleDark: () => void
}

export function Sidebar({ darkMode, onToggleDark }: SidebarProps) {
  return (
    <aside className="w-56 shrink-0 flex flex-col h-full border-r border-border dark:border-border-dark bg-white dark:bg-surface-dark">
      {/* Logo */}
      <div className="px-5 py-5 border-b border-border dark:border-border-dark">
        <div className="flex items-center gap-2">
          <span className="text-2xl">⚡</span>
          <div>
            <div className="font-bold text-brand-600 dark:text-brand-400 text-sm leading-tight">VoltSense AI</div>
            <div className="text-xs text-slate-400">Battery Intelligence</div>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 flex flex-col gap-0.5 overflow-y-auto">
        {NAV_ITEMS.map(({ to, label, icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => clsx(
              'flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-colors',
              isActive
                ? 'bg-brand-50 text-brand-700 dark:bg-brand-950 dark:text-brand-300 font-medium'
                : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
            )}
          >
            <span className="text-base w-5 text-center">{icon}</span>
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-3 py-4 border-t border-border dark:border-border-dark flex flex-col gap-2">
        <button
          onClick={onToggleDark}
          className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors w-full"
        >
          <span>{darkMode ? '☀' : '🌙'}</span>
          {darkMode ? 'Light mode' : 'Dark mode'}
        </button>
        <div className="px-3 text-xs text-slate-400 dark:text-slate-600">
          VoltSense AI
        </div>
      </div>
    </aside>
  )
}
