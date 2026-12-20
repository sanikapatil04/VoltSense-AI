import { useState, useEffect } from 'react'
import { Routes, Route, useLocation } from 'react-router-dom'
import { Sidebar } from './components/layout/Sidebar'
import { TopBar } from './components/layout/TopBar'
import Overview from './pages/Overview'
import BatteryExplorer from './pages/BatteryExplorer'
import Simulator from './pages/Simulator'
import Recommendation from './pages/Recommendation'
import ModelHealth from './pages/ModelHealth'
import About from './pages/About'

const PAGE_TITLES: Record<string, string> = {
  '/':           'Overview',
  '/explorer':   'Battery Explorer',
  '/simulator':  'Degradation Simulator',
  '/recommend':  'Charging Recommendations',
  '/model':      'Model Health',
  '/about':      'About & Limitations',
}

export default function App() {
  const location = useLocation()
  const [darkMode, setDarkMode] = useState(() => {
    return localStorage.getItem('vs-dark') === 'true' ||
      window.matchMedia('(prefers-color-scheme: dark)').matches
  })

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
    localStorage.setItem('vs-dark', String(darkMode))
  }, [darkMode])

  const title = PAGE_TITLES[location.pathname] ?? 'VoltSense AI'

  return (
    <div className="flex h-screen bg-surface dark:bg-surface-dark text-slate-900 dark:text-slate-100 overflow-hidden">
      <Sidebar darkMode={darkMode} onToggleDark={() => setDarkMode(d => !d)} />
      <div className="flex-1 flex flex-col min-w-0">
        <TopBar title={title} />
        <main className="flex-1 overflow-y-auto">
          <Routes>
            <Route path="/"           element={<Overview />} />
            <Route path="/explorer"   element={<BatteryExplorer />} />
            <Route path="/simulator"  element={<Simulator />} />
            <Route path="/recommend"  element={<Recommendation />} />
            <Route path="/model"      element={<ModelHealth />} />
            <Route path="/about"      element={<About />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}
