/**
 * PAGE 6 — About & Limitations
 */

import { Card, Callout, SectionHeader, Badge } from '../components/ui'

export default function About() {
  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <SectionHeader
        title="About VoltSense AI"
        description="Battery health intelligence for EVs — SOH/RUL prediction, degradation simulation and charging recommendations."
      />

      <Card title="Project Objective">
        <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
          VoltSense AI predicts the State of Health (SOH) and Remaining Useful Life (RUL) of lithium-ion
          battery cells using machine learning, simulates capacity degradation under configurable operating
          conditions using a semi-empirical model, and recommends intelligent charging strategies to extend
          battery life.
        </p>
        <p className="mt-3 text-xs text-slate-400 dark:text-slate-500">
          Built for the KPIT Sparkle engineering program.
        </p>
      </Card>

      <Card title="Dataset">
        <div className="space-y-2 text-sm text-slate-600 dark:text-slate-300">
          <p><strong>Name:</strong> NASA PCoE Li-ion Battery Aging Dataset</p>
          <p><strong>Cells used:</strong> B0005, B0006, B0007, B0018</p>
          <p><strong>Chemistry:</strong> LiCoO₂ 18650, 2.0 Ah nominal</p>
          <p><strong>Cycling conditions:</strong> Constant-current, ~24 °C ambient, 2.7–4.2 V</p>
          <p><strong>Source:</strong> <a href="https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/" target="_blank" rel="noopener" className="text-brand-600 dark:text-brand-400 underline">NASA Ames Prognostics Data Repository</a></p>
          <p className="text-xs text-slate-400 mt-1">
            Saha, B. and Goebel, K. (2007). &ldquo;Battery Data Set&rdquo;, NASA Ames Prognostics Data Repository.
          </p>
        </div>
      </Card>

      <Card title="AI Methodology">
        <div className="grid sm:grid-cols-2 gap-4 text-sm text-slate-600 dark:text-slate-300">
          <div>
            <div className="font-medium mb-1">SOH Definition</div>
            <code className="text-xs bg-slate-100 dark:bg-slate-800 px-2 py-1 rounded block">SOH = (Q_current / Q_initial) × 100%</code>
            <p className="text-xs text-slate-400 mt-1">Q_initial = mean of first 3 discharge capacities</p>
          </div>
          <div>
            <div className="font-medium mb-1">EOL Threshold</div>
            <p className="text-xs">70% SOH (configurable). Cells that never reach EOL have <Badge text="CENSORED" variant="amber" /> RUL — no labels fabricated.</p>
          </div>
          <div>
            <div className="font-medium mb-1">Validation</div>
            <p className="text-xs">Leave-One-Cell-Out (LOCO). Individual cycles never split across train/test. No random cycle-level splits.</p>
          </div>
          <div>
            <div className="font-medium mb-1">Models compared</div>
            <ul className="text-xs space-y-0.5 list-disc list-inside">
              <li>Persistence baseline</li>
              <li>Linear extrapolation baseline</li>
              <li>GradientBoosting (XGBoost / sklearn)</li>
              <li>2-layer LSTM (sequential)</li>
            </ul>
          </div>
        </div>
      </Card>

      <Card title="Simulation Methodology">
        <div className="text-sm text-slate-600 dark:text-slate-300 space-y-3">
          <p>Semi-empirical Arrhenius + power-law capacity fade model:</p>
          <code className="block text-xs font-mono bg-slate-100 dark:bg-slate-800 p-3 rounded whitespace-pre">
{`ΔQ_cycle = A · exp(−Ea/R · (1/T − 1/T_ref))
           · (C_charge / C_ref)^α
           · (DoD / DoD_ref)^β
           · (1 + γ · max(0, (V_upper − 4.1) × 10))`}
          </code>
          <p className="text-xs text-slate-500">Parameters {'{A, Ea/R, α, β, γ}'} calibrated via scipy.optimize against B0005/B0006/B0007 capacity curves.</p>
        </div>
      </Card>

      <Card title="Scope & Limitations">
        <Callout variant="warning">
          All predictions represent <strong>individual battery cell laboratory behaviour</strong>, not validated EV battery pack performance.
        </Callout>
        <ul className="mt-4 space-y-2 text-sm text-slate-600 dark:text-slate-300">
          {[
            'Only 4 independent cells from one dataset (NASA PCoE). LOCO estimates have high fold-to-fold variance.',
            'RUL model trained on only two labelled cells (B0005, B0006) — B0007/B0018 never reached EOL and are censored.',
            'RUL leave-one-cell-out validation has only 2 folds — weak generalisation evidence.',
            'Under LOCO evaluation, the SOH GradientBoosting model underperforms the persistence baseline (MAE 3.02% vs 0.60%).',
            'Predictions from incomplete feature inputs are less reliable — missing features are median-imputed and flagged via feature_quality.',
            'Single chemistry (LiCoO₂) and form factor (18650). Results do not transfer to NMC, LFP, or pouch cells.',
            'Laboratory conditions only — constant-current cycling at room temperature. Real-world drive cycles not represented.',
            'Simulation extrapolations outside calibration conditions (24°C, 0.5C charge, 2C discharge) are labelled MODEL_EXTRAPOLATION.',
            'RUL models only cover cells that reached EOL within observed data. Censored cells have no RUL labels.',
            'ONNX deployment is a software-level demonstration. Not a real automotive ECU or BMS benchmark.',
            'No calendar ageing modelled. No lithium plating at low temperature or high C-rate.',
          ].map((item, i) => (
            <li key={i} className="flex gap-2 text-xs">
              <span className="text-amber-500 mt-0.5 shrink-0">⚠</span>
              {item}
            </li>
          ))}
        </ul>
      </Card>

      <Card title="Technology Stack">
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          {[
            ['Python 3.11', 'Runtime'],
            ['scikit-learn / XGBoost', 'ML (tree models)'],
            ['PyTorch', 'LSTM deep learning'],
            ['scipy.optimize', 'Sim calibration'],
            ['FastAPI', 'REST backend'],
            ['PostgreSQL', 'Persistence'],
            ['SQLAlchemy + Alembic', 'ORM + migrations'],
            ['MLflow', 'Experiment tracking'],
            ['ONNX Runtime', 'Edge inference'],
            ['React + Vite', 'Frontend'],
            ['Tailwind CSS', 'Styling'],
            ['Recharts', 'Visualisation'],
            ['Docker Compose', 'Deployment'],
            ['GitHub Actions', 'CI/CD'],
          ].map(([name, role]) => (
            <div key={name} className="text-xs rounded border border-border dark:border-border-dark p-2">
              <div className="font-medium text-slate-800 dark:text-slate-200">{name}</div>
              <div className="text-slate-400">{role}</div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}
