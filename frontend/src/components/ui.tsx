import React from 'react'

/**
 * Small shared building blocks for the side panels (Edit, Layers, Audio,
 * Effects, Analyze, Share) so they look and behave the same.
 */

export const Section: React.FC<{
  icon: React.ReactNode
  title: string
  accent?: string
  right?: React.ReactNode
  children: React.ReactNode
}> = ({ icon, title, accent = 'text-ink-300', right, children }) => (
  <div className="border-t border-ink-800 pt-3">
    <h2 className="h-title flex items-center gap-2">
      <span className={`w-6 h-6 rounded-md bg-signal-950 grid place-items-center shrink-0 ${accent === "text-ink-300" ? "text-signal-300" : accent}`}>{icon}</span>
      <span className="flex-1">{title}</span>
      {right}
    </h2>
    {children}
  </div>
)

const ACCENT_CLASS: Record<string, string> = {
  signal: 'accent-signal-500',
  sky: 'accent-ink-500',
  emerald: 'accent-emerald-500',
  violet: 'accent-signal-500',
  fuchsia: 'accent-signal-500',
  amber: 'accent-amber-500',
  rose: 'accent-rose-500',
  cyan: 'accent-signal-500',
}

export const Slider: React.FC<{
  label: string
  value: string
  min: number
  max: number
  step: number
  v: number
  onChange: (v: number) => void
  accent?: string
  onReset?: () => void
}> = ({ label, value, min, max, step, v, onChange, accent = 'signal', onReset }) => (
  <label className="block text-[11px] text-ink-400 mt-2">
    <span className="flex justify-between">
      <span>{label}</span>
      <span
        className={`font-mono text-ink-300 ${onReset ? 'cursor-pointer hover:text-white' : ''}`}
        onDoubleClick={onReset}
        title={onReset ? 'Double-click to reset' : undefined}
      >
        {value}
      </span>
    </span>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={v}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      onDoubleClick={onReset}
      className={`w-full ${ACCENT_CLASS[accent] || ACCENT_CLASS.signal}`}
    />
  </label>
)

// Smallest allowed gap between a start and its paired end value.
const MIN_PAIR_SPAN = 0.1

// Number input with an internal string draft: the raw text stays visible while
// typing (no caret snapping), and the parent is only updated when the parsed
// value is finite, inside [min, max], and respects the paired sibling
// (start ≤ sibling − 0.1 / end ≥ sibling + 0.1).
export const NumberField: React.FC<{
  value: number
  min: number
  max: number
  step?: number
  sibling?: number
  isStart?: boolean
  onChange: (v: number) => void
  className?: string
  title?: string
}> = ({ value, min, max, step = 0.1, sibling, isStart, onChange, className, title }) => {
  const [draft, setDraft] = React.useState<string | null>(null)

  const clampOrdering = (v: number) => {
    let next = v
    if (typeof sibling === 'number' && Number.isFinite(sibling)) {
      next = isStart ? Math.min(next, sibling - MIN_PAIR_SPAN) : Math.max(next, sibling + MIN_PAIR_SPAN)
    }
    return Math.min(max, Math.max(min, next))
  }

  return (
    <input
      type="number"
      min={min}
      max={Number.isFinite(max) ? max : undefined}
      step={step}
      value={draft !== null ? draft : String(Math.round(value * 100) / 100)}
      onChange={(e) => {
        const raw = e.target.value
        setDraft(raw)
        const parsed = parseFloat(raw)
        if (Number.isFinite(parsed) && parsed >= min && parsed <= max) onChange(clampOrdering(parsed))
      }}
      onBlur={() => setDraft(null)}
      className={className ?? 'w-full bg-ink-850 rounded px-1.5 py-1 text-[11px]'}
      title={title}
    />
  )
}

/** Pill button used for presets and choices. */
export const Chip: React.FC<{
  active?: boolean
  onClick: () => void
  children: React.ReactNode
  title?: string
  color?: string
  className?: string
}> = ({ active, onClick, children, title, color = 'bg-signal-600', className = '' }) => (
  <button
    type="button"
    onClick={onClick}
    title={title}
    className={`px-2 py-1 rounded-md text-[10px] font-semibold transition ${
      active ? `${color} text-white shadow` : 'bg-ink-800 text-ink-300 hover:bg-ink-700 hover:text-white'
    } ${className}`}
  >
    {children}
  </button>
)

export const Toggle: React.FC<{
  checked: boolean
  onChange: (v: boolean) => void
  label: React.ReactNode
  hint?: string
}> = ({ checked, onChange, label, hint }) => (
  <label className="flex items-start gap-2 mt-2 cursor-pointer select-none">
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`mt-0.5 w-8 h-4.5 shrink-0 rounded-full relative transition ${checked ? 'bg-signal-500' : 'bg-ink-700'}`}
      style={{ height: 18 }}
    >
      <span
        className={`absolute top-0.5 w-3.5 h-3.5 rounded-full bg-white shadow transition-all ${checked ? 'left-4' : 'left-0.5'}`}
      />
    </button>
    <span className="text-[11px] text-ink-300 leading-snug">
      {label}
      {hint && <span className="block text-[10px] text-ink-500">{hint}</span>}
    </span>
  </label>
)

/** Scrollable left column used by every tool panel. */
export const PanelShell: React.FC<{ children: React.ReactNode; wide?: boolean }> = ({ children, wide }) => (
  <div
    className={`w-full ${wide ? 'md:w-96' : 'md:w-80'} panel-in surface md:border-r flex flex-col h-full shrink-0 overflow-y-auto p-4 gap-4 pb-6`}
  >
    {children}
  </div>
)

export const Empty: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <p className="text-[11px] text-ink-500 mt-2 leading-relaxed">{children}</p>
)

export const btn = {
  primary:
    'rounded-lg cta font-semibold disabled:opacity-50 disabled:shadow-none transition',
  soft: 'rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200 transition disabled:opacity-50',
  ghost: 'rounded-lg text-ink-300 hover:text-ink-50 hover:bg-ink-800 transition',
}
