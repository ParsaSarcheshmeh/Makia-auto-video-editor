import React from 'react'
import { AlertTriangle, ChevronDown, ChevronRight, Loader2 } from 'lucide-react'
import type { TaskState } from '../../lib/manual'
import { Bar } from '../AI/aiUi'

/** A titled group in a Studio panel. `open`/`onToggle` make it collapsible. */
export const Block: React.FC<{
  icon?: React.ReactNode
  title: string
  hint?: string
  right?: React.ReactNode
  open?: boolean
  onToggle?: () => void
  children: React.ReactNode
}> = ({ icon, title, hint, right, open = true, onToggle, children }) => (
  <section className="tile rounded-2xl">
    <div className={`flex items-center gap-2 px-3 py-2.5 ${onToggle ? 'cursor-pointer select-none' : ''}`} onClick={onToggle} role={onToggle ? 'button' : undefined} aria-expanded={onToggle ? open : undefined}>
      {icon && <span className="w-6 h-6 rounded-md bg-signal-950 text-signal-300 grid place-items-center shrink-0">{icon}</span>}
      <div className="flex-1 min-w-0">
        <h3 className="text-[13px] font-semibold text-ink-50 leading-tight">{title}</h3>
        {hint && <p className="text-[10px] text-ink-500 leading-snug mt-0.5">{hint}</p>}
      </div>
      {right}
      {onToggle && (open ? <ChevronDown className="w-4 h-4 text-ink-500" /> : <ChevronRight className="w-4 h-4 text-ink-500" />)}
    </div>
    {open && <div className="px-3 pb-3 space-y-2.5">{children}</div>}
  </section>
)

/** Progress line for a running manual task (its own message), or its error. */
export const TaskLine: React.FC<{ task: TaskState; onDismiss?: () => void }> = ({ task, onDismiss }) => {
  if (task.error) {
    return (
      <div className="flex gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-[11px] text-rose-200" role="alert">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
        <span className="flex-1 min-w-0 break-words whitespace-pre-wrap">{task.error}</span>
        {onDismiss && <button onClick={onDismiss} className="text-rose-300 hover:text-white shrink-0" aria-label="Dismiss">×</button>}
      </div>
    )
  }
  if (!task.running) return null
  return (
    <div aria-live="polite">
      <div className="flex items-center gap-1.5 text-[11px] text-ink-300 mb-1">
        <Loader2 className="w-3 h-3 animate-spin text-signal-400 shrink-0" />
        <span className="flex-1 min-w-0 truncate">{task.message || 'working'}…</span>
        <span className="font-mono text-ink-400">{Math.round(task.percent)}%</span>
      </div>
      <Bar percent={task.percent} />
    </div>
  )
}

export const Seg: React.FC<{ options: { id: string; label: string; title?: string }[]; value: string; onChange: (id: string) => void; tone?: string }> = ({ options, value, onChange, tone = 'bg-signal-600' }) => (
  <div className="flex flex-wrap gap-1">
    {options.map((o) => (
      <button
        key={o.id}
        type="button"
        title={o.title}
        onClick={() => onChange(o.id)}
        className={`px-2 py-1 rounded-md text-[10px] font-semibold transition ${value === o.id ? `${tone} text-white shadow` : 'bg-ink-800 text-ink-300 hover:bg-ink-700 hover:text-white'}`}
      >
        {o.label}
      </button>
    ))}
  </div>
)

export const ColorField: React.FC<{ label: string; value: string | null | undefined; onChange: (hex: string) => void; fallback?: string }> = ({ label, value, onChange, fallback = '#ffffff' }) => (
  <label className="flex items-center justify-between gap-2 text-[11px] text-ink-400">
    <span className="truncate">{label}</span>
    <input
      type="color"
      value={/^#[0-9a-fA-F]{6}$/.test(value || '') ? (value as string).toLowerCase() : fallback}
      onChange={(e) => onChange(e.target.value.toUpperCase())}
      className="w-9 h-6 rounded bg-transparent border border-ink-700 cursor-pointer shrink-0"
    />
  </label>
)

export const fmtTime = (t: number) => {
  const m = Math.floor(t / 60)
  const s = t - m * 60
  return `${m}:${s.toFixed(1).padStart(4, '0')}`
}

export const scoreTone = (score: number) => (score >= 0.8 ? 'emerald' : score >= 0.6 ? 'amber' : 'rose') as 'emerald' | 'amber' | 'rose'
