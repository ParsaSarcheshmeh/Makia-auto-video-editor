import React from 'react'
import { AlertTriangle, Loader2 } from 'lucide-react'
import { stageLabel } from '../../lib/ai'
import type { AiJobState } from '../../lib/ai'

/** A bordered group used by the AI panels. */
export const Card: React.FC<{ title?: React.ReactNode; right?: React.ReactNode; children: React.ReactNode; className?: string }> = ({
  title, right, children, className = '',
}) => (
  <section className={`tile rounded-2xl p-4 min-w-0 ${className}`}>
    {title && (
      // On a narrow screen the title keeps its own line when the badges beside it do not fit, instead of the two overlapping.
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 mb-3">
        <h3 className="h-title min-w-0 flex items-center gap-2 mr-auto">{title}</h3>
        {right && <div className="min-w-0 max-w-full">{right}</div>}
      </div>
    )}
    {children}
  </section>
)

export const Badge: React.FC<{ tone?: 'ink' | 'emerald' | 'amber' | 'rose' | 'sky' | 'signal' | 'violet'; children: React.ReactNode; title?: string; wrap?: boolean }> = ({
  tone = 'ink', children, title, wrap = false,
}) => {
  const tones: Record<string, string> = {
    ink: 'bg-ink-800 text-ink-300', emerald: 'bg-emerald-500/15 text-emerald-300', amber: 'bg-amber-500/15 text-amber-300',
    rose: 'bg-rose-500/15 text-rose-300', sky: 'bg-sky-500/15 text-sky-300', signal: 'bg-signal-500/20 text-signal-300',
    violet: 'bg-violet-500/15 text-violet-300',
  }
  // `wrap`: a long label (a model's full name) may continue on a second line instead of running out of its box.
  return <span title={title} className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-semibold ${wrap ? 'max-w-full whitespace-normal break-words text-left' : 'whitespace-nowrap'} ${tones[tone]}`}>{children}</span>
}

export const Bar: React.FC<{ percent: number; tone?: string }> = ({ percent, tone = 'bg-signal-500' }) => (
  <div className="h-1.5 rounded-full bg-ink-800 overflow-hidden">
    <div className={`h-full ${tone} transition-all duration-500`} style={{ width: `${Math.max(2, Math.min(100, percent))}%` }} />
  </div>
)

/** Progress line for a running AI job, or its error. */
export const JobStatus: React.FC<{ job: AiJobState; onDismiss?: () => void }> = ({ job, onDismiss }) => {
  if (job.error) {
    return (
      <div className="mt-2 flex gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-[11px] text-rose-200" role="alert">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
        <span className="flex-1 min-w-0 break-words whitespace-pre-wrap">{job.error}</span>
        {onDismiss && <button onClick={onDismiss} className="text-rose-300 hover:text-white shrink-0" aria-label="Dismiss">×</button>}
      </div>
    )
  }
  if (!job.running) return null
  return (
    <div className="mt-2" aria-live="polite">
      <div className="flex items-center gap-1.5 text-[11px] text-ink-300 mb-1">
        <Loader2 className="w-3 h-3 animate-spin text-signal-400" />
        <span className="flex-1">{stageLabel(job.stage)}…</span>
        <span className="font-mono text-ink-400">{Math.round(job.percent)}%{job.eta ? ` · ~${Math.max(1, Math.round(job.eta))}s left` : ''}</span>
      </div>
      <Bar percent={job.percent} />
    </div>
  )
}

export const Field: React.FC<{ label: string; hint?: string; children: React.ReactNode }> = ({ label, hint, children }) => (
  <label className="block text-[11px] text-ink-400 min-w-0">
    <span className="block mb-1">{label}</span>
    {children}
    {hint && <span className="block mt-1 text-[10px] text-ink-500">{hint}</span>}
  </label>
)

export const inputCls = 'w-full min-w-0 bg-ink-950 border border-ink-700 rounded-lg px-2.5 py-1.5 text-xs text-ink-100 placeholder:text-ink-500 focus:border-signal-500 focus:outline-none'
export const selectCls = inputCls
