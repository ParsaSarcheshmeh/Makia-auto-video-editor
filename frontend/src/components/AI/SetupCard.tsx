import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle, CheckCircle2, Circle, Download, Hammer, Loader2, Rocket, Square } from 'lucide-react'
import type { SetupItem, SetupPlan } from '../../lib/ai'
import { getJSON, postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Bar, Card } from './aiUi'

const size = (gb: number) => (gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.max(1, Math.round(gb * 1000))} MB`)
const running = (i: SetupItem) => !!i.download && ['queued', 'running', 'installing'].includes(i.download.state)

// Extras ticked by default: small, and what most people use. Pictures and music are large, so they wait to be chosen.
const DEFAULT_EXTRAS = new Set(['subject-models', 'voice-models', 'realesrgan-ncnn'])

interface Props {
  /** Language spoken in the user's videos: Persian adds the Persian speech model to the essentials. */
  language: string
  owner: boolean
  /** Called when everything essential is installed (the welcome window closes itself then). */
  onReady?: () => void
  /** Show only what is missing (the welcome window), instead of the full list with ticks (AI Models tab). */
  compact?: boolean
}

/**
 * "Set up the studio": what this computer still needs, fetched with one press.
 *
 * The server decides what fits this computer (backend/ai/setup.py): the AI engine build for the graphics card, a thinking
 * model sized for its memory, a speech model for the language, ffmpeg only when the system's cannot draw subtitles. Pressing
 * the button queues the essentials (and any ticked extras); they are fetched one after another, and things that have to be
 * built here (music engines, the umm detector) show their steps and their last log lines.
 */
export const SetupCard: React.FC<Props> = ({ language, owner, onReady, compact }) => {
  const [plan, setPlan] = useState<SetupPlan | null>(null)
  const [picked, setPicked] = useState<Set<string>>(DEFAULT_EXTRAS)
  const [starting, setStarting] = useState(false)

  const load = useCallback(async () => {
    try {
      setPlan(await getJSON<SetupPlan>(`/api/setup/plan?language=${encodeURIComponent(language)}`))
    } catch {
      /* the server may be restarting; the next poll tries again */
    }
  }, [language])

  useEffect(() => {
    void load()
  }, [load])

  const busy = !!plan?.busy
  useEffect(() => {
    const timer = window.setInterval(() => void load(), busy ? 1500 : 15000)
    return () => window.clearInterval(timer)
  }, [busy, load])

  const ready = !!plan?.ready
  useEffect(() => {
    if (ready) onReady?.()
  }, [ready, onReady])

  const missingEssentials = useMemo(() => (plan?.essentials || []).filter((i) => !i.installed), [plan])
  const chosenExtras = useMemo(() => (plan?.extras || []).filter((i) => !i.installed && picked.has(i.id)), [plan, picked])
  const total = [...missingEssentials, ...chosenExtras].reduce((sum, i) => sum + i.missing_gb, 0)

  const start = async (items: SetupItem[]) => {
    if (!items.length) return
    setStarting(true)
    try {
      await postJSON('/api/setup/install', { ids: items.map((i) => i.id) })
      await load()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not start')
    } finally {
      setStarting(false)
    }
  }

  const stop = async () => {
    await postJSON('/api/setup/stop', {}).catch(() => undefined)
    await load()
  }

  if (!plan) {
    return <Card title={<><Rocket className="w-4 h-4 text-signal-400" /> Set up the studio</>}><div className="flex items-center gap-2 text-[12px] text-ink-400"><Loader2 className="w-3.5 h-3.5 animate-spin" /> Looking at this computer…</div></Card>
  }

  const row = (i: SetupItem, tick: boolean) => {
    const dl = i.download
    const active = running(i)
    return (
      <li key={i.id} className="flex items-start gap-2.5 py-2 border-t border-ink-800/80 first:border-t-0">
        {tick && !i.installed && !active && !i.queued ? (
          <input type="checkbox" className="mt-1 accent-signal-500" checked={picked.has(i.id)} aria-label={`Include ${i.name}`}
            onChange={(e) => setPicked((s) => { const n = new Set(s); if (e.target.checked) n.add(i.id); else n.delete(i.id); return n })} />
        ) : i.installed ? <CheckCircle2 className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
          : active ? <Loader2 className="w-4 h-4 text-sky-400 animate-spin mt-0.5 shrink-0" />
          : i.failed ? <AlertTriangle className="w-4 h-4 text-rose-400 mt-0.5 shrink-0" />
          : <Circle className={`w-4 h-4 mt-0.5 shrink-0 ${i.queued ? 'text-sky-400' : 'text-ink-600'}`} />}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[12px] text-ink-100 font-medium">{i.name}</span>
            {i.build && !i.installed && <span className="inline-flex items-center gap-0.5 text-[9px] text-amber-300"><Hammer className="w-2.5 h-2.5" /> built here</span>}
            <span className="ml-auto text-[10px] font-mono text-ink-500 shrink-0">{i.installed ? 'ready' : i.queued && !active ? 'waiting' : size(i.missing_gb)}</span>
          </div>
          <div className="text-[10px] text-ink-500 leading-snug">{i.why}</div>
          {active && dl && (
            <div className="mt-1.5">
              <div className="flex justify-between text-[10px] text-ink-400 mb-0.5 gap-2">
                <span className="truncate">{dl.build ? dl.message : dl.state === 'installing' ? 'unpacking' : `${size(dl.done_bytes / 1e9)} of ${size(dl.total_bytes / 1e9)}`}</span>
                <span>{Math.round(dl.percent)}%</span>
              </div>
              <Bar percent={Math.max(3, dl.percent)} tone="bg-sky-500" />
              {dl.build && dl.log && dl.log.length > 0 && <div className="mt-1 text-[9px] font-mono text-ink-600 truncate">{dl.log[dl.log.length - 1]}</div>}
            </div>
          )}
          {i.failed && !active && <div className="mt-1 text-[10px] text-rose-300 break-words">{i.failed}</div>}
          {i.build && !i.installed && i.needs.length > 0 && !i.failed && <div className="mt-1 text-[10px] text-amber-300">Needs {i.needs.join(', ')} on this computer first.</div>}
        </div>
      </li>
    )
  }

  const m = plan.machine
  return (
    <Card title={<><Rocket className="w-4 h-4 text-signal-400" /> {plan.ready ? 'The studio is set up' : 'Set up the studio'}</>}
      right={busy ? <button onClick={() => void stop()} className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200"><Square className="w-3 h-3" /> Stop</button> : undefined}>
      <p className="text-[11px] text-ink-400 leading-relaxed mb-2">
        {m.gpu ? `Chosen for your ${m.gpu} (${m.vram_gb} GB)` : 'No graphics card was found, so everything is chosen to run on the processor'}
        {' '}and for {language === 'fa' ? 'Persian' : 'your language'}. {m.disk_free_gb} GB free on disk. Downloads resume if the connection drops.
      </p>
      <div className="eyebrow mt-2">Needed</div>
      <ul>{(compact ? plan.essentials.filter((i) => !i.installed) : plan.essentials).map((i) => row(i, false))}</ul>
      {!compact && (
        <>
          <div className="eyebrow mt-3">Extras <span className="normal-case font-normal">— tick what you want</span></div>
          <ul>{plan.extras.map((i) => row(i, true))}</ul>
        </>
      )}
      {owner ? (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          {missingEssentials.length + chosenExtras.length > 0 && (
            <button onClick={() => void start([...missingEssentials, ...chosenExtras])} disabled={starting || busy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[12px] font-semibold disabled:opacity-50">
              {starting || busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              {busy ? 'Installing…' : compact || chosenExtras.length === 0 ? `Install what is needed · ${size(total)}` : `Install ${missingEssentials.length + chosenExtras.length} items · ${size(total)}`}
            </button>
          )}
          {plan.ready && chosenExtras.length === 0 && !busy && <span className="text-[11px] text-emerald-300">Everything needed is installed. Tick extras above to add more.</span>}
          {m.disk_free_gb > 0 && total > m.disk_free_gb - 2 && <span className="text-[11px] text-amber-300">Not enough free disk space for all of this.</span>}
        </div>
      ) : (
        <p className="mt-2 text-[11px] text-amber-300">Installing is done on the computer that runs the studio.</p>
      )}
    </Card>
  )
}
