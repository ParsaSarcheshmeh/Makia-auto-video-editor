import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, Brain, Captions, CheckCircle2, Circle, ClipboardCheck, Download, Film, Image as ImageIcon, Link2, ListPlus, Loader2, Music, Play, Sparkles, Square, Trash2, Volume2, Wand2,
} from 'lucide-react'
import { Badge, Bar, Card } from '../AI/aiUi'
import { useAi } from '../../lib/aiContext'
import { BgReplace } from './BgReplace'
import { BrainPicker } from './BrainPicker'
import { Relight } from './Relight'
import { getJSON, postJSON, streamUrl } from '../../lib/api'
import { useSpokenLanguage, SpokenLanguageSelect } from '../../lib/spokenLanguage'
import {
  STAGE_HINT, STAGE_ORDER, deleteAuto, fmtDuration, forgetMemory, forgetVoice, getMemory, setLesson, retryAuto, startAuto, stopAuto, summariseMemory, teachVoice, useAutoJob,
} from '../../lib/auto'
import type { AutoJobRow, AutoMemory, AutoOptions, AutoReport, AutoStatus } from '../../lib/auto'
import { toast } from '../../lib/toast'
import { copyPlain } from '../../lib/links'
import type { SubtitlePreset } from '../../types'
import { Select } from '../Select'

const OPTIONS_KEY = 'vse:auto-options'

interface Props {
  currentVideo: string | null
  language: string
  presets: SubtitlePreset[]
  jobId: string | null
  onJob: (id: string | null) => void
  onOpenVideo: () => void
  onUpload: () => void
  onOpenModels: () => void
  onReview: (jobId: string) => void
}

const Toggle: React.FC<{ label: string; hint?: string; on: boolean; onChange: (v: boolean) => void; disabled?: boolean }> = ({ label, hint, on, onChange, disabled }) => (
  <button
    type="button"
    role="switch"
    aria-checked={on}
    disabled={disabled}
    onClick={() => onChange(!on)}
    className={`w-full flex items-start gap-3 text-left rounded-lg px-2 py-1.5 transition ${disabled ? 'opacity-40' : 'hover:bg-ink-800'}`}
  >
    <span className={`mt-0.5 w-8 h-[18px] rounded-full shrink-0 relative transition ${on ? 'bg-signal-500' : 'bg-ink-700'}`}>
      <span className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white transition-all ${on ? 'left-[16px]' : 'left-[2px]'}`} />
    </span>
    <span className="min-w-0">
      <span className="block text-xs text-ink-100 font-medium">{label}</span>
      {hint && <span className="block text-[10px] text-ink-500 leading-snug">{hint}</span>}
    </span>
  </button>
)

function Choice<T extends string>({ label, value, options, onChange, hint }: { label: string; value: T; options: { id: T; label: string }[]; onChange: (v: T) => void; hint?: string }) {
  return (
    <div className="px-2">
      <div className="text-[11px] text-ink-400 mb-1">{label}</div>
      <div className="flex flex-wrap gap-1" role="radiogroup" aria-label={label}>
        {options.map((o) => (
          <button
            key={o.id}
            type="button"
            role="radio"
            aria-checked={value === o.id}
            onClick={() => onChange(o.id)}
            className={`px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${value === o.id ? 'bg-signal-600 border-transparent text-white' : 'border-ink-700 text-ink-400 hover:text-white hover:border-ink-500'}`}
          >
            {o.label}
          </button>
        ))}
      </div>
      {hint && <div className="text-[10px] text-ink-500 mt-1 leading-snug">{hint}</div>}
    </div>
  )
}

const Range: React.FC<{ label: string; value: number; min: number; max: number; step: number; unit?: string; onChange: (v: number) => void; hint?: string }> = ({ label, value, min, max, step, unit = '', onChange, hint }) => (
  <label className="block px-2 text-[11px] text-ink-400">
    <span className="flex justify-between"><span>{label}</span><span className="font-mono text-ink-200">{value}{unit}</span></span>
    <input type="range" className="w-full accent-signal-500 mt-1" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    {hint && <span className="block text-[10px] text-ink-500 leading-snug">{hint}</span>}
  </label>
)

const fileName = (p: string) => p.split('/').pop() || p

export const AutoPanel: React.FC<Props> = ({ currentVideo, language, presets, jobId, onJob, onOpenVideo, onUpload, onOpenModels, onReview }) => {
  const { data: ai, refresh } = useAi()
  const [status, setStatus] = useState<AutoStatus | null>(null)
  const [options, setOptions] = useState<AutoOptions | null>(null)
  // While following the video, each job hears its own video's language on the server (several videos may differ).
  const { pinned: languagePinned } = useSpokenLanguage()
  const [starting, setStarting] = useState(false)
  const [history, setHistory] = useState<AutoJobRow[]>([])
  const [report, setReport] = useState<AutoReport | null>(null)
  const [memory, setMemory] = useState<AutoMemory | null>(null)
  const [adding, setAdding] = useState('')
  const manyInput = useRef<HTMLInputElement>(null)
  const { job, error: jobError, reload: reloadJob } = useAutoJob(jobId)

  const loadMemory = useCallback(async () => {
    try {
      setMemory(await getMemory())
    } catch {
      setMemory(null)
    }
  }, [])

  // True when the status arrived. A failure is usually the studio still starting (its Python half takes a few seconds), so the caller tries again.
  const loadStatus = useCallback(async (): Promise<boolean> => {
    try {
      const s = await getJSON<AutoStatus>(`/api/auto/status?language=${encodeURIComponent(language)}`)
      setStatus(s)
      setOptions((prev) => {
        if (prev) return prev
        let saved: Partial<AutoOptions> = {}
        try {
          saved = JSON.parse(localStorage.getItem(OPTIONS_KEY) || '{}')
        } catch {
          saved = {}
        }
        // Options saved before BG Replace had a switch: a chosen background meant it was on.
        if (saved.bg_replace === undefined && saved.backdrop) saved.bg_replace = true
        return { ...s.defaults, ...saved, language }
      })
      return true
    } catch (e) {
      setStudioError(e instanceof Error ? e.message : 'Could not reach the studio')
      return false
    }
  }, [language])

  const loadHistory = useCallback(async () => {
    try {
      setHistory((await getJSON<{ jobs: AutoJobRow[] }>('/api/auto/jobs')).jobs)
    } catch {
      setHistory([])
    }
  }, [])

  const [waitingForStudio, setWaitingForStudio] = useState(false)
  const [studioError, setStudioError] = useState('')
  const [gaveUp, setGaveUp] = useState(false)
  const [retryTick, setRetryTick] = useState(0)
  useEffect(() => {
    let stopped = false
    let timer = 0
    let tries = 0
    const go = async () => {
      const ok = await loadStatus()
      if (stopped) return
      setWaitingForStudio(!ok)
      if (!ok && ++tries < 60) timer = window.setTimeout(() => void go(), 2000)
      else if (!ok) setGaveUp(true)
    }
    void go()
    void loadHistory()
    void loadMemory()
    return () => {
      stopped = true
      window.clearTimeout(timer)
    }
  }, [loadStatus, loadHistory, loadMemory, retryTick])

  // While videos wait in line, the list is kept up to date and the view moves on to the job that is running.
  const waiting = history.filter((h) => h.status === 'queued' || h.status === 'running')
  useEffect(() => {
    if (waiting.length === 0) return
    const timer = window.setInterval(() => void loadHistory(), 4000)
    return () => window.clearInterval(timer)
  }, [waiting.length, loadHistory])

  useEffect(() => {
    if (options) {
      try {
        localStorage.setItem(OPTIONS_KEY, JSON.stringify(options))
      } catch {
        /* non-fatal */
      }
    }
  }, [options])

  useEffect(() => {
    if (options && options.language !== language) setOptions({ ...options, language })
    // Only the page language drives this; options edits must not retrigger it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [language])

  const running = job?.status === 'running' || job?.status === 'queued'
  useEffect(() => {
    if (job && !running) {
      void loadHistory()
      void loadMemory()
    }
  }, [job, running, loadHistory, loadMemory])
  useEffect(() => {
    // The job on screen ended and another one is running: follow it.
    const next = history.find((h) => h.status === 'running')
    if (job && !running && next && next.id !== job.id && next.created > job.created) onJob(next.id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [history, running])

  useEffect(() => {
    setReport(null)
    if (job?.status === 'done' && job.id) {
      getJSON<AutoReport>(`/api/auto/jobs/${job.id}/report`).then(setReport).catch(() => setReport(null))
    }
  }, [job?.status, job?.id])

  const persian = language.split('-')[0] === 'fa'
  const set = <K extends keyof AutoOptions>(key: K, value: AutoOptions[K]) => setOptions((o) => (o ? { ...o, [key]: value } : o))

  const missing = useMemo(() => (status?.models || []).filter((m) => m.required && !m.installed), [status])
  const brainOk = !!status?.brain.ok

  const start = async () => {
    if (!currentVideo || !options) return
    setStarting(true)
    try {
      const { job_id, position } = await startAuto(currentVideo, { ...options, language_auto: !languagePinned })
      if (position > 0 && running) toast.info(`Added to the line: ${position} video${position === 1 ? '' : 's'} before it.`)
      else onJob(job_id)
      void loadHistory()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not start')
    } finally {
      setStarting(false)
    }
  }

  /** Upload several recordings and put each in the line with the options chosen now; they are edited one after another. */
  const addMany = async (files: FileList) => {
    if (!options) return
    let added = 0
    let first: string | null = null
    for (const [n, file] of Array.from(files).entries()) {
      setAdding(`Uploading ${n + 1} of ${files.length}: ${file.name}`)
      try {
        const body = new FormData()
        body.append('file', file)
        const res = await fetch('/api/upload', { method: 'POST', body })
        if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText)
        const { file_path } = (await res.json()) as { file_path: string }
        const { job_id } = await startAuto(file_path, { ...options, language_auto: !languagePinned })
        first = first ?? job_id
        added += 1
      } catch (e) {
        toast.error(`${file.name}: ${e instanceof Error ? e.message : 'could not be added'}`)
      }
    }
    setAdding('')
    if (added) toast.success(`${added} video${added === 1 ? '' : 's'} added. They are edited one after another; you can leave this running.`)
    if (first && !running) onJob(first)
    void loadHistory()
  }

  const install = async (id: string) => {
    try {
      await postJSON(`/api/ai/models/${id}/install`, {})
      await refresh()
      toast.info('Download started. It continues in the background.')
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not start the download')
    }
  }

  const downloadOf = (id: string) => ai?.models.find((m) => m.id === id)?.download

  /** Make (or reuse) a watch link for a finished video and copy it: anyone on the Wi-Fi opens it in a browser, no app. */
  const copyShareLink = async (path: string | undefined) => {
    if (!path) return
    try {
      const res = await postJSON<{ token: string }>('/api/share/create', { path, title: fileName(path) })
      let base = window.location.origin
      let lanOn = true
      try {
        const s = await getJSON<{ urls?: string[]; lan_enabled?: boolean }>('/api/share/status')
        base = s.urls?.find((u) => u.includes(window.location.hostname)) || s.urls?.[0] || base
        lanOn = s.lan_enabled !== false
      } catch {
        /* keep this page's own address */
      }
      const link = `${base.replace(/\/+$/, '')}/watch/${res.token}`
      if (!(await copyPlain(link))) {
        toast.error('Could not copy automatically — create the link in the Share tab instead')
      } else if (lanOn) {
        toast.success('Share link copied — anyone on your Wi-Fi can open it in a browser, no app needed')
      } else {
        toast.info('Link copied, but home Wi-Fi sharing is off in the Share tab, so other devices cannot open it yet')
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not make a share link')
    }
  }

  if (!options || !status) {
    if (gaveUp) {
      return (
        <div className="flex-1 flex items-center justify-center p-6">
          <div className="max-w-sm text-center space-y-3">
            <AlertTriangle className="w-8 h-8 mx-auto text-amber-400" />
            <p className="text-sm text-ink-100">The studio did not answer after two minutes of trying.</p>
            {studioError && <p className="text-xs text-rose-300 break-words">{studioError}</p>}
            <p className="text-[12px] text-ink-400 leading-relaxed">
              It may still be starting, the network may have dropped, or your family login may have expired.
              Open this studio in a browser tab, sign in there if it asks, then try again — anything already
              editing keeps working on the studio either way.
            </p>
            <button onClick={() => { setGaveUp(false); setRetryTick((n) => n + 1) }} className="px-4 py-2 rounded-lg cta text-sm font-bold inline-flex items-center gap-2"><Play className="w-4 h-4" /> Try again</button>
          </div>
        </div>
      )
    }
    return <div className="flex-1 flex items-center justify-center text-ink-500 text-sm"><Loader2 className="w-4 h-4 animate-spin mr-2" /> {waitingForStudio ? 'Waiting for the studio to finish starting…' : 'Loading Auto Edit…'}</div>
  }

  const stagePct = (id: (typeof STAGE_ORDER)[number]) => {
    const st = job?.stages?.[id]
    if (!st) return 0
    return st.status === 'done' ? 100 : st.status === 'running' ? st.percent ?? 2 : 0
  }

  return (
    <div className="panel-in flex-1 min-w-0 overflow-y-auto p-4 md:p-6" data-testid="auto-panel">
      <div className="mx-auto max-w-[1180px] grid gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        {/* ── Left: start + progress + result ── */}
        <div className="space-y-4 min-w-0">
          <Card
            title={<><Wand2 className="w-4 h-4 text-signal-400" /> Auto Edit</>}
            right={brainOk ? (
              <span className="flex flex-col items-end gap-1 max-w-full">
                <Badge wrap tone="emerald" title="Reads, fixes and writes the subtitles and checks every result">{status.brain.label}</Badge>
                {status.planner?.ok && status.planner.label !== status.brain.label && <Badge wrap tone="sky" title="Thinks through the edit: where pictures and zooms go and how long each stays">Planner: {status.planner.label}</Badge>}
              </span>
            ) : <Badge tone="amber">no AI model</Badge>}
          >
            <p className="text-[12px] text-ink-400 leading-relaxed">
              Cleans the sound, writes the subtitles, adds a picture every {options.image_min_gap}–{options.image_max_gap} seconds and zooms on the key moments. Every picture, subtitle and decision is checked by an AI model and redone when it is bad.
              You review the result in the <b className="text-ink-200">Review</b> tab and fix what is left by hand.
            </p>
            <BrainPicker onChanged={() => void loadStatus()} />
            <div className="mt-3 flex flex-wrap items-center gap-2">
              {currentVideo ? (
                <span className="flex items-center gap-2 text-xs bg-ink-900/70 border border-ink-800 rounded-md px-2.5 py-1.5 text-ink-200 min-w-0">
                  <Film className="w-3.5 h-3.5 text-signal-400 shrink-0" /> <span className="truncate max-w-[260px]" title={currentVideo}>{fileName(currentVideo)}</span>
                </span>
              ) : (
                <>
                  <button onClick={onOpenVideo} className="px-3 py-1.5 rounded-lg border border-ink-700 text-xs text-ink-200 hover:bg-ink-800">Open a video path</button>
                  <button onClick={onUpload} className="px-3 py-1.5 rounded-lg border border-ink-700 text-xs text-ink-200 hover:bg-ink-800">Upload a video</button>
                </>
              )}
              <input ref={manyInput} type="file" accept="video/*" multiple className="hidden" onChange={(e) => { if (e.target.files?.length) void addMany(e.target.files); e.target.value = '' }} />
              <button onClick={() => manyInput.current?.click()} disabled={!!adding} title="Choose several recordings: each is uploaded and edited in turn with the options on the right"
                className="ml-auto flex items-center gap-1.5 px-3 py-2 rounded-lg border border-ink-700 text-xs text-ink-200 hover:bg-ink-800 disabled:opacity-40">
                {adding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ListPlus className="w-3.5 h-3.5" />} Several videos
              </button>
              <button
                onClick={start}
                disabled={!currentVideo || starting || (running && job?.video === currentVideo) || waiting.some((h) => h.video === currentVideo) || missing.length > 0 && !brainOk}
                className="flex items-center gap-2 px-4 py-2 rounded-lg cta text-sm font-bold disabled:opacity-40 disabled:cursor-not-allowed transition"
              >
                {starting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                {running && job?.video === currentVideo ? 'Working…' : waiting.length > 0 ? 'Add to the line' : 'Start Auto Edit'}
              </button>
            </div>
            {adding && <div className="mt-2 text-[11px] text-ink-400" aria-live="polite">{adding}</div>}
            {waiting.length > 1 && (
              <div className="mt-3 rounded-lg border border-ink-800 bg-ink-900/50 p-2">
                <div className="text-[11px] text-ink-400 mb-1">In line ({waiting.length}), edited one after another</div>
                <ol className="space-y-1">
                  {[...waiting].sort((a, b) => (a.position ?? 99) - (b.position ?? 99)).map((h) => (
                    <li key={h.id} className="flex items-center gap-2 text-[11px]">
                      <Badge tone={h.status === 'running' ? 'signal' : 'ink'}>{h.status === 'running' ? `${Math.round(h.percent)}%` : `waiting`}</Badge>
                      <button onClick={() => onJob(h.id)} className="flex-1 min-w-0 truncate text-left text-ink-200 hover:text-white" title={h.video}>{fileName(h.video)}</button>
                      {h.status === 'queued' && <button aria-label="Take out of the line" onClick={() => void deleteAuto(h.id).then(loadHistory, (e) => toast.error(e instanceof Error ? e.message : 'Could not remove'))} className="text-ink-600 hover:text-rose-300"><Trash2 className="w-3 h-3" /></button>}
                    </li>
                  ))}
                </ol>
              </div>
            )}
            {!brainOk && (
              <div className="mt-3 flex gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-200">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{status.brain.message || 'No AI model is ready.'} Without it, subtitles come from the speech model alone and no pictures are made.</span>
              </div>
            )}
          </Card>

          {jobError && !job && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-[12px] text-rose-200 flex items-center gap-3" role="alert">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span className="flex-1 min-w-0">This job could not be read ({jobError}). The studio may be restarting — editing keeps working without this page.</span>
              <button onClick={() => void reloadJob()} className="px-2.5 py-1.5 rounded-md bg-rose-500/20 hover:bg-rose-500/30 text-rose-100 font-semibold shrink-0">Reconnect</button>
            </div>
          )}

          {job && (
            <Card
              title={<>{job.status === 'done' ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : job.status === 'error' || job.status === 'cancelled' ? <AlertTriangle className="w-4 h-4 text-amber-400" /> : <Loader2 className="w-4 h-4 animate-spin text-signal-400" />}
                {job.status === 'done' ? 'Finished' : job.status === 'error' ? 'Stopped by an error' : job.status === 'cancelled' ? 'Stopped' : job.status === 'queued' ? 'Waiting in line' : 'Working'} <span className="text-ink-500 font-normal truncate">· {fileName(job.video)}</span></>}
              right={running ? (
                <button onClick={() => void stopAuto(job.id)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-rose-200 text-[11px]"><Square className="w-3 h-3" /> Stop</button>
              ) : undefined}
            >
              {running && (
                <div className="mb-3" aria-live="polite">
                  <div className="flex justify-between text-[11px] text-ink-300 mb-1"><span className="truncate">{job.message || 'Starting…'}</span><span className="font-mono text-ink-400">{Math.round(job.percent)}%</span></div>
                  <Bar percent={job.percent} />
                </div>
              )}
              <ol className="space-y-1.5">
                {STAGE_ORDER.map((id) => {
                  const st = job.stages?.[id]
                  const state = st?.status || 'pending'
                  return (
                    <li key={id} className="flex items-start gap-2 text-xs">
                      <span className="mt-0.5 shrink-0">{state === 'done' ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> : state === 'running' ? <Loader2 className="w-3.5 h-3.5 animate-spin text-signal-400" /> : <Circle className="w-3.5 h-3.5 text-ink-700" />}</span>
                      <span className="flex-1 min-w-0">
                        <span className={state === 'pending' ? 'text-ink-500' : 'text-ink-100'}>{st?.label}</span>
                        {state === 'running' && <span className="block mt-1"><Bar percent={stagePct(id)} /></span>}
                        {state === 'pending' && <span className="block text-[10px] text-ink-600">{STAGE_HINT[id]}</span>}
                      </span>
                      {state === 'done' && <span className="text-[10px] font-mono text-ink-500">{fmtDuration(st?.seconds || 0)}</span>}
                    </li>
                  )
                })}
              </ol>
              {(job.error || jobError) && <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-[11px] text-rose-200 whitespace-pre-wrap break-words" role="alert">{job.error || jobError}</div>}
              {(job.status === 'error' || job.status === 'cancelled') && (
                <button
                  className="mt-3 w-full rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-xs font-medium py-2 disabled:opacity-50"
                  disabled={starting}
                  title="A new run of the same video with the same options. Every stage that was finished is kept, so it starts where this one stopped."
                  onClick={() => {
                    setStarting(true)
                    retryAuto(job.id).then(({ job_id }) => { onJob(job_id); void loadHistory() }, (e) => toast.error(e instanceof Error ? e.message : 'Could not start')).finally(() => setStarting(false))
                  }}
                >
                  Carry on from where it stopped
                </button>
              )}

              {job.status === 'done' && (
                <div className="mt-4 space-y-3">
                  {job.outputs.video && (
                    <video className="w-full max-h-[56vh] rounded-xl bg-black" controls preload="metadata" src={streamUrl(job.outputs.video)} />
                  )}
                  {report && <Summary report={report} />}
                  <div className="flex flex-wrap gap-2">
                    <button onClick={() => onReview(job.id)} className="flex items-center gap-2 px-3 py-2 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-xs font-bold"><ClipboardCheck className="w-4 h-4" /> Review & edit {report && report.flags.length > 0 ? `(${report.flags.length} to check)` : ''}</button>
                    {job.outputs.video && <a className="flex items-center gap-2 px-3 py-2 rounded-lg border border-ink-700 text-ink-200 text-xs hover:bg-ink-800" href={streamUrl(job.outputs.video)} download={fileName(job.outputs.video)}><Download className="w-4 h-4" /> Download</a>}
                    {job.outputs.video && <button onClick={() => void copyShareLink(job.outputs.video)} className="flex items-center gap-2 px-3 py-2 rounded-lg border border-ink-700 text-ink-200 text-xs hover:bg-ink-800" title="A link anyone on your Wi-Fi can open in a browser — no app needed"><Link2 className="w-4 h-4" /> Copy share link</button>}
                  </div>
                </div>
              )}
            </Card>
          )}

          {history.length > 0 && (
            <Card title="Earlier jobs">
              <ul className="divide-y divide-ink-800">
                {history.slice(0, 8).map((h) => (
                  // The file name keeps at least 9rem: on a narrow screen the date and buttons drop to a second line, so the name is readable.
                  <li key={h.id} className="flex flex-wrap items-center gap-x-2 gap-y-0.5 py-1.5 text-xs">
                    <Badge tone={h.status === 'done' ? 'emerald' : h.status === 'error' ? 'rose' : h.status === 'running' ? 'signal' : 'ink'}>{h.status === 'queued' ? 'waiting' : h.status}</Badge>
                    <span className="flex-1 min-w-[9rem] truncate text-ink-300" title={h.video}>{fileName(h.video)}</span>
                    <span className="text-[10px] text-ink-500 shrink-0">{new Date(h.created * 1000).toLocaleString()}</span>
                    {h.status === 'done' && <button onClick={() => onReview(h.id)} className="text-signal-300 hover:text-white shrink-0">Review</button>}
                    <button onClick={() => onJob(h.id)} className="text-ink-400 hover:text-white shrink-0">Open</button>
                    <button
                      aria-label="Delete job"
                      onClick={async () => {
                        try {
                          await deleteAuto(h.id)
                          if (jobId === h.id) onJob(null)
                          void loadHistory()
                        } catch (e) {
                          toast.error(e instanceof Error ? e.message : 'Could not delete')
                        }
                      }}
                      className="text-ink-600 hover:text-rose-300 shrink-0"
                    ><Trash2 className="w-3.5 h-3.5" /></button>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>

        {/* ── Right: readiness + options ── */}
        <div className="space-y-4 min-w-0">
          <Card title={<><Sparkles className="w-4 h-4 text-amber-400" /> Models this needs</>} right={<button onClick={onOpenModels} className="text-[11px] text-signal-300 hover:text-white">AI Models tab</button>}>
            <ul className="space-y-2">
              {status.models.map((m) => {
                const dl = downloadOf(m.id)
                return (
                  <li key={m.id} className="text-xs">
                    <div className="flex items-center gap-2">
                      {m.installed ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" /> : <Circle className="w-3.5 h-3.5 text-ink-600 shrink-0" />}
                      <span className="flex-1 min-w-0 truncate text-ink-200" title={m.note}>{m.name}</span>
                      {!m.required && <Badge>optional</Badge>}
                      <span className="text-[10px] font-mono text-ink-500 shrink-0">{m.installed ? `${m.size_gb.toFixed(1)} GB` : `${m.missing_gb.toFixed(1)} GB to get`}</span>
                      {!m.installed && !(dl && ['running', 'queued', 'installing'].includes(dl.state)) && (
                        <button onClick={() => void install(m.id)} className="px-2 py-0.5 rounded bg-signal-600 hover:bg-signal-500 text-white text-[10px] font-bold shrink-0">Get</button>
                      )}
                    </div>
                    {dl && ['running', 'queued', 'installing'].includes(dl.state) && <div className="mt-1 ml-5"><Bar percent={dl.percent} tone="bg-ink-500" /></div>}
                  </li>
                )
              })}
            </ul>
            <div className="mt-3 text-[10px] text-ink-500 leading-snug">
              {Math.round(status.machine.vram_free_mb / 100) / 10} GB of video memory free. One model is loaded at a time, so a card of this size is enough; the whole job takes a few minutes for a 1–2 minute video.
            </div>
          </Card>

          {memory && <MemoryCard memory={memory} reload={loadMemory} />}

          <Card title={<><Volume2 className="w-4 h-4 text-ink-400" /> Sound</>}>
            <div className="space-y-3">
              <Choice label="Noise removal" value={options.denoise} onChange={(v) => set('denoise', v)}
                options={[{ id: 'ai', label: 'AI (DeepFilterNet)' }, { id: 'rnnoise', label: 'RNNoise' }, { id: 'classic', label: 'Classic filter' }, { id: 'off', label: 'Off' }]}
                hint={status.audio.deepfilter ? 'AI removes hiss, hum and room noise on the CPU. It is checked against the original and backed off if the voice would be damaged.' : 'DeepFilterNet is not installed; the RNNoise filter is used instead.'} />
              <Choice label="Other people's voices" value={options.voice_focus} onChange={(v) => set('voice_focus', v)}
                options={[{ id: 'auto', label: 'Remove where heard' }, { id: 'thorough', label: 'Remove everywhere' }, { id: 'off', label: 'Leave' }]}
                hint={!status.voice.available ? 'The voice models are not installed (models/ai/voice), so other voices stay.'
                  : options.voice_focus === 'thorough' ? 'The whole recording is separated: other voices and music under your voice are turned down. About 1.5x the length of the video.'
                  : 'When someone else is heard talking, their voice is pulled apart from yours and turned down; the rest of the video is untouched. Only your own recording is kept, nothing is re-created.'} />
              {status.voice.available && options.voice_focus !== 'off' && (
                <div className="flex items-center justify-between gap-2 text-[11px] text-ink-400">
                  <span>{status.voice.enrolled ? `Your voice is known (${Math.round(status.voice.seconds ?? 0)} s from ${status.voice.source}).` : 'Your voice is taken to be the loudest one in each video.'}</span>
                  <span className="flex gap-1 shrink-0">
                    <button disabled={!currentVideo} title="Use a video where only you are talking" className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 disabled:opacity-40 text-ink-200"
                      onClick={() => currentVideo && teachVoice(currentVideo).then((v) => { setStatus((s) => (s ? { ...s, voice: v } : s)); toast.success('This video\'s voice is now remembered as yours') }).catch((e) => toast.error(e instanceof Error ? e.message : 'Could not learn the voice'))}>
                      Teach my voice from this video
                    </button>
                    {status.voice.enrolled && (
                      <button className="px-2 py-1 rounded-md bg-ink-800 hover:bg-rose-500/20 text-rose-300" onClick={() => forgetVoice().then((v) => setStatus((s) => (s ? { ...s, voice: v } : s)))}>Forget</button>
                    )}
                  </span>
                </div>
              )}
              <Range label="Loudness target" value={options.target_lufs} min={-24} max={-10} step={1} unit=" LUFS" onChange={(v) => set('target_lufs', v)} hint="-16 is right for phones and social video." />
            </div>
          </Card>

          <Card title={<><Captions className="w-4 h-4 text-signal-400" /> Subtitles</>}>
            <div className="space-y-2">
              <div className="px-2">
                <label className="block text-[11px] text-ink-400">Language spoken in the video
                  <SpokenLanguageSelect className="mt-1 w-full bg-ink-800 border-0 rounded-lg px-2.5 py-1.5 text-xs text-ink-100" />
                </label>
              </div>
              <Toggle label="Second opinion" hint={persian ? 'Shenava-Koochik writes the Persian text and Whisper listens too; where they disagree the AI model decides.' : 'A second listener is compared with the first; where they disagree the AI model decides.'} on={options.two_pass} onChange={(v) => set('two_pass', v)} />
              <Toggle label="AI listens and votes on doubtful words" hint={persian ? 'کلمه‌هایی که اشتباه شنیده شدن رو با توجه به صدا و موضوع درست می‌کنه.' : 'Fixes words that were heard wrong (a sound-alike word that does not fit), using the sound and the topic.'} on={options.ai_correct} onChange={(v) => set('ai_correct', v)} />
              <Toggle label="AI re-listens to every sentence" hint="A second pair of ears on each few seconds of speech." on={options.listen_check} onChange={(v) => set('listen_check', v)} disabled={!options.ai_correct} />
              <Range label="Big highlighted words" value={Math.round(options.emphasis_density * 100)} min={10} max={80} step={5} unit="% of captions" onChange={(v) => set('emphasis_density', v / 100)} hint="Each highlighted caption gets one word drawn about 45% larger." />
              <div className="px-2">
                <label className="block text-[11px] text-ink-400">Subtitle style
                  <Select className="mt-1 w-full bg-ink-800 border-0 rounded-lg px-2.5 py-1.5 text-xs text-ink-100" value={options.preset_id} onChange={(v) => set('preset_id', v)} ariaLabel="Subtitle style"
                    options={[{ value: '', label: 'Default (Shifting pill · Solar Yellow)' }, ...presets.map((p) => ({ value: p.id, label: p.name }))]} />
                </label>
              </div>
            </div>
          </Card>

          <Card title={<><ImageIcon className="w-4 h-4 text-emerald-400" /> Pictures</>}>
            <div className="space-y-3">
              <Toggle label="Add AI pictures" hint="Where a picture helps the viewer understand something." on={options.images} onChange={(v) => set('images', v)} />
              {options.images && (
                <>
                  <Toggle label="AI director decides every picture" hint="The model thinks before each decision: which moment needs a picture, how long it stays (as long as the subject is talked about), full screen or card, and where to zoom. Off = a fixed rhythm." on={options.director} onChange={(v) => set('director', v)} />
                  {options.director ? (
                    <>
                      <Choice label="How long it thinks" value={options.director_think} onChange={(v) => set('director_think', v)}
                        options={[{ id: 'off', label: 'No thinking (fastest)' }, { id: 'light', label: 'Light (recommended)' }, { id: 'normal', label: 'Normal' }, { id: 'deep', label: 'Deep (slow)' }]}
                        hint="Light: the planner answers straight away and the checker thinks before it fixes the plan, about 1.5 minutes per minute of video. Normal and Deep let the planner think too, two to four times slower, and in our tests did not choose better pictures." />
                      <Range label="A picture never stays longer than" value={options.image_max_hold} min={4} max={30} step={1} unit=" s" onChange={(v) => set('image_max_hold', v)} />
                    </>
                  ) : (
                    <>
                      <Range label="At least this far apart" value={options.image_min_gap} min={5} max={40} step={1} unit=" s" onChange={(v) => set('image_min_gap', v)} />
                      <Range label="At most this long without one" value={options.image_max_gap} min={10} max={90} step={1} unit=" s" onChange={(v) => set('image_max_gap', Math.max(v, options.image_min_gap + 2))} />
                      <Range label="Usual picture length" value={options.image_seconds} min={2} max={9} step={0.5} unit=" s" onChange={(v) => set('image_seconds', v)} hint="Each picture stays about as long as its sentence, between 0.6 and 2 times this." />
                    </>
                  )}
                  <Choice label="How it appears" value={options.image_style} onChange={(v) => set('image_style', v)} options={[{ id: 'auto', label: 'AI chooses' }, { id: 'cutaway', label: 'Full screen' }, { id: 'card', label: 'Card on top' }]} />
                  <Choice label="Look" value={options.image_flavor} onChange={(v) => set('image_flavor', v)}
                    options={[{ id: 'illustration', label: 'Illustration' }, { id: 'photo', label: 'Photo' }, { id: 'watercolor', label: 'Watercolor' }, { id: 'infographic', label: 'Infographic' }]} />
                  <Choice label="Picture detail" value={options.image_quality} onChange={(v) => set('image_quality', v)}
                    options={[{ id: 'draft', label: 'Draft (fast)' }, { id: 'standard', label: 'Standard' }, { id: 'high', label: 'High (slow)' }]} hint="Pictures are sharpened with an AI upscaler afterwards." />
                  <Range label="Remake a bad picture up to" value={options.image_retries} min={0} max={4} step={1} unit=" times" onChange={(v) => set('image_retries', v)} hint="The AI model looks at each picture and rewrites the prompt when it fails." />
                </>
              )}
            </div>
          </Card>

          <Card title={<><Film className="w-4 h-4 text-amber-400" /> Edit & quality</>}>
            <div className="space-y-2">
              <Toggle label="Zoom in on key moments" hint="A push-in on stressed sentences, never under a picture." on={options.zooms} onChange={(v) => set('zooms', v)} />
              {options.zooms && (
                <>
                  <Toggle label="Change the framing every few seconds" hint="Wide, push-in, wide, a tighter push-in: the changes are timed to the cuts, the pictures and new sentences so they hide jump cuts, and every push goes toward the presenter's face." on={options.framing} onChange={(v) => set('framing', v)} />
                  {options.framing && (
                    <Choice label="How busy" value={options.framing_style} onChange={(v) => set('framing_style', v)}
                      options={[{ id: 'calm', label: 'Calm' }, { id: 'balanced', label: 'Balanced' }, { id: 'dynamic', label: 'Dynamic' }]}
                      hint="Calm changes about every 10 s, Balanced every 6 s, Dynamic every 4 s. Educational videos usually want Balanced." />
                  )}
                </>
              )}
              <Toggle label="Watch the footage" hint="A video model looks for moments you are not presenting (reaching for the phone, fixing clothes, turning away). At the start or end they are trimmed, a silent one in the middle is cut, the rest are listed in Review. Needs TimeLens2 from AI Models." on={options.watch} onChange={(v) => set('watch', v)} />
              <Toggle label="Name the parts of the video" hint="Chapter titles with their times, ready to paste under the video." on={options.chapters} onChange={(v) => set('chapters', v)} />
              <Toggle label="Fade out at the end" hint="The picture and the sound fade out over the last half second." on={options.fade_out} onChange={(v) => set('fade_out', v)} />
              <Toggle label="Cut pauses, umm, emm, hiccups and second takes" hint="Pauses where nobody talks, thinking sounds like umm and emm, a phrase stumbled on and said again, and a whole sentence said twice (the last take stays). The AI model listens again to the ones the detector is not sure of; a doubtful second take is listed in Review instead of cut." on={options.tighten} onChange={(v) => set('tighten', v)} />
              <Toggle label="Trim dead air at the start and end" hint="Only the silence before the first word and after the last." on={options.trim_dead_air} onChange={(v) => set('trim_dead_air', v)} />
              <Toggle label="Pictures move slowly" hint="A still picture drifts a few percent in or out while it is shown, so it reads as a shot and not as a slide. Off: pictures stand still." on={options.image_motion ?? true} onChange={(v) => set('image_motion', v)} />
              <Toggle label="Write words and numbers on pictures properly" hint="An image model cannot write: a calendar comes out saying nonsense. With this on, the AI model decides whether a picture needs words or numbers (a date, a price, a sign), the picture is painted with that place left blank, and the writing is set on it in a real font, in the language of the video." on={options.lettering ?? true} onChange={(v) => set('lettering', v)} />
              <BgReplace enabled={!!options.bg_replace} onEnabled={(v) => set('bg_replace', v)} value={options.backdrop || ''} onChange={(v) => set('backdrop', v)} blur={options.backdrop_blur ?? 1.6} onBlur={(v) => set('backdrop_blur', v)} video={currentVideo} language={language} busy={!!status?.running} />
              <Relight mode={options.relight || 'off'} light={options.light || {}} video={currentVideo} backdrop={options.bg_replace ? options.backdrop || '' : ''} blur={options.backdrop_blur ?? 1.6} busy={!!status?.running}
                onChange={(m, l) => setOptions((o) => { if (!o) return o; const next = { ...o, relight: m, ...(l ? { light: l } : {}) }; try { localStorage.setItem(OPTIONS_KEY, JSON.stringify(next)) } catch { /* non-fatal */ } return next })} />
              <Toggle label="Sound effects" hint="A soft whoosh as a picture arrives, a small pop on a highlighted word, a low thud when a “do not” mark lands. One track you can turn down or mute in Review; mute it a few times and it stops being added." on={options.sfx} onChange={(v) => set('sfx', v)} />
              <Toggle label="Title, description, tags and thumbnail" hint="Three titles, a description with the chapter list, search tags and a cover made from a frame of you, ready in Review to copy when you publish." on={options.kit} onChange={(v) => set('kit', v)} />
              <Toggle label="Quiet background music" hint="Made locally, checked for singing and glitches, ducked under your voice." on={options.music} onChange={(v) => set('music', v)} />
              {options.music && <Range label="Music level" value={Math.round(options.music_volume * 100)} min={2} max={40} step={1} unit="%" onChange={(v) => set('music_volume', v / 100)} />}
              <Choice label="Picture quality" value={options.quality} onChange={(v) => set('quality', v)}
                options={[{ id: 'standard', label: 'Standard' }, { id: 'high', label: 'Higher (colour + exposure)' }, { id: 'max', label: 'Maximum (AI upscale, slow)' }]}
                hint="The footage is already good, so Standard is usually right. Maximum re-draws every frame at 2× and can take a long time." />
              <Toggle label="Draft first" hint="A quick first look at the cuts, the subtitles and where pictures would go: the planner does not think before each step, every picture is painted once, and the new room, the light, the colour fix and the title and thumbnail are left out. About a third faster. Turn it off and run again for the finished video: the sound, subtitles and cuts are kept, so that run starts at the plan. Nothing is learned from the pictures of a draft." on={options.draft ?? false} onChange={(v) => set('draft', v)} />
              <Toggle label="Start from scratch" hint="Off: a video edited before reuses what has not changed (clean sound, subtitles, plan, pictures), so trying another option takes a fraction of the time. On: every stage is done again." on={options.fresh} onChange={(v) => set('fresh', v)} />
            </div>
          </Card>
          <div className="text-[10px] text-ink-600 px-1"><Music className="inline w-3 h-3 mr-1" />Music and pictures use the licences of their models; the picture model is for non-commercial use.</div>
        </div>
      </div>
    </div>
  )
}

/** What the editor has learned about this user, the lessons it drew from their reviews, and its notes on past edits. */
const MemoryCard: React.FC<{ memory: AutoMemory; reload: () => Promise<void> }> = ({ memory, reload }) => {
  const [open, setOpen] = useState(false)
  const m = memory
  const facts: string[] = []
  if (m.speech.videos) facts.push(`You speak at about ${m.speech.wpm} words a minute${m.speech.sentence_words ? `, in sentences of about ${Math.round(m.speech.sentence_words)} words` : ''}.`)
  if (m.reviewed) {
    facts.push(`Pauses longer than ${m.tighten.min_gap}s are cut, leaving ${m.tighten.keep}s.${m.tighten.avoid.length ? ` It no longer cuts: ${m.tighten.avoid.join(', ')}.` : ''}`)
    if (m.pictures.n >= 3) facts.push(`You keep ${Math.round(m.pictures.keep * 100)}% of its pictures${m.pictures.density < 0.9 ? ', so it plans fewer' : m.pictures.density > 1.08 ? ' and add your own, so it plans more' : ''}.`)
    Object.entries(m.pictures.by_timing).filter(([, r]) => r.n >= 3 && Math.abs(r.shift) >= 0.2).forEach(([t, r]) => facts.push(`Pictures that arrive ${t === 'on' ? 'with their word' : t} are moved ${Math.abs(r.shift).toFixed(1)}s ${r.shift < 0 ? 'earlier' : 'later'}.`))
    if (m.pictures.avoid.length) facts.push(`Never shown again: ${m.pictures.avoid.join(', ')}.`)
    facts.push(`${Math.round(m.emphasis_density * 100)}% of subtitles get a big word.`)
    if (m.music.n) facts.push(`Music at ${Math.round(m.music.volume * 100)}%${m.music.liked.length ? `; you kept ${m.music.liked.join(', ')}` : ''}.`)
    if (m.sfx.n) facts.push(m.sfx.off ? 'Sound effects are left out: you keep muting them.' : `Sound effects at ${Math.round(m.sfx.volume * 100)}%.`)
    const style = Object.entries(m.style)
    if (style.length) facts.push(`Subtitle style: ${style.map(([k, v]) => `${k.replace(/_/g, ' ')} ${v}`).join(', ')}.`)
  }
  if (m.taste_text) facts.push(m.taste_text)
  return (
    <Card title={<><Brain className="w-4 h-4 text-signal-400" /> What it has learned</>} right={<Badge tone={m.reviewed ? 'emerald' : 'ink'} title="Videos edited, and how many of them you exported (exporting or rendering a result counts as reviewing it)">{m.videos} videos · {m.reviewed} reviewed</Badge>}>
      {m.videos === 0 ? (
        <p className="text-[11px] text-ink-500 leading-relaxed">Nothing yet. After each Auto Edit it remembers how you spoke and what it did; when you fix the result in Review and render, it compares your version with its own and adjusts the next edit: cuts, pictures and their timing, highlighted words, sound levels, subtitle style.</p>
      ) : (
        <>
          <ul className="space-y-1 text-[11px] text-ink-300 leading-snug">{facts.map((f, k) => <li key={k}>{f}</li>)}</ul>
          {m.speech.words && m.speech.words.length > 0 && <div className="mt-2 text-[10px] text-ink-500 leading-snug" dir="auto">Your words: {m.speech.words.slice(0, 24).join('، ')}</div>}
          {m.lessons.length > 0 && (
            <div className="mt-3">
              <div className="text-[11px] text-ink-400 mb-1">Lessons from your reviews (given to the picture planner)</div>
              <ul className="space-y-1">
                {m.lessons.slice(-8).map((l) => (
                  <li key={l.text} className="flex items-start gap-2 text-[11px]">
                    <input type="checkbox" className="mt-0.5 accent-signal-500" checked={l.on} aria-label="Use this lesson" onChange={(e) => void setLesson(l.text, e.target.checked).then(reload, () => toast.error('Could not change the lesson'))} />
                    <span className={l.on ? 'text-ink-200' : 'text-ink-600 line-through'}>{l.text}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <button onClick={() => setOpen((v) => !v)} className="mt-3 text-[11px] text-signal-300 hover:text-white">{open ? 'Hide' : 'Show'} the notes on past edits ({m.journal.length})</button>
          {open && (
            <ul className="mt-2 space-y-2 max-h-72 overflow-y-auto pr-1">
              {m.journal.map((j) => (
                <li key={j.job} className="rounded-lg border border-ink-800 bg-ink-900/50 p-2 text-[11px]">
                  <div className="flex items-center gap-2"><span className="flex-1 min-w-0 truncate text-ink-100" title={j.video}>{j.video}</span>{j.reviewed && <Badge tone="emerald">reviewed</Badge>}<span className="text-[10px] text-ink-500 shrink-0">{new Date(j.at * 1000).toLocaleDateString()}</span></div>
                  <div className="mt-1 text-ink-400 leading-snug">{j.summary || `${j.topic || 'No topic'} · ${j.pictures} pictures${j.deleted.length ? `, ${j.deleted.length} deleted (${j.deleted.join(', ')})` : ''}. The written note is made when the studio is idle.`}</div>
                </li>
              ))}
            </ul>
          )}
          <div className="mt-3 flex flex-wrap gap-1.5">
            {m.pending > 0 && <button onClick={() => void summariseMemory().then((r) => { toast.info(r.started ? `Writing ${r.pending} note${r.pending === 1 ? '' : 's'}; they appear here in a minute.` : 'An edit is running; the notes are written when it ends.'); window.setTimeout(() => void reload(), 45000) })} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200" title="They are otherwise written by themselves while the studio is idle">Write {m.pending} pending note{m.pending === 1 ? '' : 's'} now</button>}
            <button onClick={() => { if (window.confirm('Forget everything Auto Edit has learned about your videos and reviews? Your word corrections and your saved voice stay.')) void forgetMemory().then(reload) }} className="px-2 py-1 rounded-md bg-ink-800 hover:bg-rose-500/20 text-[10px] text-rose-300">Forget</button>
          </div>
        </>
      )}
    </Card>
  )
}

const Summary: React.FC<{ report: AutoReport }> = ({ report }) => {
  const a = report.audio
  const t = report.transcript
  const imgs = report.images || []
  const good = imgs.filter((i) => i.passed).length
  const items: { k: string; v: React.ReactNode }[] = []
  if (a) items.push({ k: 'Noise', v: a.verdict.ok ? `${Math.round(a.verdict.noise_drop_db ?? 0)} dB quieter pauses` : 'kept original' })
  if (t) items.push({ k: 'Words fixed', v: `${t.stats.changed} of ${t.stats.words}` })
  if (imgs.length) items.push({ k: 'Pictures', v: `${good}/${imgs.length} passed the check` })
  if (report.framing) items.push({ k: 'Framing', v: `${report.framing.zoomed_shots} push-ins, ${Math.round(report.framing.zoom_share * 100)}% of the time` })
  if (report.director?.summary && report.director.answered) items.push({ k: 'Director', v: `${report.director.summary.pictures} pictures, ${report.director.summary.mean_hold.toFixed(1)} s on average` })
  if (report.tighten) items.push({ k: 'Cut', v: `${report.tighten.seconds.toFixed(0)} s${report.tighten.retakes ? `, ${report.tighten.retakes} second take${report.tighten.retakes === 1 ? '' : 's'}` : ''}` })
  if (report.backdrop) items.push({ k: 'Background', v: report.backdrop.ok ? `replaced (${report.backdrop.id.replace(/_/g, ' ')})` : `kept: ${report.backdrop.why || 'could not be replaced'}` })
  if (report.relight) items.push({ k: 'Light', v: report.relight.ok ? (report.relight.mode === 'auto' ? 'chosen automatically' : 'your own') : `unchanged: ${report.relight.why || 'could not be relit'}` })
  if (report.kit?.titles.length) items.push({ k: 'To publish', v: 'titles, tags, thumbnail' })
  if (report.decisions) items.push({ k: 'AI checks', v: `${report.decisions.total} (${report.decisions.unsure} unsure)` })
  items.push({ k: 'Time', v: fmtDuration(report.seconds) })
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
      {items.map((i) => (
        <div key={i.k} className="rounded-lg bg-ink-900/70 border border-ink-800 px-2.5 py-1.5">
          <div className="text-[10px] text-ink-500">{i.k}</div>
          <div className="text-xs text-ink-100 font-semibold">{i.v}</div>
        </div>
      ))}
      {report.notes.map((n, k) => <div key={k} className="col-span-full text-[11px] text-amber-300">{n}</div>)}
    </div>
  )
}
