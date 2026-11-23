import React, { useEffect, useState } from 'react'
import { CheckCircle2, Download, Loader2, Sparkles, Wand2 } from 'lucide-react'
import { useAiJob } from '../../lib/ai'
import { useAi } from '../../lib/aiContext'
import { postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Bar, JobStatus } from './aiUi'

interface Rec { op: 'stabilize' | 'upscale' | 'interpolate' | 'enhance'; why: string }
interface Result { path: string; name: string; steps: { op: string; width?: number; height?: number; scale?: number; changes?: string[]; frames?: number; mode?: string }[] }

interface Props {
  videoPath: string | null
  brief: unknown
  analysis: unknown
  trimStart: number
  trimEnd: number
  onUseVideo: (path: string, timingChanged: boolean) => void
}

const OP_LABEL: Record<string, string> = { stabilize: 'Steady shaky footage', upscale: 'AI upscale', interpolate: 'Smoother motion', enhance: 'Fix exposure & colour' }

/** Install button + progress for one improvement engine. */
const EngineInstall: React.FC<{ id: string; label: string }> = ({ id, label }) => {
  const { data, refresh } = useAi()
  const m = data?.models.find((x) => x.id === id)
  if (!m || m.installed) return null
  const dl = m.download
  const running = dl && (dl.state === 'running' || dl.state === 'queued' || dl.state === 'installing')
  const start = async () => {
    const res = await fetch(`/api/ai/models/${id}/install`, { method: 'POST' })
    if (!res.ok) toast.error('Only the owner of this computer can install engines')
    void refresh()
  }
  return (
    <div className="mt-1.5 rounded-lg bg-ink-900/60 border border-ink-800 p-2 text-[10px] text-ink-400">
      {running && dl ? (
        <><div className="flex justify-between mb-1"><span>{dl.state === 'installing' ? 'Unpacking…' : `Downloading ${label}…`}</span><span>{Math.round(dl.percent)}%</span></div><Bar percent={dl.percent} /></>
      ) : (
        <button onClick={() => void start()} className="flex items-center gap-1 text-sky-300 hover:text-sky-200"><Download className="w-3 h-3" /> Install {label} ({m.size_gb >= 0.1 ? `${Math.round(m.size_gb * 1000)} MB` : `${Math.round(m.size_gb * 1000)} MB`})</button>
      )}
    </div>
  )
}

/** AI picture improvement: stabilize, upscale, interpolate, auto-enhance. Produces a new video file. */
export const ImproveSection: React.FC<Props> = ({ videoPath, brief, analysis, trimStart, trimEnd, onUseVideo }) => {
  const { data } = useAi()
  const engines = data?.improve
  const job = useAiJob<Result>()
  const [recs, setRecs] = useState<Rec[]>([])
  const [loadingRecs, setLoadingRecs] = useState(false)
  const [stabilize, setStabilize] = useState(false)
  const [smoothing, setSmoothing] = useState(15)
  const [upscale, setUpscale] = useState(false)
  const [scale, setScale] = useState(2)
  const [model, setModel] = useState<'fast' | 'photo'>('fast')
  const [interp, setInterp] = useState(false)
  const [mode, setMode] = useState<'smooth' | 'slowmo'>('smooth')
  const [factor, setFactor] = useState(2)
  const [enhance, setEnhance] = useState(false)
  const [trimmedOnly, setTrimmedOnly] = useState(false)
  const [result, setResult] = useState<Result | null>(null)

  useEffect(() => {
    setRecs([])
    setResult(null)
  }, [videoPath])

  const advise = async () => {
    if (!videoPath) return
    setLoadingRecs(true)
    try {
      const res = await postJSON<{ recommendations: Rec[] }>('/api/ai/improve/recommend', { video_path: videoPath, brief, analysis })
      setRecs(res.recommendations)
      setStabilize(res.recommendations.some((r) => r.op === 'stabilize'))
      setUpscale(res.recommendations.some((r) => r.op === 'upscale'))
      setInterp(res.recommendations.some((r) => r.op === 'interpolate'))
      setEnhance(res.recommendations.some((r) => r.op === 'enhance'))
      if (res.recommendations.length === 0) toast.success('Nothing obvious to improve')
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not check the video')
    } finally {
      setLoadingRecs(false)
    }
  }

  const run = async () => {
    if (!videoPath) return
    const ops: Record<string, unknown> = {}
    if (stabilize) ops.stabilize = { smoothing }
    if (upscale) ops.upscale = { scale, model }
    if (interp) ops.interpolate = { mode, factor }
    if (enhance) ops.enhance = true
    if (trimmedOnly && trimEnd > trimStart) {
      ops.start = trimStart
      ops.length = trimEnd - trimStart
    }
    setResult(null)
    const res = await job.run('/api/ai/improve/run', { video_path: videoPath, ops })
    if (res) setResult(res)
  }

  const picked = [stabilize, upscale && !!engines?.realesrgan, interp && !!engines?.rife, enhance].filter(Boolean).length
  const row = 'flex items-start gap-2 text-[11px] text-ink-200 mt-2'
  return (
    <div>
      <p className="text-[11px] text-ink-400 mt-1 leading-relaxed">Makes a new, better copy of your video. The original is never touched.</p>
      <button onClick={() => void advise()} disabled={!videoPath || loadingRecs} className="mt-2 w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50">
        {loadingRecs ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5 text-amber-400" />} What would help this video?
      </button>
      {recs.length > 0 && <ul className="mt-2 space-y-1 text-[11px] text-ink-300">{recs.map((r) => <li key={r.op} className="flex gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" /><span><b>{OP_LABEL[r.op]}:</b> {r.why}</span></li>)}</ul>}

      <label className={row}><input type="checkbox" className="mt-0.5 accent-signal-500" checked={enhance} onChange={(e) => setEnhance(e.target.checked)} /><span><b>Fix exposure & colour</b><span className="block text-[10px] text-ink-500">Measures brightness, contrast and saturation, then corrects only what is off.</span></span></label>

      <label className={row}><input type="checkbox" className="mt-0.5 accent-signal-500" checked={stabilize} onChange={(e) => setStabilize(e.target.checked)} disabled={engines ? !engines.vidstab : false} /><span className="flex-1"><b>Steady shaky footage</b><span className="block text-[10px] text-ink-500">Smooths hand-held camera motion (two passes).</span>
        {stabilize && <input type="range" min={5} max={40} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} className="w-full accent-signal-500 mt-1" aria-label="Smoothing" />}</span></label>

      <label className={row}><input type="checkbox" className="mt-0.5 accent-signal-500" checked={upscale} onChange={(e) => setUpscale(e.target.checked)} disabled={!engines?.realesrgan} /><span className="flex-1"><b>AI upscale</b><span className="block text-[10px] text-ink-500">Real-ESRGAN: adds sharpness and detail to small or soft video.</span>
        {upscale && engines?.realesrgan && (
          <span className="flex gap-1.5 mt-1.5">
            {[2, 3, 4].map((n) => <button type="button" key={n} onClick={() => setScale(n)} className={`px-2 py-0.5 rounded text-[10px] font-semibold ${scale === n ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300'}`}>×{n}</button>)}
            <button type="button" onClick={() => setModel(model === 'fast' ? 'photo' : 'fast')} className="ml-auto px-2 py-0.5 rounded text-[10px] bg-ink-800 text-ink-300">{model === 'fast' ? 'Fast model' : 'Photo model (slower)'}</button>
          </span>
        )}</span></label>
      {engines && !engines.realesrgan && <EngineInstall id="realesrgan-ncnn" label="the AI upscaler" />}

      <label className={row}><input type="checkbox" className="mt-0.5 accent-signal-500" checked={interp} onChange={(e) => setInterp(e.target.checked)} disabled={!engines?.rife} /><span className="flex-1"><b>Smoother motion / slow motion</b><span className="block text-[10px] text-ink-500">RIFE invents the frames in between.</span>
        {interp && engines?.rife && (
          <span className="flex gap-1.5 mt-1.5 flex-wrap">
            <button type="button" onClick={() => setMode('smooth')} className={`px-2 py-0.5 rounded text-[10px] font-semibold ${mode === 'smooth' ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300'}`}>Smoother (higher fps)</button>
            <button type="button" onClick={() => setMode('slowmo')} className={`px-2 py-0.5 rounded text-[10px] font-semibold ${mode === 'slowmo' ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300'}`}>Slow motion</button>
            {[2, 4].map((n) => <button type="button" key={n} onClick={() => setFactor(n)} className={`px-2 py-0.5 rounded text-[10px] font-semibold ${factor === n ? 'bg-ink-600 text-white' : 'bg-ink-800 text-ink-300'}`}>×{n}</button>)}
          </span>
        )}</span></label>
      {engines && !engines.rife && <EngineInstall id="rife-ncnn" label="frame interpolation" />}

      {trimEnd > trimStart && <label className={row}><input type="checkbox" className="mt-0.5 accent-signal-500" checked={trimmedOnly} onChange={(e) => setTrimmedOnly(e.target.checked)} /><span>Only the part I trimmed<span className="block text-[10px] text-ink-500">Much faster for long videos.</span></span></label>}

      <button onClick={() => void run()} disabled={!videoPath || picked === 0 || job.running} className="mt-3 w-full py-2 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
        <Wand2 className="w-4 h-4" /> Improve my video
      </button>
      <JobStatus job={job} onDismiss={job.clearError} />
      {result && (
        <div className="mt-3 rounded-xl border border-emerald-500/40 bg-emerald-500/5 p-3 text-[11px] text-ink-200">
          <div className="font-semibold text-emerald-300 flex items-center gap-1.5"><CheckCircle2 className="w-4 h-4" /> Done: {result.name}</div>
          <ul className="mt-1 text-[10px] text-ink-400 space-y-0.5">
            {result.steps.map((s, i) => <li key={i}>{OP_LABEL[s.op] || s.op}{s.width ? ` → ${s.width}×${s.height}` : ''}{s.changes ? `: ${s.changes.join('; ')}` : ''}</li>)}
          </ul>
          <button onClick={() => onUseVideo(result.path, trimmedOnly || result.steps.some((s) => s.op === 'interpolate' && s.mode === 'slowmo'))} className="mt-2 w-full py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold">Use the improved video</button>
        </div>
      )}
    </div>
  )
}
