import React, { useState } from 'react'
import {
  ScanSearch,
  Loader2,
  Scissors,
  ImagePlus,
  Type,
  Music,
  ZoomIn,
  Volume2,
  Check,
  Gauge,
  VolumeX,
  Film,
  Wand2,
} from 'lucide-react'
import type { Analysis, EditState, Suggestion } from '../../types'
import { runTask } from '../../lib/api'
import { fmtTime } from '../../lib/timing'
import { toast } from '../../lib/toast'
import { PanelShell, Section, Slider } from '../ui'
import { ImproveSection } from '../AI/ImproveSection'
import { VisionSection } from '../AI/VisionSection'
import type { VisionResult } from '../../lib/ai'
import { Brain, Sparkles } from 'lucide-react'

interface AnalyzePanelProps {
  videoPath: string | null
  analysis: Analysis | null
  onAnalysis: (a: Analysis | null) => void
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  onSeek: (t: number) => void
  onAddTitle: (start: number, end: number) => void
  onAddImageAt: (start: number, end: number) => void
  onOpenMusic: () => void
  /** AI read of the video (kept by the app so other tabs can use it). */
  vision: VisionResult | null
  onVision: (r: VisionResult | null) => void
  duration: number
  language: string
  transcript: string
  onApplyLook: (lookId: string) => void
  onMakeMusic: (styleId: string) => void
  onMakeImage: (prompt: string, at: number) => void
  onUseVideo: (path: string, timingChanged: boolean) => void
  onOpenModels: () => void
}

const SEVERITY: Record<Suggestion['severity'], string> = {
  high: 'border-rose-500/50 bg-rose-500/5',
  medium: 'border-amber-500/40 bg-amber-500/5',
  low: 'border-ink-700 bg-ink-900/40',
}

const ACTION_LABEL: Record<Suggestion['action'], { label: string; Icon: typeof Scissors }> = {
  cut: { label: 'Cut it', Icon: Scissors },
  image: { label: 'Cover with picture', Icon: ImagePlus },
  title: { label: 'Add title', Icon: Type },
  music: { label: 'Add music', Icon: Music },
  zoom: { label: 'Zoom in', Icon: ZoomIn },
  normalize: { label: 'Fix loudness', Icon: Volume2 },
  none: { label: '', Icon: Check },
}

/**
 * Video analyzer: finds silences, dead air, static shots, black frames and
 * pacing problems (backend/analyzer.py), then offers one-click fixes that
 * write straight into the edit (cuts, zooms, titles, pictures, music).
 */
export const AnalyzePanel: React.FC<AnalyzePanelProps> = ({
  videoPath,
  analysis,
  onAnalysis,
  edit,
  onEditPatch,
  onSeek,
  onAddTitle,
  onAddImageAt,
  onOpenMusic,
  vision,
  onVision,
  duration,
  language,
  transcript,
  onApplyLook,
  onMakeMusic,
  onMakeImage,
  onUseVideo,
  onOpenModels,
}) => {
  const [running, setRunning] = useState(false)
  const [minSilence, setMinSilence] = useState(0.6)
  const [pad, setPad] = useState(0.12)
  const [done, setDone] = useState<Set<string>>(new Set())

  const run = async () => {
    if (!videoPath) return
    setRunning(true)
    setDone(new Set())
    try {
      const res = await runTask('/api/analyze', { video_path: videoPath, min_silence: minSilence, pad })
      if (res.analysis) {
        onAnalysis(res.analysis)
        toast.success(`Analysis done — ${res.analysis.suggestions.length} suggestions`)
      }
    } catch (err) {
      toast.error(`Analysis failed: ${err instanceof Error ? err.message : err}`)
    } finally {
      setRunning(false)
    }
  }

  const addCuts = (ranges: number[][]) => {
    const next = [...edit.cuts, ...ranges].sort((a, b) => a[0] - b[0])
    onEditPatch({ cuts: next })
  }

  const silenceCuts = (): number[][] =>
    (analysis?.audio.silences ?? [])
      .map((s) => [s.start + pad, s.end - pad])
      .filter(([a, b]) => b - a >= 0.3)

  const apply = (s: Suggestion) => {
    switch (s.action) {
      case 'cut':
        addCuts([[s.start, s.end]])
        break
      case 'zoom':
        onEditPatch({ zooms: [...edit.zooms, { start: s.start, end: Math.min(s.end, s.start + 4), amount: 0.5 }] })
        break
      case 'title':
        onAddTitle(s.start, s.end)
        break
      case 'image':
        onAddImageAt(s.start, s.end)
        break
      case 'music':
        onOpenMusic()
        break
      case 'normalize':
        onEditPatch({ audioFx: { ...edit.audioFx, normalize: true } })
        break
      default:
        return
    }
    setDone((d) => new Set(d).add(s.id))
  }

  const cuts = silenceCuts()
  const saved = cuts.reduce((sum, [a, b]) => sum + (b - a), 0)

  return (
    <PanelShell wide>
      <Section icon={<ScanSearch className="w-4 h-4" />} title="Video analyzer" accent="text-teal-300">
        <p className="text-[11px] text-ink-400 mt-2 leading-relaxed">
          Listens for pauses and dead air, watches for static shots, black frames and missing cuts, then suggests fixes you can apply in one click.
        </p>
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Shortest pause" value={`${minSilence.toFixed(1)}s`} min={0.3} max={3} step={0.1} v={minSilence} onChange={setMinSilence} accent="cyan" />
          <Slider label="Keep breathing room" value={`${Math.round(pad * 1000)}ms`} min={0} max={0.4} step={0.02} v={pad} onChange={setPad} accent="cyan" />
        </div>
        <button
          onClick={run}
          disabled={!videoPath || running}
          className="mt-2 w-full py-2 rounded-lg cta text-xs font-bold text-white disabled:opacity-50 flex items-center justify-center gap-1.5"
        >
          {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <ScanSearch className="w-4 h-4" />}
          {running ? 'Analyzing sound and picture…' : analysis ? 'Analyze again' : 'Analyze this video'}
        </button>
      </Section>

      {analysis && (
        <>
          <div className="grid grid-cols-3 gap-1.5">
            <Stat Icon={Gauge} label="Pace score" value={`${analysis.pace_score}`} tone={analysis.pace_score >= 70 ? 'text-emerald-300' : analysis.pace_score >= 45 ? 'text-amber-300' : 'text-rose-300'} />
            <Stat Icon={VolumeX} label="Silent" value={`${(analysis.audio.silent_seconds ?? 0).toFixed(1)}s`} tone="text-sky-300" />
            <Stat Icon={Film} label="Cuts / min" value={`${analysis.cuts_per_minute}`} tone="text-violet-300" />
          </div>

          <Section icon={<Wand2 className="w-4 h-4" />} title="Quick fixes" accent="text-teal-300">
            <button
              onClick={() => {
                addCuts(cuts)
                toast.success(`Removed ${cuts.length} pauses (${saved.toFixed(1)}s shorter)`)
              }}
              disabled={cuts.length === 0}
              className="mt-2 w-full py-2 rounded-lg bg-rose-500/15 border border-rose-500/40 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/25 disabled:opacity-40 flex items-center justify-center gap-1.5"
            >
              <Scissors className="w-3.5 h-3.5" />
              {cuts.length ? `Jump-cut all ${cuts.length} pauses (−${saved.toFixed(1)}s)` : 'No pauses to remove'}
            </button>
            <div className="grid grid-cols-2 gap-1.5 mt-1.5">
              <button
                onClick={() => {
                  const zooms = (analysis.video.scenes.length ? analysis.video.scenes : [])
                    .concat(analysis.video.static.map((s) => s.start + 2))
                    .slice(0, 20)
                    .map((t) => ({ start: t, end: t + 2.5, amount: 0.45 }))
                  if (!zooms.length) {
                    toast.info('No static stretches to zoom')
                    return
                  }
                  onEditPatch({ zooms: [...edit.zooms, ...zooms] })
                  toast.success(`Added ${zooms.length} zoom punch-ins`)
                }}
                className="py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 flex items-center justify-center gap-1"
              >
                <ZoomIn className="w-3.5 h-3.5 text-teal-300" /> Auto zooms
              </button>
              <button
                onClick={() => {
                  onEditPatch({ transition: 'zoom' })
                  toast.success('Zoom transition at every cut')
                }}
                className="py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 flex items-center justify-center gap-1"
              >
                <Film className="w-3.5 h-3.5 text-teal-300" /> Punch on cuts
              </button>
            </div>
          </Section>

          <Section icon={<ScanSearch className="w-4 h-4" />} title={`Suggestions (${analysis.suggestions.length})`} accent="text-teal-300">
            <div className="mt-2 space-y-1.5">
              {analysis.suggestions.map((s) => {
                const action = ACTION_LABEL[s.action]
                const isDone = done.has(s.id)
                return (
                  <div key={s.id} className={`rounded-lg border p-2 ${SEVERITY[s.severity]}`}>
                    <div className="flex items-center gap-2">
                      <button onClick={() => onSeek(s.start)} className="text-[10px] font-mono text-teal-300 hover:underline" title="Jump there">
                        {fmtTime(s.start)}
                      </button>
                      <span className="text-[11px] font-semibold text-ink-100 flex-1">{s.title}</span>
                      {s.action !== 'none' && (
                        <button
                          onClick={() => apply(s)}
                          disabled={isDone}
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold flex items-center gap-1 ${
                            isDone ? 'bg-emerald-600/30 text-emerald-200' : 'bg-signal-600 hover:bg-signal-500 text-white'
                          }`}
                        >
                          {isDone ? <Check className="w-3 h-3" /> : <action.Icon className="w-3 h-3" />}
                          {isDone ? 'Done' : action.label}
                        </button>
                      )}
                    </div>
                    <p className="text-[10px] text-ink-400 mt-0.5 leading-snug">{s.detail}</p>
                    {s.action === 'image' && !isDone && s.end - s.start > 0.3 && (
                      <button onClick={() => { addCuts([[s.start, s.end]]); setDone((d) => new Set(d).add(s.id)) }} className="mt-1 text-[10px] text-rose-300 hover:underline">
                        or cut it instead
                      </button>
                    )}
                  </div>
                )
              })}
              {analysis.suggestions.length === 0 && <p className="text-[11px] text-emerald-300">Nothing to fix — nice pacing!</p>}
            </div>
          </Section>

          {analysis.audio.loudness.length > 0 && (
            <Section icon={<Volume2 className="w-4 h-4" />} title="Loudness over time" accent="text-sky-300">
              <div className="mt-2 h-14 flex items-end gap-px cursor-pointer" title="Click to jump">
                {analysis.audio.loudness.map((db, i) => {
                  const h = Math.max(2, Math.min(100, ((db + 60) / 60) * 100))
                  return (
                    <div
                      key={i}
                      onClick={() => onSeek(i)}
                      className={`flex-1 rounded-t-sm ${db < (analysis.audio.threshold_db ?? -45) ? 'bg-ink-700' : 'bg-sky-500/70 hover:bg-sky-400'}`}
                      style={{ height: `${h}%` }}
                    />
                  )
                })}
              </div>
              <p className="text-[10px] text-ink-500 mt-1">Grey bars are quiet seconds. Silences are also shaded on the timeline.</p>
            </Section>
          )}
        </>
      )}

      <Section icon={<Brain className="w-4 h-4" />} title="AI understanding" accent="text-fuchsia-300">
        <VisionSection
          videoPath={videoPath} duration={duration} language={language} transcript={transcript} analysis={analysis}
          result={vision} onResult={onVision} onSeek={onSeek} onApplyLook={onApplyLook} onMakeMusic={onMakeMusic}
          onMakeImage={onMakeImage} onOpenModels={onOpenModels}
        />
      </Section>

      <Section icon={<Sparkles className="w-4 h-4" />} title="Improve the picture" accent="text-emerald-300">
        <ImproveSection videoPath={videoPath} brief={vision?.brief ?? null} analysis={analysis} trimStart={edit.trimStart} trimEnd={edit.trimEnd} onUseVideo={onUseVideo} />
      </Section>
    </PanelShell>
  )
}

const Stat: React.FC<{ Icon: typeof Gauge; label: string; value: string; tone: string }> = ({ Icon, label, value, tone }) => (
  <div className="rounded-xl border border-ink-800 bg-ink-925 p-2 text-center">
    <Icon className={`w-4 h-4 mx-auto ${tone}`} />
    <div className={`text-base font-bold font-mono ${tone}`}>{value}</div>
    <div className="text-[9px] text-ink-500 uppercase tracking-wide">{label}</div>
  </div>
)
