import React, { useState } from 'react'
import { AlertTriangle, Check, Copy, Eye, Image as ImageIcon, Music, Palette } from 'lucide-react'
import type { AiBrief, VisionResult } from '../../lib/ai'
import { useAiJob } from '../../lib/ai'
import { useTaskLabel } from '../../lib/aiContext'
import { copyPlain } from '../../lib/links'
import { fmtTime } from '../../lib/timing'
import { toast } from '../../lib/toast'
import { Badge, JobStatus } from './aiUi'

interface Props {
  videoPath: string | null
  duration: number
  language: string
  transcript: string
  analysis: unknown
  result: VisionResult | null
  onResult: (r: VisionResult | null) => void
  onSeek: (t: number) => void
  onApplyLook: (lookId: string) => void
  onMakeMusic: (styleId: string) => void
  onMakeImage: (prompt: string, at: number) => void
  onOpenModels: () => void
}

const copy = async (text: string) => ((await copyPlain(text)) ? toast.success('Copied') : toast.error('Could not copy'))
const ISSUE_TONE: Record<string, 'amber' | 'rose'> = { dark: 'amber', overexposed: 'amber', blurry: 'rose', shaky: 'rose', cluttered: 'amber' }

/** Show the editing brief and the frame and audio samples that informed it. */
export const VisionSection: React.FC<Props> = ({ videoPath, duration, language, transcript, analysis, result, onResult, onSeek, onApplyLook, onMakeMusic, onMakeImage, onOpenModels }) => {
  const engine = useTaskLabel('vision')
  const job = useAiJob<VisionResult>()
  const [frames, setFrames] = useState(8)
  const [appliedLook, setAppliedLook] = useState(false)

  const run = async () => {
    if (!videoPath) return
    setAppliedLook(false)
    const res = await job.run('/api/ai/vision/analyze', { video_path: videoPath, duration, language, frames, transcript, analysis })
    if (res) onResult(res)
  }
  const b: AiBrief | null = result?.brief ?? null
  const audio = result?.audio

  return (
    <div>
      {!engine.label && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200 mt-2">
          No vision model is set up. <button className="underline font-semibold" onClick={onOpenModels}>Open AI Models</button> and download Qwen3-VL 4B (or Gemma 4 E4B), or add a provider that can see images.
        </div>
      )}
      <label className="block text-[11px] text-ink-400 mt-2">
        <span className="flex justify-between"><span>Frames to look at</span><span className="font-mono text-ink-300">{frames}</span></span>
        <input type="range" min={4} max={16} step={1} value={frames} onChange={(e) => setFrames(Number(e.target.value))} className="w-full accent-fuchsia-500" />
      </label>
      <button onClick={() => void run()} disabled={!videoPath || job.running || !engine.label} className="mt-2 w-full py-2 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
        <Eye className="w-4 h-4" /> <span className="whitespace-nowrap">Analyze my video</span>{engine.label ? <span className="font-normal opacity-80 min-w-0 truncate">· {engine.label}</span> : null}
      </button>
      <JobStatus job={job} onDismiss={job.clearError} />

      {result && b && (
        <div className="mt-3 space-y-3">
          {result.warning && <p className="text-[10px] text-amber-300">{result.warning}</p>}
          <div className="rounded-xl border border-fuchsia-500/30 bg-fuchsia-500/5 p-3">
            <p className="text-[12px] text-ink-100 leading-relaxed" dir="auto">{b.summary}</p>
            <div className="flex flex-wrap gap-1.5 mt-2">
              <Badge tone="violet">{b.topic}</Badge>{b.genre && <Badge tone="ink">{b.genre}</Badge>}<Badge tone="sky">mood: {b.mood}</Badge>
            </div>
            <div className="mt-2 flex items-center gap-2 text-[10px] text-ink-400">
              Energy
              <div className="flex gap-0.5">{[1, 2, 3, 4, 5].map((n) => <span key={n} className={`w-4 h-1.5 rounded-full ${n <= b.energy ? 'bg-fuchsia-400' : 'bg-ink-700'}`} />)}</div>
              <span className="font-mono">{b.energy}/5</span>
            </div>
          </div>

          {(b.strengths.length > 0 || b.problems.length > 0) && (
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div><div className="text-[10px] font-bold uppercase text-emerald-400 mb-1">Working well</div><ul className="space-y-1 text-ink-300">{b.strengths.map((s, i) => <li key={i} className="flex gap-1" dir="auto"><Check className="w-3 h-3 text-emerald-400 shrink-0 mt-0.5" />{s}</li>)}</ul></div>
              <div><div className="text-[10px] font-bold uppercase text-amber-400 mb-1">Could be better</div><ul className="space-y-1 text-ink-300">{b.problems.map((s, i) => <li key={i} className="flex gap-1" dir="auto"><AlertTriangle className="w-3 h-3 text-amber-400 shrink-0 mt-0.5" />{s}</li>)}</ul></div>
            </div>
          )}

          <div className="flex flex-wrap gap-1.5">
            <button onClick={() => onMakeMusic(b.music_style)} className="flex items-center gap-1 px-2 py-1 rounded-md bg-fuchsia-500/15 hover:bg-fuchsia-500/25 text-fuchsia-200 text-[10px] font-semibold"><Music className="w-3 h-3" /> Make {b.music_style.replace(/_/g, ' ')} music</button>
            {b.look !== 'none' && (
              <button onClick={() => { onApplyLook(b.look); setAppliedLook(true) }} disabled={appliedLook} className="flex items-center gap-1 px-2 py-1 rounded-md bg-sky-500/15 hover:bg-sky-500/25 text-sky-200 text-[10px] font-semibold disabled:opacity-60"><Palette className="w-3 h-3" /> {appliedLook ? 'Look applied' : `Try the ${b.look} look`}</button>
            )}
          </div>

          {b.titles.length > 0 && (
            <div>
              <div className="text-[10px] font-bold uppercase text-ink-500 mb-1">Title ideas</div>
              {b.titles.map((t, i) => (
                <div key={i} className="flex items-start gap-1.5 text-[11px] text-ink-200 py-0.5"><span className="flex-1 min-w-0 break-words" dir="auto">{t}</span><button onClick={() => void copy(t)} className="text-ink-500 hover:text-white shrink-0" aria-label="Copy title"><Copy className="w-3 h-3" /></button></div>
              ))}
              {b.hashtags.length > 0 && <button onClick={() => void copy(b.hashtags.map((h) => `#${h}`).join(' '))} className="mt-1 text-[10px] text-sky-300 hover:text-sky-200 text-left break-words">{b.hashtags.map((h) => `#${h}`).join(' ')} · copy</button>}
            </div>
          )}

          {b.image_ideas.length > 0 && (
            <div>
              <div className="text-[10px] font-bold uppercase text-ink-500 mb-1">Where a picture would help</div>
              {b.image_ideas.map((i, k) => (
                <div key={k} className="flex items-center gap-2 text-[11px] py-1">
                  <button onClick={() => onSeek(i.at)} className="font-mono text-teal-300 hover:underline shrink-0">{fmtTime(i.at)}</button>
                  <span className="flex-1 min-w-0 text-ink-300 break-words" dir="auto">{i.idea}</span>
                  <button onClick={() => onMakeImage(i.prompt, i.at)} className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-sky-600/30 hover:bg-sky-600/50 text-sky-100 text-[10px] shrink-0"><ImageIcon className="w-3 h-3" /> Draw</button>
                </div>
              ))}
            </div>
          )}

          <details className="text-[11px]">
            <summary className="cursor-pointer text-ink-400 hover:text-white">What the AI saw, frame by frame ({result.frames.length})</summary>
            <ul className="mt-2 space-y-1.5">
              {result.frames.map((f, i) => (
                <li key={i} className="flex gap-2">
                  <button onClick={() => onSeek(f.t)} className="font-mono text-teal-300 hover:underline w-10 shrink-0 text-left">{fmtTime(f.t)}</button>
                  <span className="flex-1 min-w-0 text-ink-300 break-words" dir="auto">{f.caption}
                    {f.text && <i className="text-amber-200"> “{f.text}”</i>}
                    {f.issues.map((x) => <Badge key={x} tone={ISSUE_TONE[x] || 'amber'}>{x}</Badge>)}
                  </span>
                </li>
              ))}
            </ul>
          </details>
          {audio?.status === 'analyzed' && audio.samples.length > 0 && (
            <details className="text-[11px]">
              <summary className="cursor-pointer text-ink-400 hover:text-white">What the AI heard ({audio.samples.length} {audio.samples.length === 1 ? 'sample' : 'samples'})</summary>
              <ul className="mt-2 space-y-1.5">
                {audio.samples.map((sample) => (
                  <li key={sample.start} className="flex items-start gap-2">
                    <button onClick={() => onSeek(sample.start)} className="font-mono text-teal-300 hover:underline shrink-0 text-left">{fmtTime(sample.start)}–{fmtTime(sample.end)}</button>
                    <span className="min-w-0 break-words text-ink-300" dir="auto">{sample.description}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
          {audio?.status === 'unavailable' && <p className="text-[11px] text-ink-400">Audio samples were unavailable for this analysis.</p>}
          {audio?.status === 'unsupported' && <p className="text-[11px] text-ink-400">Select local LFM3-Omni in AI Models to include sound.</p>}
          <p className="text-[10px] text-ink-600">Written by {result.model}. A small model can misread a scene: treat this as a first draft.</p>
        </div>
      )}
    </div>
  )
}
