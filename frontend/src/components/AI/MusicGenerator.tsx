import React, { useEffect, useRef, useState } from 'react'
import { Download, Lightbulb, Music, Plus, RefreshCw, Sparkles, Wand2 } from 'lucide-react'
import { assetDrag, downloadFile, fileNameFor } from '../../lib/assets'
import type { Analysis } from '../../types'
import type { AiBrief, MusicStyle, MusicSuggestion, MusicTrackResult } from '../../lib/ai'
import { mediaUrl, useAiJob } from '../../lib/ai'
import { useTaskLabel } from '../../lib/aiContext'
import { getJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Badge, Field, JobStatus, inputCls } from './aiUi'
import { Select } from '../Select'
import type { LibraryPick } from '../Audio/MusicLibrary'

interface Props {
  /** Length of the video in seconds (0 when none is open). */
  videoSeconds: number
  analysis: Analysis | null
  brief: AiBrief | null
  transcript: string
  onAddTrack: (pick: LibraryPick) => void
  onOpenModels: () => void
  onOpenLibrary?: () => void
  /** A style chosen elsewhere (e.g. the Analyze tab's suggestion). */
  presetStyle?: string
}

const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`

/** Instrumental music from a description, made on this computer (or by a music provider). */
export const MusicGenerator: React.FC<Props> = ({ videoSeconds, analysis, brief, transcript, onAddTrack, onOpenModels, onOpenLibrary, presetStyle }) => {
  const engine = useTaskLabel('music')
  const [styles, setStyles] = useState<MusicStyle[]>([])
  const [style, setStyle] = useState<string>('chill_lofi')
  const [prompt, setPrompt] = useState('')
  const [seconds, setSeconds] = useState(60)
  const [bpm, setBpm] = useState('')
  const [variations, setVariations] = useState(1)
  const [tracks, setTracks] = useState<MusicTrackResult[]>([])
  const [added, setAdded] = useState<Set<string>>(new Set())
  const job = useAiJob<{ tracks: MusicTrackResult[] }>()
  const suggestJob = useAiJob<MusicSuggestion>()
  const [suggestion, setSuggestion] = useState<MusicSuggestion | null>(null)
  const seeded = useRef(false)

  useEffect(() => {
    getJSON<MusicStyle[]>('/api/ai/music/moods').then(setStyles).catch(() => undefined)
  }, [])
  // Default the length to the video once it is known.
  useEffect(() => {
    if (videoSeconds > 0 && !seeded.current) {
      setSeconds(Math.max(10, Math.min(300, Math.ceil(videoSeconds) + 2)))
      seeded.current = true
    }
  }, [videoSeconds])
  useEffect(() => {
    if (presetStyle) setStyle(presetStyle)
  }, [presetStyle])

  const current = styles.find((s) => s.id === style)

  const generate = async () => {
    const res = await job.run('/api/ai/music/generate', {
      mood: style, caption: prompt.trim(), duration: seconds, bpm: Number(bpm) || 0, variations, seed: -1,
    })
    if (res) setTracks((t) => [...res.tracks, ...t])
  }

  const suggest = async () => {
    const res = await suggestJob.run('/api/ai/music/suggest', { brief, analysis, transcript, language: 'en' })
    if (res) {
      setSuggestion(res)
      if (res.styles[0]) setStyle(res.styles[0].id)
      if (res.bpm) setBpm(String(res.bpm))
    }
  }

  const add = (t: MusicTrackResult) => {
    onAddTrack({ path: t.path, url: mediaUrl(t.path), name: `AI music · ${current?.label || 'custom'}`, duration: t.seconds, kind: 'music', credit: 'AI-generated music (ACE-Step 1.5)' })
    setAdded((a) => new Set(a).add(t.path))
    toast.success('Added to the Audio tab')
  }

  return (
    <div className="space-y-3">
      {!engine.label && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
          No music engine is set up yet. <button className="underline font-semibold" onClick={onOpenModels}>Set up the music engine and model in AI Models</button>, or add a music server as a provider.
        </div>
      )}

      <div className="tile rounded-xl p-2.5">
        <button onClick={() => void suggest()} disabled={suggestJob.running || (!brief && !analysis)} className="w-full flex items-center justify-center gap-1.5 py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-100 disabled:opacity-50" title={!brief && !analysis ? 'Analyze the video first (Analyze tab)' : ''}>
          <Lightbulb className="w-3.5 h-3.5 text-amber-400" /> Suggest music for my video
        </button>
        <JobStatus job={suggestJob} onDismiss={suggestJob.clearError} />
        {!brief && !analysis && <p className="text-[10px] text-ink-500 mt-1.5">Run the Analyze tab first so the suggestion knows what your video is like.</p>}
        {suggestion && (
          <div className="mt-2 space-y-1.5">
            {suggestion.styles.slice(0, 3).map((s) => (
              <button key={s.id} onClick={() => setStyle(s.id)} className={`w-full text-left rounded-lg border p-2 text-[11px] ${style === s.id ? 'border-signal-500 bg-signal-500/10' : 'border-ink-800 hover:border-ink-600'}`}>
                <span className="font-semibold text-ink-100">{s.label}</span>
                <span className="block text-ink-400">{s.why}</span>
              </button>
            ))}
            {suggestion.custom_prompt && (
              <button onClick={() => setPrompt(suggestion.custom_prompt)} className="w-full text-left text-[11px] text-ink-300 hover:text-ink-200">Use the written prompt: <i className="text-ink-400">“{suggestion.custom_prompt}”</i></button>
            )}
            {suggestion.search_terms.length > 0 && (
              <div className="flex flex-wrap items-center gap-1 text-[10px] text-ink-500">Free library search: {suggestion.search_terms.map((t) => <Badge key={t} tone="ink">{t}</Badge>)}
                {onOpenLibrary && <button className="text-ink-300 underline ml-1" onClick={onOpenLibrary}>open</button>}</div>
            )}
            <p className="text-[10px] text-ink-500">{suggestion.engine === 'ai' ? `Refined by ${suggestion.model}.` : 'Based on the measured pace and speech.'}</p>
          </div>
        )}
      </div>

      <div>
        <div className="text-[11px] text-ink-400 mb-1.5">Style</div>
        <div className="flex flex-wrap gap-1.5">
          {styles.map((s) => (
            <button key={s.id} onClick={() => setStyle(s.id)} className={`px-2 py-1 rounded-md text-[10px] font-semibold transition ${style === s.id ? 'bg-signal-600 text-white shadow' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{s.label}</button>
          ))}
        </div>
      </div>

      <Field label="Describe it yourself (optional)" hint={current ? `Style says: “${current.caption}”` : undefined}>
        <textarea className={`${inputCls} h-16`} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="e.g. calm piano with soft rain, slow and warm" maxLength={400} />
      </Field>

      <div className="grid grid-cols-3 gap-2">
        <div className="col-span-3">
          <label className="block text-[11px] text-ink-400">
            <span className="flex justify-between"><span>Length</span><span className="font-mono text-ink-300">{fmt(seconds)}</span></span>
            <input type="range" min={10} max={300} step={5} value={seconds} onChange={(e) => setSeconds(Number(e.target.value))} className="w-full accent-signal-500" />
          </label>
          {videoSeconds > 0 && <button onClick={() => setSeconds(Math.max(10, Math.min(300, Math.ceil(videoSeconds) + 2)))} className="text-[10px] text-ink-300 hover:text-ink-200">Match my video ({fmt(videoSeconds)})</button>}
        </div>
        <Field label="Tempo (BPM)"><input className={inputCls} inputMode="numeric" value={bpm} onChange={(e) => setBpm(e.target.value.replace(/\D/g, '').slice(0, 3))} placeholder={current ? `${current.bpm[0]}–${current.bpm[1]}` : 'auto'} /></Field>
        <Field label="Versions">
          <Select className={inputCls} value={variations} onChange={setVariations} ariaLabel="Versions" options={[1, 2, 3].map((n) => ({ value: n, label: String(n) }))} />
        </Field>
      </div>

      <button onClick={() => void generate()} disabled={job.running || !engine.label} className="w-full py-2 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
        <Wand2 className="w-4 h-4" /> <span className="whitespace-nowrap">Make music</span>{engine.label ? <span className="font-normal opacity-80 min-w-0 truncate">· {engine.label}</span> : null}
      </button>
      <p className="text-[10px] text-ink-500 leading-snug">Instrumental only. The first track loads the models (about a minute); a minute of music then takes well under a minute on a good GPU.</p>
      <JobStatus job={job} onDismiss={job.clearError} />

      {tracks.length > 0 && (
        <div className="space-y-2">
          <div className="flex items-center text-[11px] font-bold text-ink-300 gap-1.5"><Music className="w-3.5 h-3.5 text-signal-400" /> Your tracks</div>
          {tracks.map((t) => (
            <div key={t.path} className="rounded-xl border border-ink-800 bg-ink-950 p-2.5 cursor-grab" title="Drag onto the timeline" {...assetDrag({ type: 'audio', path: t.path, url: mediaUrl(t.path), name: `AI music · ${current?.label || 'custom'}`, kind: 'music', duration: t.seconds, credit: 'AI-generated music (ACE-Step 1.5)' })}>
              <div className="flex items-center gap-1.5 text-[10px] text-ink-400 mb-1.5 flex-wrap">
                <Badge tone="violet">{fmt(t.seconds)}</Badge>{t.bpm ? <Badge tone="ink">{t.bpm} BPM</Badge> : null}{t.key ? <Badge tone="ink">{t.key}</Badge> : null}
              </div>
              <audio controls preload="none" src={mediaUrl(t.path)} className="w-full h-8" />
              <div className="flex gap-1.5 mt-2">
                <button onClick={() => add(t)} disabled={added.has(t.path)} className="flex-1 flex items-center justify-center gap-1 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold disabled:bg-emerald-700"><Plus className="w-3.5 h-3.5" /> {added.has(t.path) ? 'Added' : 'Add to video'}</button>
                <button onClick={() => downloadFile(mediaUrl(t.path), fileNameFor(`AI music ${current?.label || ''}`, t.path))} className="px-2.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200" aria-label="Download the song" title="Download"><Download className="w-3.5 h-3.5" /></button>
                <button onClick={() => void generate()} disabled={job.running} className="px-2.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200" aria-label="Make another version"><RefreshCw className="w-3.5 h-3.5" /></button>
              </div>
            </div>
          ))}
        </div>
      )}
      {tracks.length === 0 && !job.running && <p className="flex items-center gap-1 text-[10px] text-ink-600"><Sparkles className="w-3 h-3" /> Tracks you make appear here.</p>}
    </div>
  )
}
