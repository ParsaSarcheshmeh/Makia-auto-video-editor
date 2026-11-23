import React, { useEffect, useRef, useState } from 'react'
import {
  Music,
  Zap,
  Mic,
  Square,
  Upload,
  FolderOpen,
  Trash2,
  Volume2,
  VolumeX,
  Repeat,
  Waves,
  Clock,
  Copy,
  Activity,
  ChevronDown,
  ChevronRight,
  Loader2,
} from 'lucide-react'
import type { AudioFx, AudioTrack, EditState } from '../../types'
import { DEFAULT_AUDIO_FX } from '../../types'
import { useEffectsCatalog } from '../../lib/catalog'
import { postJSON, uploadFile } from '../../lib/api'
import { fmtTime } from '../../lib/timing'
import { toast } from '../../lib/toast'
import { copyPlain } from '../../lib/links'
import { Chip, Empty, NumberField, PanelShell, Section, Slider, Toggle } from '../ui'

interface AudioPanelProps {
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  tracks: AudioTrack[]
  onAddTrack: (track: Partial<AudioTrack> & { path: string; url: string; name: string }) => void
  onUpdateTrack: (id: string, patch: Partial<AudioTrack>) => void
  onRemoveTrack: (id: string) => void
  onOpenLibrary: (tab: 'music' | 'sfx' | 'mine') => void
  currentTime: number
  duration: number
  /** Start/stop the video so a voice-over is recorded in sync with it. */
  onPlayVideo: (play: boolean) => void
}

/** Voice changer / EQ block shared by the clip's own sound and every track. */
const FxEditor: React.FC<{ fx: AudioFx; onChange: (fx: AudioFx) => void; allowTempo: boolean }> = ({ fx, onChange, allowTempo }) => {
  const catalog = useEffectsCatalog()
  const presets = (catalog?.audio_presets ?? []).filter((p) => allowTempo || p.group !== 'Music')
  const groups = Array.from(new Set(presets.map((p) => p.group)))
  const set = (p: Partial<AudioFx>) => onChange({ ...fx, ...p })
  return (
    <div className="space-y-1.5">
      {groups.map((g) => (
        <div key={g}>
          <p className="text-[9px] uppercase tracking-wide text-ink-500 mt-1">{g}</p>
          <div className="flex flex-wrap gap-1 mt-0.5">
            {presets
              .filter((p) => p.group === g)
              .map((p) => (
                <Chip key={p.id} active={fx.preset === p.id} onClick={() => set({ preset: p.id })}>
                  {p.name}
                </Chip>
              ))}
          </div>
        </div>
      ))}
      <div className="grid grid-cols-3 gap-2">
        <Slider label="Bass" value={`${fx.bass > 0 ? '+' : ''}${fx.bass}dB`} min={-12} max={12} step={1} v={fx.bass} onChange={(v) => set({ bass: v })} accent="emerald" onReset={() => set({ bass: 0 })} />
        <Slider label="Mid" value={`${fx.mid > 0 ? '+' : ''}${fx.mid}dB`} min={-12} max={12} step={1} v={fx.mid} onChange={(v) => set({ mid: v })} accent="emerald" onReset={() => set({ mid: 0 })} />
        <Slider label="Treble" value={`${fx.treble > 0 ? '+' : ''}${fx.treble}dB`} min={-12} max={12} step={1} v={fx.treble} onChange={(v) => set({ treble: v })} accent="emerald" onReset={() => set({ treble: 0 })} />
      </div>
      <Slider label="Pitch (keeps length)" value={`${fx.pitch > 0 ? '+' : ''}${fx.pitch} st`} min={-12} max={12} step={1} v={fx.pitch} onChange={(v) => set({ pitch: v })} accent="emerald" onReset={() => set({ pitch: 0 })} />
      <div className="grid grid-cols-2 gap-x-2">
        <Toggle checked={fx.denoise} onChange={(v) => set({ denoise: v })} label="Reduce noise" />
        <Toggle checked={fx.normalize} onChange={(v) => set({ normalize: v })} label="Even loudness" />
      </div>
    </div>
  )
}

/**
 * Full-width scrolling script shown while a voice-over records (like the
 * teleprompter in Instagram Edits). Scrolls ~40 px/s × speed; tap to stop.
 */
const Teleprompter: React.FC<{ text: string; speed: number; onStop: () => void }> = ({ text, speed, onStop }) => {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let raf = 0
    let last = performance.now()
    const step = (now: number) => {
      const el = box.current
      if (el) el.scrollTop += ((now - last) / 1000) * 40 * speed
      last = now
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [speed])
  return (
    <div className="fixed inset-x-0 top-0 z-50 p-3 pointer-events-none">
      <div
        ref={box}
        onClick={onStop}
        className="pointer-events-auto mx-auto max-w-3xl h-44 overflow-hidden rounded-2xl bg-black/85 border border-rose-500/50 px-6 py-16 text-center text-2xl leading-relaxed text-white shadow-2xl cursor-pointer"
        dir="auto"
        title="Tap to stop recording"
      >
        <div className="whitespace-pre-wrap pb-40">{text}</div>
      </div>
    </div>
  )
}

export const AudioPanel: React.FC<AudioPanelProps> = ({
  edit,
  onEditPatch,
  tracks,
  onAddTrack,
  onUpdateTrack,
  onRemoveTrack,
  onOpenLibrary,
  currentTime,
  duration,
  onPlayVideo,
}) => {
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const [recording, setRecording] = useState<{ startedAt: number; at: number } | null>(null)
  const [recSeconds, setRecSeconds] = useState(0)
  const [syncVideo, setSyncVideo] = useState(true)
  const [script, setScript] = useState('')
  const [promptSpeed, setPromptSpeed] = useState(1)
  const [busy, setBusy] = useState<string | null>(null)
  const recorder = useRef<MediaRecorder | null>(null)
  const chunks = useRef<Blob[]>([])
  const canRecord = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && window.isSecureContext

  useEffect(() => {
    if (!recording) return
    const t = window.setInterval(() => setRecSeconds((Date.now() - recording.startedAt) / 1000), 200)
    return () => window.clearInterval(t)
  }, [recording])

  // Release the microphone if the panel unmounts mid-recording.
  useEffect(() => () => recorder.current?.stream.getTracks().forEach((t) => t.stop()), [])

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
      const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'].find((m) => MediaRecorder.isTypeSupported(m))
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined)
      chunks.current = []
      const at = currentTime
      rec.ondataavailable = (e) => e.data.size && chunks.current.push(e.data)
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop())
        const type = rec.mimeType || 'audio/webm'
        const blob = new Blob(chunks.current, { type })
        if (blob.size < 1000) {
          toast.info('Recording was empty')
          return
        }
        setBusy('rec')
        try {
          const ext = type.includes('ogg') ? 'ogg' : type.includes('mp4') ? 'm4a' : 'webm'
          const up = await uploadFile(new File([blob], `voiceover.${ext}`, { type }))
          const info = await postJSON<{ duration: number }>('/api/media/info', { path: up.file_path }).catch(() => ({ duration: 0 }))
          onAddTrack({
            kind: 'voice',
            path: up.file_path,
            url: `/api/media/stream?path=${encodeURIComponent(up.file_path)}`,
            name: `Voice-over ${fmtTime(at)}`,
            start: at,
            mediaDuration: info.duration,
          })
          toast.success('Voice-over added')
        } catch (err) {
          toast.error(`Saving the recording failed: ${err instanceof Error ? err.message : err}`)
        } finally {
          setBusy(null)
        }
      }
      rec.start(250)
      recorder.current = rec
      setRecording({ startedAt: Date.now(), at })
      setRecSeconds(0)
      if (syncVideo) onPlayVideo(true)
    } catch (err) {
      toast.error(`Microphone unavailable: ${err instanceof Error ? err.message : err}`)
    }
  }

  const stopRecording = () => {
    recorder.current?.stop()
    recorder.current = null
    setRecording(null)
    if (syncVideo) onPlayVideo(false)
  }

  const uploadAudio = async (files: FileList) => {
    for (const file of Array.from(files)) {
      setBusy('upload')
      try {
        const up = await uploadFile(file)
        const info = await postJSON<{ duration: number; has_audio: boolean }>('/api/media/info', { path: up.file_path })
        if (!info.has_audio) {
          toast.error(`${file.name} has no sound`)
          continue
        }
        onAddTrack({
          kind: file.type.startsWith('video/') ? 'audio' : 'music',
          path: up.file_path,
          url: `/api/media/stream?path=${encodeURIComponent(up.file_path)}`,
          name: file.name,
          mediaDuration: info.duration,
        })
      } catch (err) {
        toast.error(`${file.name}: ${err instanceof Error ? err.message : err}`)
      } finally {
        setBusy(null)
      }
    }
  }

  const detectBeats = async (t: AudioTrack) => {
    setBusy(`beats_${t.id}`)
    try {
      const data = await postJSON<{ tempo: number; beats: number[] }>('/api/audio/beats', { path: t.path })
      onUpdateTrack(t.id, { beats: data.beats })
      toast.success(`${data.beats.length} beats found (${Math.round(data.tempo)} BPM) — shown on the timeline`)
    } catch (err) {
      toast.error(`Beat detection failed: ${err instanceof Error ? err.message : err}`)
    } finally {
      setBusy(null)
    }
  }

  const credits = tracks.filter((t) => t.credit).map((t) => t.credit as string)
  const kindColor: Record<AudioTrack['kind'], string> = {
    music: 'text-emerald-300',
    sfx: 'text-yellow-300',
    voice: 'text-rose-300',
    audio: 'text-sky-300',
  }

  return (
    <PanelShell wide>
      <Section icon={<Music className="w-4 h-4" />} title="Add sound" accent="text-emerald-400">
        <div className="grid grid-cols-2 gap-1.5 mt-2">
          <button onClick={() => onOpenLibrary('music')} className="py-2 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-500/25 flex items-center justify-center gap-1.5">
            <Music className="w-3.5 h-3.5" /> Free music
          </button>
          <button onClick={() => onOpenLibrary('sfx')} className="py-2 rounded-lg bg-yellow-500/10 border border-yellow-500/40 text-[11px] font-semibold text-yellow-200 hover:bg-yellow-500/20 flex items-center justify-center gap-1.5">
            <Zap className="w-3.5 h-3.5" /> Sound effects
          </button>
          <label className="py-2 rounded-lg bg-ink-800 text-[11px] text-ink-200 hover:bg-ink-700 flex items-center justify-center gap-1.5 cursor-pointer">
            {busy === 'upload' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5 text-sky-400" />}
            Upload audio / video
            <input
              type="file"
              accept="audio/*,video/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) uploadAudio(e.target.files)
                e.target.value = ''
              }}
            />
          </label>
          <button onClick={() => onOpenLibrary('mine')} className="py-2 rounded-lg bg-ink-800 text-[11px] text-ink-200 hover:bg-ink-700 flex items-center justify-center gap-1.5">
            <FolderOpen className="w-3.5 h-3.5 text-sky-400" /> My audio
          </button>
        </div>

        <div className="mt-2 rounded-xl border border-rose-500/30 bg-rose-500/5 p-2">
          <div className="flex items-center gap-2">
            {recording ? (
              <button onClick={stopRecording} className="w-9 h-9 rounded-full bg-rose-600 text-white flex items-center justify-center animate-pulse" aria-label="Stop recording">
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            ) : (
              <button
                onClick={startRecording}
                disabled={!canRecord || busy === 'rec'}
                className="w-9 h-9 rounded-full bg-rose-500/20 text-rose-300 hover:bg-rose-500/40 flex items-center justify-center disabled:opacity-40"
                aria-label="Record voice-over"
              >
                {busy === 'rec' ? <Loader2 className="w-4 h-4 animate-spin" /> : <Mic className="w-4 h-4" />}
              </button>
            )}
            <div className="flex-1">
              <p className="text-[11px] font-semibold text-rose-200">{recording ? `Recording… ${recSeconds.toFixed(1)}s` : 'Record a voice-over'}</p>
              <p className="text-[10px] text-ink-500">
                {canRecord ? `Starts at the playhead (${fmtTime(currentTime)}).` : 'Microphone works on this laptop (localhost) — browsers block it on plain http Wi-Fi links.'}
              </p>
            </div>
          </div>
          <Toggle checked={syncVideo} onChange={setSyncVideo} label="Play the video while recording" />
          <details className="mt-2">
            <summary className="text-[11px] text-rose-200 cursor-pointer select-none">Teleprompter (optional)</summary>
            <textarea
              value={script}
              onChange={(e) => setScript(e.target.value)}
              dir="auto"
              rows={4}
              placeholder="Paste what you want to say — it scrolls on screen while you record."
              className="mt-1 w-full bg-ink-950 border border-ink-700 rounded-lg p-2 text-[11px]"
            />
            <Slider label="Scroll speed" value={`${promptSpeed.toFixed(1)}×`} min={0.3} max={3} step={0.1} v={promptSpeed} onChange={setPromptSpeed} accent="rose" />
          </details>
        </div>
      </Section>

      <Section icon={<Waves className="w-4 h-4" />} title={`Tracks (${tracks.length})`} accent="text-sky-400">
        <div className="mt-2 space-y-2">
          {tracks.map((t) => {
            const usable = Math.max(0.1, (t.mediaDuration || 0) - t.trimIn)
            const isOpen = open[t.id]
            return (
              <div key={t.id} className={`rounded-xl border p-2 space-y-1.5 ${t.muted ? 'border-ink-800 opacity-60' : 'border-ink-700'}`}>
                <div className="flex items-center gap-1.5">
                  <button onClick={() => setOpen((o) => ({ ...o, [t.id]: !o[t.id] }))} className="text-ink-400">
                    {isOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  </button>
                  <span className={`text-[9px] uppercase font-bold ${kindColor[t.kind]}`}>{t.kind}</span>
                  <span className="flex-1 truncate text-[11px] text-ink-200" dir="auto" title={t.name}>
                    {t.name}
                  </span>
                  <button onClick={() => onUpdateTrack(t.id, { muted: !t.muted })} className="text-ink-400 hover:text-white" title={t.muted ? 'Unmute' : 'Mute'}>
                    {t.muted ? <VolumeX className="w-3.5 h-3.5 text-rose-400" /> : <Volume2 className="w-3.5 h-3.5" />}
                  </button>
                  <button onClick={() => onRemoveTrack(t.id)} className="text-ink-500 hover:text-rose-400" title="Remove">
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <Slider label="Volume" value={`${Math.round(t.volume * 100)}%`} min={0} max={3} step={0.05} v={t.volume} onChange={(v) => onUpdateTrack(t.id, { volume: v })} accent="sky" onReset={() => onUpdateTrack(t.id, { volume: 1 })} />
                <div className="grid grid-cols-[1fr_auto] gap-2 items-end">
                  <label className="text-[10px] text-ink-500">
                    Starts at (video time)
                    <NumberField value={t.start} min={0} max={duration || 1e9} onChange={(v) => onUpdateTrack(t.id, { start: v })} />
                  </label>
                  <button onClick={() => onUpdateTrack(t.id, { start: currentTime })} className="p-1.5 rounded bg-ink-800 text-ink-400 hover:text-white" title="Start at playhead">
                    <Clock className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div className="flex flex-wrap gap-x-3">
                  <Toggle checked={t.duck} onChange={(v) => onUpdateTrack(t.id, { duck: v })} label="Lower under voice" hint="Auto-ducking" />
                  <Toggle checked={t.loop} onChange={(v) => onUpdateTrack(t.id, { loop: v })} label={<span className="inline-flex items-center gap-1"><Repeat className="w-3 h-3" /> Loop</span>} />
                </div>
                {isOpen && (
                  <div className="space-y-1.5 border-t border-ink-800 pt-1.5">
                    <Slider
                      label="Skip the first"
                      value={`${t.trimIn.toFixed(1)}s`}
                      min={0}
                      max={Math.max(0.1, (t.mediaDuration || 1) - 0.5)}
                      step={0.1}
                      v={t.trimIn}
                      onChange={(v) => onUpdateTrack(t.id, { trimIn: v })}
                      accent="sky"
                    />
                    <Slider
                      label="Play length"
                      value={t.duration > 0 ? `${t.duration.toFixed(1)}s` : t.loop ? 'to the end of video' : `whole (${usable.toFixed(1)}s)`}
                      min={0}
                      max={Math.max(1, t.loop ? duration || usable : usable)}
                      step={0.1}
                      v={t.duration}
                      onChange={(v) => onUpdateTrack(t.id, { duration: v })}
                      accent="sky"
                      onReset={() => onUpdateTrack(t.id, { duration: 0 })}
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <Slider label="Fade in" value={`${t.fadeIn.toFixed(1)}s`} min={0} max={10} step={0.1} v={t.fadeIn} onChange={(v) => onUpdateTrack(t.id, { fadeIn: v })} accent="sky" />
                      <Slider label="Fade out" value={`${t.fadeOut.toFixed(1)}s`} min={0} max={10} step={0.1} v={t.fadeOut} onChange={(v) => onUpdateTrack(t.id, { fadeOut: v })} accent="sky" />
                    </div>
                    {t.duck && (
                      <Slider label="Ducking amount" value={`${Math.round(t.duckAmount * 100)}%`} min={0.1} max={1} step={0.05} v={t.duckAmount} onChange={(v) => onUpdateTrack(t.id, { duckAmount: v })} accent="sky" />
                    )}
                    <Slider label="Speed" value={`${t.speed.toFixed(2)}×`} min={0.5} max={2} step={0.05} v={t.speed} onChange={(v) => onUpdateTrack(t.id, { speed: v })} accent="sky" onReset={() => onUpdateTrack(t.id, { speed: 1 })} />
                    <FxEditor fx={t.fx} onChange={(fx) => onUpdateTrack(t.id, { fx })} allowTempo />
                    <button
                      onClick={() => detectBeats(t)}
                      disabled={busy !== null}
                      className="w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 flex items-center justify-center gap-1.5 disabled:opacity-50"
                    >
                      {busy === `beats_${t.id}` ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5 text-sky-400" />}
                      {t.beats?.length ? `${t.beats.length} beats marked — detect again` : 'Find the beats (for cutting on the beat)'}
                    </button>
                    {t.credit && <p className="text-[10px] text-ink-500 leading-snug" dir="auto">Credit: {t.credit}</p>}
                  </div>
                )}
              </div>
            )
          })}
          {tracks.length === 0 && <Empty>Music, sound effects and voice-overs you add show here and on the timeline. Drag them on the timeline to move them.</Empty>}
        </div>
      </Section>

      <Section icon={<Mic className="w-4 h-4" />} title="Voice changer & EQ (original sound)" accent="text-rose-300">
        <div className="mt-2">
          <FxEditor fx={edit.audioFx} onChange={(fx) => onEditPatch({ audioFx: fx })} allowTempo={false} />
          {JSON.stringify(edit.audioFx) !== JSON.stringify(DEFAULT_AUDIO_FX) && (
            <button onClick={() => onEditPatch({ audioFx: { ...DEFAULT_AUDIO_FX } })} className="mt-1 text-[10px] text-ink-500 hover:text-white">
              Reset voice effects
            </button>
          )}
          <p className="text-[10px] text-ink-500 mt-1">Effects are heard in the export. Volume and fades are in the Edit tab.</p>
        </div>
      </Section>

      {recording && script.trim() && <Teleprompter text={script} speed={promptSpeed} onStop={stopRecording} />}

      {credits.length > 0 && (
        <Section icon={<Copy className="w-4 h-4" />} title="Music credits" accent="text-ink-300">
          <textarea readOnly value={credits.join('\n')} rows={Math.min(6, credits.length + 1)} className="mt-2 w-full bg-ink-950 border border-ink-800 rounded p-2 text-[10px] text-ink-300" />
          <button
            onClick={() => copyPlain(credits.join('\n')).then((ok) => (ok ? toast.success('Credits copied') : toast.error('Copy blocked — select the text instead')))}
            className="mt-1 w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200"
          >
            Copy credits for your post
          </button>
        </Section>
      )}
    </PanelShell>
  )
}
