import React, { useEffect, useState } from 'react'
import { AudioLines, Loader2, RotateCcw, Save, Sparkles, Wand2 } from 'lucide-react'
import { Slider, Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block, Seg } from './ui'

/**
 * The AI clean-ups, made here before exporting: take the noise out of the sound, and sharpen / de-grain / brighten the picture.
 * Each one can be tried first (a few seconds of sound, or one frame split before and after), then applied: it makes a new copy of
 * the video file, the clips on the timeline switch to it (nothing moves), and the step is listed so it can be undone.
 */

const ago = (t: number) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

export const CleanupPanel: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [aiNoise, setAiNoise] = useState(true)
  const [engine, setEngine] = useState<'ai' | 'classic'>('ai')
  const [strength, setStrength] = useState(0.75)
  const [clicks, setClicks] = useState(true)
  const [loudness, setLoudness] = useState(true)
  const [sharpen, setSharpen] = useState(0.4)
  const [grain, setGrain] = useState(true)
  const [colour, setColour] = useState(true)
  const [upscale, setUpscale] = useState(false)
  const [heard, setHeard] = useState<string | null>(null)
  const [seen, setSeen] = useState<string | null>(null)
  const [busy, setBusy] = useState<'sound' | 'picture' | null>(null)

  useEffect(() => {
    fetch('/api/audio/capabilities')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && typeof d.ai_denoise === 'boolean') {
          setAiNoise(d.ai_denoise)
          if (!d.ai_denoise) setEngine('classic')
        }
      })
      .catch(() => setAiNoise(false))
  }, [])

  const portrait = ctx.frame.h >= ctx.frame.w
  const sound = {
    audio: { enabled: true, denoise: true, denoise_engine: engine, denoise_strength: strength, declick: clicks, declip: false, highpass_hz: 80, presence_db: 2, dialogue_enhance: 1.1, compressor: loudness, loudnorm: loudness, target_lufs: -16 },
  }
  const picture = {
    sharpen: { enabled: sharpen > 0, type: 'cas', strength: sharpen },
    denoise: { enabled: grain, temporal: 0.08, spatial: 2 },
    upscale: { enabled: upscale, target_width: portrait ? 1080 : 1920, target_height: portrait ? 1920 : 1080, filter: 'lanczos', dither: 'error_diffusion' },
    color_grade: { enabled: colour, contrast: 1.06, saturation: 1.08, deband: true },
    audio: { enabled: false },
  }
  const none = !(sharpen > 0 || grain || colour || upscale)
  const working = ctx.cleaning !== null
  const percent = Math.round(ctx.progress?.percent ?? 0)

  const listen = async () => {
    setBusy('sound')
    setHeard(await ctx.previewCleanup('sound', sound))
    setBusy(null)
  }
  const look = async () => {
    setBusy('picture')
    setSeen(await ctx.previewCleanup('picture', picture))
    setBusy(null)
  }

  return (
    <Block icon={<Wand2 className="w-4 h-4" />} title="Clean up with AI" hint="Try it on a few seconds first, then apply it. Nothing is exported yet.">
      <div className="rounded-lg bg-ink-925 border border-ink-800 p-2 space-y-2">
        <div className="flex items-center gap-1.5 text-[11px] font-bold text-white"><AudioLines className="w-3.5 h-3.5 text-emerald-400" /> Remove noise from the sound</div>
        <Seg
          value={engine}
          onChange={(v) => setEngine(v as 'ai' | 'classic')}
          options={[{ id: 'ai', label: 'AI noise remover', title: aiNoise ? 'RNNoise: takes out hiss, hum and room noise' : 'Not available on this computer' }, { id: 'classic', label: 'Classic filter' }].filter((o) => o.id === 'classic' || aiNoise)}
        />
        <Slider label="How much" value={`${Math.round(strength * 100)}%`} min={0.2} max={1} step={0.05} v={strength} onChange={setStrength} accent="emerald" />
        <div className="grid grid-cols-2 gap-x-2">
          <Toggle checked={clicks} onChange={setClicks} label="Remove clicks" />
          <Toggle checked={loudness} onChange={setLoudness} label="Even loudness" />
        </div>
        {heard && (
          <div className="space-y-1">
            <p className="text-[10px] text-ink-500">The sound after noise removal, from the playhead. Play the video to hear the original.</p>
            <audio src={heard} controls className="w-full h-8" aria-label="After noise removal" />
          </div>
        )}
        <div className="grid grid-cols-2 gap-1.5">
          <button onClick={() => void listen()} disabled={!ctx.videoPath || busy !== null || working} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Process 8 seconds from the playhead so you can hear the difference">
            {busy === 'sound' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null} Listen to a sample
          </button>
          <button onClick={() => ctx.runCleanup('sound', sound, 'Noise removed')} disabled={!ctx.videoPath || working} className={`${btn.primary} py-1.5 text-[11px] flex items-center justify-center gap-1`}>
            {ctx.cleaning === 'sound' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null} {ctx.cleaning === 'sound' ? `${percent}%` : 'Apply to the video'}
          </button>
        </div>
      </div>

      <div className="rounded-lg bg-ink-925 border border-ink-800 p-2 space-y-2">
        <div className="flex items-center gap-1.5 text-[11px] font-bold text-white"><Sparkles className="w-3.5 h-3.5 text-amber-400" /> Improve the picture</div>
        <Slider label="Sharpen" value={sharpen.toFixed(2)} min={0} max={0.8} step={0.02} v={sharpen} onChange={setSharpen} accent="amber" onReset={() => setSharpen(0)} />
        <div className="grid grid-cols-2 gap-x-2">
          <Toggle checked={grain} onChange={setGrain} label="Remove grain" />
          <Toggle checked={colour} onChange={setColour} label="Richer colour" />
        </div>
        <Toggle checked={upscale} onChange={setUpscale} label={`Enlarge to ${portrait ? '1080×1920' : '1920×1080'}`} hint="Slower. Only worth it for small videos." />
        {seen && (
          <div className="space-y-1">
            <p className="text-[10px] text-ink-500">Left: original · right: improved</p>
            <img src={seen} alt="Before and after" className="w-full rounded-lg border border-ink-800" />
          </div>
        )}
        <div className="grid grid-cols-2 gap-1.5">
          <button onClick={() => void look()} disabled={!ctx.videoPath || busy !== null || working || none} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="One frame at the playhead, split into before and after">
            {busy === 'picture' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null} Compare a frame
          </button>
          <button onClick={() => ctx.runCleanup('picture', picture, 'Picture improved')} disabled={!ctx.videoPath || working || none} className={`${btn.primary} py-1.5 text-[11px] flex items-center justify-center gap-1`}>
            {ctx.cleaning === 'picture' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null} {ctx.cleaning === 'picture' ? `${percent}%` : 'Apply to the video'}
          </button>
        </div>
      </div>

      <p className="text-[10px] text-ink-500 leading-snug">
        Works on the video file of the picked clip (or the clip under the playhead). Each step makes a new copy; the original stays, so any step can be undone.
        Sound and picture are separate, in any order.
      </p>

      {ctx.edit.cleanups.length > 0 && (
        <div className="space-y-1">
          <div className="eyebrow">Done so far</div>
          {ctx.edit.cleanups.map((c) => (
            <div key={c.id} className="flex items-center gap-2 rounded-lg border border-ink-800 bg-ink-925 px-2 py-1.5 text-[11px] text-ink-300">
              <span className="flex-1 min-w-0 truncate">{c.label}</span>
              <span className="text-ink-600 font-mono">{ago(c.at)}</span>
              <button onClick={() => ctx.revertCleanup(c.id)} disabled={working} className="p-1 text-ink-400 hover:text-white" title="Go back to the file before this step" aria-label={`Undo ${c.label}`}><RotateCcw className="w-3.5 h-3.5" /></button>
            </div>
          ))}
        </div>
      )}
    </Block>
  )
}

/** The project's draft: where it is saved, and the buttons to save it or open another. */
export const DraftBar: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => (
  <Block icon={<Save className="w-4 h-4" />} title="Your progress" hint={ctx.draft ? `Saved as “${ctx.draft.name}”` : 'Not saved as a draft yet'}>
    <div className="flex items-center gap-2 text-[11px] text-ink-400">
      {ctx.draft && <span className={`w-2 h-2 rounded-full ${ctx.draft.state === 'saved' ? 'bg-emerald-400' : ctx.draft.state === 'error' ? 'bg-rose-400' : 'bg-amber-400 animate-pulse'}`} />}
      <span className="flex-1">{!ctx.draft ? 'A draft keeps everything you did, even if you close the browser.' : ctx.draft.state === 'saved' ? 'Up to date.' : ctx.draft.state === 'error' ? 'The last save failed. Press Save.' : 'Saving…'}</span>
    </div>
    <div className="grid grid-cols-2 gap-1.5">
      <button onClick={ctx.saveDraft} disabled={!ctx.videoPath} className={`${btn.primary} py-1.5 text-[11px]`}>{ctx.draft ? 'Save now' : 'Save as a draft'}</button>
      <button onClick={ctx.openDrafts} className={`${btn.soft} py-1.5 text-[11px]`}>All drafts…</button>
    </div>
  </Block>
)
