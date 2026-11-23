import React from 'react'
import { Download, Film, Music, RotateCcw, Trash2, ZoomIn } from 'lucide-react'
import { downloadFile, fileNameFor } from '../../lib/assets'
import { useEffectsCatalog } from '../../lib/catalog'
import type { AudioTrack, EditAdjust, EditFilters, FxRange } from '../../types'
import { DEFAULT_ADJUST } from '../../types'
import { selectCls } from '../AI/aiUi'
import { Select } from '../Select'
import { NumberField, Slider, Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block } from './ui'

const NEUTRAL: EditFilters = { brightness: 0, contrast: 1, saturation: 1, blur: 0, grayscale: 0, vignette: 0 }
const SLIDERS: { key: keyof EditFilters; label: string; min: number; max: number; step: number; show: (v: number) => string }[] = [
  { key: 'brightness', label: 'Brightness', min: -0.5, max: 0.5, step: 0.01, show: (v) => `${v > 0 ? '+' : ''}${Math.round(v * 100)}` },
  { key: 'contrast', label: 'Contrast', min: 0.4, max: 2, step: 0.01, show: (v) => `${Math.round(v * 100)}%` },
  { key: 'saturation', label: 'Colour', min: 0, max: 2.5, step: 0.01, show: (v) => `${Math.round(v * 100)}%` },
  { key: 'grayscale', label: 'Black & white', min: 0, max: 1, step: 0.01, show: (v) => `${Math.round(v * 100)}%` },
  { key: 'blur', label: 'Blur', min: 0, max: 20, step: 0.5, show: (v) => v.toFixed(1) },
  { key: 'vignette', label: 'Dark corners', min: 0, max: 1, step: 0.01, show: (v) => `${Math.round(v * 100)}%` },
]
const ADJUST: { key: keyof EditAdjust; label: string; min: number; max: number; step: number }[] = [
  { key: 'temperature', label: 'Warm / cool', min: -1, max: 1, step: 0.01 }, { key: 'tint', label: 'Tint', min: -1, max: 1, step: 0.01 }, { key: 'hue', label: 'Hue', min: -180, max: 180, step: 1 },
  { key: 'vibrance', label: 'Vibrance', min: -1, max: 1, step: 0.01 }, { key: 'gamma', label: 'Midtones', min: 0.5, max: 2, step: 0.01 }, { key: 'sharpen', label: 'Sharpen', min: 0, max: 3, step: 0.05 },
  { key: 'fade', label: 'Faded film', min: 0, max: 1, step: 0.01 }, { key: 'highlights', label: 'Highlights', min: -1, max: 1, step: 0.01 }, { key: 'shadows', label: 'Shadows', min: -1, max: 1, step: 0.01 },
]

interface FilterValue {
  filters: Partial<EditFilters>
  look: string
  lookStrength: number
  adjust?: Partial<EditAdjust>
}

/** Looks and sliders for a stretch of footage, shared by the whole video and by a filter on part of it. */
export const FilterControls: React.FC<{ value: FilterValue; onChange: (patch: Partial<FilterValue>) => void }> = ({ value, onChange }) => {
  const catalog = useEffectsCatalog()
  const f = { ...NEUTRAL, ...value.filters }
  const a = { ...DEFAULT_ADJUST, ...(value.adjust || {}) }
  const [fine, setFine] = React.useState(false)
  const dirty = Object.keys(NEUTRAL).some((k) => Math.abs(f[k as keyof EditFilters] - NEUTRAL[k as keyof EditFilters]) > 1e-6) || value.look !== 'none'
  return (
    <div className="space-y-2">
      <div className="eyebrow flex items-center">
        Look
        {dirty && (
          <button className="ml-auto flex items-center gap-1 normal-case tracking-normal font-normal text-ink-400 hover:text-white" onClick={() => onChange({ filters: {}, look: 'none', lookStrength: 1, adjust: {} })}>
            <RotateCcw className="w-3 h-3" /> Reset
          </button>
        )}
      </div>
      <div className="grid grid-cols-3 gap-1 max-h-40 overflow-y-auto pr-1">
        <button onClick={() => onChange({ look: 'none' })} className={`py-1.5 rounded-md text-[10px] font-semibold ${value.look === 'none' ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>None</button>
        {catalog?.looks.filter((l) => l.id !== 'none').map((l) => (
          <button key={l.id} onClick={() => onChange({ look: l.id })} className={`py-1.5 px-1 rounded-md text-[10px] font-semibold truncate ${value.look === l.id ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`} title={l.name}>
            {l.name}
          </button>
        ))}
      </div>
      {value.look !== 'none' && <Slider label="Look strength" value={`${Math.round(value.lookStrength * 100)}%`} min={0} max={1} step={0.05} v={value.lookStrength} onChange={(v) => onChange({ lookStrength: v })} />}
      {SLIDERS.map((s) => (
        <Slider key={s.key} label={s.label} value={s.show(f[s.key])} min={s.min} max={s.max} step={s.step} v={f[s.key]} onChange={(v) => onChange({ filters: { ...value.filters, [s.key]: v } })} onReset={() => onChange({ filters: { ...value.filters, [s.key]: NEUTRAL[s.key] } })} />
      ))}
      <button className={`${btn.soft} w-full py-1 text-[11px]`} onClick={() => setFine((v) => !v)} aria-expanded={fine}>{fine ? 'Hide' : 'More'} colour controls</button>
      {fine && ADJUST.map((s) => (
        <Slider key={s.key} label={s.label} value={a[s.key].toFixed(2)} min={s.min} max={s.max} step={s.step} v={a[s.key]} onChange={(v) => onChange({ adjust: { ...value.adjust, [s.key]: v } })} onReset={() => onChange({ adjust: { ...value.adjust, [s.key]: DEFAULT_ADJUST[s.key] } })} />
      ))}
    </div>
  )
}

export const Times: React.FC<{ start: number; end: number; max: number; now: number; onChange: (patch: { start?: number; end?: number }) => void }> = ({ start, end, max, now, onChange }) => (
  <div className="grid grid-cols-2 gap-2">
    {(['start', 'end'] as const).map((field) => (
      <div key={field} className="space-y-1">
        <div className="text-[10px] text-ink-500 flex justify-between">
          <span>{field === 'start' ? 'From' : 'To'}</span>
          <button className="text-signal-300 hover:text-white" onClick={() => onChange(field === 'start' ? { start: Math.min(now, end - 0.1) } : { end: Math.max(now, start + 0.1) })}>= playhead</button>
        </div>
        <NumberField value={field === 'start' ? start : end} min={0} max={max} step={0.1} sibling={field === 'start' ? end : start} isStart={field === 'start'} onChange={(v) => onChange({ [field]: v })} className="w-full bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
      </div>
    ))}
  </div>
)

export const Remove: React.FC<{ onClick: () => void; label: string }> = ({ onClick, label }) => (
  <button onClick={onClick} className="w-full py-1.5 rounded-lg text-[11px] text-rose-300 hover:bg-rose-500/15 border border-rose-500/20 flex items-center justify-center gap-1"><Trash2 className="w-3.5 h-3.5" /> {label}</button>
)

/** The whole clip: trim, speed, sound level and the filters that apply to all of it. */
export const VideoInspector: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const e = ctx.edit
  return (
    <div className="space-y-3">
      <Block icon={<Film className="w-4 h-4" />} title="Whole video" hint="Applies to the finished video, on top of each clip's own settings">
        <Slider label="Sound level" value={`${Math.round(e.volume * 100)}%`} min={0} max={4} step={0.05} v={Math.min(4, e.volume)} onChange={(v) => ctx.patchEdit({ volume: v })} />
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Sound fades in" value={`${e.fadeIn.toFixed(1)}s`} min={0} max={5} step={0.1} v={e.fadeIn} onChange={(v) => ctx.patchEdit({ fadeIn: v })} />
          <Slider label="Sound fades out" value={`${e.fadeOut.toFixed(1)}s`} min={0} max={5} step={0.1} v={e.fadeOut} onChange={(v) => ctx.patchEdit({ fadeOut: v })} />
          <Slider label="Picture fades in" value={`${e.vfadeIn.toFixed(1)}s`} min={0} max={5} step={0.1} v={e.vfadeIn} onChange={(v) => ctx.patchEdit({ vfadeIn: v })} />
          <Slider label="Picture fades out" value={`${e.vfadeOut.toFixed(1)}s`} min={0} max={5} step={0.1} v={e.vfadeOut} onChange={(v) => ctx.patchEdit({ vfadeOut: v })} />
        </div>
        <Toggle checked={e.stabilize} onChange={(v) => ctx.patchEdit({ stabilize: v })} label="Steady shaky footage" />
        <Toggle checked={e.linked} onChange={(v) => ctx.patchEdit({ linked: v })} label="Move everything together" hint="Cutting time out of the video also moves the subtitles, pictures, titles and sounds that come after it." />
      </Block>
      <Block title="Filters for the whole video">
        <FilterControls value={{ filters: e.filters, look: e.look, lookStrength: e.lookStrength, adjust: e.adjust }} onChange={(p) => ctx.patchEdit({ ...(p.filters ? { filters: { ...e.filters, ...p.filters } as EditFilters } : {}), ...(p.look !== undefined ? { look: p.look } : {}), ...(p.lookStrength !== undefined ? { lookStrength: p.lookStrength } : {}), ...(p.adjust ? { adjust: { ...e.adjust, ...p.adjust } as EditAdjust } : {}) })} />
        <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => ctx.openTab('edit')}>More: crop, rotate, canvas, effects…</button>
      </Block>
    </div>
  )
}

/** Filters that act on one stretch of the video. */
export const FxInspector: React.FC<{ ctx: StudioCtx; r: FxRange }> = ({ ctx, r }) => {
  const set = (patch: Partial<FxRange>) => ctx.patchEdit({ fxRanges: ctx.edit.fxRanges.map((x) => (x.id === r.id ? { ...x, ...patch } : x)) })
  return (
    <div className="space-y-3">
      <Block icon={<Film className="w-4 h-4" />} title="Filter on a part" hint={`${(r.end - r.start).toFixed(1)} seconds`}>
        <input value={r.name || ''} onChange={(e) => set({ name: e.target.value })} placeholder="Name (optional)" className={`${selectCls}`} aria-label="Name" />
        <Times start={r.start} end={r.end} max={ctx.mediaDuration} now={ctx.currentTime} onChange={(p) => set(p)} />
        <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => ctx.seek(r.start)}>Jump to where it starts</button>
      </Block>
      <Block title="What it does">
        <FilterControls value={r} onChange={(p) => set({ ...(p.filters ? { filters: { ...r.filters, ...p.filters } } : {}), ...(p.look !== undefined ? { look: p.look } : {}), ...(p.lookStrength !== undefined ? { lookStrength: p.lookStrength } : {}), ...(p.adjust ? { adjust: { ...r.adjust, ...p.adjust } } : {}) })} />
      </Block>
      <Remove label="Delete this filter" onClick={() => { ctx.patchEdit({ fxRanges: ctx.edit.fxRanges.filter((x) => x.id !== r.id) }); ctx.select(null) }} />
    </div>
  )
}

/** A zoom-in on a moment. */
export const ZoomInspector: React.FC<{ ctx: StudioCtx; index: number }> = ({ ctx, index }) => {
  const z = ctx.edit.zooms[index]
  if (!z) return null
  const set = (patch: Partial<typeof z>) => ctx.patchEdit({ zooms: ctx.edit.zooms.map((x, k) => (k === index ? { ...x, ...patch } : x)) })
  return (
    <div className="space-y-3">
      <Block icon={<ZoomIn className="w-4 h-4" />} title="Zoom in" hint={`${(z.end - z.start).toFixed(1)} seconds`}>
        <Times start={z.start} end={z.end} max={ctx.mediaDuration} now={ctx.currentTime} onChange={(p) => set(p)} />
        <Slider label="How far" value={`+${Math.round((0.05 + z.amount * 0.4) * 100)}%`} min={0} max={1} step={0.05} v={z.amount} onChange={(v) => set({ amount: v })} />
        <p className="text-[10px] text-ink-500">It eases in and out over a quarter of a second.</p>
      </Block>
      <Remove label="Delete this zoom" onClick={() => { ctx.patchEdit({ zooms: ctx.edit.zooms.filter((_, k) => k !== index) }); ctx.select(null) }} />
    </div>
  )
}

/** A song or sound on the video. */
export const TrackInspector: React.FC<{ ctx: StudioCtx; t: AudioTrack }> = ({ ctx, t }) => {
  const catalog = useEffectsCatalog()
  const set = (patch: Partial<AudioTrack>) => ctx.updateTrack(t.id, patch)
  return (
    <div className="space-y-3">
      <Block icon={<Music className="w-4 h-4" />} title={t.kind === 'music' ? 'Music' : t.kind === 'sfx' ? 'Sound effect' : 'Sound'} hint={t.name} right={t.credit ? <span className="text-[9px] text-ink-500 max-w-[8rem] truncate" title={t.credit}>{t.credit}</span> : undefined}>
        <audio controls preload="none" src={t.url} className="w-full h-8" />
        <div className="grid grid-cols-2 gap-2">
          <label className="text-[10px] text-ink-500">Starts at (s)
            <NumberField value={t.start} min={0} max={ctx.mediaDuration} step={0.1} onChange={(v) => set({ start: v })} className="mt-1 w-full bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
          </label>
          <label className="text-[10px] text-ink-500">Skip the first (s)
            <NumberField value={t.trimIn} min={0} max={Math.max(0.1, t.mediaDuration - 0.2)} step={0.1} onChange={(v) => set({ trimIn: v })} className="mt-1 w-full bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
          </label>
        </div>
        <Slider label="Volume" value={`${Math.round(t.volume * 100)}%`} min={0} max={2} step={0.05} v={Math.min(2, t.volume)} onChange={(v) => set({ volume: v })} />
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Fade in" value={`${t.fadeIn.toFixed(1)}s`} min={0} max={10} step={0.1} v={t.fadeIn} onChange={(v) => set({ fadeIn: v })} />
          <Slider label="Fade out" value={`${t.fadeOut.toFixed(1)}s`} min={0} max={10} step={0.1} v={t.fadeOut} onChange={(v) => set({ fadeOut: v })} />
        </div>
        <Slider label="Speed" value={`${t.speed.toFixed(2)}×`} min={0.5} max={2} step={0.05} v={t.speed} onChange={(v) => set({ speed: v })} />
        <Toggle checked={t.loop} onChange={(v) => set({ loop: v })} label="Repeat to the end of the video" />
        <Toggle checked={t.duck} onChange={(v) => set({ duck: v })} label="Lower it while someone speaks" />
        {t.duck && <Slider label="How much" value={`${Math.round(t.duckAmount * 100)}%`} min={0.1} max={1} step={0.05} v={t.duckAmount} onChange={(v) => set({ duckAmount: v })} />}
        <Toggle checked={t.muted} onChange={(v) => set({ muted: v })} label="Mute" />
        {catalog && (
          <Select className={selectCls} value={t.fx.preset} onChange={(v) => set({ fx: { ...t.fx, preset: v } })} ariaLabel="Sound effect preset"
            options={catalog.audio_presets.map((p) => ({ value: p.id, label: p.name }))} />
        )}
      </Block>
      <div className="grid grid-cols-2 gap-1.5">
        <button onClick={() => downloadFile(t.url, fileNameFor(t.name, t.path))} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`}><Download className="w-3.5 h-3.5" /> Download</button>
        <Remove label="Remove" onClick={() => { ctx.removeTrack(t.id); ctx.select(null) }} />
      </div>
    </div>
  )
}
