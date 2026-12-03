import React from 'react'
import { Copy, Film, Flag, Gauge, Magnet, Maximize, Scissors, Sparkles, Trash2, Volume2 } from 'lucide-react'
import { clipLength, setSpeed, trimEdge } from '../../lib/clips'
import { ANIMATABLE, setKey, transformAt } from '../../lib/motion'
import { useEffectsCatalog } from '../../lib/catalog'
import type { Clip, ClipTransform, Marker } from '../../types'
import { DEFAULT_TRANSFORM } from '../../types'
import { inputCls } from '../AI/aiUi'
import { NumberField, Slider, Toggle, btn } from '../ui'
import { FilterControls, Remove } from './ClipInspectors'
import { KeyedSlider, KeyframePanel, MaskPanel, SpeedCurvePanel, TrackPanel } from './ClipMotion'
import type { StudioCtx } from './types'
import { Block, Seg } from './ui'

const SPEEDS = [0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8]
/** How much a clip must be enlarged to fill the frame with no bars (the opposite of "fit"). */
const fillScale = (c: Clip, frame: { w: number; h: number }) => {
  if (!c.width || !c.height) return 1
  const a = c.width / c.height
  const b = frame.w / frame.h
  return Math.max(a / b, b / a)
}

/** Everything about one clip of the main track, like the clip panels of Premiere and CapCut. */
export const ClipInspector: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const magnet = ctx.edit.magnet
  const patch = (changes: Partial<Clip>, coalesce = false) => ctx.setClips((list) => list.map((x) => (x.id === c.id ? { ...x, ...changes } : x)), coalesce ? { coalesce: true } : undefined)
  // A property that has keyframes is changed by writing a keyframe at the playhead; the others change the fixed value.
  const patchT = (changes: Partial<ClipTransform>) => {
    const rel = Math.max(0, ctx.currentTime - c.start)
    let keys = c.keyframes
    const fixed: Partial<ClipTransform> = {}
    for (const [k, v] of Object.entries(changes) as [keyof ClipTransform, number | boolean][]) {
      const animated = (ANIMATABLE as string[]).includes(k) && (keys?.[k as 'x']?.length ?? 0) > 0
      if (animated) keys = setKey(keys, k as 'x', rel, v as number, keys?.[k as 'x']?.find((q) => Math.abs(q.t - rel) < 0.017)?.ease ?? 'inout')
      else Object.assign(fixed, { [k]: v })
    }
    patch({ transform: { ...c.transform, ...fixed }, keyframes: keys }, true)
  }
  const video = c.kind === 'video'
  const len = clipLength(c)
  const inside = ctx.currentTime > c.start + 0.1 && ctx.currentTime < c.start + len - 0.1
  const t = transformAt(c, ctx.currentTime)
  const moved = JSON.stringify(c.transform) !== JSON.stringify(DEFAULT_TRANSFORM) || !!c.keyframes
  const setLength = (seconds: number) => ctx.setClips((list) => trimEdge(list, c.id, 'end', c.start + Math.max(0.1, seconds), magnet))

  return (
    <div className="space-y-3">
      <Block icon={<Film className="w-4 h-4" />} title={c.kind === 'freeze' ? 'Freeze frame' : c.kind === 'image' ? 'Picture clip' : 'Video clip'} hint={`${c.name} · ${len.toFixed(2)} s`}>
        <input value={c.name} onChange={(e) => patch({ name: e.target.value }, true)} className={inputCls} dir="auto" aria-label="Clip name" />
        <div className="grid grid-cols-2 gap-2 text-[10px] text-ink-500">
          <label>Starts at (s)
            <NumberField value={c.start} min={0} max={Number.POSITIVE_INFINITY} step={0.1} onChange={(v) => ctx.setClips((list) => list.map((x) => (x.id === c.id ? { ...x, start: v } : x)))} className="mt-1 w-full bg-ink-800 border-0 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
          </label>
          {video ? (
            <div>
              Uses the file from
              <div className="mt-1 font-mono text-[11px] text-ink-300 py-1">{c.srcIn.toFixed(1)}s → {c.srcOut.toFixed(1)}s</div>
            </div>
          ) : (
            <label>Lasts (s)
              <NumberField value={len} min={0.1} max={600} step={0.1} onChange={setLength} className="mt-1 w-full bg-ink-800 border-0 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
            </label>
          )}
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button onClick={() => ctx.onAction({ type: 'split' })} disabled={!inside} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Cut the clip at the playhead (S)"><Scissors className="w-3.5 h-3.5 text-signal-400" /> Split at playhead</button>
          <button onClick={() => ctx.onAction({ type: 'duplicate' })} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`}><Copy className="w-3.5 h-3.5" /> Duplicate</button>
          <button onClick={() => ctx.onAction({ type: 'freeze', at: ctx.currentTime })} disabled={!inside || !video} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Hold the picture at the playhead for 1.5 seconds"><Magnet className="w-3.5 h-3.5 text-signal-300" /> Freeze frame here</button>
          <button onClick={() => ctx.onAction({ type: 'detach' })} disabled={!video || !c.hasAudio} className={`${btn.soft} py-1.5 text-[11px] flex items-center justify-center gap-1`} title="Move this clip's sound to its own track"><Volume2 className="w-3.5 h-3.5 text-emerald-300" /> Detach sound</button>
        </div>
      </Block>

      <TrackPanel ctx={ctx} c={c} />

      {video && (
        <Block icon={<Gauge className="w-4 h-4" />} title="Speed">
          <Seg value={SPEEDS.includes(c.speed) ? String(c.speed) : ''} onChange={(v) => ctx.setClips((list) => setSpeed(list, c.id, Number(v), magnet))} options={SPEEDS.map((s) => ({ id: String(s), label: `${s}×` }))} />
          <Slider label="Custom speed" value={`${c.speed.toFixed(2)}×`} min={0.1} max={8} step={0.05} v={Math.min(8, c.speed)} onChange={(v) => ctx.setClips((list) => setSpeed(list, c.id, v, magnet), { coalesce: true })} />
          <Toggle checked={c.reverse} onChange={(v) => patch({ reverse: v })} label="Play backwards" hint="The preview steps backwards; the export is smooth." />
          <p className="text-[10px] text-ink-500">The clip now lasts {len.toFixed(2)} s. {magnet ? 'The clips after it moved to follow.' : ''}</p>
        </Block>
      )}

      {video && <SpeedCurvePanel ctx={ctx} c={c} />}

      {video && c.hasAudio && (
        <Block icon={<Volume2 className="w-4 h-4" />} title="Sound of this clip">
          <Slider label="Volume" value={`${Math.round(c.volume * 100)}%`} min={0} max={4} step={0.05} v={Math.min(4, c.volume)} onChange={(v) => patch({ volume: v }, true)} onReset={() => patch({ volume: 1 })} />
          <Toggle checked={c.muted} onChange={(v) => patch({ muted: v })} label="Mute this clip" />
          <div className="grid grid-cols-2 gap-2">
            <Slider label="Fades in" value={`${c.fadeIn.toFixed(1)}s`} min={0} max={Math.min(5, len / 2)} step={0.1} v={c.fadeIn} onChange={(v) => patch({ fadeIn: v }, true)} />
            <Slider label="Fades out" value={`${c.fadeOut.toFixed(1)}s`} min={0} max={Math.min(5, len / 2)} step={0.1} v={c.fadeOut} onChange={(v) => patch({ fadeOut: v }, true)} />
          </div>
        </Block>
      )}

      <Block icon={<Maximize className="w-4 h-4" />} title="Size and position" right={moved ? <button className="text-[10px] text-ink-400 hover:text-white" onClick={() => patch({ transform: { ...DEFAULT_TRANSFORM }, keyframes: undefined })}>Reset</button> : undefined}>
        <Seg
          value={Math.abs(t.scale - 1) < 0.001 ? 'fit' : Math.abs(t.scale - fillScale(c, ctx.frame)) < 0.01 ? 'fill' : ''}
          onChange={(v) => patchT({ scale: v === 'fit' ? 1 : fillScale(c, ctx.frame), x: 50, y: 50 })}
          options={[{ id: 'fit', label: 'Fit (whole picture)' }, { id: 'fill', label: 'Fill (no bars)' }]}
        />
        <KeyedSlider c={c} prop="scale" ctx={ctx} label="Zoom" min={0.1} max={4} step={0.01} format={(v) => `${Math.round(v * 100)}%`} reset={1} onValue={(v) => patchT({ scale: v })} />
        <div className="grid grid-cols-2 gap-2">
          <KeyedSlider c={c} prop="x" ctx={ctx} label="Left / right" min={-50} max={150} step={1} format={(v) => `${Math.round(v)}%`} reset={50} onValue={(v) => patchT({ x: v })} />
          <KeyedSlider c={c} prop="y" ctx={ctx} label="Up / down" min={-50} max={150} step={1} format={(v) => `${Math.round(v)}%`} reset={50} onValue={(v) => patchT({ y: v })} />
        </div>
        <KeyedSlider c={c} prop="rotation" ctx={ctx} label="Rotate" min={-180} max={180} step={1} format={(v) => `${Math.round(v)}°`} reset={0} onValue={(v) => patchT({ rotation: v })} />
        <KeyedSlider c={c} prop="tiltX" ctx={ctx} label="Tilt up / down" min={-45} max={45} step={1} format={(v) => `${Math.round(v)}°`} reset={0} onValue={(v) => patchT({ tiltX: v })} />
        <KeyedSlider c={c} prop="tiltY" ctx={ctx} label="Tilt left / right" min={-45} max={45} step={1} format={(v) => `${Math.round(v)}°`} reset={0} onValue={(v) => patchT({ tiltY: v })} />
        <KeyedSlider c={c} prop="opacity" ctx={ctx} label="Opacity" min={0} max={1} step={0.01} format={(v) => `${Math.round(v * 100)}%`} reset={1} onValue={(v) => patchT({ opacity: v })} />
        <div className="grid grid-cols-2 gap-1.5">
          <Toggle checked={t.hflip} onChange={(v) => patchT({ hflip: v })} label="Mirror" />
          <Toggle checked={t.vflip} onChange={(v) => patchT({ vflip: v })} label="Flip upside down" />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Picture fades in" value={`${c.fadeIn.toFixed(1)}s`} min={0} max={Math.min(5, len / 2)} step={0.1} v={c.fadeIn} onChange={(v) => patch({ fadeIn: v }, true)} />
          <Slider label="Picture fades out" value={`${c.fadeOut.toFixed(1)}s`} min={0} max={Math.min(5, len / 2)} step={0.1} v={c.fadeOut} onChange={(v) => patch({ fadeOut: v }, true)} />
        </div>
      </Block>

      <KeyframePanel ctx={ctx} c={c} />
      <MaskPanel ctx={ctx} c={c} />

      <Block icon={<Sparkles className="w-4 h-4" />} title="Filters for this clip">
        <FilterControls
          value={{ filters: c.filters, look: c.look, lookStrength: c.lookStrength, adjust: c.adjust }}
          onChange={(p) => patch({ ...(p.filters ? { filters: { ...c.filters, ...p.filters } } : {}), ...(p.look !== undefined ? { look: p.look } : {}), ...(p.lookStrength !== undefined ? { lookStrength: p.lookStrength } : {}), ...(p.adjust ? { adjust: { ...c.adjust, ...p.adjust } } : {}) }, true)}
        />
        <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => ctx.select({ kind: 'video', id: 'all' })}>Filters and sound for the whole video →</button>
      </Block>

      <Remove label="Delete this clip" onClick={() => ctx.onAction({ type: 'delete' })} />
      <button onClick={() => ctx.onAction({ type: 'ripple-delete' })} className={`${btn.soft} w-full py-1.5 text-[11px] flex items-center justify-center gap-1`}><Trash2 className="w-3.5 h-3.5" /> Delete and close the gap</button>
    </div>
  )
}

/** The effect where one clip meets the one before it. */
export const TransitionInspector: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const catalog = useEffectsCatalog()
  const current = c.transition ?? { type: 'none', duration: 0.6 }
  const set = (patch: Partial<typeof current>) => ctx.setClips((list) => list.map((x) => (x.id === c.id ? { ...x, transition: { ...current, ...patch } } : x)))
  const all = catalog?.transitions ?? [{ id: 'none', name: 'None' }]
  const quick = all.filter((tr) => !tr.blend)
  const blends = all.filter((tr) => tr.blend)
  const isBlend = !!blends.find((tr) => tr.id === current.type)
  const pick = (id: string) => set({ type: id, duration: id === 'none' ? current.duration : Math.max(current.duration, blends.some((b) => b.id === id) ? 0.6 : 0.4) })
  const button = (tr: { id: string; name: string }) => (
    <button key={tr.id} onClick={() => pick(tr.id)} className={`py-2 rounded-lg text-[11px] font-semibold ${current.type === tr.id ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{tr.name}</button>
  )
  return (
    <div className="space-y-3">
      <Block icon={<Sparkles className="w-4 h-4" />} title="Transition" hint={`Into “${c.name}”`}>
        <div className="grid grid-cols-2 gap-1.5">{quick.map(button)}</div>
        {blends.length > 0 && (
          <>
            <p className="text-[10px] font-semibold text-ink-400 pt-1">Blend the two clips</p>
            <div className="grid grid-cols-2 gap-1.5">{blends.map(button)}</div>
          </>
        )}
        {current.type !== 'none' && <Slider label="Length" value={`${current.duration.toFixed(1)} s`} min={0.2} max={2.5} step={0.1} v={current.duration} onChange={(v) => set({ duration: v })} />}
        <p className="text-[10px] text-ink-500">
          {isBlend
            ? 'The two clips overlap around the cut: it uses the footage just before the end of one and just after the start of the other, so the clips do not move. Where a clip has no spare footage, its first or last picture is held.'
            : 'It plays around the moment the two clips meet, so the clips do not move.'}
        </p>
      </Block>
    </div>
  )
}

/** A flag on the ruler. */
export const MarkerInspector: React.FC<{ ctx: StudioCtx; m: Marker }> = ({ ctx, m }) => {
  const set = (patch: Partial<Marker>) => ctx.patchEdit({ markers: ctx.edit.markers.map((x) => (x.id === m.id ? { ...x, ...patch } : x)) })
  return (
    <div className="space-y-3">
      <Block icon={<Flag className="w-4 h-4" />} title="Marker" hint={`${m.t.toFixed(2)} s`}>
        <input value={m.label} onChange={(e) => set({ label: e.target.value })} placeholder="What happens here" className={inputCls} dir="auto" aria-label="Marker note" />
        <div className="flex items-center gap-2">
          {['#fb7185', '#fbbf24', '#34d399', '#38bdf8', '#a78bfa'].map((color) => (
            <button key={color} onClick={() => set({ color })} className={`w-6 h-6 rounded-full border-2 ${m.color === color ? 'border-white' : 'border-transparent'}`} style={{ background: color }} aria-label={`Colour ${color}`} />
          ))}
        </div>
        <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => ctx.seek(m.t)}>Jump to it</button>
      </Block>
      <Remove label="Delete this marker" onClick={() => ctx.onAction({ type: 'delete' })} />
    </div>
  )
}
