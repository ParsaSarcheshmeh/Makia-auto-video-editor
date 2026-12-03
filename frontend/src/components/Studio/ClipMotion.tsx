import React, { useRef } from 'react'
import { ChevronLeft, ChevronRight, Diamond, Layers, Scan, TrendingUp } from 'lucide-react'
import { MAX_TRACK, clipLength, moveClip, setCurve, trackOf } from '../../lib/clips'
import { ANIMATABLE, CURVE_PRESETS, curveAt, keyTimes, removeKey, setKey, transformAt } from '../../lib/motion'
import type { Animatable, BlendMode, Clip, ClipMask, Ease, MaskShape, SpeedPoint } from '../../types'
import { DEFAULT_MASK } from '../../types'
import { BLEND_NAMES, maskUrl } from '../Player/ClipLayers'
import { Slider, Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block, Seg } from './ui'

/**
 * The panels that make a clip move, change speed over time, show only part of itself, or sit on another track.
 * They edit the clip's `keyframes`, `curve`, `mask`, `blend` and `track` (see types/index.ts); the preview and the export read the same fields.
 */

const EASES: { id: Ease; label: string; title: string }[] = [
  { id: 'linear', label: 'Even', title: 'Moves at a steady pace' },
  { id: 'in', label: 'Ease in', title: 'Starts slowly' },
  { id: 'out', label: 'Ease out', title: 'Ends slowly' },
  { id: 'inout', label: 'Smooth', title: 'Slow at both ends' },
  { id: 'hold', label: 'Jump', title: 'Stays until the next keyframe, then jumps' },
]
const NAMES: Record<Animatable, string> = { x: 'Left / right', y: 'Up / down', scale: 'Zoom', rotation: 'Rotate', opacity: 'Opacity', tiltX: 'Tilt up / down', tiltY: 'Tilt left / right' }
const SPAN = 0.017 // a keyframe within about half a frame of the playhead counts as "on" the playhead

/** The ◆ button next to a slider: adds a keyframe at the playhead, or removes the one that is there. ‹ › jump between keyframes. */
export const KeyButton: React.FC<{ c: Clip; prop: Animatable; ctx: StudioCtx }> = ({ c, prop, ctx }) => {
  const list = c.keyframes?.[prop] ?? []
  const rel = ctx.currentTime - c.start
  const here = list.find((k) => Math.abs(k.t - rel) < SPAN)
  const inside = rel >= -SPAN && rel <= clipLength(c) + SPAN
  const write = (keys: Clip['keyframes']) => ctx.setClips((all) => all.map((x) => (x.id === c.id ? { ...x, keyframes: keys } : x)))
  const toggle = () => {
    if (!inside) return
    if (here) write(removeKey(c.keyframes, prop, here.t))
    else write(setKey(c.keyframes, prop, Math.max(0, rel), (transformAt(c, ctx.currentTime)[prop] ?? 0), 'inout'))
  }
  const sorted = [...list].sort((a, b) => a.t - b.t)
  const prev = [...sorted].reverse().find((k) => k.t < rel - SPAN)
  const next = sorted.find((k) => k.t > rel + SPAN)
  return (
    <div className="flex items-center shrink-0 mb-0.5">
      {list.length > 0 && <button onClick={() => prev && ctx.seek(c.start + prev.t)} disabled={!prev} className="p-0.5 text-ink-400 hover:text-white disabled:opacity-25" title="Previous keyframe" aria-label={`Previous ${NAMES[prop]} keyframe`}><ChevronLeft className="w-3 h-3" /></button>}
      <button
        onClick={toggle}
        disabled={!inside}
        className={`p-1 rounded ${here ? 'text-amber-300' : list.length > 0 ? 'text-amber-200/60 hover:text-amber-200' : 'text-ink-500 hover:text-amber-200'} disabled:opacity-30`}
        title={here ? 'Remove the keyframe at the playhead' : list.length > 0 ? 'Add a keyframe at the playhead' : 'Animate this: add the first keyframe at the playhead'}
        aria-pressed={!!here}
        aria-label={`${NAMES[prop]} keyframe`}
      >
        <Diamond className={`w-3.5 h-3.5 ${here ? 'fill-current' : ''}`} />
      </button>
      {list.length > 0 && <button onClick={() => next && ctx.seek(c.start + next.t)} disabled={!next} className="p-0.5 text-ink-400 hover:text-white disabled:opacity-25" title="Next keyframe" aria-label={`Next ${NAMES[prop]} keyframe`}><ChevronRight className="w-3 h-3" /></button>}
    </div>
  )
}

/** A slider with a keyframe button beside it. Changing it while the property has keyframes writes a keyframe at the playhead. */
export const KeyedSlider: React.FC<{ c: Clip; prop: Animatable; ctx: StudioCtx; label: string; min: number; max: number; step: number; format: (v: number) => string; reset: number; onValue: (v: number) => void }> = ({
  c, prop, ctx, label, min, max, step, format, reset, onValue,
}) => {
  const v = (transformAt(c, ctx.currentTime)[prop] ?? 0)
  return (
    <div className="flex items-end gap-1">
      <div className="flex-1 min-w-0">
        <Slider label={label} value={format(v)} min={min} max={max} step={step} v={Math.max(min, Math.min(max, v))} onChange={onValue} onReset={() => onValue(reset)} />
      </div>
      <KeyButton c={c} prop={prop} ctx={ctx} />
    </div>
  )
}

/** How the keyframes move: the pace of the one at the playhead, and clearing them. Shown only for a clip that has keyframes. */
export const KeyframePanel: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const times = keyTimes(c)
  if (times.length === 0) return null
  const rel = ctx.currentTime - c.start
  const atHere = ANIMATABLE.filter((p) => c.keyframes?.[p]?.some((k) => Math.abs(k.t - rel) < SPAN))
  const current = atHere.length ? c.keyframes?.[atHere[0]]?.find((k) => Math.abs(k.t - rel) < SPAN)?.ease : undefined
  const setEase = (ease: Ease) =>
    ctx.setClips((all) =>
      all.map((x) => {
        if (x.id !== c.id || !x.keyframes) return x
        const next = { ...x.keyframes }
        for (const p of ANIMATABLE) if (next[p]) next[p] = next[p]!.map((k) => (Math.abs(k.t - rel) < SPAN ? { ...k, ease } : k))
        return { ...x, keyframes: next }
      }),
    )
  return (
    <Block icon={<Diamond className="w-4 h-4" />} title="Keyframes" hint={`${times.length} moment${times.length === 1 ? '' : 's'} · move the playhead, change a slider, and it is saved as a keyframe`}>
      {atHere.length > 0 ? (
        <>
          <p className="text-[10px] text-ink-400">At the playhead: {atHere.map((p) => NAMES[p]).join(', ')}. How it moves on from here:</p>
          <Seg value={current ?? ''} onChange={(v) => setEase(v as Ease)} options={EASES} />
        </>
      ) : (
        <p className="text-[10px] text-ink-500">Put the playhead on a ◆ (on the clip, or use ‹ ›) to choose how the move from it behaves.</p>
      )}
      <div className="flex flex-wrap gap-1">
        {times.map((t) => (
          <button key={t} onClick={() => ctx.seek(c.start + t)} className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${Math.abs(t - rel) < SPAN ? 'bg-amber-400 text-black' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{t.toFixed(2)}s</button>
        ))}
      </div>
      <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => ctx.setClips((all) => all.map((x) => (x.id === c.id ? { ...x, keyframes: undefined } : x)))}>Remove all keyframes (keeps the current look)</button>
    </Block>
  )
}

// ── speed ramp ──
const GRAPH_W = 260
const GRAPH_H = 110
const LOG_LO = Math.log2(0.1)
const LOG_HI = Math.log2(8)
const toY = (speed: number) => GRAPH_H - ((Math.log2(Math.max(0.1, Math.min(8, speed))) - LOG_LO) / (LOG_HI - LOG_LO)) * GRAPH_H
const fromY = (y: number) => Math.pow(2, LOG_LO + (1 - Math.max(0, Math.min(GRAPH_H, y)) / GRAPH_H) * (LOG_HI - LOG_LO))

/** Speed ramp: presets and a graph. The line is the speed along the clip (up is faster); drag the dots, click to add one, double-click a dot to remove it. */
export const SpeedCurvePanel: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const svg = useRef<SVGSVGElement>(null)
  const points = c.curve ?? []
  const len = clipLength(c)
  const apply = (next: SpeedPoint[], coalesce = false) => ctx.setClips((all) => setCurve(all, c.id, next, ctx.edit.magnet), coalesce ? { coalesce: true } : undefined)
  const pos = (e: { clientX: number; clientY: number }) => {
    const r = svg.current!.getBoundingClientRect()
    return { at: Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)), speed: fromY(((e.clientY - r.top) / r.height) * GRAPH_H) }
  }
  const line = Array.from({ length: 65 }, (_, i) => {
    const at = i / 64
    return `${(at * GRAPH_W).toFixed(1)},${toY(curveAt(points, at)).toFixed(1)}`
  }).join(' ')
  const dragPoint = (index: number) => (e: React.PointerEvent) => {
    e.preventDefault()
    e.stopPropagation()
    const edge = index === 0 || index === points.length - 1
    const move = (p: PointerEvent) => {
      const q = pos(p)
      apply(points.map((pt, i) => (i === index ? { at: edge ? pt.at : Math.max(0.02, Math.min(0.98, q.at)), speed: Math.round(q.speed * 20) / 20 } : pt)), true)
    }
    const up = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }
  const preset = CURVE_PRESETS.find((p) => JSON.stringify(p.points) === JSON.stringify(points))?.id ?? ''
  return (
    <Block icon={<TrendingUp className="w-4 h-4" />} title="Speed ramp" hint={points.length ? `Plays in ${len.toFixed(2)} s · the speed changes along the clip` : 'Fast and slow parts inside one clip'}>
      <Seg value={preset} onChange={(id) => apply(CURVE_PRESETS.find((p) => p.id === id)?.points ?? [])} options={CURVE_PRESETS.map((p) => ({ id: p.id, label: p.name }))} />
      {points.length > 0 && (
        <>
          <svg
            ref={svg}
            viewBox={`0 0 ${GRAPH_W} ${GRAPH_H}`}
            className="w-full rounded-lg bg-ink-950 border border-ink-800 touch-none"
            style={{ aspectRatio: `${GRAPH_W} / ${GRAPH_H}` }}
            onPointerDown={(e) => {
              const q = pos(e)
              if (q.at <= 0.02 || q.at >= 0.98) return
              apply([...points, { at: q.at, speed: Math.round(q.speed * 20) / 20 }])
            }}
            role="img"
            aria-label="Speed along the clip"
          >
            {[0.25, 0.5, 1, 2, 4].map((s) => (
              <g key={s}>
                <line x1={0} x2={GRAPH_W} y1={toY(s)} y2={toY(s)} stroke={s === 1 ? '#475569' : '#1e293b'} strokeDasharray={s === 1 ? '' : '3 3'} />
                <text x={3} y={toY(s) - 2} fontSize={8} fill="#64748b">{s}×</text>
              </g>
            ))}
            <polyline points={line} fill="none" stroke="#fb923c" strokeWidth={2} />
            {points.map((p, i) => (
              <circle key={i} cx={p.at * GRAPH_W} cy={toY(p.speed)} r={5} fill="#fb923c" stroke="#fff" strokeWidth={1.5} className="cursor-grab" onPointerDown={dragPoint(i)} onDoubleClick={(e) => { e.stopPropagation(); if (points.length > 2) apply(points.filter((_, k) => k !== i)) }}>
                <title>{`${p.speed.toFixed(2)}× at ${Math.round(p.at * 100)}% of the clip`}</title>
              </circle>
            ))}
          </svg>
          <p className="text-[10px] text-ink-500">The numbers multiply the clip's own speed ({c.speed}×). Click the graph to add a dot, double-click a dot to remove it.</p>
          <button className={`${btn.soft} w-full py-1.5 text-[11px]`} onClick={() => apply([])}>Back to one steady speed</button>
        </>
      )}
    </Block>
  )
}

// ── mask ──
const SHAPES: { id: MaskShape; label: string }[] = [
  { id: 'circle', label: 'Circle' }, { id: 'rect', label: 'Rectangle' }, { id: 'linear', label: 'Line' }, { id: 'mirror', label: 'Band' }, { id: 'heart', label: 'Heart' }, { id: 'star', label: 'Star' },
]

/** Shows only part of the clip. The small picture is the mask itself: white is shown, black is hidden. */
export const MaskPanel: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const m = c.mask
  const set = (patch: Partial<ClipMask>, coalesce = true) => ctx.setClips((all) => all.map((x) => (x.id === c.id ? { ...x, mask: { ...(x.mask ?? DEFAULT_MASK), ...patch } } : x)), coalesce ? { coalesce: true } : undefined)
  const pic = c.width > 0 && c.height > 0 ? c.width / c.height : 9 / 16
  const sized = m && (m.shape === 'circle' || m.shape === 'rect' || m.shape === 'heart' || m.shape === 'star')
  return (
    <Block icon={<Scan className="w-4 h-4" />} title="Mask" hint={m ? 'Only the white part of the picture below shows' : 'Show only a shape of the clip'} right={m ? <button className="text-[10px] text-ink-400 hover:text-white" onClick={() => ctx.setClips((all) => all.map((x) => (x.id === c.id ? { ...x, mask: undefined } : x)))}>Remove</button> : undefined}>
      <Seg value={m?.shape ?? ''} onChange={(id) => set({ shape: id as MaskShape }, false)} options={SHAPES} />
      {m && (
        <>
          <div className="rounded-lg border border-ink-800 overflow-hidden mx-auto" style={{ width: 96, aspectRatio: String(pic), background: 'repeating-conic-gradient(#1e293b 0% 25%, #0f172a 0% 50%) 50% / 12px 12px' }}>
            <img src={maskUrl(m, pic)} alt="The mask" className="w-full h-full" draggable={false} style={{ filter: 'invert(0)' }} />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Slider label="Left / right" value={`${Math.round(m.x)}%`} min={0} max={100} step={1} v={m.x} onChange={(v) => set({ x: v })} onReset={() => set({ x: 50 })} />
            <Slider label="Up / down" value={`${Math.round(m.y)}%`} min={0} max={100} step={1} v={m.y} onChange={(v) => set({ y: v })} onReset={() => set({ y: 50 })} />
          </div>
          {sized && (
            <div className="grid grid-cols-2 gap-2">
              <Slider label="Width" value={`${Math.round(m.w)}%`} min={2} max={200} step={1} v={m.w} onChange={(v) => set({ w: v })} />
              <Slider label="Height" value={`${Math.round(m.h)}%`} min={2} max={200} step={1} v={m.h} onChange={(v) => set({ h: v })} />
            </div>
          )}
          {m.shape === 'mirror' && <Slider label="Band height" value={`${Math.round(m.h)}%`} min={2} max={200} step={1} v={m.h} onChange={(v) => set({ h: v })} />}
          {m.shape === 'rect' && <Slider label="Round corners" value={`${Math.round(m.radius)}%`} min={0} max={100} step={1} v={m.radius} onChange={(v) => set({ radius: v })} />}
          <Slider label="Turn" value={`${Math.round(m.rotation)}°`} min={-180} max={180} step={1} v={m.rotation} onChange={(v) => set({ rotation: v })} onReset={() => set({ rotation: 0 })} />
          <Slider label="Soft edge" value={`${Math.round(m.feather)}%`} min={0} max={50} step={1} v={m.feather} onChange={(v) => set({ feather: v })} />
          <Toggle checked={m.invert} onChange={(v) => set({ invert: v }, false)} label="Invert" hint="Hide the shape and show everything around it." />
        </>
      )}
    </Block>
  )
}

// ── tracks and blending ──
const MODES = Object.keys(BLEND_NAMES) as BlendMode[]

/** Which video track the clip is on, and (above the main track) how it mixes with the picture behind it. */
export const TrackPanel: React.FC<{ ctx: StudioCtx; c: Clip }> = ({ ctx, c }) => {
  const track = trackOf(c)
  const used = new Set(ctx.edit.clips.map(trackOf))
  const go = (n: number) => ctx.setClips((all) => moveClip(all, c.id, c.start, ctx.edit.magnet, n))
  const options = Array.from({ length: MAX_TRACK + 1 }, (_, n) => ({ id: String(n), label: n === 0 ? 'Main' : `Video ${n + 1}${used.has(n) ? '' : ' (new)'}` }))
  return (
    <Block icon={<Layers className="w-4 h-4" />} title="Track" hint={track === 0 ? 'The main track' : `Video track ${track + 1}, above the main one`}>
      <Seg value={String(track)} onChange={(v) => go(Number(v))} options={options} />
      {track > 0 && (
        <>
          <p className="text-[10px] text-ink-400 mt-1">How it mixes with the picture behind it</p>
          <Seg value={c.blend ?? 'normal'} onChange={(v) => ctx.setClips((all) => all.map((x) => (x.id === c.id ? { ...x, blend: v as BlendMode } : x)))} options={MODES.map((id) => ({ id, label: BLEND_NAMES[id] }))} />
          <p className="text-[10px] text-ink-500">Normal puts it on top. Multiply darkens, Screen lightens, Overlay adds contrast, Difference inverts where they differ.</p>
        </>
      )}
      {track === 0 && <p className="text-[10px] text-ink-500">Move it to a video track above to blend it with the main video, make picture in picture, or layer it.</p>}
    </Block>
  )
}

