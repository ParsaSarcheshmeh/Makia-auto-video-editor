import type { Animatable, Clip, ClipTransform, Ease, Keyframe, Keyframes, SpeedPoint } from '../types'

/**
 * How a clip moves and how fast it plays over time. Pure functions, no React: the preview and the tests use these, and
 * backend/compose.py repeats the same arithmetic so the exported video matches what the preview shows
 * (frontend/tests/motion.test.ts and backend/test_timeline.py check the same numbers on both sides).
 *
 * Keyframes: for each property (x, y, scale, rotation, opacity) a clip may hold a list of {t, v, ease}. `t` is in seconds
 * from the START OF THE CLIP on the timeline. Between two keyframes the value moves from one to the next with the ease
 * of the first. Before the first and after the last the value stays put. A property with no keyframes uses the clip's
 * fixed transform.
 *
 * Speed curve: a list of {at, speed} where `at` is how far through the clip's media (0 to 1) and `speed` multiplies the
 * clip's own speed. The curve is cut into CURVE_CHUNKS equal slices of media; each slice plays at one steady speed (the
 * curve's value in its middle), so a ramp is a staircase of 16 small steps that is too fine to see or hear.
 */

export const CURVE_CHUNKS = 16
export const MIN_RATE = 0.1
export const MAX_RATE = 16
export const ANIMATABLE: Animatable[] = ['x', 'y', 'scale', 'rotation', 'opacity', 'tiltX', 'tiltY']

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** Shape of the move between two keyframes. 0 to 1 in, 0 to 1 out. `hold` stays at the first value until the next keyframe. */
export function ease(kind: Ease, u: number): number {
  const x = clamp(u, 0, 1)
  switch (kind) {
    case 'in':
      return x * x
    case 'out':
      return 1 - (1 - x) * (1 - x)
    case 'inout':
      return x * x * (3 - 2 * x)
    case 'hold':
      return 0
    default:
      return x
  }
}

export const sortKeys = (list: Keyframe[]) => [...list].sort((a, b) => a.t - b.t)

/** The value at `t` (seconds from the clip's start) given its keyframes; `base` when there are none. */
export function valueAt(list: Keyframe[] | undefined, t: number, base: number): number {
  if (!list || list.length === 0) return base
  const k = sortKeys(list)
  if (t <= k[0].t) return k[0].v
  const last = k[k.length - 1]
  if (t >= last.t) return last.v
  let i = 0
  while (i < k.length - 2 && t >= k[i + 1].t) i++
  const a = k[i]
  const b = k[i + 1]
  const span = b.t - a.t
  return a.v + (b.v - a.v) * ease(a.ease, span > 1e-9 ? (t - a.t) / span : 1)
}

/** The clip's transform at timeline second `t`, with keyframes applied. */
export function transformAt(c: Clip, t: number): ClipTransform {
  const k = c.keyframes
  if (!k) return c.transform
  const at = t - c.start
  const tr = c.transform
  return {
    ...tr,
    x: valueAt(k.x, at, tr.x),
    y: valueAt(k.y, at, tr.y),
    scale: valueAt(k.scale, at, tr.scale),
    rotation: valueAt(k.rotation, at, tr.rotation),
    tiltX: clamp(valueAt(k.tiltX, at, tr.tiltX ?? 0), -45, 45),
    tiltY: clamp(valueAt(k.tiltY, at, tr.tiltY ?? 0), -45, 45),
    opacity: clamp(valueAt(k.opacity, at, tr.opacity), 0, 1),
  }
}

/** Match the renderer's centred projection and use the fitted picture size for camera distance. */
export function clipTransformStyle(tr: ClipTransform, clip: Clip, frameWidth: number, frameAspect: number): string {
  const x = Math.max(-45, Math.min(45, tr.tiltX ?? 0))
  const y = Math.max(-45, Math.min(45, tr.tiltY ?? 0))
  const fx = tr.hflip ? -1 : 1
  const fy = tr.vflip ? -1 : 1
  const translate = `translate(${tr.x - 50}%, ${tr.y - 50}%)`
  if (!x && !y) return `${translate} scale(${tr.scale * fx}, ${tr.scale * fy}) rotate(${tr.rotation}deg)`
  const f = fitted(clip.width > 0 && clip.height > 0 ? clip.width / clip.height : frameAspect, frameAspect)
  const distance = Math.max(1, 2 * frameWidth * Math.max(f.w, f.h / frameAspect) / 100)
  return `${translate} rotate(${tr.rotation}deg) scale(${tr.scale}) perspective(${distance}px) rotateY(${y}deg) rotateX(${x}deg) scale(${fx}, ${fy})`
}

export const hasKeyframes = (c: Clip) => !!c.keyframes && ANIMATABLE.some((p) => (c.keyframes?.[p]?.length ?? 0) > 0)

/** Every distinct keyframe time of a clip (seconds from its start), for drawing diamonds and jumping between them. */
export function keyTimes(c: Clip): number[] {
  const set = new Set<number>()
  for (const p of ANIMATABLE) for (const k of c.keyframes?.[p] ?? []) set.add(Math.round(k.t * 1000) / 1000)
  return [...set].sort((a, b) => a - b)
}

/** Put a keyframe on one property at `t` (replacing one that is within a frame of it). */
export function setKey(keys: Keyframes | undefined, prop: Animatable, t: number, v: number, easing: Ease = 'inout'): Keyframes {
  const list = (keys?.[prop] ?? []).filter((k) => Math.abs(k.t - t) > 0.017)
  return { ...keys, [prop]: sortKeys([...list, { t, v, ease: easing }]) }
}

export function removeKey(keys: Keyframes | undefined, prop: Animatable, t: number): Keyframes | undefined {
  const list = (keys?.[prop] ?? []).filter((k) => Math.abs(k.t - t) > 0.017)
  const next: Keyframes = { ...keys, [prop]: list }
  if (list.length === 0) delete next[prop]
  return Object.keys(next).length > 0 ? next : undefined
}

/** Keyframes seen from a later start: everything moves by `-dt`. Keyframes that fall before 0 are replaced by one at 0 holding the value there. */
export function shiftKeys(keys: Keyframes | undefined, dt: number): Keyframes | undefined {
  if (!keys) return keys
  const out: Keyframes = {}
  for (const p of ANIMATABLE) {
    const list = keys[p]
    if (!list || list.length === 0) continue
    const moved = list.map((k) => ({ ...k, t: k.t - dt }))
    if (dt > 0 && moved.some((k) => k.t < 0)) {
      const first = moved.findIndex((k) => k.t >= 0)
      const at0 = valueAt(list, dt, list[0].v)
      const ease0 = first > 0 ? moved[first - 1].ease : 'linear'
      out[p] = [{ t: 0, v: at0, ease: ease0 }, ...moved.filter((k) => k.t > 0.017)]
    } else out[p] = moved
  }
  return out
}

/** Keyframes for the part of a clip before `at`, and for the part after it (the second restarts at 0). */
export function splitKeys(keys: Keyframes | undefined, at: number): [Keyframes | undefined, Keyframes | undefined] {
  if (!keys) return [undefined, undefined]
  const left: Keyframes = {}
  for (const p of ANIMATABLE) {
    const list = keys[p]
    if (!list || list.length === 0) continue
    const before = list.filter((k) => k.t < at - 0.017)
    left[p] = list.some((k) => k.t > at + 0.017) ? [...before, { t: at, v: valueAt(list, at, list[0].v), ease: 'linear' as Ease }] : before.length > 0 ? before : [list[0]]
  }
  return [left, shiftKeys(keys, at)]
}

/** Scale keyframe times when a clip gets longer or shorter (a speed change). */
export function stretchKeys(keys: Keyframes | undefined, factor: number): Keyframes | undefined {
  if (!keys || !Number.isFinite(factor) || factor <= 0) return keys
  const out: Keyframes = {}
  for (const p of ANIMATABLE) if (keys[p]) out[p] = keys[p]!.map((k) => ({ ...k, t: k.t * factor }))
  return out
}

// ── speed curve ──

/** Ready-made ramps (the names CapCut uses): where the clip is fast and where it is slow. */
export const CURVE_PRESETS: { id: string; name: string; points: SpeedPoint[] }[] = [
  { id: 'none', name: 'Normal', points: [] },
  { id: 'montage', name: 'Montage', points: [{ at: 0, speed: 2 }, { at: 0.5, speed: 0.4 }, { at: 1, speed: 2 }] },
  { id: 'hero', name: 'Hero', points: [{ at: 0, speed: 1 }, { at: 0.3, speed: 1 }, { at: 0.5, speed: 0.25 }, { at: 0.7, speed: 1 }, { at: 1, speed: 1 }] },
  { id: 'bullet', name: 'Bullet', points: [{ at: 0, speed: 3 }, { at: 0.35, speed: 3 }, { at: 0.5, speed: 0.15 }, { at: 0.65, speed: 3 }, { at: 1, speed: 3 }] },
  { id: 'jump', name: 'Jump cut', points: [{ at: 0, speed: 1 }, { at: 0.4, speed: 0.5 }, { at: 0.6, speed: 3 }, { at: 1, speed: 1 }] },
  { id: 'flash-in', name: 'Flash in', points: [{ at: 0, speed: 4 }, { at: 0.4, speed: 1 }, { at: 1, speed: 1 }] },
  { id: 'flash-out', name: 'Flash out', points: [{ at: 0, speed: 1 }, { at: 0.6, speed: 1 }, { at: 1, speed: 0.25 }] },
]

/** The curve's multiplier at progress `at` (0 to 1): straight lines between points, flat beyond the first and last. */
export function curveAt(points: SpeedPoint[] | undefined, at: number): number {
  if (!points || points.length === 0) return 1
  const p = [...points].sort((a, b) => a.at - b.at)
  if (at <= p[0].at) return p[0].speed
  const last = p[p.length - 1]
  if (at >= last.at) return last.speed
  let i = 0
  while (i < p.length - 2 && at >= p[i + 1].at) i++
  const a = p[i]
  const b = p[i + 1]
  const span = b.at - a.at
  return a.speed + (b.speed - a.speed) * (span > 1e-9 ? (at - a.at) / span : 1)
}

export interface Chunk {
  /** Source seconds this slice plays, low to high. */
  lo: number
  hi: number
  speed: number
  /** Seconds the slice lasts on the timeline, and where it starts counted from the clip's start. */
  length: number
  offset: number
}

/**
 * The steady-speed slices a clip plays in order. A clip without a curve (or a picture) is one slice. For a backwards clip
 * the first slice is the LAST part of the media.
 */
export function chunksOf(c: Pick<Clip, 'kind' | 'srcIn' | 'srcOut' | 'speed' | 'reverse' | 'curve'>): Chunk[] {
  const span = c.srcOut - c.srcIn
  if (c.kind !== 'video' || !c.curve || c.curve.length === 0) {
    const speed = c.kind === 'video' ? Math.max(0.05, c.speed) : 1
    return [{ lo: c.srcIn, hi: c.srcOut, speed, length: span / speed, offset: 0 }]
  }
  const n = CURVE_CHUNKS
  const m = span / n
  const out: Chunk[] = []
  let offset = 0
  for (let k = 0; k < n; k++) {
    const speed = clamp(c.speed * curveAt(c.curve, (k + 0.5) / n), MIN_RATE, MAX_RATE)
    const lo = c.reverse ? c.srcOut - (k + 1) * m : c.srcIn + k * m
    const length = m / speed
    out.push({ lo, hi: lo + m, speed, length, offset })
    offset += length
  }
  return out
}

/** Seconds a clip lasts on the timeline. */
export function lengthOf(c: Pick<Clip, 'kind' | 'srcIn' | 'srcOut' | 'speed' | 'reverse' | 'curve'>): number {
  if (c.kind !== 'video') return c.srcOut - c.srcIn
  if (!c.curve || c.curve.length === 0) return (c.srcOut - c.srcIn) / Math.max(0.05, c.speed)
  return chunksOf(c).reduce((s, k) => s + k.length, 0)
}

/** The slice playing `into` seconds after the clip started, and how far through it. */
export function chunkAt(chunks: Chunk[], into: number): { chunk: Chunk; frac: number } {
  const x = Math.max(0, into)
  for (const chunk of chunks) if (x < chunk.offset + chunk.length) return { chunk, frac: clamp((x - chunk.offset) / chunk.length, 0, 1) }
  const last = chunks[chunks.length - 1]
  return { chunk: last, frac: 1 }
}

/**
 * The curve for a clip whose media range changed from [oldLo, oldHi] to [newLo, newHi] (a split, a trim): every point keeps
 * the media moment it was on, and the new ends get the value the old curve had there.
 */
export function remapCurve(points: SpeedPoint[] | undefined, reverse: boolean, old: [number, number], next: [number, number]): SpeedPoint[] | undefined {
  if (!points || points.length === 0) return points
  const [oldLo, oldHi] = old
  const [lo, hi] = next
  const oldSpan = oldHi - oldLo
  const span = hi - lo
  if (oldSpan <= 1e-9 || span <= 1e-9) return points
  const abs = (at: number) => (reverse ? oldHi - at * oldSpan : oldLo + at * oldSpan)
  const frac = (media: number) => (reverse ? (hi - media) / span : (media - lo) / span)
  const oldAt = (media: number) => (reverse ? (oldHi - media) / oldSpan : (media - oldLo) / oldSpan)
  const inside = points.map((p) => ({ at: frac(abs(p.at)), speed: p.speed })).filter((p) => p.at > 0.004 && p.at < 0.996)
  const startMedia = reverse ? hi : lo
  const endMedia = reverse ? lo : hi
  const out = [
    { at: 0, speed: curveAt(points, clamp(oldAt(startMedia), 0, 1)) },
    ...inside,
    { at: 1, speed: curveAt(points, clamp(oldAt(endMedia), 0, 1)) },
  ]
  return out.sort((a, b) => a.at - b.at)
}

/** How much of the frame a picture of aspect `pic` covers when it is fitted inside a frame of aspect `frame`, in % of each side. */
export function fitted(pic: number, frame: number): { w: number; h: number } {
  if (!(pic > 0) || !(frame > 0)) return { w: 100, h: 100 }
  return pic >= frame ? { w: 100, h: (100 * frame) / pic } : { w: (100 * pic) / frame, h: 100 }
}
