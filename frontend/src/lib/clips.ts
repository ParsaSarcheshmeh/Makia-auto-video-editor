import type { Clip, ClipTransform, PictureOverlay, SpeedPoint } from '../types'
import { DEFAULT_TRANSFORM } from '../types/index.ts'
import { chunkAt, chunksOf, fitted, lengthOf, remapCurve, shiftKeys, splitKeys, stretchKeys } from './motion.ts'

/**
 * The main video track as plain functions: every edit takes the list of clips and returns a new list.
 * Nothing here touches React or the network, so each rule is checked on its own (frontend/tests/clips.test.ts).
 *
 * Times are TIMELINE seconds. With `magnet` on (the default) clips always sit end to end from 0, so deleting or
 * shortening one pulls the rest left, as on CapCut's main track and as "ripple" does in Premiere. With it off, clips
 * stay where they are and gaps are allowed (they export as black and silence), and a clip never overlaps its neighbour.
 */

export const MIN_CLIP = 0.1
const EPS = 1e-6

let counter = 0
export const clipId = () => `clip_${Date.now().toString(36)}_${(counter++).toString(36)}`

/** How long a clip lasts on the timeline (a speed curve is taken into account). */
export const clipLength = (c: Clip) => lengthOf(c)

/**
 * Give every clip the fields the player, the inspector and the export read, for clips that did not come from this
 * session: a project saved by an older version, or a project the assistant handed over.
 *
 * Fields that are there are kept as they are; a missing or non-finite number falls back to a sane one (a clip with no
 * `volume` used to make the sound level NaN, and `video.volume = NaN` throws and blanked the page).
 */
export const normaliseClips = (clips: Clip[] | undefined): Clip[] =>
  (clips ?? []).map((c) => ({
    ...c,
    url: c.url || '',
    name: c.name || '',
    srcIn: Number.isFinite(c.srcIn) ? c.srcIn : 0,
    srcOut: Number.isFinite(c.srcOut) ? c.srcOut : 0,
    start: Number.isFinite(c.start) ? c.start : 0,
    speed: Number.isFinite(c.speed) && c.speed > 0 ? c.speed : 1,
    volume: Number.isFinite(c.volume) ? c.volume : 1,
    muted: c.muted === true,
    reverse: c.reverse === true,
    fadeIn: Number.isFinite(c.fadeIn) ? c.fadeIn : 0,
    fadeOut: Number.isFinite(c.fadeOut) ? c.fadeOut : 0,
    lookStrength: Number.isFinite(c.lookStrength) ? c.lookStrength : 1,
    filters: c.filters ?? {},
    transform: { ...DEFAULT_TRANSFORM, ...(c.transform || {}) },
  }))

/** 0 is the main track; 1 and up are video tracks stacked above it. */
export const trackOf = (c: Clip) => c.track ?? 0
export const MAX_TRACK = 4
export const mainClips = (clips: Clip[]) => clips.filter((c) => trackOf(c) === 0)
export const layerClips = (clips: Clip[]) => clips.filter((c) => trackOf(c) > 0)
/** Free layout on a layer; the magnet only ever acts on the main track. */
const magnetFor = (c: Clip, magnet: boolean) => magnet && trackOf(c) === 0
export const clipEnd = (c: Clip) => c.start + clipLength(c)
export const byStart = (clips: Clip[]) => [...clips].sort((a, b) => a.start - b.start)
export const timelineEnd = (clips: Clip[]) => clips.reduce((m, c) => Math.max(m, clipEnd(c)), 0)

/** The main-track clip showing at timeline second `t`, if any. */
export function clipAt(clips: Clip[], t: number): Clip | null {
  return byStart(mainClips(clips)).find((c) => t >= c.start - EPS && t < clipEnd(c) - EPS) ?? null
}

/** Clips on the video tracks above the main one that show at `t`, back to front. */
export function layersAt(clips: Clip[], t: number): Clip[] {
  return layerClips(clips)
    .filter((c) => t >= c.start - EPS && t < clipEnd(c) - EPS)
    .sort((a, b) => trackOf(a) - trackOf(b) || a.start - b.start)
}

/** The second of the source file a clip shows at timeline second `t`. */
export function sourceTime(c: Clip, t: number): number {
  const into = Math.max(0, Math.min(clipLength(c), t - c.start))
  if (c.kind !== 'video') return c.srcIn
  if (!c.curve || c.curve.length === 0) return c.reverse ? c.srcOut - into * c.speed : c.srcIn + into * c.speed
  const { chunk, frac } = chunkAt(chunksOf(c), into)
  return c.reverse ? chunk.hi - frac * (chunk.hi - chunk.lo) : chunk.lo + frac * (chunk.hi - chunk.lo)
}

/** The timeline second at which a forward-playing video clip shows source second `src` (the opposite of `sourceTime`). */
export function timeOfSource(c: Clip, src: number): number {
  if (!c.curve || c.curve.length === 0) return c.start + (src - c.srcIn) / Math.max(0.05, c.speed)
  const parts = chunksOf(c)
  const hit = parts.find((p) => src <= p.hi + 1e-9) ?? parts[parts.length - 1]
  const frac = hit.hi > hit.lo ? Math.max(0, Math.min(1, (src - hit.lo) / (hit.hi - hit.lo))) : 0
  return c.start + hit.offset + frac * hit.length
}

/** How fast the media runs at `t` (media seconds per timeline second, never negative): what the player's rate should be. */
export function rateAt(c: Clip, t: number): number {
  if (c.kind !== 'video') return 1
  if (!c.curve || c.curve.length === 0) return c.speed
  return chunkAt(chunksOf(c), t - c.start).chunk.speed
}

/** The lowest video track above the main one that has nothing in [start, start + length) (the highest track if all are busy). */
export function freeTrack(clips: Clip[], start: number, length: number): number {
  for (let n = 1; n <= MAX_TRACK; n++) {
    if (!clips.some((c) => trackOf(c) === n && start < clipEnd(c) - EPS && start + length > c.start + EPS)) return n
  }
  return MAX_TRACK
}

/** Put the main track's clips end to end from 0 in their current order (the magnet). Clips on other tracks are left alone. */
export function layout(clips: Clip[]): Clip[] {
  return [...place(byStart(mainClips(clips))), ...layerClips(clips)]
}

/** Like `layout`, but keeps the order of the list it is given. */
function place(ordered: Clip[]): Clip[] {
  let at = 0
  return ordered.map((c) => {
    const placed = { ...c, start: at }
    at += clipLength(c)
    return placed
  })
}

const settle = (clips: Clip[], magnet: boolean) => (magnet ? byStart(layout(clips)) : byStart(clips))

/**
 * Cut one clip in two at timeline second `t`. Null when `t` is not inside it or either piece would be shorter than
 * a tenth of a second. The second piece starts with no transition (the first keeps the clip's own). A speed curve and
 * keyframes are divided at the cut so both halves keep playing and moving exactly as before.
 */
export function splitClip(c: Clip, t: number, id = clipId()): [Clip, Clip] | null {
  if (c.kind === 'freeze') return null
  const len = clipLength(c)
  const into = t - c.start
  if (into < MIN_CLIP || len - into < MIN_CLIP) return null
  const at = sourceTime(c, t)
  const first: Clip = { ...c }
  const second: Clip = { ...c, id, start: t, transition: undefined }
  const reverse = c.reverse && c.kind === 'video'
  if (c.kind !== 'video') {
    first.srcOut = c.srcIn + into
    second.srcIn = c.srcIn + into
  } else if (reverse) {
    first.srcIn = at
    second.srcOut = at
  } else {
    first.srcOut = at
    second.srcIn = at
  }
  if (c.curve && c.curve.length > 0) {
    first.curve = remapCurve(c.curve, reverse, [c.srcIn, c.srcOut], [first.srcIn, first.srcOut])
    second.curve = remapCurve(c.curve, reverse, [c.srcIn, c.srcOut], [second.srcIn, second.srcOut])
  }
  if (c.keyframes) [first.keyframes, second.keyframes] = splitKeys(c.keyframes, into)
  first.fadeOut = 0
  second.fadeIn = 0
  return [first, second]
}

/** Split the given clips (or, with no ids, every clip under the playhead) at `t`. Returns the new list and how many were cut. */
export function splitAt(clips: Clip[], t: number, ids?: string[]): { clips: Clip[]; count: number } {
  let count = 0
  const next = clips.flatMap((c) => {
    if (ids && !ids.includes(c.id)) return [c]
    const parts = splitClip(c, t)
    if (!parts) return [c]
    count++
    return parts
  })
  return { clips: byStart(next), count }
}

/** Remove clips. `ripple` pulls the later clips of the same track left (always, for the main track when the magnet is on). */
export function removeClips(clips: Clip[], ids: string[], ripple: boolean, magnet: boolean): Clip[] {
  const gone = clips.filter((c) => ids.includes(c.id))
  const kept = clips.filter((c) => !ids.includes(c.id))
  if (magnet) return byStart(layout(kept))
  if (!ripple) return byStart(kept)
  return byStart(
    kept.map((c) => {
      const shift = gone.filter((g) => trackOf(g) === trackOf(c) && clipEnd(g) <= c.start + EPS).reduce((sum, g) => sum + clipLength(g), 0)
      return shift > 0 ? { ...c, start: c.start - shift } : c
    }),
  )
}

/**
 * Move a clip so it starts at `start`, on its own track or (with `track`) on another one. On the main track with the
 * magnet it is dropped between the other clips where its middle lands; anywhere else it goes where asked unless that
 * overlaps a neighbour on the same track, in which case it sits against the nearer side.
 */
export function moveClip(clips: Clip[], id: string, start: number, magnet: boolean, track?: number): Clip[] {
  const found = clips.find((c) => c.id === id)
  if (!found) return clips
  const dest = Math.max(0, Math.min(MAX_TRACK, track ?? trackOf(found)))
  const moving: Clip = dest === 0 ? { ...found, track: undefined } : { ...found, track: dest }
  const others = byStart(clips.filter((c) => c.id !== id && trackOf(c) === dest))
  const rest = clips.filter((c) => c.id !== id && trackOf(c) !== dest)
  const len = clipLength(moving)
  if (magnet && dest === 0) {
    const middle = start + len / 2
    const at = others.filter((c) => c.start + clipLength(c) / 2 < middle).length
    return byStart([...rest, ...place([...others.slice(0, at), moving, ...others.slice(at)])])
  }
  let s = Math.max(0, start)
  for (let pass = 0; pass <= others.length; pass++) {
    const hit = others.find((o) => s < clipEnd(o) - EPS && s + len > o.start + EPS)
    if (!hit) break
    const before = hit.start - len
    const after = clipEnd(hit)
    s = before >= 0 && Math.abs(before - s) < Math.abs(after - s) ? before : after
  }
  return settle([...rest, ...others, { ...moving, start: s }], magnet)
}

/**
 * Drag an edge of a clip to timeline second `t`. The left edge trims the start of the media; the right edge its end.
 * Media never runs past the file, a clip never gets shorter than a tenth of a second, and a clip never runs into its
 * neighbour on the same track (unless it is on the main track with the magnet on, which pushes the neighbours instead).
 * A speed curve is kept along the media that is left; keyframes keep their place on the timeline.
 */
export function trimEdge(clips: Clip[], id: string, edge: 'start' | 'end', t: number, magnetOn: boolean): Clip[] {
  const c = clips.find((x) => x.id === id)
  if (!c) return clips
  const magnet = magnetFor(c, magnetOn)
  const others = byStart(clips.filter((x) => x.id !== id && trackOf(x) === trackOf(c)))
  const apart = clips.filter((x) => x.id !== id && trackOf(x) !== trackOf(c))
  const len = clipLength(c)
  const end = c.start + len
  const isVideo = c.kind === 'video'
  const curved = isVideo && !!c.curve && c.curve.length > 0
  const speed = isVideo ? (curved ? len > 0 ? (c.srcOut - c.srcIn) / len : c.speed : c.speed) : 1
  const reach = isVideo ? c.sourceDuration || Infinity : Infinity
  let start = c.start
  let newLen = len
  if (edge === 'start') {
    const roomBack = isVideo ? (c.reverse ? reach - c.srcOut : c.srcIn) / speed : Infinity
    const prev = [...others].reverse().find((o) => clipEnd(o) <= c.start + EPS)
    const floor = magnet || !prev ? 0 : clipEnd(prev)
    const lo = Math.max(Number.isFinite(roomBack) ? c.start - roomBack : -Infinity, magnet ? -Infinity : floor)
    start = Math.max(lo, Math.min(end - MIN_CLIP, t))
    newLen = end - start
  } else {
    const roomForward = isVideo ? (c.reverse ? c.srcIn : reach - c.srcOut) / speed : Infinity
    const after = others.find((o) => o.start >= end - EPS)
    const hi = Math.min(end + roomForward, magnet || !after ? Infinity : after.start)
    newLen = Math.min(hi, Math.max(c.start + MIN_CLIP, t)) - c.start
  }
  const delta = (newLen - len) * speed
  const next: Clip = { ...c, start }
  if (isVideo) {
    // On a speed curve the media that is cut away is whatever plays in that stretch; media added is at the speed of that end.
    let moved = delta
    if (curved) {
      const shrinking = newLen < len
      const edgeAt = edge === 'start' ? start : c.start + newLen
      if (shrinking) moved = edge === 'start' ? Math.abs(sourceTime(c, edgeAt) - (c.reverse ? c.srcOut : c.srcIn)) * -1 : Math.abs(sourceTime(c, edgeAt) - (c.reverse ? c.srcIn : c.srcOut)) * -1
      else moved = (newLen - len) * rateAt(c, edge === 'start' ? c.start : end - 1e-6)
    }
    if (edge === 'start') {
      if (c.reverse) next.srcOut = c.srcOut + moved
      else next.srcIn = c.srcIn - moved
    } else if (c.reverse) next.srcIn = c.srcIn - moved
    else next.srcOut = c.srcOut + moved
    if (curved) next.curve = remapCurve(c.curve, c.reverse, [c.srcIn, c.srcOut], [next.srcIn, next.srcOut])
  } else next.srcOut = c.srcIn + newLen
  if (edge === 'start' && c.keyframes && Math.abs(start - c.start) > 1e-9) next.keyframes = shiftKeys(c.keyframes, start - c.start)
  return settle([...apart, ...others, next], magnet)
}

/** Slide the media inside a clip (the clip keeps its place and length): "slip". */
export function slipClip(c: Clip, deltaTimeline: number): Clip {
  if (c.kind !== 'video') return c
  const len = c.srcOut - c.srcIn
  const reach = c.sourceDuration || Infinity
  const shift = deltaTimeline * c.speed
  const srcIn = Math.max(0, Math.min(reach - len, c.srcIn + shift))
  return { ...c, srcIn, srcOut: srcIn + len }
}

/** How much media lies beyond a clip's end, and before its start, in timeline seconds (pictures have no limit). */
function handles(c: Clip): { after: number; before: number } {
  if (c.kind !== 'video') return { after: Infinity, before: Infinity }
  const len = clipLength(c)
  const per = len > 0 ? (c.srcOut - c.srcIn) / len : c.speed
  const reach = c.sourceDuration || Infinity
  const beyondOut = (reach - c.srcOut) / per
  const beforeIn = c.srcIn / per
  return c.reverse ? { after: beforeIn, before: beyondOut } : { after: beyondOut, before: beforeIn }
}

/**
 * Rolling edit: move the cut between a clip and the one touching its end by `dt` seconds. One clip gets longer and the
 * other shorter by the same amount, so nothing else moves and the total stays the same. `dt` is limited by the media
 * left in the clip that grows and by a tenth of a second in the one that shrinks.
 */
export function rollEdit(clips: Clip[], leftId: string, dt: number): Clip[] {
  const a = clips.find((c) => c.id === leftId)
  if (!a) return clips
  const b = byStart(clips.filter((c) => trackOf(c) === trackOf(a) && c.id !== a.id)).find((c) => Math.abs(c.start - clipEnd(a)) < 0.02)
  if (!b) return clips
  const lo = -Math.min(clipLength(a) - MIN_CLIP, handles(b).before)
  const hi = Math.min(clipLength(b) - MIN_CLIP, handles(a).after)
  const d = Math.max(lo, Math.min(hi, dt))
  if (Math.abs(d) < 1e-6) return clips
  const cut = clipEnd(a) + d
  if (d > 0) return trimEdge(trimEdge(clips, b.id, 'start', cut, false), a.id, 'end', cut, false)
  return trimEdge(trimEdge(clips, a.id, 'end', cut, false), b.id, 'start', cut, false)
}

/**
 * Slide: move a clip between its two neighbours without changing what it shows. The clip before it gets longer or
 * shorter, and so does the one after it, so the total stays the same. A neighbour that is not touching is left alone.
 */
export function slideClip(clips: Clip[], id: string, dt: number): Clip[] {
  const c = clips.find((x) => x.id === id)
  if (!c) return clips
  const same = byStart(clips.filter((x) => trackOf(x) === trackOf(c) && x.id !== id))
  const prev = same.find((x) => Math.abs(clipEnd(x) - c.start) < 0.02)
  const next = same.find((x) => Math.abs(x.start - clipEnd(c)) < 0.02)
  const lo = -Math.min(prev ? clipLength(prev) - MIN_CLIP : c.start, next ? handles(next).before : Infinity)
  const hi = Math.min(next ? clipLength(next) - MIN_CLIP : Infinity, prev ? handles(prev).after : Infinity)
  const d = Math.max(lo, Math.min(hi, dt))
  if (Math.abs(d) < 1e-6) return clips
  let list = clips
  const move = (list0: Clip[]) => list0.map((x) => (x.id === id ? { ...x, start: x.start + d } : x))
  if (d > 0) {
    if (next) list = trimEdge(list, next.id, 'start', next.start + d, false)
    list = move(list)
    if (prev) list = trimEdge(list, prev.id, 'end', clipEnd(prev) + d, false)
  } else {
    if (prev) list = trimEdge(list, prev.id, 'end', clipEnd(prev) + d, false)
    list = move(list)
    if (next) list = trimEdge(list, next.id, 'start', next.start + d, false)
  }
  return byStart(list)
}

/** Change a clip's speed; the clip gets shorter or longer and (with the magnet) the clips after it follow. Keyframes stretch with it. */
export function setSpeed(clips: Clip[], id: string, speed: number, magnetOn: boolean): Clip[] {
  const c = clips.find((x) => x.id === id)
  if (!c || c.kind !== 'video') return clips
  const magnet = magnetFor(c, magnetOn)
  const sp = Math.max(0.1, Math.min(16, speed))
  const before = clipLength(c)
  const updated = { ...c, speed: sp }
  const after = clipLength(updated)
  if (c.keyframes && before > 0) updated.keyframes = stretchKeys(c.keyframes, after / before)
  const rest = clips.map((x) => (x.id === id ? updated : x))
  if (magnet) return byStart(layout(rest))
  return byStart(rest.map((x) => (x.id !== id && trackOf(x) === trackOf(c) && x.start >= c.start + before - EPS ? { ...x, start: x.start + (after - before) } : x)))
}

/** Give a clip a speed ramp (or none, with an empty list). The clip gets shorter or longer, the later clips of its track follow, and keyframes stretch with it. */
export function setCurve(clips: Clip[], id: string, curve: SpeedPoint[], magnetOn: boolean): Clip[] {
  const c = clips.find((x) => x.id === id)
  if (!c || c.kind !== 'video') return clips
  const magnet = magnetFor(c, magnetOn)
  const before = clipLength(c)
  const updated: Clip = { ...c, curve: curve.length > 0 ? [...curve].sort((a, b) => a.at - b.at) : undefined }
  const after = clipLength(updated)
  if (c.keyframes && before > 0) updated.keyframes = stretchKeys(c.keyframes, after / before)
  const rest = clips.map((x) => (x.id === id ? updated : x))
  if (magnet) return byStart(layout(rest))
  return byStart(rest.map((x) => (x.id !== id && trackOf(x) === trackOf(c) && x.start >= c.start + before - EPS ? { ...x, start: x.start + (after - before) } : x)))
}

/** Put `clip` in at timeline second `at` (between clips with the magnet; otherwise at the nearest free place on its track). */
export function insertClip(clips: Clip[], clip: Clip, at: number, magnet: boolean): Clip[] {
  if (magnet && trackOf(clip) === 0) {
    const sorted = byStart(mainClips(clips))
    const index = sorted.filter((c) => c.start + clipLength(c) / 2 < at).length
    return byStart([...layerClips(clips), ...place([...sorted.slice(0, index), clip, ...sorted.slice(index)])])
  }
  return moveClip([...clips, { ...clip, start: Math.max(0, at) }], clip.id, at, false)
}

/** A copy right after the original; the later clips of its track make room. */
export function duplicateClip(clips: Clip[], id: string, magnet: boolean): { clips: Clip[]; id: string } {
  const c = clips.find((x) => x.id === id)
  if (!c) return { clips, id }
  const copy: Clip = { ...c, id: clipId(), start: clipEnd(c), transition: undefined }
  const len = clipLength(c)
  const pushed = clips.map((x) => (trackOf(x) === trackOf(c) && x.start >= clipEnd(c) - EPS ? { ...x, start: x.start + len } : x))
  return { clips: settle([...pushed, copy], magnetFor(c, magnet)), id: copy.id }
}

/**
 * Hold the picture at timeline second `t` for `hold` seconds: the clip is cut there and a still is put between the halves.
 * Null when `t` is not inside a video clip of the main track.
 */
export function freezeFrame(clips: Clip[], t: number, hold: number, magnet: boolean): { clips: Clip[]; id: string } | null {
  const c = clipAt(clips, t)
  if (!c || c.kind !== 'video') return null
  const frame = sourceTime(c, t)
  const parts = splitClip(c, t)
  const still: Clip = {
    ...c, id: clipId(), kind: 'freeze', srcIn: frame, srcOut: frame + hold, start: t, speed: 1, reverse: false, curve: undefined, keyframes: undefined, volume: 0, muted: true, transition: undefined, fadeIn: 0, fadeOut: 0,
  }
  const rest = clips.filter((x) => x.id !== c.id)
  const pieces = parts ? [parts[0], still, { ...parts[1], start: t + hold }] : [still]
  const shifted = rest.map((x) => (trackOf(x) === 0 && x.start >= t - EPS ? { ...x, start: x.start + hold } : x))
  return { clips: settle([...shifted, ...pieces], magnet), id: still.id }
}

/** Premiere's Q / W: cut away the start (or end) of the main-track clip under `t` up to the playhead, and close the gap. */
export function trimToPlayhead(clips: Clip[], t: number, side: 'before' | 'after', magnet: boolean): Clip[] {
  const c = clipAt(clips, t)
  if (!c) return clips
  return side === 'before' ? trimEdge(clips, c.id, 'start', t, magnet) : trimEdge(clips, c.id, 'end', t, magnet)
}

/** Timeline seconds where one clip ends and another begins (and the very start), for jumping and snapping. */
export function editPoints(clips: Clip[]): number[] {
  const points = new Set<number>([0])
  for (const c of clips) {
    points.add(Math.round(c.start * 1000) / 1000)
    points.add(Math.round(clipEnd(c) * 1000) / 1000)
  }
  return [...points].sort((a, b) => a - b)
}

export function nextEdit(points: number[], t: number): number | null {
  return points.find((p) => p > t + 0.02) ?? null
}
export function previousEdit(points: number[], t: number): number | null {
  return [...points].reverse().find((p) => p < t - 0.02) ?? null
}

export const withTransform = (c: Clip, patch: Partial<ClipTransform>): Clip => ({ ...c, transform: { ...c.transform, ...patch } })

/**
 * Transitions that really blend two pictures (they need a short overlap of both clips, taken from the media on either side of
 * the cut). The rest are short effects applied around the cut.
 */
export const BLEND_TRANSITIONS: Record<string, string> = {
  dissolve: 'Cross dissolve',
  fade_black: 'Fade through black',
  fade_white: 'Fade through white',
  wipe_left: 'Wipe left',
  wipe_right: 'Wipe right',
  wipe_up: 'Wipe up',
  wipe_down: 'Wipe down',
  slide_left: 'Push left',
  slide_right: 'Push right',
  push_up: 'Push up',
  push_down: 'Push down',
  circle_open: 'Circle open',
  circle_close: 'Circle close',
  radial: 'Clock wipe',
  pixelize: 'Pixelate',
  zoom_in: 'Zoom in',
}

/** Where each transition sits: the second the first clip ends, and how long the transition is, so exports and previews agree. */
export function transitionPoints(clips: Clip[]): { at: number; type: string; duration: number; clipId: string }[] {
  const sorted = byStart(mainClips(clips))
  return sorted.flatMap((c, i) => (i > 0 && c.transition && c.transition.type !== 'none' && Math.abs(c.start - clipEnd(sorted[i - 1])) < 0.02 ? [{ at: c.start, type: c.transition.type, duration: c.transition.duration, clipId: c.id }] : []))
}

/**
 * The blending transition playing at `t`, if any: the clip leaving, the clip coming, and how far through it is (0 to 1).
 * It is centred on the cut, so it starts half its length before the cut and ends half after.
 */
export function blendAt(clips: Clip[], t: number): { from: Clip; to: Clip; type: string; progress: number } | null {
  const sorted = byStart(mainClips(clips))
  for (let i = 1; i < sorted.length; i++) {
    const to = sorted[i]
    const type = to.transition?.type
    if (!type || !(type in BLEND_TRANSITIONS)) continue
    const from = sorted[i - 1]
    if (Math.abs(to.start - clipEnd(from)) > 0.02) continue
    const d = Math.min(to.transition!.duration, clipLength(from), clipLength(to))
    if (d <= 0.04) continue
    if (t >= to.start - d / 2 && t < to.start + d / 2) return { from, to, type, progress: (t - (to.start - d / 2)) / d }
  }
  return null
}

/**
 * Take the stretch [a, b) out of the main track: its clips are cut at a and at b, what lies between is removed, and with the
 * magnet (or `ripple`) the rest of the main track moves left to close the hole. Other tracks are not touched here.
 * Returns the new list and how many seconds of the main track went.
 */
export function removeRange(clips: Clip[], a0: number, b0: number, ripple: boolean, magnet: boolean): { clips: Clip[]; removed: number } {
  // A clip cannot be split closer than MIN_CLIP to its own edge, so a cut ending 0.04 s before the end of a clip would leave that
  // sliver in one piece with the cut and nothing would be removed. An end that is that close to a clip edge is moved onto the edge.
  const edges = mainClips(clips).flatMap((c) => [c.start, clipEnd(c)])
  const snap = (t: number) => edges.find((e) => Math.abs(e - t) < MIN_CLIP) ?? t
  const a = snap(a0)
  const b = snap(b0)
  if (b - a < MIN_CLIP) return { clips, removed: 0 }
  const mainIds = mainClips(clips).map((c) => c.id)
  const cutB = splitAt(clips, b, mainIds).clips
  const cutA = splitAt(cutB, a, mainClips(cutB).map((c) => c.id)).clips
  const inside = mainClips(cutA).filter((c) => c.start >= a - EPS && clipEnd(c) <= b + EPS)
  const removed = inside.reduce((s, c) => s + clipLength(c), 0)
  const kept = cutA.filter((c) => !inside.includes(c))
  if (magnet) return { clips: byStart(layout(kept)), removed }
  if (!ripple) return { clips: byStart(kept), removed }
  const gone = b - a
  return { clips: byStart(kept.map((c) => (trackOf(c) === 0 && c.start >= b - EPS ? { ...c, start: c.start - gone } : c))), removed }
}

/** Keep only [a, b) of the main track: everything before and after is removed and the rest starts at 0. */
export function keepRange(clips: Clip[], a: number, b: number): Clip[] {
  const end = timelineEnd(mainClips(clips))
  const after = b < end ? removeRange(clips, b, end, true, true).clips : clips
  return a > 0 ? removeRange(after, 0, a, true, true).clips : after
}

/** Move a clip by a few frames (Alt + arrows). Free layout only slides it into free space; with the magnet it can only swap places. */
export function nudgeClip(clips: Clip[], id: string, delta: number, magnet: boolean): Clip[] {
  const c = clips.find((x) => x.id === id)
  return c ? moveClip(clips, id, c.start + delta + (magnetFor(c, magnet) && delta > 0 ? 0.001 : 0), magnet) : clips
}

/** A copy of clips for pasting at `at`: new ids, same relative spacing and tracks, transitions kept inside the group. */
export function pasteClips(clips: Clip[], copied: Clip[], at: number, magnet: boolean): { clips: Clip[]; ids: string[] } {
  if (copied.length === 0) return { clips, ids: [] }
  const origin = Math.min(...copied.map((c) => c.start))
  const copies = copied.map((c, i) => ({ ...c, id: clipId(), start: at + (c.start - origin), transition: i === 0 ? undefined : c.transition }))
  let list = clips
  for (const c of copies) list = insertClip(list, c, c.start, magnet)
  return { clips: list, ids: copies.map((c) => c.id) }
}

/**
 * A picture layer as a clip on a video track, looking the same: the layer's width is a % of the frame, a clip's zoom is a
 * multiple of its picture fitted to the frame, so the zoom is worked out from the two. `natural` is the picture's own size.
 */
export function overlayToClip(o: PictureOverlay, frame: { w: number; h: number }, natural: { w: number; h: number }): Clip {
  const video = o.kind === 'video'
  const fit = fitted(natural.w / Math.max(1, natural.h), frame.w / Math.max(1, frame.h))
  const length = Math.max(0.1, o.end - o.start)
  const srcIn = video ? o.trimIn || 0 : 0
  return {
    id: clipId(), kind: video ? 'video' : 'image', path: o.path, url: o.url, name: o.name, sourceDuration: video ? o.mediaDuration || srcIn + length : 0, hasAudio: video && (o.volume ?? 0) > 0,
    width: natural.w, height: natural.h, srcIn, srcOut: srcIn + length, start: o.start, speed: 1, reverse: false, volume: o.volume ?? 0, muted: !video || !(o.volume && o.volume > 0),
    fadeIn: o.fadeIn ?? 0, fadeOut: o.fadeOut ?? 0,
    transform: { x: o.x, y: o.y, scale: o.scale / Math.max(1, fit.w), rotation: o.rotation ?? 0, hflip: !!o.hflip, vflip: false, opacity: o.opacity },
    filters: {}, look: 'none', lookStrength: 1,
  }
}

/**
 * Cut the timeline down to one source window: keep `start..end` of the file and drop everything outside it.
 *
 * The agent describes a cut as a kept part of the file (`trimStart`/`trimEnd`) while the editor draws clips, so a
 * "cut everything after ten seconds" answer is applied here: main-track clips of that file are shortened or dropped,
 * the rest of the main track closes up, and layer clips move left by however much was taken off the front. Clips of
 * other files are left alone.
 *
 * Returns the clips, whether anything was cut off the front (the caller shifts everything else by it), and how much.
 */
export function trimToWindow(clips: Clip[], path: string, start: number, end: number): { clips: Clip[]; head: number } {
  const main = byStart(mainClips(clips))
  const first = main.find((c) => c.path === path && c.kind === 'video')
  if (!first) return { clips, head: 0 }
  const head = Math.max(0, (start - first.srcIn) / Math.max(0.05, first.speed))
  const kept: Clip[] = []
  for (const c of main) {
    if (c.path !== path || c.kind !== 'video') {
      kept.push(c)
      continue
    }
    const a = Math.max(c.srcIn, start)
    const b = Math.min(c.srcOut, end)
    if (b - a < MIN_CLIP) continue
    kept.push({ ...c, srcIn: a, srcOut: b })
  }
  if (kept.length === 0) return { clips, head: 0 }
  const layers = layerClips(clips).map((c) => ({ ...c, start: Math.max(0, c.start - head) }))
  return { clips: [...place(kept), ...layers], head }
}
