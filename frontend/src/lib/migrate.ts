import { clipId, clipLength } from './clips.ts'
import type { AudioTrack, Caption, Clip, EditState, FxRange, PictureOverlay, TextOverlay, ZoomMoment } from '../types/index.ts'
import { DEFAULT_TRANSFORM } from '../types/index.ts'

/**
 * Older projects (and Auto Edit results) describe the video as one file with a trim, cut-out stretches, one speed and
 * freeze points, and place everything else in seconds of that file. The editor now works in timeline seconds with the
 * video as clips. `legacyToClips` makes the clips; the same mapping then moves every other item to timeline time.
 * Transcripts made later go through `captionsToTimeline`, which uses the clips as they are.
 */

export interface SourceFile {
  path: string
  url: string
  name: string
  duration: number
  hasAudio: boolean
  width: number
  height: number
}

/** A stretch of the source file and where it sits on the timeline. */
export interface Piece {
  a: number
  b: number
  start: number
  speed: number
}

export interface SourceMap {
  /** Source second → timeline second. Seconds that were cut out map to the nearest kept edge. */
  at(t: number): number
  /** True when the second is inside material that still exists. */
  kept(t: number): boolean
}

export function mapOf(pieces: Piece[]): SourceMap {
  const first = pieces[0]
  return {
    at(t) {
      if (!first) return t
      for (const p of pieces) {
        if (t < p.a) return p.start
        if (t <= p.b) return p.start + (t - p.a) / p.speed
      }
      const last = pieces[pieces.length - 1]
      return last.start + (last.b - last.a) / last.speed
    },
    kept: (t) => pieces.some((p) => t >= p.a - 1e-6 && t <= p.b + 1e-6),
  }
}

/** The mapping for the clips of one file as they are now (a section that appears twice maps to its first appearance). */
export function mapFromClips(clips: Clip[], path: string): SourceMap {
  const pieces = clips
    .filter((c) => c.kind === 'video' && c.path === path && !c.reverse)
    .sort((x, y) => x.srcIn - y.srcIn)
    .map((c) => ({ a: c.srcIn, b: c.srcOut, start: c.start, speed: c.speed }))
  return mapOf(pieces)
}

export function legacyToClips(edit: Pick<EditState, 'trimStart' | 'trimEnd' | 'cuts' | 'speed' | 'freezes'>, file: SourceFile): { clips: Clip[]; map: SourceMap } {
  const end = edit.trimEnd > edit.trimStart ? Math.min(edit.trimEnd, file.duration || edit.trimEnd) : file.duration
  const speed = Math.max(0.1, edit.speed || 1)
  // Kept stretches of the file: the trim minus the cuts.
  const cuts = [...edit.cuts].map(([x, y]) => [Math.min(x, y), Math.max(x, y)]).sort((p, q) => p[0] - q[0])
  const kept: [number, number][] = []
  let at = Math.max(0, edit.trimStart)
  for (const [x, y] of cuts) {
    if (y <= at) continue
    if (x > at) kept.push([at, Math.min(x, end)])
    at = Math.max(at, y)
  }
  if (at < end) kept.push([at, end])
  const freezes = [...edit.freezes].sort((p, q) => p.at - q.at)
  const clips: Clip[] = []
  const pieces: Piece[] = []
  let cursor = 0
  const base = (): Omit<Clip, 'id' | 'kind' | 'srcIn' | 'srcOut' | 'start'> => ({
    path: file.path, url: file.url, name: file.name, sourceDuration: file.duration, hasAudio: file.hasAudio, width: file.width, height: file.height, speed, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
    transform: { ...DEFAULT_TRANSFORM }, filters: {}, look: 'none', lookStrength: 1,
  })
  for (const [a, b] of kept) {
    let from = a
    const inside = freezes.filter((f) => f.at > a + 0.05 && f.at < b - 0.05)
    for (const f of [...inside, null]) {
      const to = f ? f.at : b
      if (to - from >= 0.05) {
        const clip: Clip = { ...base(), id: clipId(), kind: 'video', srcIn: from, srcOut: to, start: cursor }
        clips.push(clip)
        pieces.push({ a: from, b: to, start: cursor, speed })
        cursor += clipLength(clip)
      }
      if (f) {
        clips.push({ ...base(), id: clipId(), kind: 'freeze', srcIn: f.at, srcOut: f.at + f.duration, start: cursor, speed: 1, volume: 0, muted: true })
        cursor += f.duration
      }
      from = to
    }
  }
  if (clips.length === 0) clips.push({ ...base(), id: clipId(), kind: 'video', srcIn: 0, srcOut: file.duration, start: 0 })
  return { clips, map: mapOf(pieces.length ? pieces : [{ a: 0, b: file.duration, start: 0, speed: 1 }]) }
}

/** A span moved through a map; null when it lay wholly inside material that was cut out. */
export function mapSpan(map: SourceMap, start: number, end: number): { start: number; end: number } | null {
  const s = map.at(start)
  const e = map.at(end)
  if (e - s < 0.04 && !map.kept(start) && !map.kept(end)) return null
  return { start: s, end: Math.max(e, s + 0.1) }
}

export function captionsToTimeline(captions: Caption[], map: SourceMap): Caption[] {
  return captions.flatMap((c) => {
    if (c.words.length === 0) {
      const span = mapSpan(map, c.start, c.end)
      return span ? [{ ...c, ...span }] : []
    }
    const words = c.words.flatMap((w) => {
      if (!map.kept((w.start + w.end) / 2)) return []
      const s = map.at(w.start)
      return [{ ...w, start: s, end: Math.max(map.at(w.end), s + 0.02) }]
    })
    if (words.length === 0) return []
    // When words were cut away the text says only what is left.
    const text = words.length === c.words.length ? c.text : words.map((w) => w.text).join(' ')
    return [{ ...c, text, start: words[0].start, end: words[words.length - 1].end, words }]
  })
}

export interface Project {
  edit: EditState
  captions: Caption[]
  overlays: PictureOverlay[]
  texts: TextOverlay[]
  tracks: AudioTrack[]
}

/** Move a whole project from "seconds of the file" to timeline seconds. A project that already has clips is returned as it is. */
export function migrateProject(project: Project, file: SourceFile): Project {
  if (project.edit.clips.length > 0) return project
  const { clips, map } = legacyToClips(project.edit, file)
  const span = (s: number, e: number) => mapSpan(map, s, e)
  const overlays = project.overlays.flatMap((o) => {
    const m = span(o.start, o.end)
    return m ? [{ ...o, ...m }] : []
  })
  const texts = project.texts.flatMap((t) => {
    const m = span(t.start, t.end)
    return m ? [{ ...t, ...m }] : []
  })
  const zooms = project.edit.zooms.flatMap((z: ZoomMoment) => {
    const m = span(z.start, z.end)
    return m ? [{ ...z, ...m }] : []
  })
  const fxRanges = project.edit.fxRanges.flatMap((r: FxRange) => {
    const m = span(r.start, r.end)
    return m ? [{ ...r, ...m }] : []
  })
  return {
    captions: captionsToTimeline(project.captions, map),
    overlays,
    texts,
    tracks: project.tracks.map((t) => ({ ...t, start: map.at(t.start) })),
    edit: { ...project.edit, clips, zooms, fxRanges, cuts: [], freezes: [], trimStart: 0, trimEnd: 0, speed: 1 },
  }
}
