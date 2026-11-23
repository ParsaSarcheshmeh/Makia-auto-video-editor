import type { Clip } from '../types/index.ts'
import { clipEnd, mainClips, removeRange, sourceTime, timeOfSource, timelineEnd } from './clips.ts'
import type { Word } from '../types/index.ts'
import { rippleRemove } from './ripple.ts'
import type { Rippling } from './ripple.ts'

/**
 * Tightening a talking video: turning what the scanner found (dead air in seconds of a file, hiccups in timeline seconds) into
 * cuts on the timeline, and making them in one go. Pure functions, checked in frontend/tests/tidy.test.ts.
 */

export interface TidyItem {
  id: string
  kind: 'dead' | 'hiccup' | 'filler' | 'stretch'
  /** Timeline seconds. */
  start: number
  end: number
  label: string
  /** What the speaker says in the stretch that goes, or what the dead air is. */
  detail: string
  confidence: 'high' | 'medium'
}

export interface FileCut {
  start: number
  end: number
  kind: 'start' | 'end' | 'pause'
}

/** One thing the scanner found in a media file, in seconds of that file (backend/manual/tidy.py `scan`). */
export interface FileItem {
  kind: 'start' | 'end' | 'pause' | 'restart' | 'stutter' | 'filler' | 'stretch'
  start: number
  end: number
  confidence: 'high' | 'medium'
  removed: string
  kept: string
  pause?: number
  /** The filled-pause model heard it too. */
  heard?: boolean
}

export interface Hiccup {
  start: number
  end: number
  kind: 'restart' | 'stutter' | 'filler'
  confidence: 'high' | 'medium'
  removed: string
  kept: string
}

const round = (v: number) => Math.round(v * 1000) / 1000

/** Cuts in seconds of a media file, as stretches of the timeline: wherever a clip of the main track plays that part of the file. */
export function deadAirItems(clips: Clip[], path: string, cuts: FileCut[]): TidyItem[] {
  const out: TidyItem[] = []
  for (const c of mainClips(clips)) {
    if (c.kind !== 'video' || c.path !== path || c.reverse) continue
    for (const cut of cuts) {
      const lo = Math.max(cut.start, c.srcIn)
      const hi = Math.min(cut.end, c.srcOut)
      if (hi - lo < 0.1) continue
      const a = timeOfSource(c, lo)
      const b = Math.min(clipEnd(c), timeOfSource(c, hi))
      if (b - a < 0.1) continue
      out.push({
        id: `dead_${c.id}_${round(lo)}`, kind: 'dead', start: round(a), end: round(b), confidence: 'high',
        label: cut.kind === 'start' ? 'Silence at the start' : cut.kind === 'end' ? 'Silence at the end' : 'Nobody talking',
        detail: `${(b - a).toFixed(1)} s of quiet`,
      })
    }
  }
  return out.sort((x, y) => x.start - y.start)
}

export function hiccupItems(found: Hiccup[]): TidyItem[] {
  return found.map((h, i) => ({
    id: `hic_${i}_${round(h.start)}`, kind: h.kind === 'filler' ? 'filler' : 'hiccup', start: round(h.start), end: round(h.end), confidence: h.confidence,
    label: h.kind === 'filler' ? 'Filler sound' : h.kind === 'stutter' ? 'Stutter' : 'Said again',
    detail: h.kind === 'filler' ? h.removed : `“${h.removed}” → “${h.kept}”`,
  }))
}

/** Overlapping or touching stretches joined into one. */
export function mergeRanges(ranges: [number, number][]): [number, number][] {
  const out: [number, number][] = []
  for (const [a, b] of [...ranges].sort((x, y) => x[0] - y[0])) {
    const last = out[out.length - 1]
    if (last && a <= last[1] + 1e-6) last[1] = Math.max(last[1], b)
    else out.push([a, b])
  }
  return out
}

/**
 * Cut every stretch out of the main track and pull the rest together: from the last stretch to the first, so the earlier ones keep
 * their places while the later ones are taken out. Everything on the other tracks and lanes (subtitles, pictures, titles, sounds,
 * zooms, filters, markers) moves with the time, so nothing falls out of step. Returns the new project and the seconds that went.
 */
export function removeAll(p: Rippling, ranges: [number, number][], magnet: boolean): { project: Rippling; removed: number } {
  let project = p
  let removed = 0
  for (const [a, b] of mergeRanges(ranges).reverse()) {
    const total = timelineEnd(project.edit.clips)
    const r = removeRange(project.edit.clips, a, b, true, magnet)
    if (r.removed <= 0) continue
    project = rippleRemove({ ...project, edit: { ...project.edit, clips: r.clips } }, a, b, total)
    removed += r.removed
  }
  return { project, removed }
}

/**
 * The words of the subtitles that play from `path`, in seconds of that file, ready for the scanner. A word belongs to the main-track
 * clip that is showing when it starts; its times are turned into the file's own clock (speed and trims honoured). Words of other
 * files, of clips played backwards and of time with no clip are left out.
 */
export function wordsOfFile(clips: Clip[], path: string, words: Word[]): Word[] {
  const mine = mainClips(clips).filter((c) => c.kind === 'video' && c.path === path && !c.reverse)
  const out: Word[] = []
  for (const w of words) {
    const c = mine.find((x) => w.start >= x.start - 1e-6 && w.start < clipEnd(x) - 1e-6)
    if (!c) continue
    out.push({ ...w, start: round(sourceTime(c, w.start)), end: round(sourceTime(c, Math.min(w.end, clipEnd(c)))) })
  }
  return out
}

const LABEL: Record<FileItem['kind'], string> = {
  start: 'Silence at the start', end: 'Silence at the end', pause: 'Nobody talking', restart: 'Said again', stutter: 'Stutter', filler: 'Thinking sound', stretch: 'Drawn-out sound',
}

/** What the scanner found in a file, as stretches of the timeline wherever a clip of the main track plays that part of the file. */
export function fileItems(clips: Clip[], path: string, found: FileItem[]): TidyItem[] {
  const out: TidyItem[] = []
  for (const c of mainClips(clips)) {
    if (c.kind !== 'video' || c.path !== path || c.reverse) continue
    for (const f of found) {
      const lo = Math.max(f.start, c.srcIn)
      const hi = Math.min(f.end, c.srcOut)
      if (hi - lo < 0.06) continue
      const a = timeOfSource(c, lo)
      const b = Math.min(clipEnd(c), timeOfSource(c, hi))
      if (b - a < 0.05) continue
      const dead = f.kind === 'start' || f.kind === 'end' || f.kind === 'pause'
      const hiccup = f.kind === 'restart' || f.kind === 'stutter'
      out.push({
        id: `${f.kind}_${c.id}_${round(lo)}`, kind: dead ? 'dead' : hiccup ? 'hiccup' : f.kind === 'stretch' ? 'stretch' : 'filler', start: round(a), end: round(b), confidence: f.confidence,
        label: f.heard && f.kind === 'stretch' ? 'Umm / emm in a word' : LABEL[f.kind],
        detail: dead ? `${(b - a).toFixed(1)} s of quiet` : hiccup ? `“${f.removed}” → “${f.kept}”` : f.kind === 'stretch' ? f.removed : f.removed.startsWith('(') ? `${(b - a).toFixed(1)} s, said but not written` : f.removed,
      })
    }
  }
  return out.sort((x, y) => x.start - y.start)
}
