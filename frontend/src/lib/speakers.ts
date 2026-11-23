import type { Caption, Clip, SpeakerInfo, Word } from '../types/index.ts'
import { clipEnd, mainClips, timeOfSource } from './clips.ts'

/**
 * Speakers: who says what in a video with more than one person. The scanner (backend/manual/speakers.py) gives turns in seconds of
 * a file; these pure functions put them on the timeline, give every subtitle word its speaker, split subtitles where the speaker
 * changes, colour them, and work out which stretches to cut to remove one person. Checked in frontend/tests/speakers.test.ts.
 */

export interface SpeakerTurn {
  start: number
  end: number
  speaker: number
}

export const PALETTE = ['#FFE600', '#4DD2FF', '#FF6B9A', '#7CFF8B', '#FFA94D', '#B794F6', '#FF5D5D', '#9AE6B4']

const round = (v: number) => Math.round(v * 1000) / 1000

export function defaultSpeakers(ids: number[]): SpeakerInfo[] {
  return [...new Set(ids)].sort((a, b) => a - b).map((id) => ({ id, name: `Speaker ${id}`, color: PALETTE[(id - 1) % PALETTE.length] }))
}

/** Turns in seconds of a file, as turns on the timeline: wherever a clip of the main track plays that part of the file. */
export function turnsOnTimeline(clips: Clip[], path: string, turns: SpeakerTurn[]): SpeakerTurn[] {
  const out: SpeakerTurn[] = []
  for (const c of mainClips(clips)) {
    if (c.kind !== 'video' || c.path !== path || c.reverse) continue
    for (const t of turns) {
      const lo = Math.max(t.start, c.srcIn)
      const hi = Math.min(t.end, c.srcOut)
      if (hi - lo < 0.05) continue
      const a = timeOfSource(c, lo)
      const b = Math.min(clipEnd(c), timeOfSource(c, hi))
      if (b - a >= 0.05) out.push({ start: round(a), end: round(b), speaker: t.speaker })
    }
  }
  return out.sort((x, y) => x.start - y.start || x.end - y.end)
}

/** The speaker who talks most during [a, b], or null when nobody does. Ties go to the one who spoke first. */
export function speakerOf(turns: SpeakerTurn[], a: number, b: number): number | null {
  const total = new Map<number, number>()
  for (const t of turns) {
    const o = Math.min(b, t.end) - Math.max(a, t.start)
    if (o > 0) total.set(t.speaker, (total.get(t.speaker) ?? 0) + o)
  }
  let best: number | null = null
  let most = 0
  for (const [s, v] of total) if (v > most + 1e-9 || (Math.abs(v - most) <= 1e-9 && best !== null && s < best)) [best, most] = [s, v]
  return best
}

const joinText = (words: Word[]) => words.map((w) => w.text).join(' ')

/**
 * Subtitles with the speaker of every word, split wherever the speaker changes. A word belongs to whoever talks most during it (a word
 * nobody talks during takes the speaker of the word before it). A run of fewer than `minWords` words between two runs of one other speaker
 * is a mis-hearing of the turns, not a person cutting in, and joins them. Each new subtitle keeps the old one's look and is numbered
 * `<id>_s1`, `<id>_s2`... only when the caption was split; a caption that stays whole keeps its id.
 */
export function splitBySpeaker(captions: Caption[], turns: SpeakerTurn[], minWords = 2): Caption[] {
  const out: Caption[] = []
  for (const cap of captions) {
    if (cap.words.length === 0) {
      out.push({ ...cap, speaker: speakerOf(turns, cap.start, cap.end) ?? cap.speaker })
      continue
    }
    const who: (number | null)[] = cap.words.map((w) => speakerOf(turns, w.start, w.end))
    for (let i = 0; i < who.length; i++) if (who[i] === null) who[i] = i > 0 ? who[i - 1] : who.find((x) => x !== null) ?? null
    // a short run squeezed between two runs of one other speaker joins them
    const runs: { s: number | null; from: number; to: number }[] = []
    who.forEach((s, i) => {
      const last = runs[runs.length - 1]
      if (last && last.s === s) last.to = i + 1
      else runs.push({ s, from: i, to: i + 1 })
    })
    for (let r = 1; r < runs.length - 1; r++) {
      if (runs[r].to - runs[r].from < minWords && runs[r - 1].s === runs[r + 1].s) {
        runs[r - 1].to = runs[r + 1].to
        runs.splice(r, 2)
        r--
      }
    }
    if (runs.length === 1) {
      out.push({ ...cap, speaker: runs[0].s ?? undefined })
      continue
    }
    runs.forEach((run, k) => {
      const words = cap.words.slice(run.from, run.to)
      out.push({ ...cap, id: `${cap.id}_s${k + 1}`, words, text: joinText(words), start: words[0].start, end: words[words.length - 1].end, speaker: run.s ?? undefined })
    })
  }
  return out
}

/** Subtitles coloured by who says them (the colour goes in the subtitle's own look), or put back to the style's colour when `on` is false. */
export function paintSpeakers(captions: Caption[], speakers: SpeakerInfo[], on: boolean): Caption[] {
  const colours = new Map(speakers.map((s) => [s.id, s.color]))
  const own = new Set(speakers.map((s) => s.color.toLowerCase()))
  return captions.map((c) => {
    if (c.speaker === undefined) return c
    const color = colours.get(c.speaker)
    if (on && color) return { ...c, look: { ...c.look, primary_color: color } }
    const current = c.look?.primary_color?.toLowerCase()
    if (!on && current && own.has(current)) {
      const { primary_color: _drop, ...rest } = c.look ?? {}
      void _drop
      return { ...c, look: Object.keys(rest).length ? rest : undefined }
    }
    return c
  })
}

/** The stretches of the timeline where only `speaker` talks (merged, shortened by `pad` seconds at each end so the neighbours' first and last sounds stay). */
export function soloRanges(turns: SpeakerTurn[], speaker: number, pad = 0.05): [number, number][] {
  const mine = turns.filter((t) => t.speaker === speaker).sort((a, b) => a.start - b.start)
  const merged: [number, number][] = []
  for (const t of mine) {
    const last = merged[merged.length - 1]
    if (last && t.start <= last[1] + 0.2) last[1] = Math.max(last[1], t.end)
    else merged.push([t.start, t.end])
  }
  const others = turns.filter((t) => t.speaker !== speaker)
  const out: [number, number][] = []
  for (const [a, b] of merged) {
    // cut out of the range whatever another speaker says during it: nobody else is cut off mid-word
    let pieces: [number, number][] = [[a, b]]
    for (const o of others) {
      pieces = pieces.flatMap(([x, y]) => {
        if (o.end <= x || o.start >= y) return [[x, y] as [number, number]]
        const left: [number, number][] = o.start > x ? [[x, o.start]] : []
        const right: [number, number][] = o.end < y ? [[o.end, y]] : []
        return [...left, ...right]
      })
    }
    for (const [x, y] of pieces) if (y - x - 2 * pad >= 0.15) out.push([round(x + pad), round(y - pad)])
  }
  return out
}

/**
 * The times where the person talking changes (the start of a turn by someone other than the speaker of the turn before), for cutting the
 * picture there. A turn shorter than `minTurn` seconds ("mm-hm" from the listener) is not a change, and two cuts are never closer than 0.5 s.
 */
export function changePoints(turns: SpeakerTurn[], minTurn = 0.6): number[] {
  const sorted = turns.filter((t) => t.end - t.start >= minTurn).sort((a, b) => a.start - b.start)
  const out: number[] = []
  let prev: SpeakerTurn | null = null
  for (const t of sorted) {
    if (prev && t.speaker !== prev.speaker && t.start >= prev.start + 0.5) {
      // the cut goes into the gap between the two turns, not into someone's words
      const at = t.start >= prev.end ? (prev.end + t.start) / 2 : t.start
      if (!out.length || at - out[out.length - 1] >= 0.5) out.push(round(at))
    }
    if (!prev || t.end >= prev.end) prev = t
  }
  return out
}
