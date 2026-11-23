import type { EditState } from '../types'

/**
 * Source seconds → output seconds, mirroring `Timing` in backend/editor.py.
 *
 * The timeline shows source time. An export trims, removes cut ranges, changes
 * speed and inserts freeze holds, so a moment at source 12.0s may land at
 * output 7.3s. Added audio tracks are placed at that output moment and then
 * play at normal speed — the preview uses the same function so what you hear
 * while editing is what gets rendered.
 */
export interface EditTiming {
  start: number
  end: number
  speed: number
  cuts: [number, number][]
  freezes: [number, number][]
  base: number
  final: number
}

export function computeTiming(edit: EditState, duration: number): EditTiming {
  const start = Math.max(0, Math.min(edit.trimStart || 0, duration))
  let end = edit.trimEnd > start ? Math.min(edit.trimEnd, duration || edit.trimEnd) : duration
  if (end <= start) end = start + 1
  const length = Math.max(0.1, end - start)
  const speed = Math.min(4, Math.max(0.25, edit.speed || 1))

  const spans = edit.cuts
    .map(([a, b]) => [Math.max(start, Math.min(a, b)), Math.min(end, Math.max(a, b))] as [number, number])
    .filter(([a, b]) => b - a >= 0.03)
    .sort((x, y) => x[0] - y[0])
  const merged: [number, number][] = []
  for (const [a, b] of spans) {
    const last = merged[merged.length - 1]
    if (last && a <= last[1] + 0.03) last[1] = Math.max(last[1], b)
    else merged.push([a, b])
  }
  const cuts = merged.map(([a, b]) => [a - start, b - start] as [number, number])
  const removed = cuts.reduce((sum, [a, b]) => sum + (b - a), 0)
  const base = Math.max(0.05, (length - removed) / speed)

  const baseTime = (src: number) => {
    const rel = Math.min(length, Math.max(0, src - start))
    let cut = 0
    for (const [a, b] of cuts) {
      if (rel >= b) cut += b - a
      else if (rel > a) cut += rel - a
    }
    return Math.max(0, (rel - cut) / speed)
  }
  const freezes = (edit.freezes || [])
    .filter((f) => f.at >= start && f.at <= end)
    .map((f) => [Math.min(Math.max(0, baseTime(f.at)), base - 0.05), Math.min(10, Math.max(0.1, f.duration))] as [number, number])
    .sort((x, y) => x[0] - y[0])
    .slice(0, 20)
  const held = freezes.reduce((s, [, d]) => s + d, 0)
  const forward = base + held
  return {
    start,
    end,
    speed,
    cuts,
    freezes,
    base,
    final: edit.playback === 'boomerang' ? forward * 2 : forward,
  }
}

/** Output second for a source second (forward pass, freeze holds included). */
export function mapTime(t: EditTiming, src: number): number {
  const length = t.end - t.start
  const rel = Math.min(length, Math.max(0, src - t.start))
  let cut = 0
  for (const [a, b] of t.cuts) {
    if (rel >= b) cut += b - a
    else if (rel > a) cut += rel - a
  }
  const out = Math.max(0, (rel - cut) / t.speed)
  return out + t.freezes.filter(([at]) => at < out - 1e-6).reduce((s, [, d]) => s + d, 0)
}

export const fmtTime = (sec: number) => {
  const s = Math.max(0, sec)
  const m = Math.floor(s / 60)
  return `${m}:${(s % 60).toFixed(1).padStart(4, '0')}`
}
