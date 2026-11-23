/**
 * Pure helpers for the timeline: where things go and what they snap to.
 * No React here, so each rule can be checked on its own (frontend/tests/timeline.test.ts).
 */

export interface Span {
  start: number
  end: number
}

/** Rows for bars that overlap in time, so none hides another: each goes in the first row that is free at its start. */
export function packRows<T extends Span>(items: T[]): { row: number; item: T }[] {
  const ends: number[] = []
  return [...items]
    .sort((a, b) => a.start - b.start)
    .map((item) => {
      let row = ends.findIndex((end) => end <= item.start + 0.01)
      if (row < 0) row = ends.length
      ends[row] = item.end
      return { row, item }
    })
}

const STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600]

/** The ruler tick spacing in seconds for a zoom level: the smallest nice step that is at least `minPx` wide. */
export function rulerStep(pps: number, minPx = 64): number {
  return STEPS.find((s) => s * pps >= minPx) ?? STEPS[STEPS.length - 1]
}

export function formatRuler(t: number, step: number): string {
  const m = Math.floor(t / 60)
  const s = t - m * 60
  return step < 1 ? `${m}:${s.toFixed(1).padStart(4, '0')}` : `${m}:${String(Math.round(s)).padStart(2, '0')}`
}

/** `t` moved to the nearest target within `threshold` seconds, else unchanged. */
export function snapTime(t: number, targets: number[], threshold: number): number {
  let best = t
  let gap = threshold
  for (const target of targets) {
    const d = Math.abs(target - t)
    if (d <= gap) {
      best = target
      gap = d
    }
  }
  return best
}

/** Seconds from an x position: `left` is where second 0 is on screen. */
export const timeAt = (clientX: number, left: number, pps: number) => (clientX - left) / pps

/** Order a pair and keep it inside [0, max]. Null when it is too short to mean anything. */
export function normalizeRange(a: number, b: number, max: number, min = 0.1): Span | null {
  const start = Math.max(0, Math.min(a, b))
  const end = Math.min(max, Math.max(a, b))
  return end - start >= min ? { start, end } : null
}

/** Cut ranges after removing [start, end): ranges it overlaps are trimmed or merged into one. */
export function addCut(cuts: number[][], start: number, end: number): number[][] {
  const merged: number[][] = []
  let a = start
  let b = end
  for (const [x, y] of [...cuts].sort((p, q) => p[0] - q[0])) {
    if (y < a - 0.03 || x > b + 0.03) merged.push([x, y])
    else {
      a = Math.min(a, x)
      b = Math.max(b, y)
    }
  }
  merged.push([a, b])
  return merged.sort((p, q) => p[0] - q[0])
}

/** The part of a clip of `total` seconds that survives the trim and cuts. */
export function keptSeconds(trimStart: number, trimEnd: number, total: number, cuts: number[][]): number {
  const end = trimEnd > trimStart ? trimEnd : total
  let kept = end - trimStart
  for (const [a, b] of cuts) kept -= Math.max(0, Math.min(b, end) - Math.max(a, trimStart))
  return Math.max(0, kept)
}

/** If `t` falls inside a cut, the second playback should jump to (the cut's end); else null. */
export function skipTarget(t: number, cuts: number[][]): number | null {
  for (const [a, b] of cuts) if (t >= a && t < b - 0.01) return b
  return null
}
