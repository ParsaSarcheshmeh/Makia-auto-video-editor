import test from 'node:test'
import assert from 'node:assert/strict'
import { clipTransformStyle, chunksOf, curveAt, ease, lengthOf, remapCurve, removeKey, setKey, shiftKeys, splitKeys, transformAt, valueAt } from '../src/lib/motion.ts'
import { clipEnd, clipLength, overlayToClip, rateAt, sourceTime, splitClip, trimEdge } from '../src/lib/clips.ts'
import type { Clip } from '../src/types/index.ts'

const clip = (id: string, start: number, srcIn: number, srcOut: number, extra: Partial<Clip> = {}): Clip => ({
  id, kind: 'video', path: '/a.mp4', url: '/a', name: id, sourceDuration: 100, hasAudio: true, width: 1080, height: 1920, srcIn, srcOut, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
  transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, ...extra,
})
const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`)

test('eases start at 0, end at 1 and hold stays at the first value', () => {
  for (const k of ['linear', 'in', 'out', 'inout'] as const) {
    near(ease(k, 0), 0)
    near(ease(k, 1), 1)
  }
  near(ease('in', 0.5), 0.25)
  near(ease('out', 0.5), 0.75)
  near(ease('inout', 0.5), 0.5)
  near(ease('hold', 0.9), 0)
})

test('a value moves between keyframes, stays flat outside them, and falls back to the fixed value without any', () => {
  const k = [{ t: 1, v: 10, ease: 'linear' as const }, { t: 3, v: 50, ease: 'linear' as const }]
  assert.equal(valueAt(undefined, 2, 7), 7)
  assert.equal(valueAt(k, 0, 0), 10)
  assert.equal(valueAt(k, 2, 0), 30)
  assert.equal(valueAt(k, 9, 0), 50)
  const held = [{ t: 0, v: 0, ease: 'hold' as const }, { t: 2, v: 100, ease: 'linear' as const }]
  assert.equal(valueAt(held, 1.9, 0), 0)
  assert.equal(valueAt(held, 2, 0), 100)
})

test('a clip transform follows its keyframes in timeline time', () => {
  let keys = setKey(undefined, 'x', 0, 20, 'linear')
  keys = setKey(keys, 'x', 4, 80, 'linear')
  const c = clip('a', 10, 0, 8, { keyframes: keys })
  near(transformAt(c, 12).x, 50)
  near(transformAt(c, 10).x, 20)
  assert.equal(transformAt(c, 12).scale, 1)
  assert.equal(removeKey(removeKey(keys, 'x', 0), 'x', 4), undefined)
})

test('perspective uses clip-local keyframes and the fitted picture size', () => {
  const c = clip('card', 2, 0, 6, { keyframes: { tiltY: [{ t: 0, v: 30, ease: 'inout' }, { t: 4, v: 0, ease: 'linear' }] } })
  const halfway = transformAt(c, 4)
  assert.equal(halfway.tiltY, 15)
  assert.match(clipTransformStyle(halfway, c, 320, 16 / 9), /perspective\(360px\) rotateY\(15deg\)/)
  assert.doesNotMatch(clipTransformStyle(transformAt(c, 6), c, 320, 16 / 9), /perspective/)
})

test('splitting keyframes keeps the value on both sides of the cut', () => {
  const keys = setKey(setKey(undefined, 'scale', 0, 1, 'linear'), 'scale', 4, 3, 'linear')
  const [a, b] = splitKeys(keys, 2)
  near(valueAt(a!.scale, 2, 0), 2)
  near(valueAt(b!.scale, 0, 0), 2)
  near(valueAt(b!.scale, 2, 0), 3)
  const moved = shiftKeys(keys, 1)!
  near(valueAt(moved.scale, 0, 0), 1.5)
})

test('a split clip keeps moving the same way on both halves', () => {
  const keys = setKey(setKey(undefined, 'x', 0, 0, 'linear'), 'x', 8, 80, 'linear')
  const c = clip('a', 0, 0, 8, { keyframes: keys })
  const [p, q] = splitClip(c, 2)!
  near(transformAt(p, 1).x, transformAt(c, 1).x)
  near(transformAt(q, 5).x, transformAt(c, 5).x)
  near(transformAt(q, 2).x, 20)
})

test('trimming the start keeps keyframes on the same moments of the timeline', () => {
  const keys = setKey(setKey(undefined, 'x', 0, 0, 'linear'), 'x', 8, 80, 'linear')
  const c = clip('a', 0, 0, 8, { keyframes: keys })
  const t = trimEdge([c], 'a', 'start', 2, false)[0]
  near(transformAt(t, 5).x, 50)
})

test('a speed curve changes how long a clip lasts, and the slices add up to the media', () => {
  const fast = clip('a', 0, 0, 10, { curve: [{ at: 0, speed: 2 }, { at: 1, speed: 2 }] })
  near(clipLength(fast), 5)
  const ramp = clip('a', 0, 0, 10, { curve: [{ at: 0, speed: 1 }, { at: 1, speed: 3 }] })
  const parts = chunksOf(ramp)
  assert.equal(parts.length, 16)
  near(parts.reduce((s, k) => s + (k.hi - k.lo), 0), 10)
  near(parts[parts.length - 1].hi, 10)
  assert.ok(parts[0].speed < parts[15].speed)
  near(lengthOf(ramp), parts.reduce((s, k) => s + k.length, 0))
  near(lengthOf(clip('r', 0, 0, 10, { curve: [{ at: 0, speed: 1 }, { at: 1, speed: 3 }] })), 5.4902, 5e-4) // the same number backend/test_compose_features.py reads
  near(curveAt(ramp.curve, 0.5), 2)
  near(rateAt(ramp, 0), parts[0].speed)
})

test('on a speed ramp the source time moves faster where the curve is fast, and ends at the end of the media', () => {
  const ramp = clip('a', 0, 10, 20, { curve: [{ at: 0, speed: 0.5 }, { at: 1, speed: 4 }] })
  near(sourceTime(ramp, 0), 10)
  near(sourceTime(ramp, clipLength(ramp)), 20, 1e-6)
  const early = sourceTime(ramp, 1) - sourceTime(ramp, 0)
  const lateStart = clipLength(ramp) - 1
  const late = sourceTime(ramp, clipLength(ramp)) - sourceTime(ramp, lateStart)
  assert.ok(late > early * 3)
  const back = clip('a', 0, 10, 20, { reverse: true, curve: [{ at: 0, speed: 0.5 }, { at: 1, speed: 4 }] })
  near(sourceTime(back, 0), 20)
  near(sourceTime(back, clipLength(back)), 10)
  assert.ok(sourceTime(back, 1) < 20)
})

test('splitting a ramp gives two ramps that play the same moments at the same speeds', () => {
  const ramp = clip('a', 0, 0, 10, { curve: [{ at: 0, speed: 0.5 }, { at: 1, speed: 4 }] })
  const cut = clipLength(ramp) / 2
  const [p, q] = splitClip(ramp, cut)!
  near(clipLength(p) + clipLength(q), clipLength(ramp), 0.2)
  near(p.srcOut, sourceTime(ramp, cut), 1e-6)
  const t = cut + 0.7
  near(sourceTime(q, t), sourceTime(ramp, t), 0.15)
  near(rateAt(q, t), rateAt(ramp, t), 0.5)
})

test('trimming the end of a ramp keeps the part that is left', () => {
  const ramp = clip('a', 0, 0, 10, { curve: [{ at: 0, speed: 1 }, { at: 1, speed: 3 }] })
  const trimmed = trimEdge([ramp], 'a', 'end', clipLength(ramp) / 2, false)[0]
  assert.ok(trimmed.srcOut < 10 && trimmed.srcOut > 2)
  near(clipEnd(trimmed), clipLength(ramp) / 2, 0.2)
  assert.ok(trimmed.curve && trimmed.curve[0].speed < trimmed.curve[trimmed.curve.length - 1].speed)
})

test('a curve remapped onto a smaller media range keeps the value at each moment', () => {
  const pts = [{ at: 0, speed: 1 }, { at: 1, speed: 3 }]
  const r = remapCurve(pts, false, [0, 10], [5, 10])!
  near(r[0].speed, 2)
  near(r[r.length - 1].speed, 3)
})

test('a picture layer becomes a clip that looks the same: its width in % of the frame is turned into a zoom of the fitted picture', () => {
  const o = { id: 'o', path: '/p.png', url: '/p', name: 'p', x: 30, y: 70, scale: 50, opacity: 0.8, start: 2, end: 5, kind: 'image' as const, rotation: 10, hflip: true, fadeIn: 0.3 }
  const wide = overlayToClip(o, { w: 1080, h: 1920 }, { w: 1000, h: 1000 })
  near(wide.transform.scale, 0.5)
  assert.deepEqual([wide.transform.x, wide.transform.y, wide.transform.rotation, wide.transform.hflip, wide.transform.opacity], [30, 70, 10, true, 0.8])
  assert.deepEqual([wide.kind, wide.start, wide.srcOut - wide.srcIn, wide.fadeIn], ['image', 2, 3, 0.3])
  const narrow = overlayToClip({ ...o, scale: 40 }, { w: 1080, h: 1920 }, { w: 250, h: 1000 })
  near(narrow.transform.scale, 40 / 44.4444, 1e-3)
  const video = overlayToClip({ ...o, kind: 'video', trimIn: 4, volume: 0.7, mediaDuration: 30 }, { w: 1080, h: 1920 }, { w: 1080, h: 1920 })
  assert.deepEqual([video.kind, video.srcIn, video.srcOut, video.volume, video.muted, video.hasAudio], ['video', 4, 7, 0.7, false, true])
})
