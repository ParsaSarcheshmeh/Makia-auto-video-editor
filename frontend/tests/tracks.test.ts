import test from 'node:test'
import assert from 'node:assert/strict'
import { blendAt, clipAt, clipEnd, clipLength, duplicateClip, insertClip, layersAt, layout, mainClips, moveClip, removeClips, removeRange, rollEdit, slideClip, splitAt, timelineEnd, trackOf, trimEdge } from '../src/lib/clips.ts'
import type { Clip } from '../src/types/index.ts'

const clip = (id: string, start: number, srcIn: number, srcOut: number, extra: Partial<Clip> = {}): Clip => ({
  id, kind: 'video', path: '/a.mp4', url: '/a', name: id, sourceDuration: 100, hasAudio: true, width: 1080, height: 1920, srcIn, srcOut, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
  transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, ...extra,
})
const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`)
const by = (cs: Clip[], id: string) => cs.find((c) => c.id === id)!

test('the main track and the tracks above it are separate: playback finds the main clip, layers are listed back to front', () => {
  const clips = [clip('m', 0, 0, 10), clip('l2', 2, 0, 4, { track: 2 }), clip('l1', 3, 0, 4, { track: 1 })]
  assert.equal(clipAt(clips, 3.5)!.id, 'm')
  assert.deepEqual(layersAt(clips, 3.5).map((c) => c.id), ['l1', 'l2'])
  assert.deepEqual(layersAt(clips, 8).map((c) => c.id), [])
  assert.equal(timelineEnd(clips), 10)
  assert.deepEqual(mainClips(clips).map((c) => c.id), ['m'])
})

test('the magnet closes gaps on the main track only; layers keep their place', () => {
  const clips = [clip('a', 0, 0, 4), clip('b', 6, 0, 4), clip('l', 20, 0, 4, { track: 1 })]
  const laid = layout(clips)
  assert.equal(by(laid, 'b').start, 4)
  assert.equal(by(laid, 'l').start, 20)
  const removed = removeClips(clips, ['a'], false, true)
  assert.equal(by(removed, 'b').start, 0)
  assert.equal(by(removed, 'l').start, 20)
})

test('layer clips may overlap main clips and sit freely, but not on top of each other on the same track', () => {
  const clips = [clip('m', 0, 0, 20), clip('l1', 2, 0, 4, { track: 1 }), clip('l2', 12, 0, 4, { track: 1 })]
  const moved = moveClip(clips, 'l1', 11, true)
  const a = by(moved, 'l1')
  assert.ok(a.start + 4 <= 12 + 1e-9 || a.start >= 16 - 1e-9)
  assert.equal(by(moved, 'm').start, 0)
  const free = moveClip(clips, 'l1', 5, true)
  assert.equal(by(free, 'l1').start, 5, 'the magnet does not apply to a layer')
})

test('a clip dragged to another track lands there at the asked time', () => {
  const clips = [clip('m', 0, 0, 10), clip('x', 2, 0, 3, { track: 1 })]
  const up = moveClip(clips, 'x', 4, true, 2)
  assert.equal(trackOf(by(up, 'x')), 2)
  assert.equal(by(up, 'x').start, 4)
  const down = moveClip(up, 'x', 3, true, 0)
  assert.equal(trackOf(by(down, 'x')), 0)
  assert.equal(by(down, 'm').start === 0 || by(down, 'x').start === 0, true)
})

test('splitting cuts layer clips too, and removing a range only touches the main track', () => {
  const clips = [clip('m', 0, 0, 10), clip('l', 2, 0, 6, { track: 1 })]
  assert.equal(splitAt(clips, 4).count, 2)
  const r = removeRange(clips, 3, 5, true, true)
  assert.equal(r.removed, 2)
  assert.equal(clipLength(by(r.clips, 'l')), 6)
  assert.equal(by(r.clips, 'l').start, 2)
  near(mainClips(r.clips).reduce((s, c) => s + clipLength(c), 0), 8)
})

test('trimming a layer clip does not collide with the other track', () => {
  const clips = [clip('m', 0, 0, 10), clip('l', 2, 0, 3, { track: 1 })]
  const t = trimEdge(clips, 'l', 'end', 8, true)
  near(clipEnd(by(t, 'l')), 8)
  assert.equal(by(t, 'm').start, 0)
})

test('duplicating a layer clip pushes only its own track', () => {
  const clips = [clip('m', 0, 0, 10), clip('l', 2, 0, 3, { track: 1 }), clip('k', 6, 0, 2, { track: 1 })]
  const r = duplicateClip(clips, 'l', true)
  assert.equal(by(r.clips, 'k').start, 9)
  assert.equal(by(r.clips, 'm').start, 0)
  assert.equal(trackOf(by(r.clips, r.id)), 1)
})

test('inserting on a layer is free placement even with the magnet on', () => {
  const clips = [clip('m', 0, 0, 10)]
  const r = insertClip(clips, clip('n', 0, 0, 2, { track: 1 }), 5, true)
  assert.equal(by(r, 'n').start, 5)
  assert.equal(by(r, 'm').start, 0)
})

test('rolling an edit moves the cut and nothing else', () => {
  const clips = [clip('a', 0, 10, 20), clip('b', 10, 30, 40)]
  const r = rollEdit(clips, 'a', 2)
  near(clipEnd(by(r, 'a')), 12)
  near(by(r, 'b').start, 12)
  near(by(r, 'a').srcOut, 22)
  near(by(r, 'b').srcIn, 32)
  near(clipEnd(by(r, 'b')), 20)
  const back = rollEdit(clips, 'a', -3)
  near(by(back, 'a').srcOut, 17)
  near(by(back, 'b').srcIn, 27)
  near(by(back, 'b').start, 7)
})

test('a roll stops where the media ends or a clip would be shorter than a tenth of a second', () => {
  const clips = [clip('a', 0, 10, 20, { sourceDuration: 21 }), clip('b', 10, 30, 40)]
  near(by(rollEdit(clips, 'a', 5), 'a').srcOut, 21)
  near(clipLength(by(rollEdit(clips, 'a', -50), 'a')), 0.1)
  const tight = [clip('a', 0, 10, 20), clip('b', 10, 0, 40)]
  assert.equal(by(rollEdit(tight, 'a', 3), 'b').srcIn, 3, 'b has 0 s before its start in the file, so a cannot grow past it... a grows, b trims in')
})

test('a roll respects speed: a clip at 2x covers twice the media per second', () => {
  const clips = [clip('a', 0, 10, 20, { speed: 2 }), clip('b', 5, 30, 40, { speed: 2 })]
  const r = rollEdit(clips, 'a', 1)
  near(by(r, 'a').srcOut, 22)
  near(by(r, 'b').srcIn, 32)
  near(clipEnd(by(r, 'a')), 6)
})

test('sliding moves the clip and trims its neighbours so the total stays the same', () => {
  const clips = [clip('a', 0, 10, 20), clip('b', 10, 30, 36), clip('c', 16, 50, 60)]
  const s = slideClip(clips, 'b', 2)
  near(by(s, 'b').start, 12)
  near(by(s, 'b').srcIn, 30)
  near(by(s, 'b').srcOut, 36)
  near(clipEnd(by(s, 'a')), 12)
  near(by(s, 'a').srcOut, 22)
  near(by(s, 'c').start, 18)
  near(by(s, 'c').srcIn, 52)
  near(clipEnd(by(s, 'c')), 26)
  near(timelineEnd(s), timelineEnd(clips))
  const l = slideClip(clips, 'b', -3)
  near(by(l, 'a').srcOut, 17)
  near(by(l, 'c').srcIn, 47)
  near(timelineEnd(l), timelineEnd(clips))
})

test('a blending transition is centred on the cut and reports its progress', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 10, { transition: { type: 'dissolve', duration: 2 } })]
  assert.equal(blendAt(clips, 8.9), null)
  near(blendAt(clips, 9)!.progress, 0)
  near(blendAt(clips, 10)!.progress, 0.5)
  near(blendAt(clips, 10.99)!.progress, 0.995, 1e-3)
  assert.equal(blendAt(clips, 11.01), null)
  const short = [clip('a', 0, 0, 1), clip('b', 1, 0, 10, { transition: { type: 'dissolve', duration: 5 } })]
  near(blendAt(short, 1)!.progress, 0.5)
  assert.equal(blendAt([clip('a', 0, 0, 10), clip('b', 10, 0, 10, { transition: { type: 'dip_black', duration: 1 } })], 10), null)
})
