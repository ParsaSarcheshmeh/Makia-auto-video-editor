import test from 'node:test'
import assert from 'node:assert/strict'
import { deadAirItems, fileItems, hiccupItems, mergeRanges, removeAll, wordsOfFile } from '../src/lib/tidy.ts'
import { clipEnd, removeRange, timelineEnd } from '../src/lib/clips.ts'
import { DEFAULT_EDIT } from '../src/types/index.ts'
import type { Clip } from '../src/types/index.ts'

const clip = (id: string, start: number, srcIn: number, srcOut: number, extra: Partial<Clip> = {}): Clip => ({
  id, kind: 'video', path: '/a.mp4', url: '/a', name: id, sourceDuration: 100, hasAudio: true, width: 1080, height: 1920, srcIn, srcOut, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
  transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, ...extra,
})
const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`)
const word = (id: string, text: string, start: number, end: number) => ({ id, text, start, end })
const project = (clips: Clip[]) => ({
  captions: [{ id: 'c1', start: 0, end: 20, text: 'a b c d', words: [word('a', 'a', 1, 2), word('b', 'b', 5, 6), word('c', 'c', 12, 13), word('d', 'd', 18, 19)] }],
  overlays: [{ id: 'o', path: '/p', url: '/p', name: 'p', x: 50, y: 50, scale: 40, opacity: 1, start: 14, end: 16 }],
  texts: [], tracks: [{ id: 't', start: 15 } as never], edit: { ...DEFAULT_EDIT, clips },
}) as never

test('cuts in a file become cuts on the timeline wherever clips play that part, honouring speed and the clip edges', () => {
  const clips = [clip('a', 0, 10, 30), clip('b', 20, 50, 60, { speed: 2 }), clip('c', 25, 10, 20, { path: '/other.mp4' })]
  const items = deadAirItems(clips, '/a.mp4', [{ start: 12, end: 14, kind: 'pause' }, { start: 8, end: 11, kind: 'start' }, { start: 52, end: 56, kind: 'pause' }, { start: 70, end: 80, kind: 'end' }])
  assert.deepEqual(items.map((i) => [i.start, i.end]), [[0, 1], [2, 4], [21, 23]])
  assert.equal(items[0].label, 'Silence at the start')
  assert.equal(deadAirItems([clip('r', 0, 0, 10, { reverse: true })], '/a.mp4', [{ start: 1, end: 3, kind: 'pause' }]).length, 0, 'a backwards clip is not touched')
})

test('hiccups become items with readable text', () => {
  const items = hiccupItems([{ start: 1, end: 2.2, kind: 'restart', confidence: 'high', removed: 'من فکر', kept: 'من فکر' }, { start: 3, end: 3.3, kind: 'filler', confidence: 'medium', removed: 'اوم', kept: '' }])
  assert.deepEqual(items.map((i) => [i.kind, i.label, i.detail]), [['hiccup', 'Said again', '“من فکر” → “من فکر”'], ['filler', 'Filler sound', 'اوم']])
})

test('ranges merge', () => {
  assert.deepEqual(mergeRanges([[5, 6], [1, 2], [1.5, 3], [6, 7]]), [[1, 3], [5, 7]])
})

test('removing several stretches at once takes them all out, closes the holes and moves everything else with the time', () => {
  const p = project([clip('a', 0, 0, 20)])
  const { project: out, removed } = removeAll(p, [[3, 4], [10, 12], [3.5, 4.5]], true)
  near(removed, 1.5 + 2)
  near(timelineEnd(out.edit.clips), 16.5)
  // subtitle words: 'b' (5-6) is after the first cut (shifted 1.5), 'c' (12-13) after both cuts (shifted 3.5), 'd' 18-19 -> 14.5
  const words = out.captions[0].words.map((w) => [w.id, +w.start.toFixed(2)])
  assert.deepEqual(words, [['a', 1], ['b', 3.5], ['c', 8.5], ['d', 14.5]])
  near(out.overlays[0].start, 10.5)
  near(out.tracks[0].start, 11.5)
})

test('words wholly inside a cut disappear from the subtitles; clips keep their sources', () => {
  const p = project([clip('a', 0, 0, 20)])
  const { project: out } = removeAll(p, [[4.5, 6.5]], true)
  assert.deepEqual(out.captions[0].words.map((w) => w.id), ['a', 'c', 'd'])
  assert.equal(out.captions[0].text, 'a c d', 'the text follows the words that are left')
  const spans = out.edit.clips.map((c) => [c.srcIn, c.srcOut, c.start])
  assert.deepEqual(spans, [[0, 4.5, 0], [6.5, 20, 4.5]])
  near(clipEnd(out.edit.clips[1]), 18)
})

test('a stretch with nothing under it changes nothing', () => {
  const p = project([clip('a', 0, 0, 5)])
  const { project: out, removed } = removeAll(p, [[8, 9]], true)
  assert.equal(removed, 0)
  assert.equal(out, p)
})

test('words are handed to the scanner in the clock of their file, and scanner results come back on the timeline', () => {
  const clips = [clip('a', 0, 10, 20), clip('b', 10, 50, 60, { speed: 2 })]
  const words = [word('w1', 'x', 1, 1.5), word('w2', 'y', 11, 12), word('w3', 'z', 40, 41)]
  const got = wordsOfFile(clips, '/a.mp4', words)
  assert.deepEqual(got.map((w) => [w.id, w.start, w.end]), [['w1', 11, 11.5], ['w2', 52, 54]], 'a word with no clip under it is left out')
  const items = fileItems(clips, '/a.mp4', [
    { kind: 'filler', start: 11, end: 11.5, confidence: 'high', removed: 'امم', kept: '' },
    { kind: 'stretch', start: 52, end: 54, confidence: 'medium', heard: true, removed: '1.0 s held in “خیلی”', kept: 'خیلی' },
    { kind: 'restart', start: 15, end: 16, confidence: 'high', removed: 'من فکر', kept: 'من فکر' },
  ])
  assert.deepEqual(items.map((i) => [i.kind, i.start, i.end, i.confidence]), [['filler', 1, 1.5, 'high'], ['hiccup', 5, 6, 'high'], ['stretch', 11, 12, 'medium']])
  assert.equal(items[2].label, 'Umm / emm in a word')
})

test('a cut that ends just short of the end of a clip still takes the end with it', () => {
  // the file is 99.444 s long and the scanner says the silence runs to 99.4: a 0.044 s sliver cannot be split off
  const clips = [clip('a', 0, 0, 99.444)]
  const r = removeRange(clips, 96.3, 99.4, true, true)
  near(r.removed, 99.444 - 96.3, 1e-3)
  near(timelineEnd(r.clips), 96.3, 1e-3)
  const front = removeRange(clips, 0.03, 3.8, true, true)
  near(front.removed, 3.8, 1e-3)
  const { removed } = removeAll(project(clips), [[96.3, 99.4]], true)
  near(removed, 99.444 - 96.3, 1e-3)
})
