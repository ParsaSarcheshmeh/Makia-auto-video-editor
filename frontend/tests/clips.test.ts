import test from 'node:test'
import assert from 'node:assert/strict'
import { clipAt, clipEnd, clipLength, duplicateClip, editPoints, freezeFrame, insertClip, layout, moveClip, nextEdit, normaliseClips, previousEdit, removeClips, setSpeed, slipClip, sourceTime, splitAt, splitClip, timelineEnd, transitionPoints, trimEdge, trimToPlayhead, trimToWindow } from '../src/lib/clips.ts'
import type { Clip } from '../src/types/index.ts'

const clip = (id: string, start: number, srcIn: number, srcOut: number, extra: Partial<Clip> = {}): Clip => ({
  id, kind: 'video', path: '/a.mp4', url: '/a', name: id, sourceDuration: 100, hasAudio: true, width: 1080, height: 1920, srcIn, srcOut, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
  transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, ...extra,
})
const starts = (cs: Clip[]) => cs.map((c) => [c.id, +c.start.toFixed(3), +clipLength(c).toFixed(3)])

test('a clip lasts its media divided by its speed; pictures last their own length', () => {
  assert.equal(clipLength(clip('a', 0, 10, 20)), 10)
  assert.equal(clipLength(clip('a', 0, 10, 20, { speed: 2 })), 5)
  assert.equal(clipLength(clip('a', 0, 0, 3, { kind: 'image', speed: 4 })), 3)
})

test('splitting cuts the media where the playhead is and leaves the halves end to end', () => {
  const parts = splitClip(clip('a', 5, 10, 20), 9)!
  assert.deepEqual([parts[0].srcIn, parts[0].srcOut, parts[1].srcIn, parts[1].srcOut, parts[1].start], [10, 14, 14, 20, 9])
  assert.equal(clipEnd(parts[0]), parts[1].start)
  const fast = splitClip(clip('a', 0, 10, 20, { speed: 2 }), 2)!
  assert.deepEqual([fast[0].srcOut, fast[1].srcIn], [14, 14])
  const back = splitClip(clip('a', 0, 10, 20, { reverse: true }), 3)!
  assert.deepEqual([back[0].srcIn, back[0].srcOut, back[1].srcIn, back[1].srcOut], [17, 20, 10, 17])
  assert.equal(splitClip(clip('a', 0, 10, 20), 0.05), null)
  assert.equal(splitClip(clip('a', 0, 10, 20), 9.95), null)
  assert.equal(splitClip(clip('f', 0, 10, 12, { kind: 'freeze' }), 1), null)
})

test('split affects only the clips asked for, or every clip under the playhead', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 10)]
  assert.equal(splitAt(clips, 5, ['b']).count, 0, 'b is not under the playhead')
  assert.equal(splitAt(clips, 5, ['a']).clips.length, 3)
  assert.equal(splitAt(clips, 5).clips.length, 3)
  assert.equal(splitAt(clips, 15, ['a']).count, 0)
})

test('deleting with the magnet pulls the rest left; without it the gap stays unless rippled', () => {
  const clips = [clip('a', 0, 0, 4), clip('b', 4, 0, 6), clip('c', 10, 0, 2)]
  assert.deepEqual(starts(removeClips(clips, ['b'], false, true)), [['a', 0, 4], ['c', 4, 2]])
  assert.deepEqual(starts(removeClips(clips, ['b'], false, false)), [['a', 0, 4], ['c', 10, 2]])
  assert.deepEqual(starts(removeClips(clips, ['b'], true, false)), [['a', 0, 4], ['c', 4, 2]])
})

test('moving a clip with the magnet reorders; without it, it slides but never overlaps', () => {
  const clips = [clip('a', 0, 0, 4), clip('b', 4, 0, 4), clip('c', 8, 0, 4)]
  assert.deepEqual(starts(moveClip(clips, 'a', 9, true)).map((x) => x[0]), ['b', 'c', 'a'])
  assert.deepEqual(starts(moveClip(clips, 'c', 0, true)).map((x) => x[0]), ['c', 'a', 'b'])
  const free = [clip('a', 0, 0, 4), clip('b', 10, 0, 4)]
  assert.equal(moveClip(free, 'a', 5, false).find((c) => c.id === 'a')!.start, 5)
  const bumped = moveClip(free, 'a', 8, false).find((c) => c.id === 'a')!.start
  assert.ok(bumped + 4 <= 10 + 1e-9 || bumped >= 14 - 1e-9, `${bumped}`)
})

test('trimming the end shortens the media; the magnet pulls the next clip in', () => {
  const clips = [clip('a', 0, 10, 20), clip('b', 10, 0, 5)]
  const cut = trimEdge(clips, 'a', 'end', 6, true)
  assert.deepEqual([cut[0].srcOut, cut[1].start], [16, 6])
  const free = trimEdge(clips, 'a', 'end', 6, false)
  assert.equal(free[1].start, 10)
  assert.equal(trimEdge(clips, 'a', 'end', 99, false)[0].srcOut, 20, 'the next clip is in the way')
  assert.equal(trimEdge([clip('a', 0, 10, 20, { sourceDuration: 25 })], 'a', 'end', 99, true)[0].srcOut, 25, 'cannot run past the file')
})

test('trimming the start moves into the media and keeps the end where it was', () => {
  const clips = [clip('a', 0, 0, 4), clip('b', 4, 10, 20)]
  const free = trimEdge(clips, 'b', 'start', 7, false).find((c) => c.id === 'b')!
  assert.deepEqual([free.srcIn, free.srcOut, free.start, clipEnd(free)], [13, 20, 7, 14])
  const magnet = trimEdge(clips, 'b', 'start', 7, true).find((c) => c.id === 'b')!
  assert.deepEqual([magnet.srcIn, magnet.start], [13, 4])
  const back = trimEdge([clip('b', 4, 10, 20)], 'b', 'start', 0, false)[0]
  assert.equal(back.srcIn, 6, 'only the media that exists before it can be uncovered')
  const rev = trimEdge([clip('r', 0, 10, 20, { reverse: true })], 'r', 'start', 3, false)[0]
  assert.deepEqual([rev.srcIn, rev.srcOut], [10, 17])
})

test('slip moves the media under a clip that stays put', () => {
  const s = slipClip(clip('a', 5, 10, 20), 3)
  assert.deepEqual([s.srcIn, s.srcOut, s.start], [13, 23, 5])
  assert.equal(slipClip(clip('a', 5, 10, 20), -50).srcIn, 0)
  assert.equal(slipClip(clip('a', 5, 10, 20, { sourceDuration: 22 }), 50).srcOut, 22)
})

test('changing speed changes the length and the magnet follows', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 5)]
  const fast = setSpeed(clips, 'a', 2, true)
  assert.deepEqual([clipLength(fast[0]), fast[1].start], [5, 5])
  assert.equal(setSpeed(clips, 'a', 2, false)[1].start, 5, 'later clips follow the change')
  assert.equal(setSpeed([clip('i', 0, 0, 3, { kind: 'image' })], 'i', 2, true)[0].speed, 1)
})

test('inserting puts a clip between the others by where its middle falls', () => {
  const clips = [clip('a', 0, 0, 4), clip('b', 4, 0, 4)]
  const out = insertClip(clips, clip('n', 0, 0, 2), 3, true)
  assert.deepEqual(out.map((c) => c.id), ['a', 'n', 'b'])
  assert.deepEqual(starts(out), [['a', 0, 4], ['n', 4, 2], ['b', 6, 4]])
})

test('duplicate lands right after the original and pushes the rest', () => {
  const r = duplicateClip([clip('a', 0, 0, 4), clip('b', 4, 0, 4)], 'a', true)
  assert.deepEqual(starts(r.clips).map((x) => x[1]), [0, 4, 8])
  assert.notEqual(r.id, 'a')
})

test('a freeze splits the clip and holds one frame between the halves', () => {
  const r = freezeFrame([clip('a', 0, 10, 20)], 4, 2, true)!
  assert.equal(r.clips.length, 3)
  const still = r.clips.find((c) => c.id === r.id)!
  assert.deepEqual([still.kind, still.srcIn, clipLength(still), still.start], ['freeze', 14, 2, 4])
  assert.equal(timelineEnd(r.clips), 12)
  assert.equal(freezeFrame([clip('a', 0, 10, 20)], 40, 2, true), null)
})

test('Q and W trim the clip under the playhead up to it', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 10)]
  const q = trimToPlayhead(clips, 14, 'before', true)
  assert.deepEqual(starts(q), [['a', 0, 10], ['b', 10, 6]])
  const w = trimToPlayhead(clips, 14, 'after', true)
  assert.deepEqual(starts(w), [['a', 0, 10], ['b', 10, 4]])
})

test('time lookups follow speed and direction', () => {
  assert.equal(sourceTime(clip('a', 5, 10, 20, { speed: 2 }), 7), 14)
  assert.equal(sourceTime(clip('a', 5, 10, 20, { reverse: true }), 7), 18)
  assert.equal(sourceTime(clip('f', 0, 10, 12, { kind: 'freeze' }), 1), 10)
  const clips = [clip('a', 0, 0, 4), clip('b', 4, 0, 4)]
  assert.equal(clipAt(clips, 4)!.id, 'b')
  assert.equal(clipAt(clips, 8), null)
  assert.deepEqual(editPoints(clips), [0, 4, 8])
  assert.equal(nextEdit([0, 4, 8], 4), 8)
  assert.equal(previousEdit([0, 4, 8], 4), 0)
  assert.equal(previousEdit([0, 4, 8], 0), null)
})

test('layout puts clips end to end in their order', () => {
  assert.deepEqual(starts(layout([clip('b', 9, 0, 2), clip('a', 1, 0, 3)])), [['a', 0, 3], ['b', 3, 2]])
})

test('transitions only count between clips that touch', () => {
  const t = { type: 'flash', duration: 0.4 }
  const touching = [clip('a', 0, 0, 4), clip('b', 4, 0, 4, { transition: t })]
  assert.equal(transitionPoints(touching).length, 1)
  assert.equal(transitionPoints([clip('a', 0, 0, 4), clip('b', 6, 0, 4, { transition: t })]).length, 0)
  assert.equal(transitionPoints([clip('a', 0, 0, 4, { transition: t })]).length, 0)
})

import { keepRange, nudgeClip, pasteClips, removeRange } from '../src/lib/clips.ts'

test('removing a stretch cuts the clips at both ends, drops the middle and closes the hole', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 10)]
  const r = removeRange(clips, 8, 13, true, true)
  assert.equal(r.removed, 5)
  assert.deepEqual(r.clips.map((c) => [c.srcIn, c.srcOut, +c.start.toFixed(2)]), [[0, 8, 0], [3, 10, 8]])
  const free = removeRange(clips, 8, 13, false, false)
  assert.deepEqual(free.clips.map((c) => +c.start.toFixed(2)), [0, 13])
  const rippled = removeRange(clips, 8, 13, true, false)
  assert.deepEqual(rippled.clips.map((c) => +c.start.toFixed(2)), [0, 8])
  assert.equal(removeRange(clips, 5, 5.01, true, true).clips, clips)
})

test('keeping a stretch leaves only it, starting at zero', () => {
  const clips = [clip('a', 0, 0, 10), clip('b', 10, 0, 10)]
  const k = keepRange(clips, 8, 13)
  assert.equal(timelineEnd(k), 5)
  assert.deepEqual(k.map((c) => [c.srcIn, c.srcOut]), [[8, 10], [0, 3]])
})

test('pasted clips get new ids and land at the playhead', () => {
  const base = [clip('a', 0, 0, 4), clip('b', 4, 0, 4)]
  const r = pasteClips(base, [clip('a', 0, 0, 4)], 4, true)
  assert.equal(r.clips.length, 3)
  assert.ok(!base.some((c) => c.id === r.ids[0]))
  assert.deepEqual(r.clips.map((c) => c.id).slice(0, 1), ['a'])
  assert.equal(r.clips[1].id, r.ids[0])
})

test('nudging a free clip moves it a little; with the magnet it only swaps when it passes a neighbour', () => {
  const free = nudgeClip([clip('a', 5, 0, 2), clip('b', 20, 0, 2)], 'a', 0.5, false)
  assert.equal(free[0].start, 5.5)
  const mag = nudgeClip([clip('a', 0, 0, 2), clip('b', 2, 0, 2)], 'a', 0.1, true)
  assert.deepEqual(mag.map((c) => c.id), ['a', 'b'])
})

test('a clip from an older project gets every field the player reads, and nothing that is there is changed', () => {
  // A saved project may be older than the clip format; the player reads volume and speed without checking, and a
  // missing volume used to become NaN and throw on the <video> element.
  const old = { id: 'a', kind: 'video', path: '/a.mp4', srcIn: 2, srcOut: 9, start: 0 } as unknown as Clip
  const [c] = normaliseClips([old])
  assert.equal(c.volume, 1)
  assert.equal(c.speed, 1)
  assert.equal(c.muted, false)
  assert.equal(c.reverse, false)
  assert.deepEqual([c.srcIn, c.srcOut, c.start], [2, 9, 0])
  assert.equal(c.transform.scale, 1)
  const kept = clip('b', 1, 0, 4, { volume: 0.3, speed: 2, muted: true })
  const [same] = normaliseClips([kept])
  assert.deepEqual([same.volume, same.speed, same.muted], [0.3, 2, true])
  assert.deepEqual(normaliseClips(undefined), [])
})


test('trimming a fast clip shifts the timeline by its own seconds, not the source seconds', () => {
  const fast = clip('a', 0, 0, 8, { speed: 2 })
  const layer = clip('layer', 3, 0, 2, { track: 1 })
  const cut = trimToWindow([fast, layer], '/a.mp4', 4, 8)
  assert.equal(cut.head, 2)
  assert.deepEqual([cut.clips[0].srcIn, cut.clips[0].srcOut, cut.clips[0].start], [4, 8, 0])
  assert.equal(cut.clips[1].start, 1)
})
