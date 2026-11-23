import test from 'node:test'
import assert from 'node:assert/strict'
import { rippleInsert, rippleRemove } from '../src/lib/ripple.ts'
import { DEFAULT_EDIT } from '../src/types/index.ts'
import type { Rippling } from '../src/lib/ripple.ts'

const project = (): Rippling => ({
  captions: [
    { id: 'c1', start: 1, end: 3, text: 'a b', words: [{ id: 'w1', text: 'a', start: 1, end: 2 }, { id: 'w2', text: 'b', start: 2, end: 3 }] },
    { id: 'c2', start: 11, end: 13, text: 'x', words: [{ id: 'w3', text: 'x', start: 11, end: 13 }] },
    { id: 'c3', start: 20, end: 22, text: 'y', words: [{ id: 'w4', text: 'y', start: 20, end: 22 }] },
  ],
  overlays: [{ id: 'o', kind: 'image', path: '', url: '', name: 'o', x: 50, y: 50, scale: 100, opacity: 1, start: 8, end: 18 }],
  texts: [{ id: 't', text: 'hi', x: 50, y: 50, size: 8, color: '#fff', bold: true, start: 21, end: 24 }],
  tracks: [{ id: 'm', start: 5 } as never],
  edit: { ...DEFAULT_EDIT, zooms: [{ start: 12, end: 14, amount: 0.5 }, { start: 30, end: 31, amount: 0.5 }], markers: [{ id: 'k', t: 16, label: '', color: '#f00' }] },
})

test('removing a stretch pulls later items left and drops those inside it', () => {
  const r = rippleRemove(project(), 10, 15, 40)
  assert.deepEqual(r.captions.map((c) => [c.id, c.start]), [['c1', 1], ['c3', 15]])
  assert.deepEqual([r.overlays[0].start, r.overlays[0].end], [8, 13], 'an item that straddles the cut shrinks')
  assert.deepEqual([r.texts[0].start, r.texts[0].end], [16, 19])
  assert.equal(r.tracks[0].start, 5)
  assert.deepEqual(r.edit.zooms.map((z) => z.start), [25], 'the zoom inside the cut is gone')
  assert.equal(r.edit.markers[0].t, 11)
})

test('putting time in pushes later items right', () => {
  const r = rippleInsert(project(), 10, 2, 40)
  assert.deepEqual(r.captions.map((c) => c.start), [1, 13, 22])
  assert.deepEqual([r.overlays[0].start, r.overlays[0].end], [8, 20], 'an item across the point is stretched')
  assert.equal(r.edit.markers[0].t, 18)
})

test('a tiny change leaves the project as it is', () => {
  const p = project()
  assert.equal(rippleRemove(p, 5, 5.01, 40), p)
  assert.equal(rippleInsert(p, 5, 0.01, 40), p)
})

test('clips on the upper tracks move with the time that was taken out, and the main track is left to the edit', () => {
  const upper = { id: 'u', kind: 'video', path: '/a.mp4', url: '/a', name: 'u', sourceDuration: 50, hasAudio: true, width: 1, height: 1, srcIn: 0, srcOut: 4, start: 10, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0, transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, track: 1 }
  const main = { ...upper, id: 'm', start: 10, track: undefined }
  const gone = { ...upper, id: 'g', start: 3, srcOut: 2 }
  const p = { captions: [], overlays: [], texts: [], tracks: [], edit: { ...DEFAULT_EDIT, clips: [main, upper, gone] } } as never
  const out = rippleRemove(p, 2, 8, 20)
  const byId = Object.fromEntries(out.edit.clips.map((c) => [c.id, c]))
  assert.equal(byId.u.start, 4)
  assert.equal(byId.m.start, 10, 'the main track is not moved by the ripple of the other things')
  assert.equal(byId.g, undefined, 'a clip wholly inside the removed time is dropped')
})
