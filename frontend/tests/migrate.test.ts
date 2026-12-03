import test from 'node:test'
import assert from 'node:assert/strict'
import { captionsToTimeline, legacyToClips, mapFromClips, mapSpan, migrateProject } from '../src/lib/migrate.ts'
import { DEFAULT_EDIT } from '../src/types/index.ts'
import type { Caption, EditState } from '../src/types/index.ts'

const file = { path: '/a.mp4', url: '/a', name: 'a.mp4', duration: 60, hasAudio: true, width: 1080, height: 1920 }
const edit = (patch: Partial<EditState>): EditState => ({ ...DEFAULT_EDIT, ...patch })

test('a trim and cuts become clips end to end', () => {
  const { clips, map } = legacyToClips(edit({ trimStart: 2, trimEnd: 50, cuts: [[10, 14], [30, 32]] }), file)
  assert.deepEqual(clips.map((c) => [c.srcIn, c.srcOut, +c.start.toFixed(2)]), [[2, 10, 0], [14, 30, 8], [32, 50, 24]])
  assert.equal(map.at(12), 8, 'a second inside a cut maps to where the cut closed')
  assert.equal(map.at(20), 8 + 6)
  assert.equal(map.kept(12), false)
})

test('speed shortens every clip; freeze points become still clips', () => {
  const sped = legacyToClips(edit({ speed: 2 }), file)
  assert.equal(sped.clips[0].speed, 2)
  assert.equal(sped.map.at(20), 10)
  const frozen = legacyToClips(edit({ freezes: [{ at: 20, duration: 3 }] }), file)
  assert.deepEqual(frozen.clips.map((c) => c.kind), ['video', 'freeze', 'video'])
  assert.deepEqual([frozen.clips[1].srcIn, frozen.clips[1].start, frozen.clips[2].start], [20, 20, 23])
})

test('an untouched project is one clip over the whole file', () => {
  const { clips } = legacyToClips(edit({}), file)
  assert.deepEqual(clips.map((c) => [c.srcIn, c.srcOut, c.start]), [[0, 60, 0]])
})

test('items move to timeline seconds, and those wholly inside a cut are dropped', () => {
  const caps = [
    { id: 'c1', start: 1, end: 3, text: 'a b', words: [{ id: 'w1', text: 'a', start: 1, end: 2 }, { id: 'w2', text: 'b', start: 2, end: 3 }] },
    { id: 'c2', start: 11, end: 13, text: 'x', words: [{ id: 'w3', text: 'x', start: 11, end: 13 }] },
    { id: 'c3', start: 20, end: 22, text: 'y', words: [{ id: 'w4', text: 'y', start: 20, end: 22 }] },
  ]
  const moved = migrateProject({
    edit: edit({ trimStart: 0, trimEnd: 0, cuts: [[10, 15]], zooms: [{ start: 11, end: 12, amount: 0.5 }, { start: 20, end: 21, amount: 0.5 }] }),
    captions: caps, overlays: [], texts: [], tracks: [],
  }, file)
  assert.deepEqual(moved.captions.map((c) => [c.id, c.start]), [['c1', 1], ['c3', 15]])
  assert.deepEqual(moved.edit.zooms.map((z) => z.start), [15])
  assert.equal(moved.edit.cuts.length, 0)
  assert.equal(moved.edit.clips.length, 2)
  assert.equal(migrateProject(moved, file), moved, 'already migrated')
})

test('a span that straddles a cut keeps its ends', () => {
  const { map } = legacyToClips(edit({ cuts: [[10, 15]] }), file)
  assert.deepEqual(mapSpan(map, 8, 18), { start: 8, end: 13 })
  assert.equal(mapSpan(map, 11, 12), null)
})

test('a transcript of the file lands where its words still are on the clips', () => {
  const { clips } = legacyToClips(edit({ trimStart: 5 }), file)
  const map = mapFromClips(clips, '/a.mp4')
  const out = captionsToTimeline([{ id: 'c', start: 4, end: 8, text: 'p q', words: [{ id: 'a', text: 'p', start: 4, end: 5 }, { id: 'b', text: 'q', start: 6, end: 8 }] }], map)
  assert.deepEqual(out[0].words.map((w) => w.text), ['q'], 'the word before the trim is gone')
  assert.equal(out[0].start, 1)
})


test('a caption without word timings survives a cut by its own span', () => {
  const { clips } = legacyToClips(edit({ cuts: [[5, 6]] }), file)
  const map = mapFromClips(clips, '/a.mp4')
  const out = captionsToTimeline([{ id: 'c', start: 4, end: 8, text: 'plain line', words: [] } as Caption], map)
  assert.equal(out.length, 1)
  assert.equal(out[0].text, 'plain line')
  assert.deepEqual([out[0].start, out[0].end], [4, 7])
})
