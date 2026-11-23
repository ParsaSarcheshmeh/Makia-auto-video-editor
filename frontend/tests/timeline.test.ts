import test from 'node:test'
import assert from 'node:assert/strict'
import { addCut, formatRuler, keptSeconds, normalizeRange, packRows, rulerStep, skipTarget, snapTime, timeAt } from '../src/components/Timeline/model.ts'

test('overlapping bars go in separate rows, touching ones share a row', () => {
  const rows = packRows([{ start: 0, end: 4 }, { start: 2, end: 5 }, { start: 4, end: 6 }, { start: 5, end: 7 }])
  assert.deepEqual(rows.map((r) => r.row), [0, 1, 0, 1])
})

test('the ruler picks the smallest step that is wide enough', () => {
  assert.equal(rulerStep(100), 1)
  assert.equal(rulerStep(10), 10)
  assert.equal(rulerStep(1000), 0.1)
  assert.equal(formatRuler(65, 5), '1:05')
  assert.equal(formatRuler(1.5, 0.5), '0:01.5')
})

test('snapping picks the nearest target in reach and leaves the rest alone', () => {
  assert.equal(snapTime(4.96, [0, 5, 10], 0.1), 5)
  assert.equal(snapTime(4.7, [0, 5, 10], 0.1), 4.7)
  assert.equal(snapTime(5.04, [5, 5.06], 0.1), 5.06)
})

test('positions map to seconds through the scroll offset', () => {
  assert.equal(timeAt(300, 100, 50), 4)
})

test('a range is ordered and clamped, and too-short ranges are nothing', () => {
  assert.deepEqual(normalizeRange(5, 2, 10), { start: 2, end: 5 })
  assert.deepEqual(normalizeRange(-3, 20, 10), { start: 0, end: 10 })
  assert.equal(normalizeRange(3, 3.05, 10), null)
})

test('a new cut merges with the cuts it touches', () => {
  assert.deepEqual(addCut([[1, 2], [6, 7]], 4, 5), [[1, 2], [4, 5], [6, 7]])
  assert.deepEqual(addCut([[1, 2], [3, 4]], 1.9, 3.1), [[1, 4]])
  assert.deepEqual(addCut([], 2, 3), [[2, 3]])
})

test('kept time is the trim minus the cuts inside it', () => {
  assert.equal(keptSeconds(2, 10, 20, [[3, 4], [9, 12]]), 8 - 1 - 1)
  assert.equal(keptSeconds(0, 0, 20, []), 20)
})

test('playback skips to the end of the cut it is in', () => {
  assert.equal(skipTarget(3.5, [[3, 4]]), 4)
  assert.equal(skipTarget(4, [[3, 4]]), null)
  assert.equal(skipTarget(1, [[3, 4]]), null)
})
