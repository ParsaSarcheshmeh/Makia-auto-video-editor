import test from 'node:test'
import assert from 'node:assert/strict'
import { streamUrl } from '../src/lib/api.ts'

test('a stream address without a version is the plain one', () => {
  assert.equal(streamUrl('/a b/out_edit.mp4'), '/api/media/stream?path=%2Fa%20b%2Fout_edit.mp4')
})

test('every render of the same file gets its own address, so a player never keeps showing the first one', () => {
  const first = streamUrl('/x/video_edit.mp4', 1000)
  const second = streamUrl('/x/video_edit.mp4', 2000)
  assert.notEqual(first, second)
  assert.equal(first, '/api/media/stream?path=%2Fx%2Fvideo_edit.mp4&v=1000')
  assert.ok(second.startsWith('/api/media/stream?path='), 'the file is still found by its path')
})
