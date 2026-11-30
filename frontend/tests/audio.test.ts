import test from 'node:test'
import assert from 'node:assert/strict'
import { normaliseTracks } from '../src/lib/audio.ts'
import type { AudioTrack } from '../src/types/index.ts'

const track = (extra: Partial<AudioTrack> = {}): AudioTrack => ({
  id: 't1', name: 'music.mp3', path: '/m.mp3', url: '/m', kind: 'music', start: 0, trimIn: 0, duration: 10,
  mediaDuration: 10, volume: 1, fadeIn: 0, fadeOut: 0, loop: false, duck: false, duckAmount: 0.5, speed: 1,
  muted: false, fx: { preset: 'none', bass: 0, mid: 0, treble: 0, pitch: 0, denoise: false, normalize: false },
  ...extra,
})

test('a track from an older project gets a level and a speed the mixer can use', () => {
  // The mixer sets `el.volume` straight from the track; NaN there throws inside the player's timer and blanks the page.
  const old = { id: 't1', path: '/m.mp3', kind: 'music', start: 0 } as unknown as AudioTrack
  const [t] = normaliseTracks([old])
  assert.equal(t.volume, 1)
  assert.equal(t.speed, 1)
  assert.equal(t.trimIn, 0)
  assert.equal(t.duration, 0)
  assert.equal(t.loop, false)
  assert.equal(t.fx.preset, 'none')
  assert.deepEqual(normaliseTracks(undefined), [])
})

test('a track that has its own values keeps every one of them', () => {
  const [t] = normaliseTracks([track({ volume: 0.4, speed: 1.5, trimIn: 2, loop: true, muted: true })])
  assert.deepEqual([t.volume, t.speed, t.trimIn, t.loop, t.muted], [0.4, 1.5, 2, true, true])
})
