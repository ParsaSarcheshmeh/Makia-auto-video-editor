import test from 'node:test'
import assert from 'node:assert/strict'
import { changePoints, defaultSpeakers, paintSpeakers, soloRanges, speakerOf, splitBySpeaker, turnsOnTimeline } from '../src/lib/speakers.ts'
import type { Caption, Clip } from '../src/types/index.ts'

const clip = (id: string, start: number, srcIn: number, srcOut: number, extra: Partial<Clip> = {}): Clip => ({
  id, kind: 'video', path: '/a.mp4', url: '/a', name: id, sourceDuration: 100, hasAudio: true, width: 1080, height: 1920, srcIn, srcOut, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0,
  transform: { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }, filters: {}, look: 'none', lookStrength: 1, ...extra,
})
const w = (id: string, text: string, start: number, end: number) => ({ id, text, start, end })
const cap = (id: string, words: ReturnType<typeof w>[], extra: Partial<Caption> = {}): Caption => ({ id, start: words[0].start, end: words[words.length - 1].end, text: words.map((x) => x.text).join(' '), words, ...extra })
const turns = [{ start: 0, end: 4, speaker: 1 }, { start: 4.4, end: 9, speaker: 2 }, { start: 9.5, end: 12, speaker: 1 }]

test('turns in a file land on the timeline wherever a clip plays that part, with speed and trims', () => {
  const clips = [clip('a', 0, 2, 6), clip('b', 10, 8, 12, { speed: 2 })]
  const got = turnsOnTimeline(clips, '/a.mp4', turns)
  assert.deepEqual(got.map((t) => [t.start, t.end, t.speaker]), [[0, 2, 1], [2.4, 4, 2], [10, 10.5, 2], [10.75, 12, 1]])
  assert.equal(turnsOnTimeline([clip('r', 0, 0, 10, { reverse: true })], '/a.mp4', turns).length, 0)
  assert.equal(turnsOnTimeline(clips, '/other.mp4', turns).length, 0)
})

test('the speaker of a stretch is whoever talks most in it', () => {
  assert.equal(speakerOf(turns, 3.5, 4.6), 1)
  assert.equal(speakerOf(turns, 3.9, 5.2), 2)
  assert.equal(speakerOf(turns, 1, 2), 1)
  assert.equal(speakerOf(turns, 12.5, 13), null)
  assert.equal(speakerOf([{ start: 0, end: 2, speaker: 3 }, { start: 2, end: 4, speaker: 2 }], 1, 3), 2, 'a tie goes to the lower number')
})

test('a subtitle is split where the speaker changes, keeps its look, and a short blip does not split it', () => {
  const look = { primary_color: '#123456' }
  const c = cap('c1', [w('1', 'سلام', 3.0, 3.4), w('2', 'خوبی', 3.5, 3.9), w('3', 'ممنون', 4.5, 5.0), w('4', 'عالی', 5.1, 5.6)], { look })
  const out = splitBySpeaker([c], turns)
  assert.deepEqual(out.map((x) => [x.id, x.text, x.speaker]), [['c1_s1', 'سلام خوبی', 1], ['c1_s2', 'ممنون عالی', 2]])
  assert.equal(out[0].start, 3.0)
  assert.equal(out[1].end, 5.6)
  assert.deepEqual(out[1].look, look)
  // one word of speaker 1 inside speaker 2's turn is a mistake in the turns, not a change
  const mixed = [{ start: 0, end: 4.0, speaker: 2 }, { start: 4.0, end: 4.3, speaker: 1 }, { start: 4.3, end: 9, speaker: 2 }]
  const d = cap('d', [w('1', 'یک', 1, 1.4), w('2', 'دو', 4.0, 4.3), w('3', 'سه', 5, 5.4)])
  const kept = splitBySpeaker([d], mixed)
  assert.equal(kept.length, 1)
  assert.equal(kept[0].id, 'd')
  assert.equal(kept[0].speaker, 2)
  // a word nobody talks during follows the word before it; a caption with no words still gets a speaker
  const gap = splitBySpeaker([cap('g', [w('1', 'الف', 1, 1.5), w('2', 'ب', 13, 13.3)])], turns)
  assert.deepEqual(gap.map((x) => x.speaker), [1])
  assert.equal(splitBySpeaker([{ id: 'e', start: 5, end: 6, text: 'x', words: [] }], turns)[0].speaker, 2)
})

test('colouring by speaker sets the subtitle look and putting it back only removes what was set', () => {
  const people = defaultSpeakers([2, 1])
  assert.deepEqual(people.map((p) => p.name), ['Speaker 1', 'Speaker 2'])
  const caps = [cap('a', [w('1', 'x', 1, 2)], { speaker: 1 }), cap('b', [w('2', 'y', 5, 6)], { speaker: 2, look: { primary_color: '#00FF00', font_size: 90 } }), cap('c', [w('3', 'z', 7, 8)])]
  const painted = paintSpeakers(caps, people, true)
  assert.equal(painted[0].look?.primary_color, people[0].color)
  assert.deepEqual(painted[1].look, { primary_color: people[1].color, font_size: 90 })
  assert.equal(painted[2], caps[2])
  const back = paintSpeakers(painted, people, false)
  assert.equal(back[0].look, undefined)
  assert.deepEqual(back[1].look, { font_size: 90 })
  const own = paintSpeakers([cap('k', [w('1', 'x', 1, 2)], { speaker: 1, look: { primary_color: '#00FF00' } })], people, false)
  assert.deepEqual(own[0].look, { primary_color: '#00FF00' }, 'a colour the person chose is not touched')
})

test('removing one person cuts only where they are alone', () => {
  const over = [...turns, { start: 6, end: 7, speaker: 1 }]   // speaker 1 talks over speaker 2 from 6 to 7
  assert.deepEqual(soloRanges(turns, 2, 0), [[4.4, 9]])
  assert.deepEqual(soloRanges(over, 2, 0), [[4.4, 6], [7, 9]])
  assert.deepEqual(soloRanges(turns, 1, 0.1), [[0.1, 3.9], [9.6, 11.9]])
  assert.deepEqual(soloRanges([{ start: 0, end: 0.2, speaker: 1 }], 1), [], 'a stretch too short to cut')
})

test('the picture is cut in the gap between two people', () => {
  assert.deepEqual(changePoints(turns), [4.2, 9.25])
  assert.deepEqual(changePoints([{ start: 0, end: 3, speaker: 1 }, { start: 3.1, end: 3.3, speaker: 2 }, { start: 3.4, end: 8, speaker: 1 }]), [], 'a short interruption is not a change')
})
