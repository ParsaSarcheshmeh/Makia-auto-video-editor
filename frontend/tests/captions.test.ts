import test from 'node:test'
import assert from 'node:assert/strict'
import { addedWords, withWordTimes, chooseOption, captionAt, duplicate, findWord, foldWord, handEdits, merge, retime, setWordText, shift, snapshotOf, splitAfter, splitAtTime, subtitleEdits, withText } from '../src/lib/captions.ts'
import type { Caption } from '../src/types/index.ts'

const cap = (): Caption => ({
  id: 'c1',
  start: 10,
  end: 14,
  text: 'a bb ccc dddd',
  words: [
    { id: 'w1', text: 'a', start: 10, end: 11 },
    { id: 'w2', text: 'bb', start: 11, end: 12, is_important: true },
    { id: 'w3', text: 'ccc', start: 12, end: 13, custom_color: '#ff0000' },
    { id: 'w4', text: 'dddd', start: 13, end: 14, emoji: '🔥' },
  ],
})

test('same word count keeps every timing and flag, only the changed text moves', () => {
  const out = withText(cap(), 'a bx ccc dddd')
  assert.equal(out.words.length, 4)
  assert.deepEqual(out.words.map((w) => [w.start, w.end]), [[10, 11], [11, 12], [12, 13], [13, 14]])
  assert.equal(out.words[1].text, 'bx')
  assert.equal(out.words[1].is_important, true)
  assert.equal(out.words[2].custom_color, '#ff0000')
})

test('a word added in the middle shares the time between its neighbours and the others keep theirs', () => {
  const out = withText(cap(), 'a bb new ccc dddd')
  assert.equal(out.words.length, 5)
  assert.deepEqual(out.words.map((w) => w.text), ['a', 'bb', 'new', 'ccc', 'dddd'])
  assert.equal(out.words[0].start, 10)
  assert.equal(out.words[1].is_important, true)
  assert.equal(out.words[3].custom_color, '#ff0000')
  assert.equal(out.words[3].emoji, undefined)
  assert.equal(out.words[4].emoji, '🔥')
  assert.equal(out.words[4].end, 14)
  for (let i = 1; i < out.words.length; i++) assert.ok(out.words[i].start >= out.words[i - 1].end - 1e-9 && out.words[i].end > out.words[i].start)
  const ids = new Set(out.words.map((w) => w.id))
  assert.equal(ids.size, 5)
})

test('words stay in order and never overlap after an edit', () => {
  const out = withText(cap(), 'a one two three four five dddd')
  for (let i = 1; i < out.words.length; i++) assert.ok(out.words[i].start >= out.words[i - 1].end - 1e-9)
  assert.equal(out.words[out.words.length - 1].end, 14)
})

test('removing every word leaves an empty caption, typing raw text keeps the raw string', () => {
  assert.equal(withText(cap(), '   ').words.length, 0)
  assert.equal(withText(cap(), 'a bb ').text, 'a bb ')
})

test('one word replaced by two shares its time and keeps its flags on the first piece', () => {
  const out = setWordText(cap(), 'w2', 'xx yy')
  assert.equal(out.words.length, 5)
  assert.equal(out.words[1].id, 'w2')
  assert.equal(out.words[1].is_important, true)
  assert.ok(Math.abs(out.words[1].end - out.words[2].start) < 1e-9)
  assert.equal(out.words[2].end, 12)
  assert.equal(out.text, 'a xx yy ccc dddd')
})

test('choosing a doubtful option keeps the punctuation the word already had', () => {
  const c: Caption = { ...cap(), words: [{ id: 'w1', text: 'شور،', start: 10, end: 11 }], text: 'شور،' }
  assert.equal(chooseOption(c, 'w1', 'شوری').words[0].text, 'شوری،')
})

test('retime stretches the words with the caption', () => {
  const out = retime(cap(), 'end', 18)
  assert.equal(out.end, 18)
  assert.equal(out.words[3].end, 18)
  assert.equal(out.words[1].start, 12)
  assert.equal(retime(cap(), 'start', 99).start, 13.9)
})

test('shift never goes before zero', () => {
  const out = shift(cap(), -50)
  assert.equal(out.start, 0)
  assert.equal(out.words[0].start, 0)
})

test('split makes two captions that cover the words once, merge puts them back', () => {
  const parts = splitAfter(cap(), 1)
  assert.ok(parts)
  const [a, b] = parts!
  assert.equal(a.words.length + b.words.length, 4)
  assert.equal(a.end, b.start)
  assert.equal(merge(a, b).words.length, 4)
  assert.equal(splitAfter(cap(), 3), null)
})

test('duplicate lands after the original with its own word ids', () => {
  const copy = duplicate(cap())
  assert.ok(copy.start >= 14)
  assert.notEqual(copy.id, 'c1')
  assert.equal(new Set([...cap().words, ...copy.words].map((w) => w.id)).size, 8)
})

test('the caption on screen stays until the next one starts', () => {
  const list: Caption[] = [{ ...cap() }, { ...cap(), id: 'c2', start: 20, end: 22 }]
  assert.equal(captionAt(list, 14.2)?.id, 'c1')
  assert.equal(captionAt(list, 21)?.id, 'c2')
  assert.equal(captionAt(list, 5), null)
})

test('splitting at the playhead puts the words spoken before it on the left', () => {
  const parts = splitAtTime(cap(), 12.4)
  assert.ok(parts)
  assert.deepEqual(parts![0].words.map((w) => w.text), ['a', 'bb'])
  assert.deepEqual(parts![1].words.map((w) => w.text), ['ccc', 'dddd'])
  assert.equal(parts![0].end, 12.4)
  assert.equal(parts![1].start, 12.4)
  assert.equal(splitAtTime(cap(), 9), null)
  assert.equal(splitAtTime(cap(), 20), null)
})

const word = (id: string, text: string, start: number) => ({ id, text, start, end: start + 0.4 })
const talk = (): Caption[] => [
  { id: 'c1', start: 0, end: 3, text: 'این قضا خوب است', words: [word('a', 'این', 0), word('b', 'قضا', 0.5), word('c', 'خوب', 1), word('d', 'است', 1.5)] },
  { id: 'c2', start: 6, end: 8, text: 'قضای دیگر، قضا', words: [word('e', 'قضای', 6), word('f', 'دیگر،', 6.5), word('g', 'قضا', 7)] },
]

test('words are compared without Arabic letters, half-spaces and punctuation', () => {
  assert.equal(foldWord('«قضا،»'), foldWord('قضا'))
  assert.equal(foldWord('كتاب'), foldWord('کتاب'))
  assert.equal(foldWord('می‌کنم'), foldWord('میکنم'))
})

test('a word is found by its spelling when the times in the report have moved', () => {
  // the report says 9.2 s, but the subtitles were cut and the word now sits at 0.5 s
  const hit = findWord(talk(), 9.2, ['قضا'], 1)
  assert.deepEqual(hit && [hit.ci, hit.wi, hit.matched], [0, 1, true])
  // without the index, the spelled-alike word nearest in time wins
  const near = findWord(talk(), 7.1, ['قضا'])
  assert.deepEqual(near && [near.ci, near.wi], [1, 2])
})

test('a word that is not there falls back to the word at that time, marked as not matched', () => {
  const hit = findWord(talk(), 1.1, ['نامی-که-نیست'])
  assert.deepEqual(hit && [hit.ci, hit.wi, hit.matched], [0, 2, false])
  assert.equal(findWord(talk(), 30, ['نامی-که-نیست']), null)
})

test('only a hand fix is a wording fix: a new transcription under the same ids is not', () => {
  const snap = (texts: [string, string, number][]) => snapshotOf(texts.map(([id, text, start]) => ({ id, text, start, end: start + 1, words: [] })))
  const before = snap([['c1', 'یک دو', 0], ['c2', 'سه چهار', 2], ['c3', 'پنج', 4]])
  const typed = [{ id: 'c1', start: 0, end: 1, text: 'یک سه', words: [] }, { id: 'c2', start: 2, end: 3, text: 'سه چهار', words: [] }, { id: 'c3', start: 4, end: 5, text: 'پنج', words: [] }]
  assert.deepEqual(handEdits(before, typed), [{ before: 'یک دو', after: 'یک سه' }])
  // the same ids, different text AND different times: a new transcription
  const again = [{ id: 'c1', start: 0.4, end: 1.6, text: 'الف ب', words: [] }, { id: 'c2', start: 2.5, end: 3.5, text: 'ج د', words: [] }, { id: 'c3', start: 4, end: 5, text: 'ه', words: [] }]
  assert.deepEqual(handEdits(before, again), [{ before: 'پنج', after: 'ه' }])
  // many subtitles changing at once is never a hand fix
  const bulk = ['c1', 'c2', 'c3', 'c4'].map((id, i) => ({ id, start: i * 2, end: i * 2 + 1, text: `x${i}`, words: [] }))
  assert.deepEqual(handEdits(snapshotOf(bulk.map((c) => ({ ...c, text: `y${c.id}` }))), bulk), [])
})

test('an edit in two places keeps the time of every word that is still there', () => {
  const out = withText(cap(), 'new a bb xx dddd')
  assert.deepEqual(out.words.map((w) => w.text), ['new', 'a', 'bb', 'xx', 'dddd'])
  const dddd = out.words[4]
  assert.deepEqual([dddd.start, dddd.end, dddd.emoji], [13, 14, '🔥'])
  assert.deepEqual([out.words[3].start, out.words[3].end, out.words[3].custom_color], [12, 13, '#ff0000'])     // «ccc» re-spelled, same time and colour
  assert.equal(out.words[2].is_important, true)
  for (let i = 1; i < out.words.length; i++) assert.ok(out.words[i].start >= out.words[i - 1].end - 1e-9 && out.words[i].end > out.words[i].start)
})

test('removing a word leaves the others exactly where they were', () => {
  const out = withText(cap(), 'a ccc dddd')
  assert.deepEqual(out.words.map((w) => [w.text, w.start, w.end]), [['a', 10, 11], ['ccc', 12, 13], ['dddd', 13, 14]])
})

test('typed-in words are told from the ones that were there, and take the times that listening found', () => {
  const before = snapshotOf([cap()])
  const edited = withText(cap(), 'a bb new ccc dddd')
  const found = addedWords(before, [edited])
  assert.equal(found.length, 1)
  assert.deepEqual(found[0].ids, [edited.words[2].id])
  assert.equal(addedWords(before, [{ ...edited, start: 11 }]).length, 0)          // it moved: not typing
  const placed = withWordTimes(edited, [{ id: edited.words[2].id, start: 11.9, end: 12.2 }, { id: 'w4', start: 13, end: 14.4 }])
  assert.deepEqual([placed.words[2].start, placed.words[2].end], [11.9, 12.2])
  assert.equal(placed.end, 14.4)                                                  // the caption grows with its last word
})

test('subtitle edits made by hand are told apart: re-worded, added, deleted, split, joined', () => {
  const mk = (id: string, text: string, start: number): Caption => ({ id, start, end: start + 2, text, words: text.split(' ').map((t, i) => ({ id: `${id}w${i}`, text: t, start: start + i * 0.1, end: start + i * 0.1 + 0.1 })) })
  const list = [mk('a', 'سلام دوستان', 0), mk('b', 'قضا خوبه', 2), mk('c', 'خب اِ', 4), mk('d', 'تمام شد', 6)]
  const base = snapshotOf(list)
  assert.deepEqual(subtitleEdits(base, list), [])
  const reworded = list.map((c) => (c.id === 'b' ? { ...c, text: 'غذا خوبه' } : c))
  assert.deepEqual(subtitleEdits(base, reworded), [{ kind: 'change', before: 'قضا خوبه', after: 'غذا خوبه', prev: 'سلام دوستان', next: 'خب اِ' }])
  const removed = list.filter((c) => c.id !== 'c')
  assert.deepEqual(subtitleEdits(base, removed), [{ kind: 'delete', before: 'خب اِ', after: '', prev: 'قضا خوبه', next: 'تمام شد' }])
  assert.deepEqual(subtitleEdits(base, removed, { deletions: false }), [], 'a subtitle that went with a cut is not a deletion')
  const added = [...list, mk('e', 'خداحافظ', 8)]
  assert.deepEqual(subtitleEdits(base, added), [{ kind: 'add', before: '', after: 'خداحافظ', prev: 'تمام شد', next: '' }])
  const split = [list[0], mk('b1', 'قضا', 2), mk('b2', 'خوبه', 3), list[2], list[3]]
  assert.deepEqual(subtitleEdits(base, split), [{ kind: 'split', before: 'قضا خوبه', after: 'قضا | خوبه', prev: 'سلام دوستان', next: 'خب اِ' }])
  const joined = [list[0], mk('bc', 'قضا خوبه خب اِ', 2), list[3]]
  assert.deepEqual(subtitleEdits(base, joined), [{ kind: 'merge', before: 'قضا خوبه | خب اِ', after: 'قضا خوبه خب اِ', prev: 'سلام دوستان', next: 'تمام شد' }])
  // A new transcription changes everything at once, and moves the times: that is not the user's hand.
  assert.deepEqual(subtitleEdits(base, list.map((c) => ({ ...c, text: c.text + ' x' }))), [])
  assert.deepEqual(subtitleEdits(base, list.map((c) => (c.id === 'b' ? { ...c, text: 'x', start: 2.5 } : c))), [])
})
