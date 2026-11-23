import type { Caption, Word } from '../types'

/**
 * Pure helpers for editing subtitles by hand. Nothing here touches React or the network, so each one
 * can be checked on its own (frontend/tests/captions.test.ts).
 *
 * The rule they all keep: a caption's `words` always match its `text`, and every word keeps its own
 * timing and flags (highlight, colour, emoji) unless the edit is about that very word.
 */

export const MIN_SPAN = 0.1
const TAIL = /[.,،؛:!؟?…]+$/

let counter = 0
/** A word id that cannot clash with the ones the transcriber made. */
const freshId = (capId: string) => `${capId}_e${(counter++).toString(36)}${Date.now().toString(36).slice(-3)}`

export const splitWords = (text: string): string[] => text.trim().split(/\s+/).filter(Boolean)
const joinWords = (words: Word[]) => words.map((w) => w.text).join(' ')

/**
 * Give the caption new text without losing timing. Every word that is still there keeps its own time and flags, wherever in
 * the caption the edit was made and however many places were edited at once (the old and new words are matched as the longest
 * run of words they share, in order). A run of changed words takes the time of the words it replaces, each word a share by its
 * length; when it replaces the same number of words they are simply re-spelled, flags and times kept. Words added where
 * nothing was removed sit in the gap between their neighbours, and when the neighbours touch, the nearest one on each side
 * gives up part of its time. Words made here are marked `placed: false` until `placeByEar` finds them in the sound.
 */
export function withText(cap: Caption, text: string): Caption {
  const next = splitWords(text)
  const old = cap.words
  if (next.length === 0) return { ...cap, text, words: [] }
  if (old.length === 0) {
    const span = Math.max(MIN_SPAN, cap.end - cap.start)
    return { ...cap, text, words: spread(cap.id, next, cap.start, cap.start + span) }
  }
  const pairs = sharedWords(old.map((w) => w.text), next)
  const words: Word[] = []
  let oi = 0
  let ni = 0
  for (const [po, pn] of [...pairs, [old.length, next.length] as [number, number]]) {
    const gone = old.slice(oi, po)
    const come = next.slice(ni, pn)
    if (come.length > 0) {
      if (gone.length === come.length) words.push(...gone.map((w, k) => ({ ...w, text: come[k] })))
      else if (gone.length > 0) words.push(...spread(cap.id, come, gone[0].start, gone[gone.length - 1].end))
      else {
        const before = words.length > 0 ? words[words.length - 1] : null
        const after = po < old.length ? old[po] : null
        const from = before ? before.end : cap.start
        const to = Math.max(from, after ? after.start : cap.end)
        const made = spread(cap.id, come, from, to)
        if (to - from < come.length * 0.12 && (before || after)) {
          // No room between the neighbours: the nearest unchanged word on each side gives up some of its time.
          const group = [...(before ? [before] : []), ...made, ...(after ? [after] : [])]
          const placed = place(group, before ? before.start : from, after ? after.end : to)
          if (before) words.pop()
          words.push(...placed.slice(0, placed.length - (after ? 1 : 0)))
          if (after) {
            words.push(placed[placed.length - 1])
            oi = po + 1
            ni = pn + 1
            continue
          }
        } else words.push(...made)
      }
    }
    if (po < old.length) words.push(old[po])
    oi = po + 1
    ni = pn + 1
  }
  return { ...cap, text, words }
}

/** Index pairs `[i in a, j in b]` of the longest run of equal words the two lists share, in order. */
function sharedWords(a: string[], b: string[]): [number, number][] {
  const n = a.length
  const m = b.length
  const len: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) len[i][j] = a[i] === b[j] ? len[i + 1][j + 1] + 1 : Math.max(len[i + 1][j], len[i][j + 1])
  const out: [number, number][] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (a[i] === b[j]) out.push([i++, j++])
    else if (len[i + 1][j] >= len[i][j + 1]) i++
    else j++
  }
  return out
}

/** The same words, re-timed one after another between two times, each taking a share by its length. */
function place(words: Word[], from: number, to: number): Word[] {
  const weights = words.map((w) => Math.max(1, w.text.length))
  const total = weights.reduce((a, b) => a + b, 0)
  let at = from
  return words.map((w, i) => {
    const end = i === words.length - 1 ? to : at + ((to - from) * weights[i]) / total
    const out = { ...w, start: at, end }
    at = end
    return out
  })
}

/** Words placed one after another between two times, each taking a share of the time by its length. */
function spread(capId: string, texts: string[], from: number, to: number): Word[] {
  if (texts.length === 0) return []
  const weights = texts.map((t) => Math.max(1, t.length))
  const total = weights.reduce((a, b) => a + b, 0)
  let at = from
  return texts.map((t, i) => {
    const end = i === texts.length - 1 ? to : at + ((to - from) * weights[i]) / total
    const word: Word = { id: freshId(capId), text: t, start: at, end }
    at = end
    return word
  })
}

/** Replace one word's text. A text with spaces becomes several words that share the original word's time. */
export function setWordText(cap: Caption, wordId: string, text: string): Caption {
  const i = cap.words.findIndex((w) => w.id === wordId)
  if (i < 0) return cap
  const parts = splitWords(text)
  const w = cap.words[i]
  let words: Word[]
  if (parts.length === 0) words = cap.words.filter((x) => x.id !== wordId)
  else if (parts.length === 1) words = cap.words.map((x) => (x.id === wordId ? { ...x, text: parts[0] } : x))
  else {
    const pieces = spread(cap.id, parts, w.start, w.end).map((p, k) => (k === 0 ? { ...p, id: w.id, is_important: w.is_important, custom_color: w.custom_color, emoji: w.emoji } : p))
    words = [...cap.words.slice(0, i), ...pieces, ...cap.words.slice(i + 1)]
  }
  return { ...cap, text: joinWords(words), words }
}

/** Put a doubtful-word option in place of the current word, keeping the punctuation the word already ends with. */
export function chooseOption(cap: Caption, wordId: string, option: string): Caption {
  const w = cap.words.find((x) => x.id === wordId)
  if (!w) return cap
  const tail = w.text.match(TAIL)?.[0] ?? ''
  return setWordText(cap, wordId, option.replace(TAIL, '') + tail)
}

/** Move the start or the end; the words stretch with the caption so the timing inside it stays in proportion. */
export function retime(cap: Caption, field: 'start' | 'end', value: number): Caption {
  if (!Number.isFinite(value)) return cap
  let { start, end } = cap
  if (field === 'start') start = Math.max(0, Math.min(value, cap.end - MIN_SPAN))
  else end = Math.max(value, cap.start + MIN_SPAN)
  const oldSpan = Math.max(0.001, cap.end - cap.start)
  const newSpan = Math.max(0.001, end - start)
  const words = cap.words.map((w) => ({
    ...w,
    start: start + ((w.start - cap.start) / oldSpan) * newSpan,
    end: start + ((w.end - cap.start) / oldSpan) * newSpan,
  }))
  return { ...cap, start, end, words }
}

/** Slide the whole caption (words included) by `delta` seconds, not before 0. */
export function shift(cap: Caption, delta: number): Caption {
  const d = Math.max(-cap.start, delta)
  return { ...cap, start: cap.start + d, end: cap.end + d, words: cap.words.map((w) => ({ ...w, start: w.start + d, end: w.end + d })) }
}

/**
 * Two captions: the words up to and including `index`, and the rest. Null when either half would be empty.
 * The cut falls between the two words, or at `cutAt` when given and inside that gap's neighbours.
 */
export function splitAfter(cap: Caption, index: number, cutAt?: number): [Caption, Caption] | null {
  if (index < 0 || index >= cap.words.length - 1) return null
  const left = cap.words.slice(0, index + 1)
  const right = cap.words.slice(index + 1)
  const middle = (left[left.length - 1].end + right[0].start) / 2
  const cut = cutAt !== undefined && cutAt > left[left.length - 1].start && cutAt < right[0].end ? cutAt : middle
  return [
    { ...cap, id: `${cap.id}_a`, end: cut, text: joinWords(left), words: left, original: undefined },
    { ...cap, id: `${cap.id}_b`, start: cut, text: joinWords(right), words: right, original: undefined },
  ]
}

/** Split where the playhead is: words whose middle is before `t` stay on the left. Null when that leaves a half empty. */
export function splitAtTime(cap: Caption, t: number): [Caption, Caption] | null {
  const before = cap.words.filter((w) => (w.start + w.end) / 2 <= t).length
  return splitAfter(cap, before - 1, t)
}

/** One caption from two neighbours. The first one's id and look win. */
export function merge(a: Caption, b: Caption): Caption {
  return { ...a, end: b.end, text: `${a.text} ${b.text}`.trim(), words: [...a.words, ...b.words], original: undefined }
}

/** A copy that starts right after the original and lasts as long. */
export function duplicate(cap: Caption): Caption {
  const span = cap.end - cap.start
  const copy = shift(cap, span + 0.05)
  const id = `${cap.id}_c${(counter++).toString(36)}`
  return { ...copy, id, words: copy.words.map((w, i) => ({ ...w, id: `${id}_w${i + 1}` })) }
}

/** The caption on screen at `t` (a caption stays until the next one starts, up to a short tail). */
export function captionAt(captions: Caption[], t: number): Caption | null {
  for (let i = 0; i < captions.length; i++) {
    const next = i + 1 < captions.length ? captions[i + 1].start : captions[i].end + 0.45
    if (t >= captions[i].start && t < next) return captions[i]
  }
  return null
}

/** Whether two looks are the same style (key order does not matter). */
export function sameLook(a: Caption['look'], b: Caption['look']): boolean {
  const x = a ?? {}
  const y = b ?? {}
  const keys = new Set([...Object.keys(x), ...Object.keys(y)])
  for (const k of keys) if ((x as Record<string, unknown>)[k] !== (y as Record<string, unknown>)[k]) return false
  return true
}

const FOLD: Record<string, string> = { ي: 'ی', ى: 'ی', ك: 'ک', ۀ: 'ه', ة: 'ه', أ: 'ا', إ: 'ا', ٱ: 'ا' }
/** A word as it is compared: Arabic letters made Persian, marks, half-spaces and edge punctuation dropped, lower case. */
export function foldWord(text: string): string {
  return text
    .normalize('NFKC')
    .replace(/[ً-ٰـۖ-ۭ‌‍‎‏]/g, '')
    .replace(/[يىكۀةأإٱ]/g, (ch) => FOLD[ch] ?? ch)
    .replace(/^[\s"'«»()[\]{}<>.,،؛:!؟?…\-–—]+|[\s"'«»()[\]{}<>.,،؛:!؟?…\-–—]+$/g, '')
    .toLowerCase()
}

export interface WordHit {
  ci: number
  wi: number
  /** Whether the word found has one of the wanted spellings (otherwise it is only the word that sits at that time). */
  matched: boolean
}

/**
 * Find a word on the timeline. Times in a report belong to the file as it was transcribed, while the subtitles on the timeline may
 * have moved since (a cut, a trimmed start), so the time alone cannot be trusted. The word is looked for by its spelling: among
 * the words spelled like one of `wanted`, the one that is the `index`-th word overall (when that is given and still fits), else
 * the one closest in time to `t`. When no word is spelled like that, the word that starts within 0.35 s of `t` is returned with
 * `matched: false`; null when there is none either.
 */
export function findWord(captions: Caption[], t: number, wanted: string[], index?: number): WordHit | null {
  const keys = new Set(wanted.map(foldWord).filter(Boolean))
  let flat = 0
  let best: (WordHit & { d: number }) | null = null
  let near: (WordHit & { d: number }) | null = null
  let byIndex: WordHit | null = null
  for (let ci = 0; ci < captions.length; ci++) {
    const words = captions[ci].words
    for (let wi = 0; wi < words.length; wi++) {
      const d = Math.abs(words[wi].start - t)
      const matched = keys.has(foldWord(words[wi].text))
      if (matched && (!best || d < best.d)) best = { ci, wi, matched, d }
      if (!matched && d < 0.35 && (!near || d < near.d)) near = { ci, wi, matched, d }
      if (matched && flat === index) byIndex = { ci, wi, matched }
      flat++
    }
  }
  const pick: WordHit | null = byIndex || best || near
  return pick ? { ci: pick.ci, wi: pick.wi, matched: pick.matched } : null
}

export interface CaptionSnapshot {
  text: string
  start: number
  end: number
  /** The ids of the words it had, so words typed in later can be told from the ones that were there. */
  words: string[]
}

/** What each subtitle said and when, to compare with later (see `handEdits`). */
export const snapshotOf = (captions: Caption[]): Map<string, CaptionSnapshot> => new Map(captions.map((c) => [c.id, { text: c.text, start: c.start, end: c.end, words: c.words.map((w) => w.id) }]))

/**
 * The subtitles the user fixed by hand since `before`: same id, same time on the timeline, different text. A new transcription or a
 * translation also changes text under the same ids, but it moves the times with it and changes many subtitles at once, so those are not
 * wording fixes: nothing is returned when more than `limit` subtitles changed in one go, or when the time moved.
 */
export function handEdits(before: Map<string, CaptionSnapshot>, captions: Caption[], limit = 3): { before: string; after: string }[] {
  const out: { before: string; after: string }[] = []
  for (const c of captions) {
    const was = before.get(c.id)
    if (!was || was.text === c.text) continue
    if (Math.abs(was.start - c.start) > 0.05 || Math.abs(was.end - c.end) > 0.05) continue
    out.push({ before: was.text, after: c.text })
  }
  return out.length > limit ? [] : out
}

export interface SubtitleEdit {
  kind: 'add' | 'delete' | 'change' | 'split' | 'merge'
  /** The text before and after ('' for a subtitle that did not exist / is gone; the pieces of a split or merge joined by ' | '). */
  before: string
  after: string
  /** The subtitles on either side, so the reason for the edit can be worked out later. */
  prev: string
  next: string
}

const squash = (s: string) => s.replace(/\s+/g, ' ').trim()

/**
 * Every subtitle the user added, deleted or re-worded since `before`, for the notebook that keeps the reasons (backend/subtitle_notes.py).
 * Subtitles that vanish and appear together with the same words are one split or one merge, not deletions and additions. As in
 * `handEdits`, a re-worded subtitle must not have moved, and more than `limit` edits at once is the work of a tool (a new transcription,
 * a translation, a cut that took subtitles with it), not of a hand: nothing is returned. `deletions` false leaves deletions out, for the
 * moment a cut was made.
 */
export function subtitleEdits(before: Map<string, CaptionSnapshot>, captions: Caption[], opts: { limit?: number; deletions?: boolean } = {}): SubtitleEdit[] {
  const { limit = 3, deletions = true } = opts
  const was = [...before.entries()]
  const now = new Map(captions.map((c, i) => [c.id, i]))
  const around = (i: number, list: { text: string }[]) => ({ prev: list[i - 1]?.text ?? '', next: list[i + 1]?.text ?? '' })
  const out: SubtitleEdit[] = []
  let moved = 0
  captions.forEach((c, i) => {
    const old = before.get(c.id)
    if (!old || old.text === c.text) return
    if (Math.abs(old.start - c.start) > 0.05 || Math.abs(old.end - c.end) > 0.05) return void moved++
    out.push({ kind: 'change', before: old.text, after: c.text, ...around(i, captions) })
  })
  const gone = was.map(([id, snap], i) => ({ id, snap, i })).filter((x) => !now.has(x.id))
  const fresh = captions.map((c, i) => ({ c, i })).filter((x) => !before.has(x.c.id))
  const goneText = squash(gone.map((x) => x.snap.text).join(' '))
  const freshText = squash(fresh.map((x) => x.c.text).join(' '))
  if (gone.length > 0 && fresh.length > 0 && goneText === freshText && gone.length !== fresh.length && (gone.length === 1 || fresh.length === 1)) {
    const first = fresh[0].i
    const last = fresh[fresh.length - 1].i
    out.push({ kind: gone.length === 1 ? 'split' : 'merge', before: gone.map((x) => x.snap.text).join(' | '), after: fresh.map((x) => x.c.text).join(' | '),
               prev: captions[first - 1]?.text ?? '', next: captions[last + 1]?.text ?? '' })
  } else {
    const list = was.map(([, snap]) => snap)
    if (deletions) for (const x of gone) out.push({ kind: 'delete', before: x.snap.text, after: '', ...around(x.i, list) })
    for (const x of fresh) out.push({ kind: 'add', before: '', after: x.c.text, ...around(x.i, captions) })
  }
  return out.length + moved > limit ? [] : out
}

/**
 * The subtitles the user typed new words into since `before`, with the ids of those words. Same rule as `handEdits`: the subtitle
 * must not have moved, and a change that touches many subtitles at once is a new transcription, not typing.
 */
export function addedWords(before: Map<string, CaptionSnapshot>, captions: Caption[], limit = 3): { caption: Caption; ids: string[] }[] {
  const out: { caption: Caption; ids: string[] }[] = []
  let changed = 0
  for (const c of captions) {
    const was = before.get(c.id)
    if (!was || was.text === c.text) continue
    changed++
    if (Math.abs(was.start - c.start) > 0.05 || Math.abs(was.end - c.end) > 0.05) continue
    const had = new Set(was.words)
    const ids = c.words.filter((w) => !had.has(w.id)).map((w) => w.id)
    if (ids.length > 0 && c.words.length > was.words.length) out.push({ caption: c, ids })
  }
  return changed > limit ? [] : out
}

/** New times for some of a caption's words (from listening again); the caption grows when a word now reaches past its edge. */
export function withWordTimes(cap: Caption, times: { id: string; start: number; end: number }[]): Caption {
  const by = new Map(times.map((t) => [t.id, t]))
  const words = cap.words.map((w) => (by.has(w.id) ? { ...w, start: by.get(w.id)!.start, end: by.get(w.id)!.end } : w))
  if (words.length === 0) return cap
  return { ...cap, words, start: Math.min(cap.start, words[0].start), end: Math.max(cap.end, words[words.length - 1].end) }
}
