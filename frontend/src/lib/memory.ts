import { getJSON, postJSON } from './api'

/** Client for /api/memory: what the studio has learned from the user's wording fixes (backend/learn.py). */

export interface Correction {
  id: string
  wrong: string
  right: string
  count: number
  source: 'edit' | 'manual'
  pinned: boolean
  enabled: boolean
  /** Also used on the word with an ending (ها, ی, ...): «قضا» fixes «قضاهایی» too. */
  inflect: boolean
  last: number
  /** Seen once and not pinned: only used where the surrounding words are the same. */
  learning: boolean
  /** The judge's verdict: used everywhere, only next to the words it was made beside, wherever the AI model agrees (`verify`), or not at all (`note` says why). */
  scope?: 'anywhere' | 'context' | 'verify' | 'held'
  note?: string
}

export interface MemoryState {
  corrections: Correction[]
  prefs: Record<string, number | string | boolean>
}

export const getMemory = () => getJSON<MemoryState>('/api/memory')
export const learnEdit = (before: string, after: string) => postJSON<{ learned: Correction[] }>('/api/memory/learn', { before, after })
export const addCorrection = (wrong: string, right: string) => postJSON<Correction>('/api/memory/corrections', { wrong, right })
export const savePrefs = (settings: Record<string, number | string | boolean>) => postJSON('/api/memory/prefs', { settings })

async function send<T>(method: 'PUT' | 'DELETE', url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : res.statusText || 'Request failed')
  return data as T
}
export const updateCorrection = (id: string, changes: Partial<Pick<Correction, 'enabled' | 'pinned' | 'inflect' | 'wrong' | 'right'>>) => send<Correction>('PUT', `/api/memory/corrections/${id}`, changes)
export const deleteCorrection = (id: string) => send<{ ok: boolean }>('DELETE', `/api/memory/corrections/${id}`)

export interface PlacedWords {
  /** Words whose time changed: the new ones that were heard, and neighbours that gave way to them. */
  words: { id: string; start: number; end: number; heard: boolean }[]
  heard: number
  remembered: number
}
/** Find words the user added to a subtitle in the sound of `video_path` (times in that file's seconds) and remember them. */
export const placeWords = (video_path: string, words: { id: string; text: string; start: number; end: number }[], new_ids: string[]) =>
  postJSON<PlacedWords>('/api/memory/place', { video_path, words, new_ids })

/** One hand-made subtitle edit in the notebook (backend/subtitle_notes.py): what changed and, once the model has read it, why. */
export interface SubtitleNote {
  id: string
  at: number
  kind: 'add' | 'delete' | 'change' | 'split' | 'merge'
  before: string
  after: string
  video: string
  why: string
  category: string
  lesson: string
  reviewed: boolean
  folded: boolean
}
/** An instruction for future subtitles, drawn from `support` edits. */
export interface SubtitleRule {
  id: string
  text: string
  support: number
  on: boolean
}
export interface SubtitleNotebook {
  rules: SubtitleRule[]
  notes: SubtitleNote[]
  /** Edits the model has not explained yet. */
  waiting: number
  /** Explained edits not folded into the rules yet, and how many it takes for the rules to be rewritten. */
  unfolded: number
  compact_at: number
}
export const noteSubtitleEdit = (edit: { kind: string; before: string; after: string; prev: string; next: string; video: string }) =>
  postJSON<{ note: SubtitleNote | null }>('/api/memory/subtitle-edit', edit)
export const getNotebook = () => getJSON<SubtitleNotebook>('/api/memory/notes')
export const reviewNotebook = () => postJSON<{ waiting: number; started: boolean }>('/api/memory/notes/review', {})
export const setSubtitleRule = (id: string, on: boolean) => send<{ ok: boolean }>('PUT', `/api/memory/notes/rules/${id}`, { on })
export const forgetNotebookItem = (id: string) => send<{ ok: boolean }>('DELETE', `/api/memory/notes/${id}`)
