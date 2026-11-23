import { useCallback, useEffect, useRef, useState } from 'react'
import type { Caption, CaptionLook } from '../types'
import { getJSON, postJSON, runTask } from './api'

/** Client for /api/manual/*: accurate subtitles, subtitle looks and pictures described in words. */

export interface ManualStatus {
  brain: { ok: boolean; label?: string; reason?: string }
  image: { ok: boolean; label?: string; reason?: string }
  fonts: string[]
  animations: string[]
  styles: string[]
  accurate_subtitles: boolean
  persian_whisper: boolean
}

export interface DoubtfulWord {
  id: string
  caption_id: string
  word_id: string
  t: number
  text: string
  options: string[]
  probs: number[]
}

export interface FixedWord {
  id: string
  caption_id: string
  word_id: string
  t: number
  before: string
  after: string
  p: number
  heard_by: string[]
}

export interface SubtitlesResult {
  captions: Caption[]
  doubtful: DoubtfulWord[]
  fixed: FixedWord[]
  topic: string
  terms: string[]
  sources: string[]
  stats: { words?: number; contested?: number; changed?: number; unsure?: number }
  language: string
}

export interface LookVariant {
  name: string
  look: CaptionLook
  notes: string[]
  preview_url: string
  readability: { waiting: number; spoken: number }
  checks: Record<string, number>
  match: number | null
  score: number
}

export interface LookResult {
  variants: LookVariant[]
  engine: 'ai' | 'rules'
  backdrop: number
  moment: number
  asked: string[]
}

export interface PictureVariant {
  path: string
  url: string
  prompt: string
  seed: number
  score: number
  answers: Record<string, number>
  failed: string[]
  passed: boolean
  judged: boolean
  attempt: number
  model: string
  width: number
  height: number
}

export interface PictureResult {
  prompt: string
  engine: 'ai' | 'plain'
  judged: boolean
  variants: PictureVariant[]
}

export interface SavedLook {
  id: string
  name: string
  look: CaptionLook
  created: number
}

export const getStatus = () => getJSON<ManualStatus>('/api/manual/status')
export const getSavedLooks = () => getJSON<SavedLook[]>('/api/manual/looks')
export const saveLook = (name: string, look: CaptionLook) => postJSON<SavedLook>('/api/manual/looks', { name, look })
export const deleteSavedLook = async (id: string) => {
  const res = await fetch(`/api/manual/looks/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!res.ok) throw new Error('Could not delete the look')
}

export interface LookPreviewBody {
  video_path: string
  caption: Caption
  preset: unknown
  look: CaptionLook
  at?: number
}
export const previewLook = (body: LookPreviewBody) => postJSON<{ url: string; look: CaptionLook }>('/api/manual/look/preview', body)

export interface TaskState {
  running: boolean
  percent: number
  message: string
  error: string
}

/**
 * Run one manual task at a time and expose its progress. `run` resolves with the task's result, or null
 * after setting `error`. A second `run` while one is going is ignored, so a double click cannot start two.
 */
export function useManualTask<T>() {
  const [state, setState] = useState<TaskState>({ running: false, percent: 0, message: '', error: '' })
  const busy = useRef(false)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  const run = useCallback(async (url: string, body: Record<string, unknown>): Promise<T | null> => {
    if (busy.current) return null
    busy.current = true
    const set = (patch: Partial<TaskState>) => alive.current && setState((s) => ({ ...s, ...patch }))
    set({ running: true, percent: 1, message: 'starting', error: '' })
    try {
      const done = await runTask(url, body, (p) => set({ percent: p.percent ?? 0, message: p.message || p.stage || '' }))
      set({ running: false, percent: 100, message: '' })
      return (done as unknown as { result: T }).result
    } catch (e) {
      set({ running: false, percent: 0, message: '', error: e instanceof Error ? e.message : 'Failed' })
      return null
    } finally {
      busy.current = false
    }
  }, [])
  const clearError = useCallback(() => setState((s) => ({ ...s, error: '' })), [])
  return { ...state, run, clearError }
}


// ── text to speech ──
export interface SpeechVoice {
  id: string
  name: string
  language: string
  size_mb: number
  installed: boolean
  download: { state: string; percent: number; error: string } | null
}
export interface SpeechStatus {
  engine: boolean
  voices: SpeechVoice[]
  max_chars: number
}
export interface SpokenLine {
  path: string
  url: string
  name: string
  duration: number
}

export const speechStatus = () => getJSON<SpeechStatus>('/api/manual/speech')
export const speechInstall = (voice: string) => postJSON('/api/manual/speech/install', { voice })
export const speechSay = (text: string, voice: string, speed: number) => postJSON<SpokenLine>('/api/manual/speech/say', { text, voice, speed, volume: 1 })
