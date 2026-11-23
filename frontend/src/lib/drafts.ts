import { getJSON, postJSON } from './api'

/** Client for /api/drafts: named saves of a project, kept on the computer (backend/drafts.py). */

export interface DraftMeta {
  id: string
  name: string
  video_path: string
  created: number
  updated: number
  duration: number
  summary: { clips: number; subtitles: number; pictures: number; titles: number; sounds: number }
}

export interface Draft extends DraftMeta {
  project: Record<string, unknown>
  /** Files the draft needs that are no longer on the computer. */
  missing: string[]
}

export const listDrafts = () => getJSON<DraftMeta[]>('/api/drafts')
export const getDraft = (id: string) => getJSON<Draft>(`/api/drafts/${id}`)
export const createDraft = (body: { name?: string; video_path: string; project: unknown; duration: number }) => postJSON<DraftMeta>('/api/drafts', body)

async function send<T>(method: 'PUT' | 'DELETE', url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : res.statusText || 'Request failed')
  return data as T
}
export const updateDraft = (id: string, body: { name?: string; video_path?: string; project?: unknown; duration?: number }) => send<DraftMeta>('PUT', `/api/drafts/${id}`, body)
export const deleteDraft = (id: string) => send<{ ok: boolean }>('DELETE', `/api/drafts/${id}`)
