import type { ProgressState } from '../types'

/** POST JSON and return the parsed body; throws with the server's `detail`. */
export async function postJSON<T = any>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(errorText(data, res.statusText))
  return data as T
}

export async function getJSON<T = any>(url: string): Promise<T> {
  const res = await fetch(url)
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(errorText(data, res.statusText))
  return data as T
}

export function errorText(data: any, fallback: string): string {
  const d = data?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((x) => x?.msg || String(x)).join('; ')
  return fallback || 'Request failed'
}

/** Upload one file to /api/upload and return its server path. */
export async function uploadFile(file: File | Blob, name?: string): Promise<{ file_path: string; file_name: string }> {
  const body = new FormData()
  body.append('file', file, name || (file instanceof File ? file.name : 'upload.bin'))
  const res = await fetch('/api/upload', { method: 'POST', body })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(errorText(data, 'Upload failed'))
  return data
}

/**
 * The address of a file's bytes. A file written again under the same name needs a `version` (every render of a video is
 * `<name>_edit.mp4`): with the same address the player keeps showing the first copy it loaded, and the browser's cache can hand
 * the old bytes back, so the picture on screen is not the file on disk. The server ignores the extra `v`.
 */
export const streamUrl = (path: string, version?: string | number) => `/api/media/stream?path=${encodeURIComponent(path)}${version === undefined ? '' : `&v=${version}`}`

/**
 * Start a background task (the endpoint takes a task_id) and resolve with its
 * final progress message, streaming intermediate ones to `onProgress`.
 */
export function runTask(
  url: string,
  body: Record<string, unknown>,
  onProgress?: (p: ProgressState) => void,
): Promise<ProgressState> {
  const taskId = `task_${Math.random().toString(36).slice(2, 10)}`
  return new Promise((resolve, reject) => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/progress/${taskId}`)
    let done = false
    ws.onmessage = (event) => {
      try {
        const data: ProgressState = JSON.parse(event.data)
        onProgress?.(data)
        if (data.done || data.error) {
          done = true
          ws.close()
          if (data.error) reject(new Error(data.error))
          else resolve(data)
        }
      } catch {
        /* ignore malformed frames */
      }
    }
    ws.onclose = () => {
      if (!done) reject(new Error('Lost connection to the server'))
    }
    ws.onopen = () => {
      postJSON(url, { ...body, task_id: taskId }).catch((err) => {
        done = true
        ws.close()
        reject(err)
      })
    }
  })
}
