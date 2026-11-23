import type { Clip } from '../types'
import { DEFAULT_TRANSFORM } from '../types'
import { clipId } from './clips'
import { postJSON, streamUrl, uploadFile } from './api'

/** A file in the project's media list: something that can be dragged onto the timeline. */
export interface MediaItem {
  id: string
  path: string
  url: string
  name: string
  kind: 'video' | 'image' | 'audio'
  /** Seconds (0 for a picture). */
  duration: number
  hasAudio: boolean
  width: number
  height: number
}

const IMAGE = /\.(png|jpe?g|webp|gif|bmp)$/i
const AUDIO = /\.(mp3|wav|aac|flac|ogg|m4a|opus)$/i

/** Read a file the server can reach and describe it. */
export async function describeMedia(path: string): Promise<MediaItem> {
  const info = await postJSON<{ path: string; name: string; duration: number; has_audio: boolean; has_video: boolean; width: number; height: number }>('/api/media/info', { path })
  const kind: MediaItem['kind'] = IMAGE.test(info.name) ? 'image' : !info.has_video || AUDIO.test(info.name) ? 'audio' : 'video'
  return { id: `media_${info.path}`, path: info.path, url: streamUrl(info.path), name: info.name, kind, duration: kind === 'image' ? 0 : info.duration, hasAudio: info.has_audio, width: info.width, height: info.height }
}

/** Upload a file from the computer and describe it. */
export async function importFile(file: File): Promise<MediaItem> {
  const up = await uploadFile(file)
  const item = await describeMedia(up.file_path)
  return { ...item, name: file.name || item.name }
}

export const thumbUrl = (item: Pick<MediaItem, 'path'>, at = 0, height = 72) => `/api/media/thumb?path=${encodeURIComponent(item.path)}&t=${at}&height=${height}`

/** A clip for the main track from a media item. Pictures last `seconds`; videos play whole. */
export function clipFromMedia(item: MediaItem, start: number, seconds = 4): Clip {
  const picture = item.kind === 'image'
  return {
    id: clipId(), kind: picture ? 'image' : 'video', path: item.path, url: item.url, name: item.name, sourceDuration: item.duration, hasAudio: item.hasAudio && !picture, width: item.width, height: item.height,
    srcIn: 0, srcOut: picture ? seconds : item.duration, start, speed: 1, reverse: false, volume: 1, muted: false, fadeIn: 0, fadeOut: 0, transform: { ...DEFAULT_TRANSFORM },
    filters: {}, look: 'none', lookStrength: 1,
  }
}
