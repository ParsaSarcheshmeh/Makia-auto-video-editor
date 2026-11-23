import type React from 'react'

/**
 * Things that can be dragged from the AI panels onto the timeline, and saved to disk.
 * The drag carries a small JSON description; the timeline decides where it lands from the drop position.
 */
export type DragAsset =
  | { type: 'image'; path: string; url: string; name: string; width?: number; height?: number; prompt?: string; score?: number; sharpen?: boolean; style?: string }
  | { type: 'audio'; path: string; url: string; name: string; kind: 'music' | 'sfx' | 'voice' | 'audio'; duration: number; credit?: string }
  | { type: 'title'; text: string }
  | { type: 'media'; item: import('./media').MediaItem }

export const ASSET_MIME = 'application/x-videostudio-asset'

/** Make an element draggable as an asset. Spread the result on it: `<div {...assetDrag(asset)}>`. */
export function assetDrag(asset: DragAsset): {
  draggable: true
  onDragStart: (e: React.DragEvent) => void
} {
  return {
    draggable: true,
    onDragStart: (e) => {
      e.dataTransfer.setData(ASSET_MIME, JSON.stringify(asset))
      e.dataTransfer.setData('text/plain', asset.type === 'title' ? asset.text : asset.type === 'media' ? asset.item.name : asset.name)
      e.dataTransfer.effectAllowed = 'copy'
    },
  }
}

export const hasAsset = (e: { dataTransfer: DataTransfer }) => Array.from(e.dataTransfer.types).includes(ASSET_MIME)

export function readAsset(e: { dataTransfer: DataTransfer }): DragAsset | null {
  try {
    const raw = e.dataTransfer.getData(ASSET_MIME)
    return raw ? (JSON.parse(raw) as DragAsset) : null
  } catch {
    return null
  }
}

/** Save a file the studio serves (a picture, a song) to the person's disk. */
export function downloadFile(url: string, filename: string): void {
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
}

/** Save some text (ideas, a script, hashtags) as a file. */
export function downloadText(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }))
  downloadFile(url, filename)
  window.setTimeout(() => URL.revokeObjectURL(url), 2000)
}

/** A file name for a download: the given name, made safe, with the extension of the source path. */
export function fileNameFor(name: string, sourcePath: string): string {
  const ext = sourcePath.includes('.') ? sourcePath.slice(sourcePath.lastIndexOf('.')) : ''
  const base = name.replace(/[\\/:*?"<>|]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 60) || 'download'
  return base.endsWith(ext) ? base : `${base}${ext}`
}
