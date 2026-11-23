import React, { useEffect, useState } from 'react'
import { clipLength, sourceTime } from '../../lib/clips'
import type { Clip } from '../../types'

const COUNT = 60
const known = new Map<string, number>()

/** The width of one frame in a file's film strip once it has loaded (0 until then). Shared by every clip cut from the file. */
function useFrameWidth(url: string, count: number): number {
  const [width, setWidth] = useState(known.get(url) ?? 0)
  useEffect(() => {
    if (known.has(url)) {
      setWidth(known.get(url) as number)
      return
    }
    let live = true
    const img = new Image()
    img.onload = () => {
      const w = img.naturalWidth / count
      known.set(url, w)
      if (live) setWidth(w)
    }
    img.src = url
    return () => {
      live = false
    }
  }, [url, count])
  return width
}

/** Frames of a clip laid side by side at their natural shape, so a clip on the timeline looks like its footage. */
export const ClipThumbs: React.FC<{ clip: Clip; pps: number; height: number }> = ({ clip, pps, height }) => {
  const picture = clip.kind === 'image'
  const url = picture
    ? `/api/media/thumb?path=${encodeURIComponent(clip.path)}&height=${height}`
    : `/api/media/filmstrip?path=${encodeURIComponent(clip.path)}&count=${COUNT}&height=${height}`
  const frameW = useFrameWidth(url, picture ? 1 : COUNT)
  const width = clipLength(clip) * pps
  if (!frameW) return <div className="absolute inset-0 bg-ink-700/40" />
  const tiles = Math.max(1, Math.min(200, Math.ceil(width / frameW)))
  const tileW = width / tiles
  return (
    <div className="absolute inset-0 overflow-hidden pointer-events-none">
      {Array.from({ length: tiles }, (_, i) => {
        const at = clip.start + ((i + 0.5) / tiles) * clipLength(clip)
        const idx = picture ? 0 : Math.max(0, Math.min(COUNT - 1, Math.floor((sourceTime(clip, at) / Math.max(0.1, clip.sourceDuration)) * COUNT)))
        return (
          <div
            key={i}
            style={{
              position: 'absolute', left: i * tileW, width: tileW + 0.5, height,
              backgroundImage: `url(${url})`,
              backgroundSize: picture ? 'cover' : `${COUNT * tileW}px ${height}px`,
              backgroundPosition: picture ? 'center' : `${-idx * tileW}px 0`,
            }}
          />
        )
      })}
    </div>
  )
}
