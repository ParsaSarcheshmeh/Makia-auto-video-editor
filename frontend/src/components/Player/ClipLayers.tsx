import React from 'react'
import type { BlendMode, Clip, ClipMask } from '../../types'
import { layersAt, sourceTime, rateAt } from '../../lib/clips'
import { fitted, transformAt } from '../../lib/motion'
import { FollowerVideo } from './Follower'

/**
 * The tracks above the main video, drawn in the preview: each clip that is showing is placed, turned, faded, masked and
 * blended with what is behind it, the same way the export does (backend/compose.py). Everything here is plain CSS laid over
 * the frame, so the browser does the compositing.
 */

/** CSS `mix-blend-mode` for each of our blend modes. */
const CSS_BLEND: Record<BlendMode, React.CSSProperties['mixBlendMode']> = {
  normal: 'normal', multiply: 'multiply', screen: 'screen', overlay: 'overlay', darken: 'darken', lighten: 'lighten', dodge: 'color-dodge', burn: 'color-burn',
  softlight: 'soft-light', hardlight: 'hard-light', difference: 'difference', exclusion: 'exclusion', add: 'plus-lighter',
}
export const BLEND_NAMES: Record<BlendMode, string> = {
  normal: 'Normal', multiply: 'Multiply', screen: 'Screen', overlay: 'Overlay', darken: 'Darken', lighten: 'Lighten', dodge: 'Colour dodge', burn: 'Colour burn',
  softlight: 'Soft light', hardlight: 'Hard light', difference: 'Difference', exclusion: 'Exclusion', add: 'Add',
}

/** The address of a mask's picture (drawn by the server, as in the export), sized to the clip's own proportions. */
export function maskUrl(mask: ClipMask, pic: number): string {
  const width = 320
  const height = Math.max(8, Math.min(1000, Math.round(width / (pic > 0 ? pic : 0.5625))))
  const q = new URLSearchParams({
    shape: mask.shape, x: String(mask.x), y: String(mask.y), w: String(mask.w), h: String(mask.h), rotation: String(mask.rotation), feather: String(mask.feather),
    radius: String(mask.radius), invert: String(mask.invert), width: String(width), height: String(height),
  })
  return `/api/media/mask?${q.toString()}`
}

/** CSS that shows only the masked part of a clip whose element fills the frame, with the picture fitted inside it. */
export function maskStyle(mask: ClipMask | undefined, clip: Pick<Clip, 'width' | 'height'>, frameAspect: number): React.CSSProperties {
  if (!mask) return {}
  const pic = clip.width > 0 && clip.height > 0 ? clip.width / clip.height : frameAspect
  const f = fitted(pic, frameAspect)
  const url = `url("${maskUrl(mask, pic)}")`
  return {
    WebkitMaskImage: url, maskImage: url,
    WebkitMaskSize: `${f.w}% ${f.h}%`, maskSize: `${f.w}% ${f.h}%`,
    WebkitMaskPosition: 'center', maskPosition: 'center',
    WebkitMaskRepeat: 'no-repeat', maskRepeat: 'no-repeat',
  }
}

/** CSS for how a clip sits in the frame at timeline second `t` (keyframes included). */
export function placeStyle(c: Clip, t: number): React.CSSProperties {
  const tr = transformAt(c, t)
  return {
    opacity: tr.opacity,
    transform: `translate(${tr.x - 50}%, ${tr.y - 50}%) scale(${tr.scale * (tr.hflip ? -1 : 1)}, ${tr.scale * (tr.vflip ? -1 : 1)}) rotate(${tr.rotation}deg)`,
  }
}

interface StackProps {
  clips: Clip[]
  time: number
  playing: boolean
  frameAspect: number
  /** CSS filter string for a clip (its own filters and look). */
  filterFor: (c: Clip) => string
  masterMuted: boolean
  masterVolume: number
  selectedId?: string | null
}

/** Every upper-track clip that is showing at `time`, back to front. */
export const LayerStack: React.FC<StackProps> = ({ clips, time, playing, frameAspect, filterFor, masterMuted, masterVolume, selectedId }) => {
  const live = layersAt(clips, time)
  if (live.length === 0) return null
  return (
    // No z-index and no isolation here: either would make a stacking context and the blend modes would find nothing behind them to blend with.
    <div className="absolute inset-0 pointer-events-none">
      {live.map((c) => {
        const filter = filterFor(c)
        const media: React.CSSProperties = { width: '100%', height: '100%', objectFit: 'contain', filter: filter || undefined, ...maskStyle(c.mask, c, frameAspect) }
        const gain = c.kind === 'video' && !c.muted && !masterMuted ? Math.min(1, c.volume * masterVolume) : 0
        return (
          <div
            key={c.id}
            className="absolute inset-0"
            style={{ ...placeStyle(c, time), mixBlendMode: c.blend ? CSS_BLEND[c.blend] : undefined, outline: selectedId === c.id ? '2px solid var(--color-signal-400)' : undefined, outlineOffset: -2 }}
          >
            {c.kind === 'video' ? (
              <FollowerVideo src={c.url} time={sourceTime(c, time)} playing={playing} volume={gain} rate={rateAt(c, time)} reverse={c.reverse} style={media} />
            ) : (
              <img src={c.url} alt="" draggable={false} style={media} />
            )}
          </div>
        )
      })}
    </div>
  )
}

/**
 * How the two pictures of a blending transition look `p` of the way through (0 to 1): the CSS of the clip leaving
 * and of the clip arriving, which is drawn on top. A preview of the export's cross dissolve, wipes and pushes.
 */
export function blendStyles(type: string, p: number): { from: React.CSSProperties; to: React.CSSProperties } {
  const k = Math.max(0, Math.min(1, p))
  const pct = (v: number) => `${(v * 100).toFixed(2)}%`
  switch (type) {
    case 'fade_black':
      return { from: { opacity: k < 0.5 ? 1 - k * 2 : 0 }, to: { opacity: k < 0.5 ? 0 : (k - 0.5) * 2 } }
    case 'fade_white':
      return { from: { filter: `brightness(${1 + k * 4})`, opacity: k < 0.5 ? 1 : 0 }, to: { filter: `brightness(${1 + (1 - k) * 4})`, opacity: k < 0.5 ? 0 : 1 } }
    case 'wipe_left':
      return { from: {}, to: { clipPath: `inset(0 0 0 ${pct(1 - k)})` } }
    case 'wipe_right':
      return { from: {}, to: { clipPath: `inset(0 ${pct(1 - k)} 0 0)` } }
    case 'wipe_up':
      return { from: {}, to: { clipPath: `inset(${pct(1 - k)} 0 0 0)` } }
    case 'wipe_down':
      return { from: {}, to: { clipPath: `inset(0 0 ${pct(1 - k)} 0)` } }
    case 'slide_left':
      return { from: { transform: `translateX(${pct(-k)})` }, to: { transform: `translateX(${pct(1 - k)})` } }
    case 'slide_right':
      return { from: { transform: `translateX(${pct(k)})` }, to: { transform: `translateX(${pct(k - 1)})` } }
    case 'push_up':
      return { from: { transform: `translateY(${pct(-k)})` }, to: { transform: `translateY(${pct(1 - k)})` } }
    case 'push_down':
      return { from: { transform: `translateY(${pct(k)})` }, to: { transform: `translateY(${pct(k - 1)})` } }
    case 'circle_open':
      return { from: {}, to: { clipPath: `circle(${pct(k * 0.75)} at 50% 50%)` } }
    case 'circle_close':
      return { from: { clipPath: `circle(${pct((1 - k) * 0.75)} at 50% 50%)`, zIndex: 2 }, to: { zIndex: 1 } }
    case 'radial': {
      const sweep = `conic-gradient(from 0deg at 50% 50%, #000 ${(k * 360).toFixed(1)}deg, transparent ${(k * 360).toFixed(1)}deg)`
      return { from: {}, to: { WebkitMaskImage: sweep, maskImage: sweep } }
    }
    case 'pixelize':
      return { from: { filter: `blur(${(k < 0.5 ? k : 1 - k) * 18}px)`, opacity: 1 - k }, to: { filter: `blur(${(k < 0.5 ? k : 1 - k) * 18}px)`, opacity: k } }
    case 'zoom_in':
      return { from: { transform: `scale(${1 + k * 1.5})`, opacity: 1 - k }, to: { opacity: k } }
    default:
      return { from: {}, to: { opacity: k } } // dissolve
  }
}
