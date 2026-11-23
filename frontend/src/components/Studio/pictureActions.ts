import type { PictureOverlay } from '../../types'

export type Placement = 'cutaway' | 'card' | 'corner'

export const PLACEMENTS: { id: Placement; label: string; hint: string }[] = [
  { id: 'cutaway', label: 'Full screen', hint: 'Covers the whole frame while it shows' },
  { id: 'card', label: 'Card', hint: 'A big picture in the upper part, the speaker stays visible below' },
  { id: 'corner', label: 'Corner', hint: 'A smaller picture in the top corner' },
]

export interface Frame {
  w: number
  h: number
}

/** The shape to ask the image model for so the picture fits the video without cropping much. */
export const aspectFor = ({ w, h }: Frame): 'portrait' | 'landscape' | 'square' => (h > w * 1.2 ? 'portrait' : w > h * 1.2 ? 'landscape' : 'square')

/** Where a picture sits and how big it is for a placement. x/y are the centre in % of the frame, scale the width in %. */
export function placementFields(placement: Placement, frame: Frame, pictureW: number, pictureH: number): Pick<PictureOverlay, 'x' | 'y' | 'scale'> {
  if (!(pictureW > 0 && pictureH > 0)) [pictureW, pictureH] = [frame.w, frame.h]      // size not known: assume it was painted in the frame's own shape
  if (placement === 'card') return { x: 50, y: 27, scale: 88 }
  if (placement === 'corner') return { x: 76, y: 22, scale: 42 }
  // Full screen: wide enough that the picture overflows the frame instead of leaving a gap at the sides.
  const scale = 100 * Math.max(1, (frame.h * pictureW) / Math.max(1, pictureH) / Math.max(1, frame.w))
  return { x: 50, y: 50, scale: Math.round(scale * 10) / 10 }
}

/** Which placement an overlay matches, or `custom` once it has been moved or resized by hand. */
export function placementOf(o: PictureOverlay, frame: Frame, pictureW: number, pictureH: number): Placement | 'custom' {
  for (const p of PLACEMENTS) {
    const f = placementFields(p.id, frame, pictureW, pictureH)
    if (Math.abs(o.x - f.x) < 2 && Math.abs(o.y - f.y) < 2 && Math.abs(o.scale - f.scale) < 3) return p.id
  }
  return 'custom'
}

/** Start and end seconds for a picture that should last `seconds`, beginning at `at`, kept inside `[0, limit]`. */
export function span(at: number, seconds: number, limit: number): { start: number; end: number } {
  const end = limit > 0 ? Math.min(limit, at + seconds) : at + seconds
  const start = limit > 0 && end - at < Math.min(seconds, 0.6 * seconds) ? Math.max(0, end - seconds) : at
  return { start: Math.max(0, start), end: Math.max(start + 0.5, end) }
}
