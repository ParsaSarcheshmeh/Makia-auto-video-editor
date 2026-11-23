import { clipEnd } from './clips.ts'
import { captionsToTimeline, mapOf, mapSpan } from './migrate.ts'
import type { SourceMap } from './migrate.ts'
import type { AudioTrack, Caption, EditState, FxRange, PictureOverlay, TextOverlay, ZoomMoment } from '../types/index.ts'

/**
 * When time is taken out of the main track (or put into it), everything else on the timeline has to move with it or the
 * subtitles, pictures and music stop lining up with the picture. Premiere calls this ripple across synced tracks.
 *
 * The change is described as a map from old timeline seconds to new ones, and every item is moved through it:
 * a second inside removed time lands on the cut, a span that lay wholly inside removed time disappears.
 */

export interface Rippling {
  captions: Caption[]
  overlays: PictureOverlay[]
  texts: TextOverlay[]
  tracks: AudioTrack[]
  edit: EditState
}

function throughMap(p: Rippling, map: SourceMap): Rippling {
  const span = (s: number, e: number) => mapSpan(map, s, e)
  const keep = <T extends { start: number; end: number }>(items: T[]): T[] =>
    items.flatMap((x) => {
      const m = span(x.start, x.end)
      return m ? [{ ...x, ...m }] : []
    })
  return {
    captions: captionsToTimeline(p.captions, map),
    overlays: keep(p.overlays),
    texts: keep(p.texts),
    tracks: p.tracks.map((t) => ({ ...t, start: map.at(t.start) })),
    edit: {
      ...p.edit,
      zooms: keep<ZoomMoment>(p.edit.zooms),
      fxRanges: keep<FxRange>(p.edit.fxRanges),
      markers: p.edit.markers.map((m) => ({ ...m, t: map.at(m.t) })),
      // Clips on the upper tracks move with the time (the main track was already changed by the edit itself).
      clips: p.edit.clips.flatMap((c) => {
        if (!c.track) return [c]
        const m = mapSpan(map, c.start, clipEnd(c))
        return m ? [{ ...c, start: m.start }] : []
      }),
    },
  }
}

/** Everything after the removed stretch [a, b) moves left by its length. */
export function rippleRemove(p: Rippling, a: number, b: number, total: number): Rippling {
  if (b - a < 0.02) return p
  return throughMap(p, mapOf([{ a: 0, b: a, start: 0, speed: 1 }, { a: b, b: Math.max(total, b), start: a, speed: 1 }]))
}

/** Everything after `at` moves right by `hold` (time was put in). */
export function rippleInsert(p: Rippling, at: number, hold: number, total: number): Rippling {
  if (hold < 0.02) return p
  return throughMap(p, mapOf([{ a: 0, b: at, start: 0, speed: 1 }, { a: at, b: Math.max(total, at), start: at + hold, speed: 1 }]))
}
