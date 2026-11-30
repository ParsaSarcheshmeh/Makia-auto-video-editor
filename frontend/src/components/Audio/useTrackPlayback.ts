import { useEffect, useRef } from 'react'
import type { AudioTrack } from '../../types'

/**
 * Plays the added audio tracks in the browser preview, locked to the video.
 *
 * Each track gets one hidden <audio> element. Several times a second (and on
 * every play/pause/seek) we work out, in *output* time, how far into the track
 * the listener should be — the same maths the export uses (lib/timing.ts) —
 * and nudge the element only when it drifts more than a quarter second, so
 * playback stays smooth. Volume includes the track's fade in/out envelope.
 * Voice effects/EQ are not previewed; they are rendered by ffmpeg on export.
 */
export function useTrackPlayback(
  /** The playhead, in timeline seconds. */
  now: number,
  playing: boolean,
  tracks: AudioTrack[],
  /** Changes when a different project loads, so the elements start fresh. */
  videoKey: string | null,
) {
  const elements = useRef<Map<string, HTMLAudioElement>>(new Map())
  const state = useRef({ tracks, now, playing })
  useEffect(() => {
    state.current = { tracks, now, playing }
  })

  // Create / drop <audio> elements as tracks come and go.
  useEffect(() => {
    const map = elements.current
    for (const t of tracks) {
      let el = map.get(t.id)
      if (!el) {
        el = new Audio()
        el.preload = 'auto'
        map.set(t.id, el)
      }
      if (el.dataset.src !== t.url) {
        el.src = t.url
        el.dataset.src = t.url
      }
    }
    for (const [id, el] of map) {
      if (!tracks.some((t) => t.id === id)) {
        el.pause()
        el.removeAttribute('src')
        el.load()
        map.delete(id)
      }
    }
  }, [tracks])

  useEffect(() => {
    const map = elements.current
    return () => {
      for (const el of map.values()) {
        el.pause()
        el.removeAttribute('src')
      }
      map.clear()
    }
  }, [])

  useEffect(() => {
    const sync = () => {
      const { tracks: list, now: at, playing: going } = state.current
      for (const t of list) {
        const el = elements.current.get(t.id)
        if (!el) continue
        const media = t.mediaDuration || el.duration || 0
        const usable = Math.max(0.05, media - t.trimIn)
        const length = t.duration > 0 ? t.duration : t.loop ? Infinity : usable / Math.max(0.1, t.speed)
        const pos = at - t.start
        const inside = pos >= 0 && pos < length
        if (!going || !inside || t.muted) {
          if (!el.paused) el.pause()
          continue
        }
        // Levels and times come from a saved project as well, so they are checked before they reach the element: a NaN
        // here throws on `el.volume` / `el.currentTime` and takes the whole page down with it.
        const speed = Number.isFinite(t.speed) && t.speed > 0 ? t.speed : 1
        let fileTime = pos * speed
        if (t.loop && usable > 0.1) fileTime %= usable
        fileTime += Number.isFinite(t.trimIn) ? t.trimIn : 0
        let gain = Number.isFinite(t.volume) ? Math.min(1, t.volume) : 1
        if (t.fadeIn > 0) gain *= Math.min(1, pos / t.fadeIn)
        if (t.fadeOut > 0 && Number.isFinite(length)) gain *= Math.min(1, Math.max(0, (length - pos) / t.fadeOut))
        el.volume = Math.max(0, Math.min(1, gain))
        if (Math.abs(el.playbackRate - speed) > 0.001) el.playbackRate = speed
        if (Number.isFinite(fileTime) && Math.abs(el.currentTime - fileTime) > 0.25) el.currentTime = fileTime
        if (el.paused) void el.play().catch(() => undefined)
      }
    }
    sync()
    const timer = window.setInterval(sync, 150)
    return () => window.clearInterval(timer)
  }, [videoKey, playing, now])
}
