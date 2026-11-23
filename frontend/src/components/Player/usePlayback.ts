import { useCallback, useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import { clipAt, clipEnd, rateAt, sourceTime, timeOfSource } from '../../lib/clips'
import type { Clip } from '../../types'

/**
 * The preview's clock. The editor works in timeline seconds, but the browser has one <video> element that knows only
 * the seconds of whatever file it holds. This hook keeps the two together:
 *
 *  - While a normal-direction video clip plays, the element drives time (it plays at the clip's speed, so the picture
 *    and sound stay smooth) and the timeline second is worked out from it.
 *  - Everything the element cannot do on its own runs on a wall clock instead: pictures, held frames, gaps between
 *    clips, clips played backwards, and J / L shuttling backwards. For a backwards clip the element is moved to the right
 *    frame a few times a second.
 *  - When the playhead crosses into another clip, the element is pointed at that clip's file and second. Clips cut from
 *    the same stretch of the same file play through without a seek, so a split is invisible.
 *
 * The timeline second the rest of the app sees (`currentTime`) is published about 16 times a second while playing.
 */

export interface PlayerControl {
  play(): void
  pause(): void
  toggle(): void
  seek(t: number): void
  step(frames: number): void
  /** Premiere's J / K / L: each press of L (or J) doubles the speed, K stops. */
  shuttle(action: 'forward' | 'back' | 'stop'): void
  isPlaying(): boolean
}

interface Args {
  clips: Clip[]
  total: number
  currentTime: number
  setCurrentTime: (t: number) => void
  videoRef: RefObject<HTMLVideoElement | null>
  fps?: number
  onEnded?: () => void
}

const PUBLISH_MS = 60

export function usePlayback({ clips, total, currentTime, setCurrentTime, videoRef, fps = 30 }: Args) {
  const [isPlaying, setIsPlaying] = useState(false)
  const [rate, setRate] = useState(1)
  const [src, setSrc] = useState('')
  const live = useRef({ clips, total, fps })
  live.current = { clips, total, fps }
  const t = useRef(currentTime)
  const playing = useRef(false)
  const speed = useRef(1)
  const pending = useRef<{ time: number; play: boolean } | null>(null)
  const frame = useRef(0)
  const published = useRef(0)
  const heldSince = useRef(0)        // when the clock started waiting for the element after a jump (0 = not waiting)

  /** Point the element at the clip's file and the second that goes with timeline second `at`. */
  const aim = useCallback(
    (clip: Clip | null, at: number, play: boolean) => {
      const v = videoRef.current
      if (!clip || clip.kind === 'image' || !v) {
        v?.pause()
        return
      }
      const want = sourceTime(clip, at)
      const forward = clip.kind === 'video' && !clip.reverse && speed.current > 0
      if (v.dataset.url !== clip.url) {
        v.dataset.url = clip.url
        pending.current = { time: want, play: play && forward }
        setSrc(clip.url)
        return
      }
      if (pending.current) {
        pending.current = { time: want, play: play && forward }
        return
      }
      // Keep going without a seek when the element is already where this clip wants it (a split in the middle of a shot).
      if (!(forward && !v.paused && Math.abs(v.currentTime - want) < 0.12)) v.currentTime = want
      if (forward && play) {
        v.playbackRate = Math.max(0.0625, Math.min(16, rateAt(clip, at) * speed.current))
        void v.play().catch(() => undefined)
      } else v.pause()
    },
    [videoRef],
  )

  const publish = useCallback(
    (at: number, force = false) => {
      const now = performance.now()
      if (force || now - published.current >= PUBLISH_MS) {
        published.current = now
        setCurrentTime(at)
      }
    },
    [setCurrentTime],
  )

  const stop = useCallback(() => {
    playing.current = false
    window.clearTimeout(frame.current)
    videoRef.current?.pause()
    setIsPlaying(false)
    setRate(1)
    speed.current = 1
    setCurrentTime(t.current)
  }, [setCurrentTime, videoRef])

  const run = useCallback(() => {
    window.clearTimeout(frame.current)
    let last = performance.now()
    let shown: string | null = clipAt(live.current.clips, t.current)?.id ?? null
    const loop = () => {
      if (!playing.current) return
      const now = performance.now()
      const dt = Math.min(0.25, (now - last) / 1000)
      last = now
      const { clips: list, total: end } = live.current
      const v = videoRef.current
      const clip = clipAt(list, t.current)
      let next = t.current
      const element = clip && clip.kind === 'video' && !clip.reverse && speed.current > 0 && v && v.dataset.url === clip.url && !pending.current && v.readyState >= 2 && !v.paused
      if (element && clip && v) {
        next = timeOfSource(clip, v.currentTime)
        if (clip.curve && clip.curve.length > 0) v.playbackRate = Math.max(0.0625, Math.min(16, rateAt(clip, next) * speed.current))
        if (next >= clipEnd(clip) - 0.004) next = clipEnd(clip) + 1e-4
        if (next < t.current - 0.5) next = t.current // the element jumped back (a loop or a seek): trust the clock until it settles
      } else {
        // After a jump (a cut) the element needs a moment to show the new picture. The clock waits for it, up to 1.2 s, instead of running
        // on: otherwise the timeline (and the subtitles with it) gets ahead of the picture and sound, and the player seems to lag and skip.
        const waiting = !!clip && clip.kind === 'video' && !clip.reverse && speed.current > 0 && !!v && (pending.current !== null || v.seeking || v.readyState < 2)
        if (waiting && (heldSince.current === 0 || now - heldSince.current < 1200)) {
          if (heldSince.current === 0) heldSince.current = now
          next = t.current
        } else {
          if (!waiting) heldSince.current = 0
          next = t.current + dt * speed.current
        }
        if (clip && clip.kind === 'video' && v && (clip.reverse || speed.current < 0) && !pending.current) v.currentTime = sourceTime(clip, next)
      }
      if (element) heldSince.current = 0
      if (next >= end - 1e-3 && speed.current > 0) {
        t.current = end
        stop()
        return
      }
      if (next <= 0 && speed.current < 0) {
        t.current = 0
        stop()
        return
      }
      t.current = next
      const now2 = clipAt(list, next)
      if ((now2?.id ?? null) !== shown) {
        shown = now2?.id ?? null
        aim(now2, next, true)
      }
      publish(next)
      frame.current = window.setTimeout(loop, 16)
    }
    frame.current = window.setTimeout(loop, 16)
  }, [aim, publish, stop, videoRef])

  const seek = useCallback(
    (to: number) => {
      const at = Math.max(0, Math.min(live.current.total, to))
      t.current = at
      aim(clipAt(live.current.clips, at), at, playing.current)
      publish(at, true)
    },
    [aim, publish],
  )

  const play = useCallback(() => {
    if (playing.current || live.current.total <= 0) return
    if (t.current >= live.current.total - 0.02) t.current = 0
    playing.current = true
    setIsPlaying(true)
    aim(clipAt(live.current.clips, t.current), t.current, true)
    run()
  }, [aim, run])

  const pause = useCallback(() => {
    if (playing.current) stop()
    else videoRef.current?.pause()
  }, [stop, videoRef])

  const toggle = useCallback(() => (playing.current ? pause() : play()), [pause, play])

  const step = useCallback(
    (frames: number) => {
      if (playing.current) stop()
      seek(t.current + frames / live.current.fps)
    },
    [seek, stop],
  )

  const shuttle = useCallback(
    (action: 'forward' | 'back' | 'stop') => {
      if (action === 'stop') return pause()
      const forward = action === 'forward'
      const now = speed.current
      speed.current = forward ? (now > 0 && playing.current ? Math.min(8, now * 2) : 1) : now < 0 && playing.current ? Math.max(-8, now * 2) : -1
      setRate(speed.current)
      if (!playing.current) {
        playing.current = true
        setIsPlaying(true)
        run()
      }
      aim(clipAt(live.current.clips, t.current), t.current, true)
    },
    [aim, pause, run],
  )

  /** Give this to the <video>'s onLoadedMetadata / onLoadedData: the element has a new file, so go to the second that was waiting for it. */
  const onReady = useCallback(() => {
    const v = videoRef.current
    const job = pending.current
    if (!v || !job) return
    pending.current = null
    v.currentTime = job.time
    const clip = clipAt(live.current.clips, t.current)
    if (job.play && playing.current && clip && clip.kind === 'video') {
      v.playbackRate = Math.max(0.0625, Math.min(16, rateAt(clip, t.current) * speed.current))
      void v.play().catch(() => undefined)
    }
  }, [videoRef])

  // Someone else moved the playhead (a click on the timeline, the scrubber, a shortcut).
  useEffect(() => {
    if (Math.abs(currentTime - t.current) < 1e-3) return
    if (playing.current && Math.abs(currentTime - t.current) < 0.35) return
    t.current = currentTime
    aim(clipAt(live.current.clips, currentTime), currentTime, playing.current)
  }, [currentTime, aim])

  // The clips changed under the playhead (a split, a delete, a speed change): show what is there now.
  const signature = clips.filter((c) => !c.track).map((c) => `${c.id}:${c.start}:${c.srcIn}:${c.srcOut}:${c.speed}:${c.reverse}:${c.url}:${c.curve ? JSON.stringify(c.curve) : ''}`).join('|')
  useEffect(() => {
    const at = Math.min(t.current, Math.max(0, total))
    if (!playing.current) aim(clipAt(live.current.clips, at), at, false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature])

  useEffect(
    () => () => {
      playing.current = false
      window.clearTimeout(frame.current)
    },
    [],
  )

  const control: PlayerControl = { play, pause, toggle, seek, step, shuttle, isPlaying: () => playing.current }
  return { isPlaying, rate, src, control, onReady, clip: clipAt(clips, currentTime) }
}
