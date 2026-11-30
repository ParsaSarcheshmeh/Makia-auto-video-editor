import React, { useEffect, useRef } from 'react'

/**
 * A secondary <video> that follows a clock someone else keeps: picture-in-picture layers, the blurred canvas background,
 * the clip on the other side of a transition. It seeks only when it drifts more than 0.3 s, so it does not stutter.
 * `rate` is how fast the media runs (a clip at 2x); `reverse` clips cannot be played backwards by a browser, so they
 * are held and moved to the right frame each time `time` changes.
 */
export const FollowerVideo: React.FC<{
  src: string
  time: number
  playing: boolean
  volume?: number
  rate?: number
  reverse?: boolean
  className?: string
  style?: React.CSSProperties
}> = ({ src, time, playing, volume = 0, rate = 1, reverse = false, className, style }) => {
  const ref = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    const v = ref.current
    if (!v) return
    // A rate or a time from a project made elsewhere can be NaN, and both setters throw on it.
    const safeRate = Number.isFinite(rate) ? Math.max(0.0625, Math.min(16, rate)) : 1
    const at = Number.isFinite(time) ? Math.max(0, time) : 0
    v.playbackRate = safeRate
    if (reverse) {
      if (!v.paused) v.pause()
      if (Math.abs(v.currentTime - at) > 0.04) v.currentTime = at
      return
    }
    if (Math.abs(v.currentTime - at) > 0.3) v.currentTime = at
    if (playing && v.paused) void v.play().catch(() => undefined)
    if (!playing && !v.paused) v.pause()
  }, [time, playing, rate, reverse])
  useEffect(() => {
    const v = ref.current
    if (!v) return
    const level = Number.isFinite(volume) ? volume : 0
    v.muted = level <= 0.001
    v.volume = Math.min(1, Math.max(0, level))
  }, [volume])
  return <video ref={ref} src={src} muted playsInline preload="auto" className={className} style={style} />
}
