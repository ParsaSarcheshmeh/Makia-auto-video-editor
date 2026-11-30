import type { AudioTrack } from '../types/index.ts'
import { DEFAULT_AUDIO_FX } from '../types/index.ts'

/**
 * Give every audio track the fields the mixer, the waveform and the export read, for tracks that did not come from this
 * session: a project saved by an older version, a draft made by hand, or a project the assistant handed over.
 *
 * The same rule as `normaliseClips`: a field that is there is kept, a missing or non-finite number falls back to a sane
 * one. A track with no `volume` used to reach `el.volume` as NaN, and setting a NaN level throws and blanked the page.
 */
export const normaliseTracks = (tracks: AudioTrack[] | undefined): AudioTrack[] =>
  (tracks ?? []).map((t) => ({
    ...t,
    url: t.url || '',
    name: t.name || '',
    start: Number.isFinite(t.start) ? t.start : 0,
    trimIn: Number.isFinite(t.trimIn) ? Math.max(0, t.trimIn) : 0,
    duration: Number.isFinite(t.duration) ? Math.max(0, t.duration) : 0,
    mediaDuration: Number.isFinite(t.mediaDuration) ? Math.max(0, t.mediaDuration) : 0,
    volume: Number.isFinite(t.volume) ? t.volume : 1,
    fadeIn: Number.isFinite(t.fadeIn) ? Math.max(0, t.fadeIn) : 0,
    fadeOut: Number.isFinite(t.fadeOut) ? Math.max(0, t.fadeOut) : 0,
    duckAmount: Number.isFinite(t.duckAmount) ? t.duckAmount : 0,
    speed: Number.isFinite(t.speed) && t.speed > 0 ? t.speed : 1,
    loop: t.loop === true,
    duck: t.duck === true,
    muted: t.muted === true,
    fx: { ...DEFAULT_AUDIO_FX, ...(t.fx || {}) },
  }))
