import { useCallback, useEffect, useRef, useState } from 'react'
import { getJSON, postJSON } from './api'

/** What the user can ask Auto Edit for. Mirrors backend/auto/options.py (the server clamps every value). */
export interface AutoOptions {
  language: string
  /** Hear the language in the video first; `language` is used when nothing sure is heard. */
  language_auto?: boolean
  denoise: 'ai' | 'rnnoise' | 'classic' | 'off'
  /** Take other people's voices out: where they are heard, everywhere (slower, also music under the voice), or not. */
  voice_focus: 'off' | 'auto' | 'thorough'
  target_lufs: number
  two_pass: boolean
  ai_correct: boolean
  listen_check: boolean
  preset_id: string
  emphasis_density: number
  images: boolean
  image_min_gap: number
  image_max_gap: number
  director: boolean
  director_think: 'off' | 'light' | 'normal' | 'deep'
  image_max_hold: number
  image_seconds: number
  image_style: 'auto' | 'cutaway' | 'card'
  image_quality: 'draft' | 'standard' | 'high'
  image_retries: number
  image_flavor: 'illustration' | 'photo' | 'infographic' | 'watercolor'
  zooms: boolean
  framing: boolean
  framing_style: 'calm' | 'balanced' | 'dynamic'
  fade_out: boolean
  chapters: boolean
  /** Look at the picture for moments the presenter is not presenting (needs a video model). */
  watch: boolean
  trim_dead_air: boolean
  tighten: boolean
  /** A whoosh as a picture arrives, a pop on a highlighted word, a thud on a "do not" mark. */
  sfx: boolean
  /** Titles, a description, tags and a thumbnail to publish with. */
  kit: boolean
  /** BG Replace on or off. Off keeps the room as filmed even when `backdrop` still names the last background chosen. */
  bg_replace: boolean
  /** A picture to put behind the presenter instead of the wall: the id of a background, or "" to keep the room as filmed. */
  backdrop: string
  /** How far out of focus the new background is drawn: 0 sharp, 1.6 a little soft, more is softer. */
  backdrop_blur: number
  /** Words and numbers a picture needs are set by code on a blank the image model leaves, instead of painted by the model. */
  lettering: boolean
  /** A quick first look: lighter planning, pictures painted once, no new room, light, colour fix or publishing kit. */
  draft: boolean
  /** Still pictures drift slowly in or out while they are shown, instead of standing still. */
  image_motion: boolean
  /** Relight the presenter: not at all, with settings measured from the video, or with the settings in `light`. */
  relight: 'off' | 'auto' | 'custom'
  light: Partial<Light>
  /** Do every stage again instead of reusing results kept from earlier runs of this video. */
  fresh: boolean
  music: boolean
  music_style: string
  music_volume: number
  quality: 'standard' | 'high' | 'max'
}

export interface AutoModelStatus {
  id: string
  name: string
  installed: boolean
  size_gb: number
  required: boolean
  missing_gb: number
  note: string
}

export interface AutoStatus {
  brain: { ok: boolean; label?: string; message?: string; warning?: string }
  /** The model that plans (director, reviews); Gemma plans when no other is installed. */
  planner?: { ok: boolean; label?: string }
  models: AutoModelStatus[]
  audio: { deepfilter: boolean; rnnoise: boolean; classic: boolean }
  voice: VoiceStatus
  defaults: AutoOptions
  running: string | null
  /** Ids of the jobs running or waiting, in the order they will run. */
  queue?: string[]
  machine: { vram_free_mb: number; vram_total_mb: number; ram_free_mb: number }
}

export type AutoStageId = 'audio' | 'transcribe' | 'analyze' | 'plan' | 'assets' | 'render' | 'verify'

export interface AutoStage {
  status: 'pending' | 'running' | 'done'
  label: string
  percent?: number
  seconds?: number
}

export interface AutoJob {
  id: string
  video: string
  options: AutoOptions
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled'
  stage: string
  message: string
  percent: number
  created: number
  updated: number
  stages: Record<AutoStageId, AutoStage>
  outputs: { video?: string; clean_video?: string; project?: string; thumbnail?: string }
  error: string
}

export interface AutoJobRow {
  /** Jobs that run before this one (0 = running or next); null when it is not in the line. */
  position?: number | null
  id: string
  video: string
  status: AutoJob['status']
  stage: string
  percent: number
  created: number
  updated: number
  outputs: AutoJob['outputs']
  error: string
}

export interface AutoFlag {
  kind: 'subtitle' | 'image' | 'render' | 'audio' | 'music' | 'retake'
  id: string
  t?: number
  /** For a possible second take: where the first take ends (seconds of the source file). */
  end?: number
  text: string
  reason: string
  probs?: number[]
  score?: number
}

export interface AutoChange {
  word: number
  t: number
  before: string
  after: string
  p: number
  heard_by: string[]
}

export interface AutoCut {
  kind: 'pause' | 'filler' | 'stretch' | 'restart' | 'stutter' | 'retake'
  start: number
  end: number
  removed: string
  kept: string
  judged?: number
  lost?: string[]
}

export interface AutoKit {
  titles: string[]
  description: string
  tags: string[]
  thumbnail_text: string
  thumbnail?: { path: string; url: string; t: number; presenter: boolean }
  text_file?: string
  notes?: string[]
}

/** What the editor has learned from this user's videos and reviews (GET /api/auto/memory). */
export interface AutoMemory {
  videos: number
  reviewed: number
  pending: number
  speech: { videos: number; wpm?: number; sentence_words?: number; fillers_per_min?: number; words?: string[]; topics?: string[] }
  tighten: { min_gap: number; keep: number; avoid: string[] }
  pictures: { n: number; keep: number; density: number; avoid: string[]; liked: string[]; by_kind: Record<string, { n: number; keep: number }>; by_timing: Record<string, { n: number; keep: number; shift: number }> }
  music: { volume: number; liked: string[]; disliked: string[]; n: number }
  sfx: { volume: number; off: boolean; n: number }
  style: Record<string, number | string>
  emphasis_density: number
  lessons: { text: string; on: boolean; job: string }[]
  journal: { job: string; video: string; at: number; topic: string; seconds: number; summary: string; reviewed: boolean; pictures: number; deleted: string[]; lessons: string[] }[]
  taste_text: string
}

export interface AutoPictureAttempt {
  try: number
  prompt: string
  score: number
  path?: string
  passed?: boolean
  failed?: string[]
  error?: string
}

export interface AutoDirectorStep {
  from: number
  seconds: number
  pictures: number
  zooms: number
  reasoning: string
  error: string
  note?: string
}

/** What the thinking director did, step by step (backend/auto/director.py). */
export interface AutoDirector {
  steps: AutoDirectorStep[]
  answered: number
  think_tokens: number
  /** Each narration line's English meaning, written once by the Persian model before planning (missing in older reports). */
  gloss?: { lines: number; calls: number; seconds: number; error: string }
  /** The reader's pass: lines marked with something to show, and how many of them are "do not" or come early / late. */
  understand?: { marked: number; negated: number; early: number; late: number; seconds: number; error: string }
  model: string
  seconds: number
  taste_text: string
  refused: string[]
  review: { verdict: string; applied: { id: string; action: string; why: string }[]; refused: string[]; reasoning: string } | null
  summary?: { pictures: number; zooms: number; mean_hold: number; coverage: number; added_by_verifier?: number; changed_by_verifier?: number; dropped_by_verifier?: number; negated?: number; early?: number; late?: number }
  verify?: { from_line: number; to_line: number; kept: number; changed: number; dropped: number; added: number; note: string }[]
}

export interface AutoReport {
  tighten?: {
    dead_air: number; hiccups: number; fillers: number; stretches: number; retakes?: number; seconds: number; ear?: boolean
    /** Every cut that was made, with its kind (seconds of the source file). */
    items?: AutoCut[]
    /** Second takes the editor was not sure of and left in. */
    maybe?: AutoCut[]
    judged?: { asked?: number; fillers_confirmed?: number; retakes_confirmed?: number; retakes_vetoed?: number }
  }
  /** What was reused from an earlier run of the same video: stage -> "reused" | "made". */
  cache?: Record<string, string>
  /** What the editor's memory of this user set before the job started. */
  memory?: { videos: number; lessons: string[]; emphasis_density: number; music_volume: number; tighten: { min_gap: number; keep: number; avoid: string[] } }
  sfx?: { count: number; kinds: Record<string, number>; volume?: number }
  /** The room behind the presenter was replaced (`ok`), or why it was left alone. */
  backdrop?: { ok: boolean; why?: string; id: string; frames?: number; seconds?: number; marks?: number }
  /** The presenter was relit (`ok`), with which settings and why they were chosen. */
  relight?: { ok: boolean; why?: string; mode: string; light?: Light | null; reasons?: string[] }
  kit?: AutoKit
  brain: string
  seconds: number
  notes: string[]
  flags: AutoFlag[]
  audio?: {
    engine: string
    pregain_db: number
    before: { noise_db: number; speech_db: number; raw_lufs: number }
    after: { noise_db: number; speech_db: number; lufs: number }
    verdict: { ok: boolean; noise_drop_db?: number; note?: string }
    /** What removing other voices did: windows separated, windows with nobody but others, and how much quieter those became. */
    focus?: { ok: boolean; note?: string; seconds?: number; windows?: number; separated?: number; silenced?: number; others_db?: number; enrolled?: boolean }
  }
  transcript?: { topic: string; sources: string[]; changes: AutoChange[]; stats: { words: number; contested: number; changed: number; unsure: number } }
  plan?: { topic?: string; candidates: number; notes: string[] }
  director?: AutoDirector
  framing?: { style: string; shots: number; zoomed_shots: number; emphasis: number; zoom_share: number; hidden_switches: number; longest_shot: number; face: { fx: number; fy: number } | null }
  chapters?: { items: { t: number; title: string; line: number }[]; text: string; error: string }
  /** What the video model saw and movement confirmed (seconds of the source file), and what was done about it. */
  watch?: { events: { start: number; end: number; labels: string[]; motion: number }[]; proposed: number; model: string; error: string; decisions?: string[] }
  plan_issues?: { level: string; text: string }[]
  images?: { id: string; path: string; score: number; passed: boolean; flagged: boolean; answers?: Record<string, number>; failed?: string[]; attempts: AutoPictureAttempt[] }[]
  music?: { style: string; flag?: string; chosen?: string }
  render_check?: { frames_checked: number; issues: string[]; ok: boolean }
  decisions?: { total: number; unsure: number; kinds: Record<string, { count: number; unsure: number }> }
}

export const STAGE_ORDER: AutoStageId[] = ['audio', 'transcribe', 'analyze', 'plan', 'assets', 'render', 'verify']

export const STAGE_HINT: Record<AutoStageId, string> = {
  audio: 'Removes noise, sets the loudness and proves the voice was not damaged',
  transcribe: 'Several listeners write the words, the AI model votes on every doubtful one',
  analyze: 'Measures pace and silences',
  plan: 'The AI director thinks through the video decision by decision: where pictures help, how long each stays, where to zoom',
  assets: 'Paints each picture, looks at it, and repaints the bad ones',
  render: 'Burns pictures, zooms, sound and subtitles in one pass',
  verify: 'Looks at frames of the finished video',
}

/** A poll that fails (the studio restarting, the network dropping for a moment) is tried again this often at first. */
const POLL_RETRY_MS = 2500
const POLL_RETRIES = 40

/** Poll one job every second until it ends. A failed poll does not end the polling: the job goes on without the page, and the page picks it up again. */
export function useAutoJob(jobId: string | null) {
  const [job, setJob] = useState<AutoJob | null>(null)
  const [error, setError] = useState('')
  const timer = useRef<number>(0)

  const load = useCallback(async () => {
    if (!jobId) return null
    try {
      const data = await getJSON<AutoJob>(`/api/auto/jobs/${jobId}`)
      setJob(data)
      setError('')
      return data
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not read the job')
      return null
    }
  }, [jobId])

  useEffect(() => {
    setJob(null)
    if (!jobId) return
    let stopped = false
    let failures = 0
    const tick = async () => {
      const data = await load()
      if (stopped) return
      failures = data ? 0 : failures + 1
      if (data && (data.status === 'queued' || data.status === 'running')) timer.current = window.setTimeout(tick, 1000)
      // A failed poll never stops the watching: the studio may restart mid-job, and giving up after ~100s left
      // the page frozen on a job that was still running. Back off to a slow retry instead; the error stays
      // visible in the panel until a poll lands again.
      else if (!data) timer.current = window.setTimeout(tick, failures <= POLL_RETRIES ? POLL_RETRY_MS : 10000)
    }
    void tick()
    return () => {
      stopped = true
      window.clearTimeout(timer.current)
    }
  }, [jobId, load])

  return { job, error, reload: load }
}

/** Carry on with a job that stopped: a new job for the same video and options, which reuses every stage the old one finished. */
export const retryAuto = (jobId: string) => postJSON<{ job_id: string; position: number }>(`/api/auto/jobs/${jobId}/retry`, {})
export const startAuto = (video_path: string, options: Partial<AutoOptions>) => postJSON<{ job_id: string; position: number }>('/api/auto/start', { video_path, options })
/** One background on offer: `url` is a small picture of it (or, after a try-on, of the presenter in front of it). */
export interface Backdrop {
  id: string
  name: string
  url: string
  /** The sentence it was painted from ("" for a picture added by hand). */
  scene?: string
}

/** A mark made in the tune window: a thing to keep in front of the new background, or to take out with the wall. */
export interface BackdropMark {
  mode: 'keep' | 'remove'
  /** "clicked", "boxed", or the thing as it was described in words. */
  label: string
}

/** What the tune window shows after every step: the marks so far, the result, the frame as filmed, and anything to tell the user. */
export interface BackdropTune {
  marks: BackdropMark[]
  notes: string[]
  preview: string
  frame: string
}

/** A room to paint: `scene` is the sentence handed to the picture model, `seed` the number its randomness starts from. */
export interface BackdropIdea {
  name: string
  scene: string
  seed: number
}

export const getBackdrops = () => getJSON<{ ready: boolean; blur: number; items: Backdrop[] }>('/api/auto/backdrops')
/** The presenter of this video in front of every background, one frame each (takes about a quarter of a minute). */
export const tryBackdrops = (videoPath: string, blur?: number) => postJSON<{ items: Backdrop[] }>('/api/auto/backdrops/try', { video_path: videoPath, blur })
/** One step in the tune window. `x`, `y` (and `x2`, `y2` for a box) run from 0 to 1 across and down the picture. */
export const tuneBackdrop = (body: { video_path: string; action: 'open' | 'click' | 'box' | 'text' | 'undo' | 'reset'; backdrop?: string; blur?: number; mode?: 'keep' | 'remove'; x?: number; y?: number; x2?: number; y2?: number; text?: string; language?: string }) =>
  postJSON<BackdropTune>('/api/auto/backdrops/tune', body)
/** Rooms to paint: several takes on `text`, or, with no text, rooms that suit the video and what the presenter chose before. */
export const backdropIdeas = (body: { video_path?: string; text?: string; count: number; vary: 'seeds' | 'words' | 'both'; language?: string }) =>
  postJSON<{ ideas: BackdropIdea[]; note: string }>('/api/auto/backdrops/ideas', body)
/** Paint one room and add it to the list. `last` false keeps the picture model loaded for the next one of the batch. */
export const paintBackdrop = (idea: BackdropIdea, last = true) => postJSON<Backdrop>('/api/auto/backdrops/paint', { ...idea, last })

/**
 * Relight settings. Neutral (0, white) everywhere changes nothing.
 * `azimuth` is where the key light comes from: 0 the camera, -90 the left of the picture, 90 the right, 180 behind.
 * `height` is degrees above eye level. Strengths run 0..1.5, `exposure` / `warmth` / `background` -1..1, `shadows` 0..1.
 */
export interface Light {
  exposure: number
  warmth: number
  shadows: number
  key: number
  azimuth: number
  height: number
  rim: number
  background: number
  key_colour: string
  rim_colour: string
}

export const NEUTRAL_LIGHT: Light = { exposure: 0, warmth: 0, shadows: 0, key: 0, azimuth: 0, height: 25, rim: 0, background: 0, key_colour: '#FFFFFF', rim_colour: '#FFFFFF' }

/** One frame as Relight would leave it. With `mode` "auto" the server measures the video and answers with the settings it chose and why. */
export const relightPreview = (body: { video_path: string; mode: 'auto' | 'custom'; light?: Partial<Light>; backdrop?: string; blur?: number }) =>
  postJSON<{ light: Light; reasons: string[]; preview: string; before: string }>('/api/auto/relight/preview', body)

export const getMemory = () => getJSON<AutoMemory>('/api/auto/memory')
export const setLesson = (text: string, on: boolean) => postJSON('/api/auto/memory/lesson', { text, on })
export const summariseMemory = () => postJSON<{ pending: number; started: boolean }>('/api/auto/memory/summarise', {})
export const forgetMemory = () => fetch('/api/auto/memory', { method: 'DELETE' }).then((r) => r.json())
export interface VoiceStatus { available: boolean; enrolled: boolean; seconds?: number; source?: string }
/** Remember the voice in this video (the user alone in it) as "my voice". */
export const teachVoice = (video_path: string, start = 0, end?: number) => postJSON<VoiceStatus>('/api/auto/voice', { video_path, start, end })
export const forgetVoice = () => fetch('/api/auto/voice', { method: 'DELETE' }).then((r) => r.json() as Promise<VoiceStatus>)
export const stopAuto = (id: string) => postJSON(`/api/auto/jobs/${id}/stop`, {})
export const deleteAuto = async (id: string) => {
  const res = await fetch(`/api/auto/jobs/${id}`, { method: 'DELETE' })
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not delete')
}
export const sendFeedback = (job_id: string, subject: string, kind: string, action: string, detail?: string) =>
  postJSON('/api/auto/feedback', { job_id, subject, kind, action, detail }).catch(() => undefined)

/**
 * Tell the server how the edit ended up. The pictures and zooms teach the director how long this user keeps pictures;
 * `project` (subtitles, pictures, sound tracks, the clips and the subtitle style as rendered) is compared with the edit the
 * editor made, so it also learns from cuts put back or added, highlighted words changed, and sound levels.
 */
export const sendOutcome = (jobId: string, overlays: { id: string; start: number; end: number; scale: number }[], zooms: { start: number; end: number }[], project?: unknown) =>
  postJSON(`/api/auto/jobs/${jobId}/outcome`, { overlays, zooms, project }).catch(() => undefined)

export const fmtDuration = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`)
