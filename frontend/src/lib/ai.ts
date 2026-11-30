import { useCallback, useEffect, useRef, useState } from 'react'
import type { ProgressState } from '../types'
import { errorText, getJSON, runTask } from './api'

/** One saved provider as the browser sees it (the key itself never arrives). */
export interface AiProvider {
  id: string
  name: string
  protocol: 'openai' | 'acestep' | 'a1111'
  base_url: string
  verify_tls: boolean
  timeout: number
  enabled: boolean
  notes: string
  has_key: boolean
  key_hint: string
  header_names: string[]
  tasks: string[]
}

export interface AiRoute {
  source: 'auto' | 'local' | 'provider'
  provider_id: string
  model: string
  local_model: string
  fallback: string
}

export interface AiTask {
  id: string
  label: string
  group: string
  hint: string
  route: AiRoute
  current: { ok: boolean; kind?: 'local' | 'provider'; label?: string; model?: string; warning?: string; message?: string }
  providers: string[]
  local: string[]
  candidates: string[]
}

export interface AiDownload {
  id: string
  state: 'queued' | 'running' | 'installing' | 'done' | 'error' | 'cancelled'
  percent: number
  speed: number
  total_bytes: number
  done_bytes: number
  error: string
  /** Builds made on this computer (no bytes to count): what it is doing now, and the last lines it printed. */
  build?: boolean
  message?: string
  log?: string[]
}

/** Where a chat model's weights go on this computer (the server works it out from the file's own header). */
export interface AiPlacement {
  mode: 'gpu' | 'moe' | 'split' | 'stream' | 'cpu' | 'no'
  fit: 'gpu' | 'mixed' | 'no'
  moe: boolean
  headline: string
  layers: number
  experts: number
  experts_used: number
  total_mb: number
  gpu_mb: number
  ram_mb: number
  /** RAM needed beyond what is free: paged from disk while the model runs. */
  stream_mb: number
  kv_mb: number
  ctx: number
  gpu_expert_layers: number
  cpu_expert_layers: number
  load_mode: 'auto' | 'none'
  notes: string[]
  /** Worked out from the size alone (the model is not downloaded yet). */
  estimated?: boolean
}

export interface AiModel {
  id: string
  name: string
  runtime: 'llama' | 'whisper' | 'sherpa' | 'acestep' | 'audiocpp' | 'sd' | 'ncnn' | 'dsp' | 'tool' | 'onnx'
  tasks: string[]
  size_gb: number
  missing_gb: number
  languages: string[]
  recommended: boolean
  license: string
  note: string
  moe: boolean
  active_b?: number | null
  custom: boolean
  /** Made on this computer instead of downloaded (ai/tools.py): the button says Build and progress shows the build's steps. */
  build?: boolean
  /** Found on this computer outside the studio (a llama.cpp built by hand): counts as installed, cannot be deleted here. */
  external?: boolean
  installed: boolean
  fit: 'gpu' | 'mixed' | 'no'
  placement?: AiPlacement | null
  /** The program that keeps this model's file (LM Studio, Ollama ...), for models found on this computer. */
  external_app?: string
  abilities?: { vision?: boolean; audio?: boolean; moe?: boolean; experts?: number; experts_per_token?: number; context?: number; arch?: string } | null
  download: AiDownload | null
}

/** A program answering on its usual local port with an OpenAI-style API. */
export interface DiscoveredServer {
  app: string
  port: number
  base_url: string
  models: string[]
  added: boolean
  provider_id: string
}

export interface DiscoverResult {
  models: AiModel[]
  servers: DiscoveredServer[]
  folders: string[]
  scanned_at: number
}

export interface AiMachine {
  gpu_name: string
  vram_total_mb: number
  vram_free_mb: number
  ram_total_mb: number
  ram_free_mb: number
  cpu_threads: number
  disk_free_gb: number
}

export interface AiOverview {
  machine: AiMachine
  models: AiModel[]
  providers: AiProvider[]
  tasks: AiTask[]
  runtime: {
    llama: { running: boolean; loaded: [string, boolean, number?] | null; plan?: AiPlacement | null }
    acestep: { running: boolean }
    engines: Record<string, { path: string | null; gpu?: boolean }>
  }
  downloads: AiDownload[]
  improve: { realesrgan: boolean; rife: boolean; vidstab: boolean }
  prefs: { keep_alive_min: number; serve_enabled: boolean; serve_key: string; serve_urls: string[] }
  is_owner: boolean
}

/**
 * The AI hub state. Refreshes every few seconds while a download runs (so the
 * progress bars move) and rarely otherwise; `refresh()` forces an update after
 * the user changes something.
 */
export function useAiOverview() {
  const [data, setData] = useState<AiOverview | null>(null)
  const [error, setError] = useState('')
  const busy = useRef(false)

  const refresh = useCallback(async () => {
    if (busy.current) return
    busy.current = true
    try {
      setData(await getJSON<AiOverview>('/api/ai/overview'))
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not reach the studio')
    } finally {
      busy.current = false
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const downloading = !!data?.models.some((m) => m.download && (m.download.state === 'running' || m.download.state === 'queued' || m.download.state === 'installing'))
  const loaded = data !== null
  useEffect(() => {
    // Until the first answer arrives (the studio may still be starting) it asks every few seconds, not every twenty.
    const id = window.setInterval(() => void refresh(), downloading ? 1500 : loaded ? 20000 : 3000)
    return () => window.clearInterval(id)
  }, [refresh, downloading, loaded])

  return { data, error, refresh }
}

/** Run a background AI job and resolve with its `result`, reporting progress. */
export async function aiRun<T>(url: string, body: Record<string, unknown>, onProgress?: (p: ProgressState) => void): Promise<T> {
  const done = await runTask(url, body, onProgress)
  return (done as unknown as { result: T }).result
}

export const mediaUrl = (path: string) => `/api/media/stream?path=${encodeURIComponent(path)}`

export function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`
  return `${Math.round(n / 1e3)} KB`
}

export const LANGUAGES: { code: string; name: string }[] = [
  { code: 'fa', name: 'Persian (فارسی)' }, { code: 'en', name: 'English' }, { code: 'ar', name: 'Arabic (العربية)' },
  { code: 'tr', name: 'Turkish' }, { code: 'ru', name: 'Russian' }, { code: 'fr', name: 'French' }, { code: 'de', name: 'German' },
  { code: 'es', name: 'Spanish' }, { code: 'it', name: 'Italian' }, { code: 'pt', name: 'Portuguese' }, { code: 'zh', name: 'Chinese' },
  { code: 'ja', name: 'Japanese' }, { code: 'ko', name: 'Korean' }, { code: 'hi', name: 'Hindi' }, { code: 'ur', name: 'Urdu' },
  { code: 'id', name: 'Indonesian' }, { code: 'vi', name: 'Vietnamese' }, { code: 'th', name: 'Thai' }, { code: 'nl', name: 'Dutch' },
  { code: 'pl', name: 'Polish' }, { code: 'uk', name: 'Ukrainian' },
]

const STAGES: Record<string, string> = {
  preparing: 'Getting ready', planning: 'Planning the music', rendering: 'Making the sound', verifying: 'Checking the text',
  emphasis: 'Choosing words', translating: 'Translating', looking: 'Looking at the video',
  listening: 'Listening to the audio', thinking: 'Writing the brief',
  painting: 'Painting', reading: 'Reading frames', upscaling: 'AI upscaling', interpolating: 'Adding frames',
  stabilizing: 'Steadying the shot', enhancing: 'Correcting the picture', encoding: 'Saving', done: 'Done',
}
export const stageLabel = (stage: string) => STAGES[stage] || stage

export interface AiJobState {
  running: boolean
  percent: number
  stage: string
  eta: number | null
  error: string
}

/**
 * Run one background AI job at a time and expose its progress.
 * `run` resolves with the job's result, or null after showing the error.
 */
export function useAiJob<T>() {
  const [state, setState] = useState<AiJobState>({ running: false, percent: 0, stage: '', eta: null, error: '' })
  const run = useCallback(async (url: string, body: Record<string, unknown>): Promise<T | null> => {
    setState({ running: true, percent: 1, stage: 'preparing', eta: null, error: '' })
    try {
      const result = await aiRun<T>(url, body, (p) => {
        const eta = (p as unknown as { eta?: number | null }).eta ?? null
        setState((s) => ({ ...s, percent: p.percent ?? s.percent, stage: p.stage || s.stage, eta }))
      })
      setState({ running: false, percent: 100, stage: 'done', eta: null, error: '' })
      return result
    } catch (e) {
      setState({ running: false, percent: 0, stage: '', eta: null, error: e instanceof Error ? e.message : 'Failed' })
      return null
    }
  }, [])
  const clearError = useCallback(() => setState((s) => ({ ...s, error: '' })), [])
  return { ...state, run, clearError }
}

export interface AiBrief {
  summary: string
  topic: string
  genre?: string
  mood: string
  energy: number
  strengths: string[]
  problems: string[]
  music_style: string
  look: string
  titles: string[]
  hashtags: string[]
  image_ideas: { at: number; idea: string; prompt: string }[]
}

export interface VisionFrame {
  t: number
  caption: string
  shot: string
  text: string
  issues: string[]
}

export interface VisionResult {
  brief: AiBrief
  frames: VisionFrame[]
  audio?: {
    status: 'analyzed' | 'unavailable' | 'unsupported'
    samples: { start: number; end: number; description: string }[]
  }
  model: string | null
  warning: string
}

export interface MusicStyle {
  id: string
  label: string
  bpm: [number, number]
  caption: string
}

export interface MusicTrackResult {
  path: string
  name: string
  seconds: number
  bpm: number
  key: string
  caption: string
  seed: number
}

export interface MusicSuggestion {
  styles: { id: string; label: string; why: string; caption: string }[]
  custom_prompt: string
  search_terms: string[]
  bpm: number
  engine: 'ai' | 'rules'
  model: string | null
  error: string | null
}

// ── Hugging Face browser ──────────────────────────────────────
export interface HfSection {
  id: string
  label: string
  hint: string
}

export interface HfModelRow {
  id: string
  name: string
  author: string
  downloads: number
  likes: number
  updated: string
  section: string
  reason: string
  runtime: string
  tasks: string[]
  gguf: boolean
  family: string
  generation: string
  size: string
  moe: boolean
  active_b: number
  gated: boolean
  /** False when the hub still lists a repository that has since been deleted. */
  exists: boolean
}

export interface HfFile {
  name: string
  size: number
  url: string
}

/**
 * One quantization of a model, as an all-or-nothing set of files.
 *
 * `files` can hold several entries: a model too big for one file is split into
 * numbered shards by `llama-gguf-split`, and llama.cpp expects all of them under
 * their original names side by side. Downloading one shard of three produces a
 * model that cannot load, which is why the server hands out the whole set.
 */
export interface HfChoice {
  label: string
  role: string
  dynamic: boolean
  bits: number
  shards: number
  size: number
  size_gb: number
  warning: string
  broken: boolean
  /** 'gpu' fully resident, 'ram' streams from system memory, 'no' will not run. */
  fit: 'gpu' | 'ram' | 'no'
  fits_disk: boolean
  fits: boolean
  recommended?: boolean
  files: HfFile[]
  name: string
  folder: string
}

/** A file the runtime needs whatever the user picks, so it is never a choice. */
export interface HfRequired extends HfFile {
  role: string
  required: true
}

export interface HfBenchmark {
  name: string
  score: number
  unit: string
  /** The section heading this score sat under in the card's table. */
  group: string
  /** How many times this model had the highest score against the others in its row. */
  beat: number
  compared: number
}

/** What a model can actually do, read from its own config.json. */
export interface HfAbilities {
  vision: boolean
  video: boolean
  audio: boolean
  moe: boolean
  experts: number
  experts_per_token: number
  active_b: number
  params_b: number
  context: number
  arch: string
  model_type: string
  projector: string
  /** Where the facts came from: its own config, its base model, or its name. */
  based_on: 'config' | 'base_model' | 'name'
  source: string
  list: string[]
}

export interface HfVersionStatus {
  known: boolean
  family?: string
  generation?: string
  latest?: string
  is_latest?: boolean
  newer?: string[]
  note?: string
  /** True when this generation is newer than anything the app knows about. */
  unlisted?: boolean
  specialist?: boolean
}

export interface HfModelInfo {
  ok: boolean
  id: string
  name: string
  author: string
  downloads: number
  likes: number
  updated: string
  gated: boolean
  license: string
  languages: string[]
  section: string
  reason: string
  runtime: string
  tasks: string[]
  needs: string
  family: string
  generation: string
  size: string
  moe: boolean
  active_b: number
  version_status: HfVersionStatus
  abilities: HfAbilities
  siblings: { family: string; generation: string; sizes: HfModelRow[]; moe: HfModelRow[] }
  files: { name: string; size: number }[]
  choices: HfChoice[]
  required: HfRequired[]
  /** Speculative-decoding drafts, explained rather than silently hidden. */
  drafts: { name: string; size: number }[]
  /** How much VRAM a model may take here, in GB (0 when there is no GPU). */
  budget_gb: number
  benchmarks: HfBenchmark[]
  summary: string
}

export interface HfUpgrade {
  id: string
  name: string
  section: string
  have: string
  latest: string
  family: string
  note: string
  newer: string[]
  suggestion: {
    repo?: string
    downloads?: number
    generation?: string
    size?: string
    /** 'same' size as installed, 'any' from the fallback search, or 'different'. */
    size_match?: string
    same_size?: boolean
    /** 'official' when the name was constructed and verified, else 'search'. */
    source?: string
  }
}

/** One thing the first-time setup offers (backend/ai/setup.py). */
export interface SetupItem {
  id: string
  name: string
  why: string
  installed: boolean
  missing_gb: number
  build: boolean
  needs: string[]
  license: string
  download: AiDownload | null
  queued: boolean
  failed: string
}

export interface SetupPlan {
  essentials: SetupItem[]
  extras: SetupItem[]
  machine: { gpu: string; vram_gb: number; disk_free_gb: number; system_ffmpeg: boolean }
  ready: boolean
  busy: boolean
}

/** The tasks a chat model can be routed to by one click ("Use for ..."), in the order they are shown. */
export const MODEL_TASKS: { id: string; label: string }[] = [
  { id: 'autoedit', label: 'Auto Edit' },
  { id: 'plan', label: 'Edit planner' },
  { id: 'verify', label: 'Check text' },
  { id: 'emphasis', label: 'Highlights' },
  { id: 'translate', label: 'Translation' },
  { id: 'vision', label: 'Video understanding' },
  { id: 'ideas', label: 'Ideas' },
  { id: 'effects', label: 'Effects' },
]

/** Sets a task's route to a local model (the other route settings stay as they are). */
export async function routeToModel(task: { id: string; route: AiRoute }, modelId: string): Promise<void> {
  const res = await fetch(`/api/ai/routes/${task.id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...task.route, source: 'local', local_model: modelId, provider_id: '', model: '' }),
  })
  if (!res.ok) throw new Error(errorText(await res.json().catch(() => ({})), 'Could not save'))
}
