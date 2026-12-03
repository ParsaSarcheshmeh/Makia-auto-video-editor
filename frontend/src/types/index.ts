export interface VideoMetadata {
  width: number
  height: number
  aspect_ratio: string
  is_portrait: boolean
  fps: number
  duration: number
  vcodec: string
  acodec: string
  pix_fmt: string
  bitrate_kbps: number
  size_bytes: number
  has_audio: boolean
  audio_sample_rate: number
  audio_channels: number
  audio_bitrate_kbps: number
}

export interface VisualMetrics {
  sharpness_score: number
  sharpness_raw: number
  noise_score: number
  noise_raw: number
  blockiness_score: number
  contrast_score: number
  exposure_status: string
  vibrance_score: number
  banding_detected: boolean
  letterbox_detected: boolean
  crop_recommendation?: string | null
}

export interface AudioMetrics {
  integrated_loudness_lufs: number
  loudness_range_lu: number
  true_peak_dbfs: number
  low_rumble_ratio: number
  vocal_presence_score: number
  noise_floor_db?: number
  noise_score?: number
  hiss_ratio?: number
  loudness_status: string
}

export interface QualityReport {
  file_path: string
  metadata: VideoMetadata
  visual: VisualMetrics
  audio: AudioMetrics
  overall_quality_score: number
  summary: string
  recommendations: string[]
  suggested_enhancements: Record<string, any>
  suggested_compression: Record<string, any>
}

export interface Word {
  id: string
  text: string
  start: number
  end: number
  confidence?: number
  is_important?: boolean
  custom_color?: string | null
  emoji?: string | null
}

export interface Caption {
  id: string
  start: number
  end: number
  text: string
  words: Word[]
  /** Set by AI translation: the text before translating, so it can be restored. */
  original?: { text: string; words: Word[] }
  /** This subtitle's own look: preset fields that replace the global style for this caption only. */
  look?: CaptionLook
  /** Who says it (1, 2, ...), when the speakers were found (lib/speakers.ts). */
  speaker?: number
}

export interface SubtitlePreset {
  id: string
  name: string
  category: string
  description?: string
  font_family: string
  font_weight: string
  font_size: number
  important_font_family?: string
  important_font_weight?: string
  important_font_size?: number
  text_transform?: string
  primary_color: string
  active_color: string
  important_color: string
  outline_width: number
  outline_color: string
  shadow_size: number
  shadow_color: string
  glow_color?: string | null
  box_enabled: boolean
  box_color: string
  box_active_text_color: string
  box_important_color?: string
  box_opacity: number
  box_corner_radius: number
  box_padding_x: number
  box_padding_y: number
  animation_type: string
  pop_scale: number
  pop_duration: number
  emoji_enabled: boolean
  emoji_position: string
  emoji_animation: string
  position_from_bottom_pct: number
  horizontal_align: string
  line_spacing: number
  word_spacing: number
  max_words_per_line: number
  is_custom?: boolean
  /** Extras a caption look can switch on (also settable on a whole style): a halo, a plate behind the line, a bar under it. */
  glow_strength?: number
  plate_enabled?: boolean
  plate_color?: string
  plate_opacity?: number
  plate_radius?: number
  plate_padding_x?: number
  plate_padding_y?: number
  plate_border_color?: string
  plate_border_width?: number
  accent_enabled?: boolean
  accent_color?: string
  accent_height?: number
}

/** A caption's own look: any of the style fields. Missing fields follow the global style. */
export type CaptionLook = Partial<SubtitlePreset>

/** A picture, sticker or picture-in-picture video layered over the clip.
 *  x/y are the centre in % of the frame, scale is the width in % of the frame,
 *  start/end are source seconds (like everything on the timeline). */
export interface PictureOverlay {
  id: string
  path: string
  url: string
  name: string
  x: number
  y: number
  scale: number
  opacity: number
  start: number
  end: number
  kind?: 'image' | 'sticker' | 'video'
  rotation?: number
  hflip?: boolean
  fadeIn?: number
  fadeOut?: number
  /** A still picture's slow move: it grows by this share of its size while shown (negative: starts bigger and settles). */
  push?: number
  /** The time the move is measured over, when it is not the layer's own start and end. */
  pushStart?: number
  pushEnd?: number
  /** Chroma key ("green screen"): this colour becomes transparent. */
  keyColor?: string | null
  keySimilarity?: number
  /** Video layers only: offset into the layer file and its own sound level. */
  trimIn?: number
  volume?: number
  mediaDuration?: number
  /** Set on pictures made by Auto Edit: what they show and how the AI judged them. */
  ai?: AiPictureMeta
}

export interface AiPictureMeta {
  concept: string
  keyword?: string
  prompt: string
  score?: number
  flagged?: boolean
  sentence?: string
  /** The director's reason, the layout it chose and how long it meant the picture to stay. */
  why?: string
  layout?: 'cutaway' | 'card'
  hold?: number
  strength?: string
  /** What the picture is: a thing, an action, or a "do not" (drawn crossed out); and whether it arrives before, with or after its word. */
  kind?: string
  timing?: string
  /** Set on the red "do not" mark that lands on a picture: the id of the picture it belongs to. It moves and leaves with that picture. */
  stamp_of?: string
}

export interface TextOverlay {
  id: string
  text: string
  x: number
  y: number
  size: number
  color: string
  bold: boolean
  font?: string
  start: number
  end: number
  outline?: number
  outlineColor?: string
  box?: boolean
  boxColor?: string
  boxOpacity?: number
  anim?: TextAnim
}

export type TextAnim = 'none' | 'fade' | 'pop' | 'slide_up' | 'slide_down' | 'zoom' | 'spin' | 'typewriter' | 'blink'

/** Effects applied to one audio stream (the clip's own sound or a track). */
export interface AudioFx {
  preset: string
  bass: number
  mid: number
  treble: number
  /** Semitones, -12..12, duration kept. */
  pitch: number
  denoise: boolean
  normalize: boolean
}

export const DEFAULT_AUDIO_FX: AudioFx = {
  preset: 'none',
  bass: 0,
  mid: 0,
  treble: 0,
  pitch: 0,
  denoise: false,
  normalize: false,
}

/** An added sound: music, a sound effect, a voice-over or any audio file.
 *  `start` is the source second of the clip where it begins; it then plays at
 *  normal speed from `trimIn` for `duration` seconds (0 = to the end). */
export interface AudioTrack {
  id: string
  name: string
  path: string
  url: string
  kind: 'music' | 'sfx' | 'voice' | 'audio'
  start: number
  trimIn: number
  duration: number
  mediaDuration: number
  volume: number
  fadeIn: number
  fadeOut: number
  loop: boolean
  duck: boolean
  duckAmount: number
  speed: number
  muted: boolean
  fx: AudioFx
  credit?: string
  beats?: number[]
}

export interface EditCrop {
  x: number
  y: number
  w: number
  h: number
}

export interface EditFilters {
  brightness: number
  contrast: number
  saturation: number
  blur: number
  grayscale: number
  vignette: number
}

export interface EditCanvas {
  ratio: 'original' | '9:16' | '16:9' | '1:1' | '4:5' | '4:3' | '3:4' | '21:9'
  fit: 'fit' | 'fill'
  bg: 'blur' | 'color' | 'black'
  color: string
  blur: number
}

export interface EditAdjust {
  temperature: number
  tint: number
  hue: number
  vibrance: number
  gamma: number
  sharpen: number
  fade: number
  highlights: number
  shadows: number
}

export interface EditOutput {
  format: 'mp4' | 'webm' | 'gif' | 'mp3' | 'wav'
  resolution: string
  fps: number
  quality: 'high' | 'medium' | 'small'
}

export interface FreezeFrame {
  at: number
  duration: number
}

/** A punch-in zoom between two source seconds; amount 0..1 = +5%..+45%. */
export interface ZoomMoment {
  start: number
  end: number
  amount: number
  /** Seconds to ease in / out (default 0.25): a hard 0.03 hides behind a jump cut, a long one is a slow push. */
  ramp?: number
  ramp_in?: number
  ramp_out?: number
  /** Where to zoom toward, as a fraction of the frame (the presenter's face). Default: the middle. */
  fx?: number
  fy?: number
}

/** How a clip sits in the frame. x / y are the centre in % of the frame, scale a multiple of "fitted", opacity 0..1. */
export interface ClipTransform {
  tiltX?: number
  tiltY?: number
  x: number
  y: number
  scale: number
  rotation: number
  hflip: boolean
  vflip: boolean
  opacity: number
}

export const DEFAULT_TRANSFORM: ClipTransform = { x: 50, y: 50, scale: 1, rotation: 0, hflip: false, vflip: false, opacity: 1 }

/**
 * One piece on the main video track, placed in TIMELINE seconds (what the exported video lasts), like a clip in
 * Premiere or CapCut. A video clip plays `srcIn..srcOut` of its file at `speed` (so it lasts `(srcOut - srcIn) / speed`);
 * a picture clip shows for `srcOut - srcIn` seconds; a freeze clip holds the frame at `srcIn` for `srcOut - srcIn` seconds.
 */
export interface Clip {
  id: string
  kind: 'video' | 'image' | 'freeze'
  path: string
  url: string
  name: string
  /** Length of the whole file (0 for a picture). */
  sourceDuration: number
  hasAudio: boolean
  /** Size of the picture as it is shown (a turned phone video is portrait). The first clip sets the size of the whole frame. */
  width: number
  height: number
  srcIn: number
  srcOut: number
  start: number
  speed: number
  reverse: boolean
  volume: number
  muted: boolean
  fadeIn: number
  fadeOut: number
  transform: ClipTransform
  filters: Partial<EditFilters>
  look: string
  lookStrength: number
  adjust?: Partial<EditAdjust>
  /** A transition from the clip before this one. */
  transition?: { type: string; duration: number }
  /** 0 or missing: the main track. 1 and up: video tracks stacked above it (a higher number is in front). */
  track?: number
  /** How this clip mixes with what is behind it (only visible when something is behind it). */
  blend?: BlendMode
  mask?: ClipMask
  /** Moves over time, per property; see lib/motion.ts. */
  keyframes?: Keyframes
  /** A speed ramp: multiplies `speed` along the clip's media. See lib/motion.ts. */
  curve?: SpeedPoint[]
}

export type BlendMode = 'normal' | 'multiply' | 'screen' | 'overlay' | 'darken' | 'lighten' | 'dodge' | 'burn' | 'softlight' | 'hardlight' | 'difference' | 'exclusion' | 'add'

export type Ease = 'linear' | 'in' | 'out' | 'inout' | 'hold'
export type Animatable = 'x' | 'y' | 'scale' | 'rotation' | 'opacity' | 'tiltX' | 'tiltY'
export interface Keyframe {
  /** Seconds from the start of the clip, on the timeline. */
  t: number
  v: number
  ease: Ease
}
export type Keyframes = Partial<Record<Animatable, Keyframe[]>>

/** One point of a speed ramp: `at` is how far through the clip's media (0 to 1), `speed` multiplies the clip's speed. */
export interface SpeedPoint {
  at: number
  speed: number
}

export type MaskShape = 'circle' | 'rect' | 'linear' | 'mirror' | 'heart' | 'star'

/** Shows only part of a clip. x, y, w, h are % of the frame; feather is the soft edge in % of the short side; radius rounds a rectangle. */
export interface ClipMask {
  shape: MaskShape
  x: number
  y: number
  w: number
  h: number
  rotation: number
  feather: number
  radius: number
  invert: boolean
}

export const DEFAULT_MASK: ClipMask = { shape: 'circle', x: 50, y: 50, w: 60, h: 60, rotation: 0, feather: 6, radius: 0, invert: false }

/** One clean-up made in the Studio: the file it was made from, the new file that replaced it in the clips, and what it did. */
export interface CleanupStep {
  id: string
  kind: 'sound' | 'picture' | 'both' | 'compress'
  label: string
  from: string
  to: string
  at: number
}

export interface Marker {
  id: string
  t: number
  label: string
  color: string
}

/** Filters that act on part of the footage only (source seconds). The basic sliders, a look, and fine adjustments, like the whole-clip ones. */
export interface FxRange {
  id: string
  name?: string
  start: number
  end: number
  filters: Partial<EditFilters>
  look: string
  lookStrength: number
  adjust?: Partial<EditAdjust>
  effects?: Record<string, number>
}

export interface CustomFxNode {
  type: string
  params: Record<string, number | string>
}

/** A person speaking in the video: the name shown in the panel and the colour of their subtitles. */
export interface SpeakerInfo {
  id: number
  name: string
  color: string
}

export interface EditState {
  trimStart: number
  trimEnd: number
  volume: number
  fadeIn: number
  fadeOut: number
  speed: number
  cuts: number[][]
  crop: EditCrop
  rotate: number
  hflip: boolean
  vflip: boolean
  filters: EditFilters
  look: string
  lookStrength: number
  adjust: EditAdjust
  effects: Record<string, number>
  /** Effect nodes (bloom, duotone, ...) made by hand or by the AI effect creator. */
  customFx: CustomFxNode[]
  stabilize: boolean
  canvas: EditCanvas
  transition: string
  vfadeIn: number
  vfadeOut: number
  playback: 'normal' | 'reverse' | 'boomerang'
  freezes: FreezeFrame[]
  zooms: ZoomMoment[]
  /** Filters for chosen stretches of the footage. */
  fxRanges: FxRange[]
  /** The main video track: pieces of video and pictures in timeline time. Empty only before a video is loaded. */
  clips: Clip[]
  markers: Marker[]
  /** The people found by "Find the speakers", with their names and colours. */
  speakers?: SpeakerInfo[]
  /** AI clean-ups already applied to a source file (noise removed, picture improved); each can be undone. */
  cleanups: CleanupStep[]
  /** Pieces of the main track snap together and closing a gap is automatic (CapCut's main-track magnet). */
  magnet: boolean
  /** Cutting time out of the main track (or putting time in) moves subtitles, pictures, titles, sounds, zooms and filters with it. */
  linked: boolean
  audioFx: AudioFx
  output: EditOutput
}

export const DEFAULT_ADJUST: EditAdjust = {
  temperature: 0,
  tint: 0,
  hue: 0,
  vibrance: 0,
  gamma: 1,
  sharpen: 0,
  fade: 0,
  highlights: 0,
  shadows: 0,
}

export const DEFAULT_CANVAS: EditCanvas = { ratio: 'original', fit: 'fit', bg: 'blur', color: '#000000', blur: 0.6 }
export const DEFAULT_OUTPUT: EditOutput = { format: 'mp4', resolution: 'source', fps: 0, quality: 'high' }

export const DEFAULT_EDIT: EditState = {
  trimStart: 0,
  trimEnd: 0,
  volume: 1,
  fadeIn: 0,
  fadeOut: 0,
  speed: 1,
  cuts: [],
  crop: { x: 0, y: 0, w: 100, h: 100 },
  rotate: 0,
  hflip: false,
  vflip: false,
  filters: { brightness: 0, contrast: 1, saturation: 1, blur: 0, grayscale: 0, vignette: 0 },
  look: 'none',
  lookStrength: 1,
  adjust: DEFAULT_ADJUST,
  effects: {},
  customFx: [],
  stabilize: false,
  canvas: DEFAULT_CANVAS,
  transition: 'none',
  vfadeIn: 0,
  vfadeOut: 0,
  playback: 'normal',
  freezes: [],
  zooms: [],
  fxRanges: [],
  clips: [],
  markers: [],
  cleanups: [],
  magnet: true,
  linked: true,
  audioFx: DEFAULT_AUDIO_FX,
  output: DEFAULT_OUTPUT,
}

export const DEFAULT_TEXT_OVERLAY: Omit<TextOverlay, 'id'> = {
  text: 'عنوان',
  x: 50,
  y: 20,
  size: 8,
  color: '#FFFFFF',
  bold: true,
  start: 0,
  end: 3,
  font: 'Lalezar',
  outline: 3,
  outlineColor: '#000000',
  box: false,
  boxColor: '#000000',
  boxOpacity: 0.85,
  anim: 'pop',
}

export interface NormalizeReport {
  engine?: string
  captions_in?: number
  captions_out?: number
  words_before?: number
  words_after?: number
  captions_changed?: number
  suspect_hallucinations?: string[]
  changes?: { caption_id: string; before: string; after: string }[]
  rules?: NormalizeReport
  ai?: {
    engine?: string
    available?: boolean
    used?: boolean
    model?: string | null
    endpoint?: string | null
    captions_fixed?: number
    lines_rejected?: number
    error?: string | null
  }
}

export interface ProgressState {
  task_id: string
  stage: string
  percent: number
  message?: string
  fps?: number
  speed?: string
  words?: number
  batches?: number
  captions_fixed?: number
  done?: boolean
  error?: string
  output_path?: string
  output_name?: string
  size_bytes?: number
  analysis?: Analysis
  normalize_report?: NormalizeReport | null
  result?: {
    captions?: Caption[]
    waveform?: number[]
  }
}

export interface Suggestion {
  id: string
  kind: string
  start: number
  end: number
  title: string
  detail: string
  action: 'cut' | 'image' | 'title' | 'music' | 'zoom' | 'normalize' | 'none'
  severity: 'high' | 'medium' | 'low'
}

export interface TimeRange {
  start: number
  end: number
}

export interface Analysis {
  duration: number
  pace_score: number
  cuts_per_minute: number
  suggestions: Suggestion[]
  audio: {
    has_audio: boolean
    silences: TimeRange[]
    silent_seconds?: number
    speech_ratio: number
    loudness: number[]
    peak_db?: number
    threshold_db?: number
  }
  video: {
    scenes: number[]
    static: TimeRange[]
    black: TimeRange[]
    motion: number[]
  }
}

export interface MusicResult {
  id: string
  title: string
  creator: string
  duration: number
  url: string
  page_url: string
  license: string
  license_label: string
  license_url: string
  attribution: string
  needs_credit: boolean
  commercial_ok: boolean
  source: string
  genres: string[]
}

export interface CatalogItem {
  id: string
  name: string
  group: string
  css?: string
}

export interface EffectsCatalog {
  looks: CatalogItem[]
  video_effects: CatalogItem[]
  transitions: { id: string; name: string; blend?: boolean }[]
  audio_presets: CatalogItem[]
}

export type StudioTab = 'auto' | 'agent' | 'review' | 'studio' | 'editor' | 'edit' | 'layers' | 'audio' | 'effects' | 'analyze' | 'enhance' | 'create' | 'models' | 'share'

/** What the Studio tab is editing: a subtitle, a picture layer or a title. */
export type StudioSelection = {
  kind: 'caption' | 'overlay' | 'text' | 'track' | 'zoom' | 'cut' | 'freeze' | 'fx' | 'video' | 'clip' | 'transition' | 'marker'
  /** An id, or for cuts, zooms and freezes the position in their list. */
  id: string
} | null
