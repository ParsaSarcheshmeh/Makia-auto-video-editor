import type { AudioTrack, Caption, Clip, EditState, PictureOverlay, ProgressState, StudioSelection, StudioTab, SubtitlePreset, TextOverlay, Word } from '../../types'
import type { DoubtfulWord, FixedWord, PictureResult } from '../../lib/manual'
import type { MediaItem } from '../../lib/media'
import type { TimelineAction } from '../Timeline/Timeline'
import type { TidyItem } from '../../lib/tidy'
import type { SpeakerTurn } from '../../lib/speakers'

type CaptionSetter = (next: Caption[] | ((prev: Caption[]) => Caption[]), opts?: { coalesce?: boolean }) => void

/** Pictures made from one description, kept while the person works so a good one can be added later. */
export interface PictureBatch {
  id: string
  description: string
  result: PictureResult
}

/** Everything the Studio tab's panels need from the app, in one object so each panel takes a single prop. */
export interface StudioCtx {
  videoPath: string | null
  /** Length of the part of the video that is kept (seconds). */
  duration: number
  currentTime: number
  seek: (t: number) => void
  /** Size of the picture as it is shown (a phone video turned sideways is portrait here). */
  frame: { w: number; h: number }
  language: string

  preset: SubtitlePreset
  presets: SubtitlePreset[]

  captions: Caption[]
  setCaptions: CaptionSetter
  /** A transcript is in seconds of the file; this puts its words where those seconds still are on the timeline. */
  mapTranscript: (captions: Caption[]) => Caption[]
  activeCaptionId: string | null
  selection: StudioSelection
  select: (selection: StudioSelection) => void
  /** True when the subtitle being edited was picked by hand; false when it simply follows the playhead. */
  pinned: boolean
  followPlayhead: () => void
  focusNonce: number

  overlays: PictureOverlay[]
  addPicture: (overlay: Omit<PictureOverlay, 'id'>) => string
  updateOverlay: (id: string, patch: Partial<PictureOverlay>, opts?: { coalesce?: boolean }) => void
  removeOverlay: (id: string) => void
  duplicateOverlay: (id: string) => void
  reorderOverlay: (id: string, dir: -1 | 1) => void

  edit: EditState
  patchEdit: (patch: Partial<EditState>) => void
  setClips: (next: Clip[] | ((prev: Clip[]) => Clip[]), opts?: { coalesce?: boolean }) => void
  onAction: (action: TimelineAction) => void
  media: MediaItem[]
  importMedia: (files: FileList | File[]) => void
  addMedia: (item: MediaItem, lane: 'video' | 'overlay' | 'audio' | 'layer') => void
  removeMedia: (id: string) => void
  /** AI clean-ups made before exporting: which one is running, run one, a short before/after, and undo one that was applied. */
  cleaning: 'sound' | 'picture' | null
  /** Changes made by the AI are not the user's wording fixes: call this around them so the studio does not learn from them. */
  pauseLearning: () => void
  /** Goes up when something new was learned (the memory panel reloads on it). */
  memoryTick: number
  applyMemory: () => void
  /** Look for dead air and hiccups, and cut the chosen ones in one undoable step. */
  tidyScan: (o: { deadAir: boolean; hiccups: boolean; fillers: boolean; minGap: number; keep: number }) => Promise<{ items: TidyItem[]; notes: string[] }>
  tidyApply: (items: TidyItem[]) => number
  /** Who speaks when on the timeline (the scan is kept for the next ask, so asking again is quick); null when no clip has sound or the model is missing. */
  speakersScan: () => Promise<{ turns: SpeakerTurn[]; notes: string[] } | null>
  runCleanup: (kind: 'sound' | 'picture', config: Record<string, unknown>, label: string) => void
  previewCleanup: (kind: 'sound' | 'picture', config: Record<string, unknown>) => Promise<string | null>
  revertCleanup: (id: string) => void
  /** The draft this project is saved to (null: not saved yet), and the buttons that save or list drafts. */
  draft: { name: string; state: 'saved' | 'saving' | 'unsaved' | 'error' } | null
  saveDraft: () => void
  openDrafts: () => void
  /** Put a sound file on the timeline as a voice-over (at `start`, or the playhead). */
  addSound: (sound: { path: string; url: string; name: string; duration: number }, start?: number) => Promise<void>
  /** Length of the whole source clip (seconds), regardless of the trim. */
  mediaDuration: number
  tracks: AudioTrack[]
  updateTrack: (id: string, patch: Partial<AudioTrack>) => void
  removeTrack: (id: string) => void

  texts: TextOverlay[]
  addText: (preset?: Partial<TextOverlay>) => string
  updateText: (id: string, patch: Partial<TextOverlay>, opts?: { coalesce?: boolean }) => void
  removeText: (id: string) => void

  doubtful: DoubtfulWord[]
  setDoubtful: (next: DoubtfulWord[]) => void
  fixed: FixedWord[]
  setFixed: (next: FixedWord[]) => void
  batches: PictureBatch[]
  setBatches: (next: PictureBatch[] | ((prev: PictureBatch[]) => PictureBatch[])) => void

  fastTranscribe: () => void
  isTranscribing: boolean
  progress: ProgressState | null
  autoCorrect: () => void
  isNormalizing: boolean
  openEmoji: (word: Word, captionId: string) => void
  openTab: (tab: StudioTab) => void
  openModels: () => void
  openMusic: () => void
  addZoomHere: () => void
  addImagesFromFiles: () => void

  render: () => void
  rendering: boolean
  finalVideo: { url: string; name: string } | null
}
