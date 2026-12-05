import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Menu, X, Save, Upload, FolderOpen, Mic, Download, Undo2, Redo2, Sparkles, Captions, Clock, SlidersHorizontal, Film, Layers, Music, Wand2, ScanSearch, Share2, Lightbulb, Brain, Zap, ClipboardCheck, Clapperboard, MessageSquareText } from 'lucide-react'
import { Header } from './components/Header'
import { toast, ToastHost } from './lib/toast'
import { useHistory } from './hooks/useHistory'
import { useMediaQuery } from './hooks/useMediaQuery'
import { VideoPlayer } from './components/Player/VideoPlayer'
import { Timeline } from './components/Timeline/Timeline'
import { SubtitleInspector } from './components/Editor/SubtitleInspector'
import { PresetGallery } from './components/Presets/PresetGallery'
import { QualityPanel } from './components/Enhancement/QualityPanel'
import { OpenLocalModal } from './components/OpenLocalModal'
import { BrandMark, Wordmark } from './components/Brand'
import { LookPicker } from './components/LookPicker'
import { EmojiPickerModal } from './components/EmojiPicker/EmojiPickerModal'
import { ExportModal } from './components/ExportModal'
import { EditPanel } from './components/Editor/EditPanel'
import { LayersPanel } from './components/Layers/LayersPanel'
import { AudioPanel } from './components/Audio/AudioPanel'
import { MusicLibrary } from './components/Audio/MusicLibrary'
import type { LibraryPick } from './components/Audio/MusicLibrary'
import { EffectsPanel } from './components/Effects/EffectsPanel'
import { AnalyzePanel } from './components/Analyze/AnalyzePanel'
import { ModelsPanel } from './components/AI/ModelsPanel'
import { AiSubtitlePanel } from './components/AI/AiSubtitlePanel'
import { CustomEffects } from './components/AI/CustomEffects'
import { MusicGenerator } from './components/AI/MusicGenerator'
import { CreatePanel } from './components/Create/CreatePanel'
import type { CreateSection } from './components/Create/CreatePanel'
import { AiProvider } from './lib/aiContext'
import { SetupWelcome } from './components/AI/SetupWelcome'
import { mediaUrl } from './lib/ai'
import { SpokenLanguageProvider, useSpokenLanguage } from './lib/spokenLanguage'
import type { VisionResult } from './lib/ai'
import { SharePanel } from './components/Share/SharePanel'
import { AutoPanel } from './components/Auto/AutoPanel'
import { AgentChat } from './components/Agent/AgentChat'
import { CoverPanel } from './components/Agent/CoverPanel'
import { ReviewPanel } from './components/Auto/ReviewPanel'
import { StudioTools } from './components/Studio/StudioTools'
import { StudioInspector } from './components/Studio/StudioInspector'
import type { PictureBatch, StudioCtx } from './components/Studio/types'
import { addedWords, duplicate as duplicateCaption, handEdits, retime, snapshotOf, subtitleEdits, withWordTimes } from './lib/captions'
import type { CaptionSnapshot } from './lib/captions'
import { normaliseTracks } from './lib/audio'
import { byStart, clipAt, clipEnd, clipLength, duplicateClip, editPoints, freeTrack, freezeFrame, insertClip, keepRange, mainClips, nextEdit, normaliseClips, nudgeClip, pasteClips, previousEdit, removeClips, removeRange, sourceTime, splitAt, timelineEnd, timeOfSource, trackOf, trimToPlayhead, trimToWindow } from './lib/clips'
import { clipFromMedia, describeMedia, importFile } from './lib/media'
import { createDraft, getDraft, updateDraft } from './lib/drafts'
import { learnEdit, noteSubtitleEdit, placeWords } from './lib/memory'
import { fileItems, mergeRanges, removeAll, wordsOfFile } from './lib/tidy'
import { turnsOnTimeline } from './lib/speakers'
import type { SpeakerTurn } from './lib/speakers'
import type { FileItem } from './lib/tidy'
import type { TidyItem } from './lib/tidy'
import { DraftsModal } from './components/Drafts/DraftsModal'
import type { MediaItem } from './lib/media'
import { rippleInsert, rippleRemove } from './lib/ripple'
import { VoiceRecorder } from './components/Audio/VoiceRecorder'
import type { Lane, Tool } from './components/Timeline/Timeline'
import { captionsToTimeline, mapFromClips, migrateProject } from './lib/migrate'
import type { SourceFile } from './lib/migrate'
import type { PlayerControl } from './components/Player/usePlayback'
import type { TimelineAction } from './components/Timeline/Timeline'
import { placementFields } from './components/Studio/pictureActions'
import { addVariant } from './components/Studio/PictureMaker'
import type { DragAsset } from './lib/assets'
import type { DoubtfulWord, FixedWord } from './lib/manual'
import { errorText, getJSON, postJSON, runTask, streamUrl } from './lib/api'
import { sendOutcome } from './lib/auto'
import type {
  Analysis,
  AudioTrack,
  Caption,
  Clip,
  EditState,
  PictureOverlay,
  ProgressState,
  QualityReport,
  CleanupStep,
  StudioSelection,
  StudioTab,
  SubtitlePreset,
  TextOverlay,
  VideoMetadata,
  Word
} from './types'
import { DEFAULT_AUDIO_FX, DEFAULT_EDIT, DEFAULT_TEXT_OVERLAY } from './types'

// Every nested object is copied so edits never mutate the shared defaults.
const freshEdit = (): EditState => ({
  ...DEFAULT_EDIT,
  crop: { ...DEFAULT_EDIT.crop },
  filters: { ...DEFAULT_EDIT.filters },
  adjust: { ...DEFAULT_EDIT.adjust },
  canvas: { ...DEFAULT_EDIT.canvas },
  output: { ...DEFAULT_EDIT.output },
  audioFx: { ...DEFAULT_EDIT.audioFx },
  effects: {},
  customFx: [],
  cuts: [],
  freezes: [],
  zooms: [],
  fxRanges: [],
  cleanups: [],
})

/** Saved edits from older versions lack newer fields; fill them in. */
const mergeEdit = (saved: Partial<EditState>): EditState => {
  const base = freshEdit()
  return {
    ...base,
    ...saved,
    crop: { ...base.crop, ...(saved.crop || {}) },
    filters: { ...base.filters, ...(saved.filters || {}) },
    adjust: { ...base.adjust, ...(saved.adjust || {}) },
    canvas: { ...base.canvas, ...(saved.canvas || {}) },
    output: { ...base.output, ...(saved.output || {}) },
    audioFx: { ...base.audioFx, ...(saved.audioFx || {}) },
    customFx: Array.isArray(saved.customFx) ? saved.customFx : [],
    fxRanges: Array.isArray(saved.fxRanges) ? saved.fxRanges : [],
    cleanups: Array.isArray(saved.cleanups) ? saved.cleanups : [],
    clips: normaliseClips(Array.isArray(saved.clips) ? saved.clips : []),
  }
}

const uid = (prefix: string) => `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`

// ── Local project persistence (survives browser refresh) ──
const projectKey = (video: string) => `vse:proj:${video}`
const PRESET_KEY = 'vse:preset'
const LAST_VIDEO_KEY = 'vse:last-video'

interface SavedProject {
  captions?: Caption[]
  overlays?: PictureOverlay[]
  texts?: TextOverlay[]
  edit?: EditState
  tracks?: AudioTrack[]
  vision?: VisionResult | null
  media?: MediaItem[]
  preset?: SubtitlePreset
  ts?: number
}

function loadProject(video: string): SavedProject | null {
  try {
    const raw = localStorage.getItem(projectKey(video))
    return raw ? (JSON.parse(raw) as SavedProject) : null
  } catch {
    return null
  }
}

/**
 * A caption from outside the studio (a draft made by hand, or the assistant's project) may leave `words` off; every
 * caption the editor works with carries them, and the subtitle inspector, the word timings and the wording memory all
 * read that array, so it is filled in once here instead of every reader having to check.
 */
function withWords(list: Caption[] | undefined): Caption[] {
  return (list ?? []).map((c) => (Array.isArray(c.words) ? c : { ...c, words: [] }))
}

/** Everything the hands edit: one undo history moves through changes to any part of it. */
interface EditorDoc {
  captions: Caption[]
  overlays: PictureOverlay[]
  texts: TextOverlay[]
  tracks: AudioTrack[]
  edit: EditState
}
const EMPTY_DOC: EditorDoc = { captions: [], overlays: [], texts: [], tracks: [], edit: freshEdit() }

export function App() {
  const [currentVideo, setCurrentVideo] = useState<string | null>(null)
  const [metadata, setMetadata] = useState<VideoMetadata | null>(null)
  const [qualityReport, setQualityReport] = useState<QualityReport | null>(null)
  // One undo history for everything the hands edit: subtitles, pictures and titles move together.
  const [doc, history] = useHistory<EditorDoc>(EMPTY_DOC)
  const { captions, overlays, texts, tracks, edit } = doc
  const patchDoc = history.set
  // Loading a project replaces everything: the wording-fix observer (below) starts again from what was loaded.
  const learnEpoch = useRef(0)
  const learnPause = useRef(0)
  const resetDoc: typeof history.reset = (value) => {
    learnEpoch.current++
    history.reset(value)
  }
  /** Changes made by the AI (transcription, auto-correct, emojis) are not the user's wording fixes: do not learn from them. */
  const pauseLearning = (ms = 3000) => {
    learnPause.current = Date.now() + ms
  }
  const setCaptions = useCallback(
    (next: Caption[] | ((prev: Caption[]) => Caption[]), opts?: { coalesce?: boolean }) =>
      patchDoc((d) => {
        const value = typeof next === 'function' ? next(d.captions) : next
        return value === d.captions ? d : { ...d, captions: value }
      }, opts),
    [patchDoc],
  )
  const setOverlays = useCallback(
    (next: PictureOverlay[] | ((prev: PictureOverlay[]) => PictureOverlay[]), opts?: { coalesce?: boolean }) =>
      patchDoc((d) => {
        const value = typeof next === 'function' ? next(d.overlays) : next
        return value === d.overlays ? d : { ...d, overlays: value }
      }, opts),
    [patchDoc],
  )
  const setTexts = useCallback(
    (next: TextOverlay[] | ((prev: TextOverlay[]) => TextOverlay[]), opts?: { coalesce?: boolean }) =>
      patchDoc((d) => {
        const value = typeof next === 'function' ? next(d.texts) : next
        return value === d.texts ? d : { ...d, texts: value }
      }, opts),
    [patchDoc],
  )
  const setEdit = useCallback(
    (next: EditState | ((prev: EditState) => EditState), opts?: { coalesce?: boolean }) =>
      patchDoc((d) => {
        const value = typeof next === 'function' ? next(d.edit) : next
        return value === d.edit ? d : { ...d, edit: value }
      }, opts),
    [patchDoc],
  )
  const setTracks = useCallback(
    (next: AudioTrack[] | ((prev: AudioTrack[]) => AudioTrack[]), opts?: { coalesce?: boolean }) =>
      patchDoc((d) => {
        const value = typeof next === 'function' ? next(d.tracks) : next
        return value === d.tracks ? d : { ...d, tracks: value }
      }, opts),
    [patchDoc],
  )
  const [waveform, setWaveform] = useState<number[]>([])
  const [activeCaptionId, setActiveCaptionId] = useState<string | null>(null)
  // Studio tab: what is picked for editing, whether a subtitle is pinned (else the editor follows the playhead), and the AI's lists.
  const [selection, setSelection] = useState<StudioSelection>(null)
  const [pinned, setPinned] = useState(false)
  const [focusNonce, setFocusNonce] = useState(0)
  const [doubtful, setDoubtful] = useState<DoubtfulWord[]>([])
  const [fixed, setFixed] = useState<FixedWord[]>([])
  const [batches, setBatches] = useState<PictureBatch[]>([])
  const [studioPane, setStudioPane] = useState<'make' | 'edit'>('make')
  const [tool, setTool] = useState<Tool>('select')
  const [range, setRange] = useState<{ start: number; end: number } | null>(null)
  const [media, setMedia] = useState<MediaItem[]>([])
  const [recording, setRecording] = useState<number | null>(null)
  const clipboard = useRef<{ kind: 'clip' | 'overlay' | 'text' | 'track' | 'caption'; items: unknown[] } | null>(null)
  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => undefined)

  // Presets
  const [presets, setPresets] = useState<SubtitlePreset[]>([])
  const [selectedPreset, setSelectedPreset] = useState<SubtitlePreset>({
    id: 'shifting_box_solar_yellow',
    name: 'Shifting Pill • Solar Yellow',
    category: 'viral',
    font_family: 'Vazirmatn',
    font_weight: 'Bold',
    font_size: 58.0,
    important_font_family: 'Lalezar',
    primary_color: '#FFFFFF',
    active_color: '#FFE600',
    important_color: '#FF3355',
    outline_width: 4.0,
    outline_color: '#000000',
    shadow_size: 4.0,
    shadow_color: '#000000',
    box_enabled: true,
    box_color: '#FFE600',
    box_active_text_color: '#000000',
    box_opacity: 1.0,
    box_corner_radius: 8.0,
    box_padding_x: 20.0,
    box_padding_y: 12.0,
    animation_type: 'shifting_box',
    pop_scale: 1.14,
    pop_duration: 0.13,
    emoji_enabled: true,
    emoji_position: 'above',
    emoji_animation: 'pop',
    position_from_bottom_pct: 13.0,
    horizontal_align: 'center',
    line_spacing: 1.30,
    word_spacing: 18.0,
    max_words_per_line: 4,
  })

  // Playback
  const [currentTime, setCurrentTime] = useState<number>(0.0)
  // `mediaDuration` is the length of the loaded file; `duration` is the length of the timeline (what an export lasts).
  const [mediaDuration, setMediaDuration] = useState<number>(0.0)
  const duration = edit.clips.length > 0 ? timelineEnd(edit.clips) : mediaDuration
  const playerControl = useRef<PlayerControl | null>(null)
  const videoPathRef = useRef<string | null>(null)
  // The latest project for callbacks that run after a background task finishes.
  const docRef = useRef(doc)
  docRef.current = doc
  const videoRef = useRef<HTMLVideoElement | null>(null)

  // Modals & Navigation
  const [activeTab, setActiveTab] = useState<StudioTab>('auto')
  // Auto Edit: the job being watched, the job opened for review, and the last file rendered from the review.
  const [autoJobId, setAutoJobIdState] = useState<string | null>(() => {
    try {
      return localStorage.getItem('vse:auto-job')
    } catch {
      return null
    }
  })
  const setAutoJobId = (id: string | null) => {
    setAutoJobIdState(id)
    try {
      if (id) localStorage.setItem('vse:auto-job', id)
      else localStorage.removeItem('vse:auto-job')
    } catch {
      /* non-fatal */
    }
  }
  const [reviewJobId, setReviewJobId] = useState<string | null>(() => {
    try {
      return localStorage.getItem('vse:review-job')
    } catch {
      return null
    }
  })
  const [finalVideo, setFinalVideo] = useState<{ url: string; name: string } | null>(null)
  const [isRenderingFinal, setIsRenderingFinal] = useState(false)
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [vision, setVision] = useState<VisionResult | null>(null)
  // Language spoken in the video: drives transcription, proofreading, highlights and translation. It follows each video
  // that opens (heard by the server) unless a language was picked by hand (lib/spokenLanguage.tsx).
  const { language, follow: followLanguage } = useSpokenLanguage()
  useEffect(() => followLanguage(currentVideo), [currentVideo, followLanguage])
  const [createSection, setCreateSection] = useState<CreateSection>('ideas')
  const [musicStyle, setMusicStyle] = useState<string | undefined>(undefined)
  const [imagePrefill, setImagePrefill] = useState<{ prompt: string; nonce: number } | null>(null)
  const imageAt = useRef<number | null>(null)
  const [library, setLibrary] = useState<{ open: boolean; tab: 'music' | 'sfx' | 'mine' | 'ai' }>({ open: false, tab: 'music' })
  // Time range for the next picture picked via the Analyze tab's "cover with picture".
  const pendingImageRange = useRef<{ start: number; end: number } | null>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)
  // Sliders send many small patches; each burst is one undo step.
  const patchEdit = useCallback((patch: Partial<EditState>) => setEdit((prev) => ({ ...prev, ...patch }), { coalesce: true }), [setEdit])
  const [isOpenLocalModal, setIsOpenLocalModal] = useState<boolean>(false)
  const [draftsOpen, setDraftsOpen] = useState(false)
  const [draft, setDraft] = useState<{ id: string; name: string } | null>(null)
  const [draftState, setDraftState] = useState<'saved' | 'saving' | 'unsaved' | 'error'>('saved')
  const [cleaning, setCleaning] = useState<'sound' | 'picture' | null>(null)
  // Bumped when the studio learns something, so the panel that lists what was learned reloads.
  const [memoryTick, setMemoryTick] = useState(0)
  const [isExportModal, setIsExportModal] = useState<boolean>(false)
  const [isEmojiModal, setIsEmojiModal] = useState<boolean>(false)
  const [selectedEmojiWord, setSelectedEmojiWord] = useState<{ word: Word; capId: string } | null>(null)

  // Mobile layout: a single-column shell driven by a bottom nav instead of the
  // desktop three-pane workspace.
  const isMobile = useMediaQuery('(max-width: 767px)')
  type MobileView = 'auto' | 'agent' | 'review' | 'studio' | 'presets' | 'captions' | 'timeline' | 'edit' | 'layers' | 'audio' | 'effects' | 'analyze' | 'quality' | 'create' | 'models' | 'share'
  const [mobileView, setMobileView] = useState<MobileView>(() => {
    try {
      const v = new URLSearchParams(window.location.search).get('view')
      const allowed: MobileView[] = ['auto', 'agent', 'review', 'studio', 'presets', 'captions', 'timeline', 'edit', 'layers', 'audio', 'effects', 'analyze', 'quality', 'create', 'models', 'share']
      if (v && (allowed as string[]).includes(v)) return v as MobileView
    } catch {
      /* noop */
    }
    return 'auto'
  })
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false)

  // Background Task Progress
  const [progress, setProgress] = useState<ProgressState | null>(null)
  const [isTranscribing, setIsTranscribing] = useState<boolean>(false)
  const [isProcessing, setIsProcessing] = useState<boolean>(false)
  const [isNormalizing, setIsNormalizing] = useState<boolean>(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const layerInputRef = useRef<HTMLInputElement>(null)
  const layerAt = useRef(0)
  // Always-fresh captions for async callbacks: a background AI pass can tell
  // whether the user edited the list while it ran instead of overwriting them.
  const captionsRef = useRef<Caption[]>([])
  useEffect(() => {
    captionsRef.current = captions
  }, [captions])

  // Fetch presets on start; restore the last-used preset if we have one saved.
  useEffect(() => {
    let savedPreset: SubtitlePreset | null = null
    try {
      const raw = localStorage.getItem(PRESET_KEY)
      if (raw) savedPreset = JSON.parse(raw) as SubtitlePreset
    } catch {
      savedPreset = null
    }
    fetch('/api/presets')
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data) && data.length > 0) {
          setPresets(data)
          if (savedPreset) setSelectedPreset(savedPreset)
          else setSelectedPreset(data[0])
        } else if (savedPreset) {
          setSelectedPreset(savedPreset)
        }
      })
      .catch((err) => console.error('Error fetching presets:', err))
  }, [])

  // Reopen the clip that was open before a page refresh (with its saved project).
  const reopened = useRef(false)
  useEffect(() => {
    if (reopened.current) return
    reopened.current = true
    let last: string | null = null
    try {
      last = localStorage.getItem(LAST_VIDEO_KEY)
    } catch {
      last = null
    }
    if (last) void handleLoadVideoPath(last, { silent: true })
    // Runs once on start-up.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Persist the active preset so styling choices survive a reload.
  useEffect(() => {
    try {
      localStorage.setItem(PRESET_KEY, JSON.stringify(selectedPreset))
    } catch {
      /* storage full / disabled — non-fatal */
    }
  }, [selectedPreset])

  // Debounced autosave of the per-video project (captions, overlays, titles, edits).
  const saveTimer = useRef<number>(0)
  useEffect(() => {
    if (!currentVideo) return
    window.clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(() => {
      try {
        localStorage.setItem(
          projectKey(currentVideo),
          JSON.stringify({ captions, overlays, texts, edit, tracks, vision, media, ts: Date.now() } as SavedProject),
        )
      } catch {
        /* non-fatal */
      }
    }, 800)
    return () => window.clearTimeout(saveTimer.current)
  }, [currentVideo, captions, overlays, texts, edit, tracks, vision, media])

  // Automatically track active caption ID as video plays
  useEffect(() => {
    if (captions.length === 0) return
    for (let i = 0; i < captions.length; i++) {
      const c = captions[i]
      const nextStart = i + 1 < captions.length ? captions[i + 1].start : c.end + 0.45
      if (currentTime >= c.start && currentTime < nextStart) {
        if (c.id !== activeCaptionId) {
          setActiveCaptionId(c.id)
        }
        break
      }
    }
  }, [currentTime, captions, activeCaptionId])

  // Coalesced caption-text edits: typing a word collapses into one undo step.
  const handleEditCaptionText = useCallback(
    (updater: (prev: Caption[]) => Caption[]) => {
      setCaptions(updater, { coalesce: true })
    },
    [setCaptions],
  )

  // Split the caption under the playhead into two at the current time.
  const handleSplitCaption = useCallback(() => {
    const t = currentTime
    const target = captionsRef.current.find((c) => t > c.start + 0.02 && t < c.end - 0.02)
    if (!target) {
      toast.info('Move the playhead inside a caption to split it')
      return
    }
    const left = target.words.filter((w) => w.end <= t)
    const right = target.words.filter((w) => w.end > t)
    if (left.length === 0 || right.length === 0) {
      toast.info('Nothing to split at this point')
      return
    }
    const leftCap: Caption = {
      id: `${target.id}_a`,
      start: target.start,
      end: t,
      text: left.map((w) => w.text).join(' '),
      words: left,
    }
    const rightCap: Caption = {
      id: `${target.id}_b`,
      start: t,
      end: target.end,
      text: right.map((w) => w.text).join(' '),
      words: right,
    }
    setCaptions((cs) => cs.flatMap((c) => (c.id === target.id ? [leftCap, rightCap] : [c])))
    setActiveCaptionId(leftCap.id)
    toast.success('Caption split')
  }, [currentTime, setCaptions])

  // Merge the active (or playhead) caption with the following one.
  const handleMergeCaption = useCallback(() => {
    const cs = captionsRef.current
    let idx = cs.findIndex((c) => c.id === activeCaptionId)
    if (idx === -1) idx = cs.findIndex((c) => currentTime >= c.start && currentTime <= c.end)
    if (idx === -1 || idx >= cs.length - 1) {
      toast.info('Select a caption that has one after it to merge')
      return
    }
    const a = cs[idx]
    const b = cs[idx + 1]
    const merged: Caption = {
      id: a.id,
      start: a.start,
      end: b.end,
      text: `${a.text} ${b.text}`.trim(),
      words: [...a.words, ...b.words],
    }
    setCaptions((list) => [...list.slice(0, idx), merged, ...list.slice(idx + 2)])
    setActiveCaptionId(merged.id)
    toast.success('Captions merged')
  }, [activeCaptionId, currentTime, setCaptions])

  const handleUndo = useCallback(() => {
    if (history.canUndo) {
      learnPause.current = Date.now() + 3000
      history.undo()
      toast.info('Undo')
    }
  }, [history])

  const handleRedo = useCallback(() => {
    if (history.canRedo) {
      learnPause.current = Date.now() + 3000
      history.redo()
      toast.info('Redo')
    }
  }, [history])

  // One keyboard listener; what a key does is decided by `keyHandler`, which is set further down where the actions exist.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keyHandler.current(e)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Listen to WebSocket progress for a task
  const listenToProgress = (taskId: string, onComplete?: (res: ProgressState) => void) => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/progress/${taskId}`)

    ws.onerror = () => {
      setIsProcessing(false)
      setIsTranscribing(false)
    }
    ws.onclose = () => {
      setIsProcessing(false)
      setIsTranscribing(false)
    }
    ws.onmessage = (event) => {
      try {
        const data: ProgressState = JSON.parse(event.data)
        setProgress(data)
        if (data.done || data.error) {
          setIsProcessing(false)
          setIsTranscribing(false)
          if (onComplete) onComplete(data)
          ws.close()
        }
      } catch (err) {
        console.error('WS parse error:', err)
      }
    }
  }

  // Load video by path. Edits/pictures/titles belong to a specific clip, so a
  // new file resets them; captions only reset when the timeline itself changed.
  const handleLoadVideoPath = async (
    filePath: string,
    opts?: { keepEdits?: boolean; keepCaptions?: boolean; silent?: boolean },
  ) => {
    try {
      const res = await fetch('/api/load-local', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: filePath }),
      })
      if (!res.ok) throw new Error('Failed to load video')
      const data = await res.json()
      setCurrentVideo(data.file_path)
      videoPathRef.current = data.file_path
      try {
        localStorage.setItem(LAST_VIDEO_KEY, data.file_path)
      } catch {
        /* non-fatal */
      }
      if (!opts?.keepEdits) {
        setAnalysis(null)
        setVision(null)
      }
      resetDoc((d) => ({
        captions: opts?.keepCaptions ? d.captions : [],
        overlays: opts?.keepEdits ? d.overlays : [],
        texts: opts?.keepEdits ? d.texts : [],
        tracks: opts?.keepEdits ? d.tracks : [],
        edit: opts?.keepEdits ? d.edit : freshEdit(),
      }))
      if (!opts?.keepCaptions) setWaveform([])
      setDoubtful([])
      setFixed([])
      setBatches([])
      setSelection(null)
      setPinned(false)

      // Bring back any prior session for this exact file so a refresh (or a
      // reopen) doesn't lose transcripts, overlays or titles.
      if (!opts?.keepCaptions && !opts?.keepEdits) {
        const saved = loadProject(data.file_path)
        const hasWork =
          saved &&
          ((saved.captions?.length ?? 0) > 0 ||
            (saved.overlays?.length ?? 0) > 0 ||
            (saved.texts?.length ?? 0) > 0 ||
            (saved.tracks?.length ?? 0) > 0 ||
            (saved.edit?.clips?.length ?? 0) > 1 ||
            (saved.edit?.cuts?.length ?? 0) > 0)
        if (saved && hasWork) {
          resetDoc({
            captions: withWords(saved.captions),
            overlays: saved.overlays ?? [],
            texts: saved.texts ?? [],
            tracks: normaliseTracks(saved.tracks),
            edit: mergeEdit(saved.edit ?? {}),
          })
          if (saved.captions?.length) setActiveCaptionId(saved.captions[0].id)
          setVision(saved.vision ?? null)
          if (saved.media) setMedia(saved.media)
          toast.info('Restored your previous session for this video')
        }
      }

      // Run Quality Analysis
      const qRes = await fetch('/api/quality/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_path: data.file_path }),
      })
      if (qRes.ok) {
        const qData: QualityReport = await qRes.json()
        setQualityReport(qData)
        setMetadata(qData.metadata)
        setMediaDuration(qData.metadata.duration)
        // The video becomes the first clip of the main track (older projects are converted to timeline seconds).
        if (!opts?.keepEdits && !opts?.keepCaptions) {
          const file: SourceFile = { path: data.file_path, url: streamUrl(data.file_path), name: data.file_path.split('/').pop() || 'video', duration: qData.metadata.duration, hasAudio: !!qData.metadata.has_audio, width: qData.metadata.width, height: qData.metadata.height }
          resetDoc((d) => migrateProject(d, file))
          setMedia((list) => (list.some((m) => m.path === file.path) ? list : [{ id: `media_${file.path}`, path: file.path, url: file.url, name: file.name, kind: 'video', duration: file.duration, hasAudio: file.hasAudio, width: file.width, height: file.height }, ...list]))
        }
      }
    } catch (err) {
      if (opts?.silent) {
        try {
          localStorage.removeItem(LAST_VIDEO_KEY)
        } catch {
          /* non-fatal */
        }
      } else {
        toast.error(`Could not load video: ${err}`)
      }
    }
  }

  // Handle file upload
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })
      if (!res.ok) throw new Error('Upload failed')
      const data = await res.json()
      handleLoadVideoPath(data.file_path)
    } catch (err) {
      toast.error(`Upload error: ${err}`)
    }
  }

  // Transcribe Video with CUDA
  const handleTranscribe = async () => {
    if (!currentVideo) return
    setIsTranscribing(true)
    const taskId = `task_trans_${Date.now()}`
    listenToProgress(taskId, (finished) => {
      const result = finished.result
      if (finished.error) {
        toast.error(`Transcription error: ${finished.error}`)
        return
      }
      // The transcript is in seconds of the file; the captions belong on the timeline where those words still are.
      const nextCaptions = captionsToTimeline(result?.captions || [], mapFromClips(mainClips(docRef.current.edit.clips), videoPathRef.current || ''))
      pauseLearning()
      setCaptions(nextCaptions)
      setDoubtful([])
      setFixed([])
      setWaveform(result?.waveform || [])
      if (nextCaptions.length > 0) {
        setActiveCaptionId(nextCaptions[0].id)
      }
      const fixed = finished.normalize_report?.rules?.captions_changed
      if (fixed) {
        toast.info(`Auto-correct repaired ${fixed} caption${fixed === 1 ? '' : 's'} during transcription`)
      }
      const engine = (finished.result as { engine?: { label?: string } } | undefined)?.engine?.label
      toast.success(`Transcribed ${nextCaptions.length} caption${nextCaptions.length === 1 ? '' : 's'}${engine ? ` with ${engine}` : ''}`)
    })

    try {
      const res = await fetch('/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_path: currentVideo,
          language,
          pacing: 'rapid',
          model_size: 'auto',
          auto_emoji: true,
          auto_normalize: true,
          task_id: taskId,
        }),
      })
      if (!res.ok) throw new Error('Transcription failed')
    } catch (err) {
      setIsTranscribing(false)
      setIsProcessing(false)
      toast.error(`Transcription error: ${err}`)
    }
  }

  // Post-transcription word repair: rules now, local LLM proofread when one is
  // reachable (the backend reports availability before we queue the AI pass).
  const handleAutoCorrect = async () => {
    if (captions.length === 0 || isNormalizing) return
    setIsNormalizing(true)
    let working = captions
    try {
      const rulesRes = await fetch('/api/normalize/captions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ captions, language }),
      })
      if (rulesRes.ok) {
        const data = await rulesRes.json()
        if (Array.isArray(data?.captions)) {
          working = data.captions
          pauseLearning()
          setCaptions(working)
        }
        const changed = data?.report?.captions_changed || 0
        const flagged = data?.report?.suspect_hallucinations?.length || 0
        console.info(`Auto-correct: ${changed} captions repaired, ${flagged} flagged for review`)
      }

      const capsRes = await fetch(`/api/normalize/capabilities?language=${encodeURIComponent(language)}`)
      const caps = capsRes.ok ? await capsRes.json() : null
      if (!caps?.ai?.available) return

      // The AI pass runs as a background task; keep the button busy until it
      // reports back, and drop its result if the list changed in the meantime.
      const snapshot = JSON.stringify(working)
      await new Promise<void>((resolve) => {
        const taskId = `task_norm_${Date.now()}`
        let settled = false
        const guard = window.setTimeout(finish, 10 * 60 * 1000)
        function finish() {
          if (settled) return
          settled = true
          window.clearTimeout(guard)
          resolve()
        }
        listenToProgress(taskId, (finished) => {
          const next = finished.result?.captions
          if (next && !finished.error) {
            if (JSON.stringify(captionsRef.current) === snapshot) {
              pauseLearning()
              setCaptions(next)
              const fixed = finished.normalize_report?.ai?.captions_fixed
              if (fixed) console.info(`AI proofread improved ${fixed} captions`)
            } else {
              console.warn('AI proofread result discarded: captions were edited while it ran')
            }
          }
          finish()
        })
        fetch('/api/normalize/ai', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ captions: working, language, task_id: taskId }),
        })
          .then((res) => { if (!res.ok) finish() })
          .catch(() => finish())
      })
    } catch (err) {
      console.error('Auto-correct failed:', err)
    } finally {
      setIsNormalizing(false)
    }
  }

  // Auto emojis
  const handleAutoEmojis = async () => {
    if (captions.length === 0) return
    try {
      const res = await fetch('/api/emojis/auto', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ captions }),
      })
      if (res.ok) {
        const updated = await res.json()
        pauseLearning()
        setCaptions(updated)
      }
    } catch (err) {
      console.error(err)
    }
  }

  // Generate A/B Split Comparison Image
  const handleGeneratePreview = async (config: any): Promise<string | null> => {
    if (!currentVideo) return null
    try {
      const res = await fetch('/api/quality/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_path: currentVideo,
          config,
          timestamp_sec: currentTime || 3.0,
        }),
      })
      if (!res.ok) return null
      const data = await res.json()
      return data.preview_url
    } catch (err) {
      console.error(err)
      return null
    }
  }

  const handleAudioPreview = async (config: any): Promise<string | null> => {
    if (!currentVideo) return null
    try {
      const res = await fetch('/api/audio/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_path: currentVideo,
          config,
          start_sec: Math.max(0, currentTime),
          duration_sec: 8,
        }),
      })
      if (!res.ok) return null
      const data = await res.json()
      return data.preview_url
    } catch (err) {
      console.error(err)
      return null
    }
  }

  // Run Enhancement
  const handleRunEnhance = async (config: any) => {
    if (!currentVideo) return
    setIsProcessing(true)
    const taskId = `task_enh_${Date.now()}`
    listenToProgress(taskId, (finished) => {
      if (finished.error) {
        toast.error(`Enhancement error: ${finished.error}`)
      } else if (finished.output_path) {
        void swapSource(currentVideo, finished.output_path, 'both', 'Enhanced (Quality tab)')
        toast.success('Enhanced video is ready')
      }
    })

    try {
      const res = await fetch('/api/quality/enhance', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_path: currentVideo, config, task_id: taskId }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(errorText(err, 'Enhancement failed'))
      }
    } catch (err) {
      setIsProcessing(false)
      toast.error(`Enhancement error: ${err}`)
    }
  }

  // Run Compression
  const handleRunCompress = async (config: any) => {
    if (!currentVideo) return
    setIsProcessing(true)
    const taskId = `task_comp_${Date.now()}`
    listenToProgress(taskId, (finished) => {
      if (finished.error) {
        toast.error(`Compression error: ${finished.error}`)
      } else if (finished.output_path) {
        void swapSource(currentVideo, finished.output_path, 'compress', 'Compressed (Quality tab)')
        const mb = finished.size_bytes ? ` (${(finished.size_bytes / 1048576).toFixed(1)} MB)` : ''
        toast.success(`Compressed video is ready${mb}`)
      }
    })

    try {
      const res = await fetch('/api/compression/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_path: currentVideo, config, task_id: taskId }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(errorText(err, 'Compression failed'))
      }
    } catch (err) {
      setIsProcessing(false)
      toast.error(`Compression error: ${err}`)
    }
  }

  // ── AI clean-ups that are made before exporting ──
  /** The source file a clean-up works on: the picked clip's, else the clip under the playhead, else the video itself. */
  const cleanupTarget = (): { path: string; at: number } => {
    const d = docRef.current.edit.clips
    const picked = selection?.kind === 'clip' ? d.find((c) => c.id === selection.id) : undefined
    const c = picked && picked.kind === 'video' ? picked : clipAt(d, currentTime)
    if (c && c.kind === 'video') return { path: c.path, at: sourceTime(c, currentTime) }
    return { path: currentVideo ?? '', at: currentTime }
  }

  /**
   * Make every clip that plays file `from` play file `to` instead (same length, so nothing on the timeline moves), and remember
   * it so it can be undone. The current video follows when it is the one that changed.
   */
  const swapSource = async (from: string | null, to: string, kind: CleanupStep['kind'], label: string, record = true) => {
    if (!from) return
    const info = await describeMedia(to)
    const apply = (c: Clip) => (c.path === from ? { ...c, path: to, url: info.url, width: info.width || c.width, height: info.height || c.height, hasAudio: info.hasAudio, sourceDuration: info.duration || c.sourceDuration } : c)
    patchDoc((d) => ({
      ...d,
      edit: { ...d.edit, clips: d.edit.clips.map(apply), cleanups: record ? [...d.edit.cleanups, { id: uid('fix'), kind, label, from, to, at: Date.now() }] : d.edit.cleanups },
    }))
    setMedia((list) => list.map((m) => (m.path === from ? { ...m, path: to, url: info.url, width: info.width || m.width, height: info.height || m.height, hasAudio: info.hasAudio } : m)))
    if (from === videoPathRef.current) {
      setCurrentVideo(to)
      videoPathRef.current = to
      try {
        // A cleaned-up copy of the video under review is still that review: exporting it must count (see reportReview).
        const reviewed: string[] = JSON.parse(localStorage.getItem('vse:review-video') || '[]')
        if (reviewed.includes(from)) localStorage.setItem('vse:review-video', JSON.stringify([...reviewed, to]))
        localStorage.setItem(LAST_VIDEO_KEY, to)
      } catch {
        /* non-fatal */
      }
      void fetch('/api/quality/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ video_path: to }) })
        .then((r) => (r.ok ? r.json() : null))
        .then((q: QualityReport | null) => {
          if (q) {
            setQualityReport(q)
            setMetadata(q.metadata)
          }
        })
        .catch(() => undefined)
    }
  }

  /** Run the sound-only or picture-only clean-up on a file, then swap the clips over to the result. */
  const runCleanup = async (kind: 'sound' | 'picture', config: Record<string, unknown>, label: string) => {
    const target = cleanupTarget()
    if (!target.path || cleaning) return
    setCleaning(kind)
    setIsProcessing(true)
    const taskId = `task_clean_${Date.now()}`
    listenToProgress(taskId, (finished) => {
      setCleaning(null)
      if (finished.error) toast.error(`Clean-up failed: ${finished.error}`)
      else if (finished.output_path) {
        void swapSource(target.path, finished.output_path, kind, label).then(() => toast.success(`${label}: done. Undo it from the list if you do not like it.`)).catch((err) => toast.error(String(err)))
      }
    })
    try {
      const res = await fetch('/api/quality/enhance', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_path: target.path, config, task_id: taskId, label: kind === 'sound' ? 'denoised' : 'sharpened' }),
      })
      if (!res.ok) throw new Error(((await res.json().catch(() => ({}))) as { detail?: string }).detail || 'Clean-up failed')
    } catch (err) {
      setCleaning(null)
      setIsProcessing(false)
      toast.error(`Clean-up failed: ${err instanceof Error ? err.message : err}`)
    }
  }

  const revertCleanup = async (id: string) => {
    const step = docRef.current.edit.cleanups.find((x) => x.id === id)
    if (!step) return
    try {
      await swapSource(step.to, step.from, step.kind, step.label, false)
      patchDoc((d) => ({ ...d, edit: { ...d.edit, cleanups: d.edit.cleanups.filter((x) => x.id !== id) } }))
      toast.info(`${step.label} undone`)
    } catch (err) {
      toast.error(`Could not undo: ${err instanceof Error ? err.message : err}`)
    }
  }

  /** A short before/after of the sound (a WAV of the processed 8 seconds) or the picture (a split frame), for the file under the playhead. */
  const previewCleanup = async (kind: 'sound' | 'picture', config: Record<string, unknown>): Promise<string | null> => {
    const target = cleanupTarget()
    if (!target.path) return null
    try {
      const data = await postJSON<{ preview_url: string }>(kind === 'sound' ? '/api/audio/preview' : '/api/quality/preview', kind === 'sound'
        ? { video_path: target.path, config, start_sec: Math.max(0, target.at), duration_sec: 8 }
        : { video_path: target.path, config, timestamp_sec: Math.max(0, target.at) })
      return data.preview_url
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Could not make the preview')
      return null
    }
  }

  // ── Drafts: named saves of the whole project ──
  const draftSnapshot = () => ({ ...docRef.current, vision: visionRef.current, media: mediaRef.current, ts: Date.now() })
  const lastDraftJson = useRef('')
  const visionRef = useRef(vision)
  visionRef.current = vision
  const mediaRef = useRef(media)
  mediaRef.current = media

  const saveDraft = async (asNew = false, name?: string) => {
    if (!currentVideo) return void toast.info('Open a video first')
    const body = { video_path: currentVideo, project: draftSnapshot(), duration: duration }
    setDraftState('saving')
    try {
      if (draft && !asNew) {
        await updateDraft(draft.id, { ...body, ...(name ? { name } : {}) })
        if (name) setDraft({ id: draft.id, name })
      } else {
        const made = await createDraft({ ...body, name: name || `${currentVideo.split('/').pop()?.replace(/\.[^.]+$/, '') ?? 'Draft'}` })
        setDraft({ id: made.id, name: made.name })
        toast.success(`Saved as “${made.name}”`)
      }
      lastDraftJson.current = JSON.stringify({ ...docRef.current, vision: visionRef.current, media: mediaRef.current })
      setDraftState('saved')
    } catch (err) {
      setDraftState('error')
      toast.error(`Could not save the draft: ${err instanceof Error ? err.message : err}`)
      throw err
    }
  }

  const openDraft = async (id: string) => {
    const d = await getDraft(id)
    if (!d.video_path || d.missing.includes(d.video_path)) throw new Error('The video this draft was made from is no longer on this computer')
    await handleLoadVideoPath(d.video_path)
    const p = d.project as unknown as SavedProject
    resetDoc({
      captions: withWords(p.captions),
      overlays: p.overlays ?? [],
      texts: p.texts ?? [],
      tracks: normaliseTracks(p.tracks),
      edit: mergeEdit(p.edit ?? {}),
    })
    setVision(p.vision ?? null)
    if (p.media) setMedia(p.media)
    setActiveCaptionId(p.captions?.[0]?.id ?? null)
    setSelection(null)
    setDraft({ id: d.id, name: d.name })
    setDraftState('saved')
    window.setTimeout(() => {
      lastDraftJson.current = JSON.stringify({ ...docRef.current, vision: visionRef.current, media: mediaRef.current })
    }, 150)
    toast.success(d.missing.length ? `Opened “${d.name}”, but ${d.missing.length} file${d.missing.length === 1 ? ' is' : 's are'} missing from this computer` : `Opened “${d.name}”`)
  }

  // ── The assistant: what it reads, and putting its answer into the studio ──
  const presetByDoc = useRef(new WeakMap<EditorDoc, SubtitlePreset>())
  /** The agent reads the same shape the export assembles: one plain object, no editor state. */
  const agentProject = useMemo(
    () => (currentVideo ? ({ video: currentVideo, ...docRef.current, preset: selectedPreset } as Record<string, unknown>) : null),
    [currentVideo, doc, selectedPreset],
  )

  /**
   * Put the assistant's project into the studio as one undoable step, so Undo goes back to what was open before.
   *
   * The assistant describes a cut as a kept part of the file (`trimStart`/`trimEnd`) because that is the clock its tools
   * think in, while the editor draws clips. A changed kept part is therefore turned into clip edits here, and every
   * other item moves left by whatever was taken off the front, so the timeline shows the cut instead of hiding it until
   * the export. The wording-fix observer starts again from what arrived: the assistant's words are not the user's.
   */
  const applyAgentProject = (next: Record<string, unknown>) => {
    const p = next as unknown as SavedProject
    const was = docRef.current
    const presetChanged = Boolean(p.preset) && JSON.stringify(p.preset) !== JSON.stringify(selectedPreset)
    let edit = mergeEdit(p.edit ?? {})
    const oldStart = was.edit.trimStart ?? 0
    const newStart = edit.trimStart ?? 0
    const newEnd = edit.trimEnd || (metadata?.duration ?? 0)
    const windowChanged = Boolean(currentVideo) && (newStart !== oldStart || (newEnd > 0 && Math.abs(newEnd - (was.edit.trimEnd || 0)) > 0.01))
    let captions = withWords(p.captions ?? [])
    let overlays = p.overlays ?? []
    let texts = p.texts ?? []
    let tracks = normaliseTracks(p.tracks)
    let clips = edit.clips
    // Cuts are source seconds from the assistant's clock. Turn each new one into a real timeline removal, so the
    // preview and the timeline close the same gaps the export does (and the export must not apply them again).
    const oldCuts = was.edit.cuts ?? []
    const newCuts = (edit.cuts ?? []).filter((pair) => !oldCuts.some((old) => Math.abs(old[0] - pair[0]) < 1e-6 && Math.abs(old[1] - pair[1]) < 1e-6))
    let cutsApplied = false
    const timelineForSource = (src: number) => {
      if (!currentVideo) return null
      const c = byStart(mainClips(clips)).find((x) => x.kind === 'video' && x.path === currentVideo && src >= x.srcIn - 1e-6 && src <= x.srcOut + 1e-6)
      return c ? timeOfSource(c, Math.min(Math.max(src, c.srcIn), c.srcOut)) : null
    }
    for (const [a, b] of [...newCuts].sort((x, y) => y[0] - x[0])) {
      const ta = timelineForSource(a)
      const tb = timelineForSource(b)
      if (ta === null || tb === null || tb - ta < 0.02) continue
      const total = timelineEnd(mainClips(clips))
      const removed = removeRange(clips, ta, tb, true, true)
      if (removed.removed <= 0) continue
      clips = removed.clips
      const rip = rippleRemove({ captions, overlays, texts, tracks, edit: { ...edit, clips } }, ta, tb, total)
      captions = rip.captions
      overlays = rip.overlays
      texts = rip.texts
      tracks = rip.tracks
      clips = rip.edit.clips
      edit = rip.edit
      cutsApplied = true
    }
    if (cutsApplied) edit = { ...edit, cuts: [] }
    const cut = windowChanged && currentVideo ? trimToWindow(clips, currentVideo, newStart, newEnd > newStart ? newEnd : newStart + 0.1) : { clips, head: 0 }
    const windowMaterialized = cut.clips !== clips
    const shift = -cut.head
    const moved = (t: number) => Math.max(0, t + shift)
    const retime = <T extends { start: number; end: number }>(item: T): T =>
      ({ ...item, start: moved(item.start), end: Math.max(moved(item.start) + 0.1, moved(item.end)) })
    const keep = (item: { start: number; end: number }) => moved(item.end) > 0.05
    learnEpoch.current++
    const nextDoc: EditorDoc = {
      captions: captions.map(retime).filter(keep),
      overlays: overlays.map(retime).filter(keep),
      texts: texts.map(retime).filter(keep),
      tracks: tracks.map((t) => ({ ...t, start: moved(t.start) })),
      edit: {
        ...edit,
        trimStart: windowMaterialized ? 0 : edit.trimStart,
        trimEnd: windowMaterialized ? 0 : edit.trimEnd,
        clips: cut.clips,
        zooms: edit.zooms.map(retime).filter(keep),
        fxRanges: edit.fxRanges.map(retime).filter(keep),
      },
    }
    if (presetChanged && p.preset) {
      // The preset is separate React state, so the document history does not carry it. Remember both sides of this
      // exact document step: undo and redo can then put back the style that went with each one.
      presetByDoc.current.set(was, selectedPreset)
      presetByDoc.current.set(nextDoc, p.preset)
    }
    patchDoc(nextDoc)
    if (p.preset) setSelectedPreset(p.preset)
    if (p.vision !== undefined) setVision(p.vision ?? null)
    setActiveCaptionId(captions[0]?.id ?? null)
    setSelection(null)
    if (windowChanged && cut.head === 0 && Math.abs((was.edit.trimEnd || 0) - newEnd) > 0.01 && was.edit.clips.length > 0) {
      toast.info('The timeline has clips from more than one file here; the kept part applies to the export.')
    }
  }

  useEffect(() => {
    const target = presetByDoc.current.get(doc)
    if (target) setSelectedPreset(target)
  }, [doc])

  // While a draft is open it follows the project: a few seconds after the last change it is updated.
  useEffect(() => {
    if (!draft || !currentVideo) return
    const now = JSON.stringify({ ...doc, vision, media })
    if (now === lastDraftJson.current) return
    setDraftState('unsaved')
    const timer = window.setTimeout(() => {
      setDraftState('saving')
      updateDraft(draft.id, { video_path: currentVideo, project: draftSnapshot(), duration })
        .then(() => {
          lastDraftJson.current = now
          setDraftState('saved')
        })
        .catch(() => setDraftState('error'))
    }, 3000)
    return () => window.clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, doc, vision, media, currentVideo])

  // ── Learning from the user's wording fixes ──
  // A while after the last keystroke, every subtitle whose text differs from what it said before is a fix the user made; the
  // server keeps the "wrong → right" pairs (backend/learn.py) and uses them the next time the same mistake shows up.
  const learnBase = useRef<{ epoch: number; texts: Map<string, CaptionSnapshot>; cuts: unknown }>({ epoch: -1, texts: new Map(), cuts: null })
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const now = snapshotOf(captions)
      const base = learnBase.current
      const fresh = base.epoch !== learnEpoch.current || Date.now() < learnPause.current
      learnBase.current = { epoch: learnEpoch.current, texts: now, cuts: edit.clips }
      if (fresh) return
      // Every subtitle added, deleted, re-worded, split or joined by hand goes into the notebook; the model later works out why
      // (backend/subtitle_notes.py). Subtitles that went away because the footage under them was cut are not deletions.
      for (const made of subtitleEdits(base.texts, captions, { deletions: base.cuts === edit.clips })) {
        void noteSubtitleEdit({ ...made, video: currentVideo ?? '' })
          .then(() => setMemoryTick((n) => n + 1))
          .catch(() => undefined)
      }
      for (const edit of handEdits(base.texts, captions)) {
        void learnEdit(edit.before, edit.after)
          .then(({ learned }) => {
            if (learned.length === 0) return
            setMemoryTick((n) => n + 1)
            const l = learned[0]
            toast.info(l.count > 1 ? `Remembered again: “${l.wrong}” → “${l.right}” (${l.count} times)` : `Remembered: “${l.wrong}” → “${l.right}”`)
          })
          .catch(() => undefined)
      }
      // Words typed into a subtitle have no time of their own yet: listen around the subtitle to find them, and remember them
      // for this video. Only where the subtitle sits on plain footage (normal speed, not reversed), so file and timeline seconds
      // differ by a fixed amount.
      for (const { caption, ids } of addedWords(base.texts, captions)) {
        const clip = clipAt(mainClips(edit.clips), caption.start)
        if (!clip || clip.kind !== 'video' || clip.reverse || clip.speed !== 1 || (clip.curve && clip.curve.length > 0)) continue
        const shift = sourceTime(clip, caption.start) - caption.start
        void placeWords(clip.path, caption.words.map((w) => ({ id: w.id, text: w.text, start: w.start + shift, end: w.end + shift })), ids)
          .then((res) => {
            if (res.words.length === 0) return
            learnPause.current = Date.now() + 1500
            setCaptions((list) => list.map((c) => (c.id === caption.id && c.text === caption.text ? withWordTimes(c, res.words.map((w) => ({ id: w.id, start: w.start - shift, end: w.end - shift }))) : c)))
            if (res.heard > 0) toast.info(res.heard === 1 ? 'Found the added word in the sound and remembered it' : `Found ${res.heard} added words in the sound and remembered them`)
          })
          .catch(() => undefined)
      }
    }, 1400)
    return () => window.clearTimeout(timer)
  }, [captions])

  /** Fix the subtitles that are on the timeline now with everything learned so far. */
  const applyMemoryNow = async () => {
    if (captionsRef.current.length === 0) return void toast.info('There are no subtitles yet')
    try {
      const res = await postJSON<{ captions: Caption[]; changes: unknown[] }>('/api/memory/apply', { captions: captionsRef.current })
      if (res.changes.length === 0) return void toast.info('No subtitle has a word with a remembered fix. A fix learned once is used only in the same sentence; pin it in the list to use it everywhere.')
      pauseLearning()
      setCaptions(res.captions)
      toast.success(`Fixed ${res.changes.length} subtitle${res.changes.length === 1 ? '' : 's'} from memory`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Could not use the memory')
    }
  }

  // ── Tightening: dead air and hiccups ──
  /** Look for dead air (in the sound of every file on the main track) and for hiccups (in the subtitles' words). */
  const tidyScan = async (o: { deadAir: boolean; hiccups: boolean; fillers: boolean; minGap: number; keep: number }): Promise<{ items: TidyItem[]; notes: string[] }> => {
    const items: TidyItem[] = []
    const notes: string[] = []
    const clips = docRef.current.edit.clips
    const paths = [...new Set(mainClips(clips).filter((c) => c.kind === 'video' && c.hasAudio).map((c) => c.path))]
    if (paths.length === 0) notes.push('No clip on the main track has sound to listen to.')
    const allWords = docRef.current.captions.flatMap((c) => c.words).filter((w) => w.text.trim()).sort((a, b) => a.start - b.start)
    for (const path of paths) {
      const words = wordsOfFile(clips, path, allWords).map((w) => ({ id: w.id, text: w.text, start: w.start, end: w.end }))
      const done = await runTask('/api/manual/tidy/scan', {
        video_path: path, words, dead_air: o.deadAir, hiccups: o.hiccups, fillers: o.fillers, stretches: o.fillers, min_gap: o.minGap, keep: o.keep, language,
      })
      const res = (done as unknown as { result: { items: FileItem[]; notes: string[] } }).result
      notes.push(...res.notes)
      items.push(...fileItems(clips, path, res.items))
    }
    return { items: items.sort((a, b) => a.start - b.start), notes }
  }

  // ── Speakers: who talks when ──
  /** Ask the speaker model about every file on the main track and put the answer on the timeline (the backend keeps it, so asking again is quick). */
  const speakersScan = async (): Promise<{ turns: SpeakerTurn[]; notes: string[] } | null> => {
    const clips = docRef.current.edit.clips
    const paths = [...new Set(mainClips(clips).filter((c) => c.kind === 'video' && c.hasAudio).map((c) => c.path))]
    if (paths.length === 0) return null
    const turns: SpeakerTurn[] = []
    const notes: string[] = []
    for (const path of paths) {
      try {
        const done = await runTask('/api/manual/speakers', { video_path: path })
        const res = (done as unknown as { result: { turns: SpeakerTurn[] } }).result
        turns.push(...turnsOnTimeline(clips, path, res.turns))
      } catch (err) {
        notes.push(err instanceof Error ? err.message : 'Could not find the speakers')
      }
    }
    return { turns: turns.sort((a, b) => a.start - b.start), notes }
  }

  /** Cut a stretch given in seconds of the open video file (an Auto Edit "possible second take"): found on the timeline, then cut like any other. */
  const cutSourceRange = (srcStart: number, srcEnd: number): boolean => {
    if (!currentVideo) return false
    const map = mapFromClips(edit.clips, currentVideo)
    const a = map.at(srcStart)
    const b = map.at(srcEnd)
    if (b - a < 0.1) {
      toast.info('That part is not on the timeline any more.')
      return false
    }
    return tidyApply([{ id: `src-${srcStart}`, kind: 'hiccup', start: a, end: b, label: '', confidence: 'high' } as unknown as TidyItem]) > 0
  }

  /**
   * Put back a stretch Auto Edit cut out (seconds of the file). The cut is the gap between two neighbouring clips of the main track:
   * the first clip is made longer by the gap and everything after it moves right. Only a cut that is still exactly a gap between two
   * clips can be put back this way (one joined with another cut, or edited since, cannot). Words that were cut with it do not come
   * back by themselves.
   */
  const restoreSourceRange = (srcStart: number, srcEnd: number): boolean => {
    let done = false
    patchDoc((d) => {
      const main = byStart(mainClips(d.edit.clips))
      const i = main.findIndex((c, k) => {
        const next = main[k + 1]
        return !!next && c.kind === 'video' && next.kind === 'video' && c.path === next.path && !c.reverse && !next.reverse && !c.curve?.length &&
          Math.abs(c.srcOut - srcStart) < 0.15 && Math.abs(next.srcIn - srcEnd) < 0.15
      })
      if (i < 0) return d
      const first = main[i]
      const hold = (main[i + 1].srcIn - first.srcOut) / Math.max(0.05, first.speed)
      const at = clipEnd(first)
      const total = timelineEnd(d.edit.clips)
      const clips = d.edit.clips.map((c) => (c.id === first.id ? { ...c, srcOut: main[i + 1].srcIn } : trackOf(c) === 0 && c.start >= at - 1e-3 ? { ...c, start: c.start + hold } : c))
      done = true
      return { ...d, ...rippleInsert({ captions: d.captions, overlays: d.overlays, texts: d.texts, tracks: d.tracks, edit: { ...d.edit, clips } }, at, hold, total) }
    })
    if (done) toast.success('The cut is back in the video. Undo takes it out again.')
    else toast.info('This cut is joined with another one or was edited since. Drag the clip edge on the timeline to bring it back.')
    return done
  }

  /** Cut the chosen stretches in one step (one undo). Subtitles, pictures, titles and sounds after each cut move with it. */
  const tidyApply = (items: TidyItem[]): number => {
    const ranges = mergeRanges(items.map((i) => [i.start, i.end] as [number, number]))
    if (ranges.length === 0) return 0
    let removed = 0
    patchDoc((d) => {
      const result = removeAll({ captions: d.captions, overlays: d.overlays, texts: d.texts, tracks: d.tracks, edit: d.edit }, ranges, d.edit.magnet)
      removed = result.removed
      return removed > 0 ? { ...d, ...result.project } : d
    })
    if (removed > 0) toast.success(`Cut ${removed.toFixed(1)} seconds. Undo brings it all back.`)
    return removed
  }

  const handleAddImages = async (files: FileList, range?: { start: number; end: number } | null) => {
    const end = edit.trimEnd > edit.trimStart ? edit.trimEnd : duration
    const start = range ? range.start : currentTime
    const stop = range ? range.end : Math.min(end, currentTime + 4)
    for (const file of Array.from(files)) {
      const body = new FormData()
      body.append('file', file)
      const res = await fetch('/api/upload', { method: 'POST', body })
      if (!res.ok) {
        toast.error(`Could not upload ${file.name}`)
        continue
      }
      const data = await res.json()
      setOverlays((current) => [
        ...current,
        {
          id: uid('pic'),
          kind: 'image',
          path: data.file_path,
          url: `/api/media/stream?path=${encodeURIComponent(data.file_path)}`,
          name: file.name,
          x: 50,
          y: 50,
          // "Cover with picture" fills the frame; a normal add is a small layer.
          scale: range ? 100 : 28,
          opacity: 1,
          start,
          end: Math.max(start + 0.2, stop),
          fadeIn: range ? 0.2 : 0,
          fadeOut: range ? 0.2 : 0,
        },
      ])
    }
  }

  const handleAddLayer = (layer: Omit<PictureOverlay, 'id' | 'start' | 'end'> & { start?: number; end?: number }) => {
    const end = edit.trimEnd > edit.trimStart ? edit.trimEnd : duration
    const start = layer.start ?? currentTime
    setOverlays((current) => [
      ...current,
      { ...layer, id: uid(layer.kind || 'layer'), start, end: layer.end ?? Math.min(end || start + 3, start + 3) },
    ])
  }

  const handleAddText = (preset?: Partial<TextOverlay>, range?: { start: number; end: number }): string => {
    const end = edit.trimEnd > edit.trimStart ? edit.trimEnd : duration
    const start = range ? range.start : Math.min(currentTime, Math.max(0, end - 1))
    const id = uid('txt')
    setTexts((current) => [
      ...current,
      {
        ...DEFAULT_TEXT_OVERLAY,
        ...(preset || {}),
        id,
        start,
        end: range ? range.end : Math.min(end || start + 3, start + 3),
      },
    ])
    return id
  }

  const reorderOverlay = (id: string, dir: -1 | 1) =>
    setOverlays((items) => {
      const i = items.findIndex((x) => x.id === id)
      const j = i + dir
      if (i < 0 || j < 0 || j >= items.length) return items
      const next = [...items]
      ;[next[i], next[j]] = [next[j], next[i]]
      return next
    })

  const duplicateOverlay = (id: string) =>
    setOverlays((items) => {
      const src = items.find((x) => x.id === id)
      return src ? [...items, { ...src, id: uid(src.kind || 'layer'), x: Math.min(95, src.x + 5), y: Math.min(95, src.y + 5) }] : items
    })

  // ── Audio tracks ──
  const handleAddTrack = async (t: Partial<AudioTrack> & { path: string; url: string; name: string }) => {
    let mediaDuration = t.mediaDuration ?? 0
    if (!mediaDuration) {
      try {
        const info = await postJSON<{ duration: number }>('/api/media/info', { path: t.path })
        mediaDuration = info.duration
      } catch {
        mediaDuration = 0
      }
    }
    const kind = t.kind ?? 'audio'
    const isMusic = kind === 'music'
    const track: AudioTrack = {
      id: uid('trk'),
      kind,
      start: currentTime,
      trimIn: 0,
      duration: 0,
      volume: isMusic ? 0.6 : 1,
      fadeIn: isMusic ? 1 : 0,
      fadeOut: isMusic ? 1.5 : 0,
      loop: false,
      duck: isMusic,
      duckAmount: 0.7,
      speed: 1,
      muted: false,
      fx: { ...DEFAULT_AUDIO_FX },
      ...t,
      mediaDuration,
    }
    setTracks((list) => [...list, track])
  }

  const updateTrack = (id: string, patch: Partial<AudioTrack>) =>
    setTracks((list) => list.map((t) => (t.id === id ? { ...t, ...patch } : t)))
  const removeTrack = (id: string) => setTracks((list) => list.filter((t) => t.id !== id))

  const handleLibraryPick = (pick: LibraryPick) =>
    handleAddTrack({
      path: pick.path,
      url: pick.url,
      name: pick.name,
      kind: pick.kind,
      mediaDuration: pick.duration,
      credit: pick.credit,
    })

  const seekTo = (t: number) => {
    if (playerControl.current) playerControl.current.seek(t)
    else setCurrentTime(t)
  }

  const playVideo = (play: boolean) => {
    if (play) playerControl.current?.play()
    else playerControl.current?.pause()
  }

  // Small still of the current frame for the look thumbnails (same-origin video).
  const grabFrame = (): string | null => {
    const v = videoRef.current
    // HAVE_CURRENT_DATA: before this the canvas would just be black.
    if (!v || !v.videoWidth || v.readyState < 2) return null
    try {
      const c = document.createElement('canvas')
      const w = 160
      c.width = w
      c.height = Math.round((v.videoHeight / v.videoWidth) * w)
      const g = c.getContext('2d')
      if (!g) return null
      g.drawImage(v, 0, 0, c.width, c.height)
      // Right after loading, Chrome can hand back an all-black frame that has
      // not been painted yet; report "not ready" so the caller retries.
      const px = g.getImageData(0, 0, c.width, c.height).data
      let sum = 0
      for (let i = 0; i < px.length; i += 16) sum += px[i] + px[i + 1] + px[i + 2]
      if (sum / (px.length / 16) < 6) return null
      return c.toDataURL('image/jpeg', 0.7)
    } catch {
      return null
    }
  }

  const handleSnapshot = async () => {
    if (!currentVideo) return
    try {
      const res = await postJSON<{ url: string; output_name: string }>('/api/frame', { video_path: currentVideo, time: currentTime })
      toast.success(`Saved ${res.output_name} — find it in the Share tab`)
      window.open(res.url, '_blank', 'noopener')
    } catch (err) {
      toast.error(`Snapshot failed: ${err instanceof Error ? err.message : err}`)
    }
  }

  /** The /api/edit/export request for the current state (shared by Export and the Review tab's Render). */
  const exportBody = (taskId: string, extra: Record<string, unknown> = {}) => ({
      video_path: currentVideo,
      trim_start: edit.trimStart,
      trim_end: edit.trimEnd > edit.trimStart ? edit.trimEnd : 0,
      clips: edit.clips.map((c) => ({
        id: c.id, kind: c.kind, path: c.path, name: c.name, src_in: c.srcIn, src_out: c.srcOut, start: c.start, speed: c.speed, reverse: c.reverse, volume: c.volume, muted: c.muted,
        fade_in: c.fadeIn, fade_out: c.fadeOut, transform: c.transform, filters: c.filters, look: c.look, look_strength: c.lookStrength, adjust: c.adjust, transition: c.transition,
        track: c.track ?? 0, blend: c.blend ?? 'normal', mask: c.mask, keyframes: c.keyframes, curve: c.curve,
      })),
      volume: edit.volume,
      fade_in: edit.fadeIn,
      fade_out: edit.fadeOut,
      speed: edit.speed,
      cuts: edit.cuts,
      crop: edit.crop,
      rotate: edit.rotate,
      hflip: edit.hflip,
      vflip: edit.vflip,
      filters: edit.filters,
      look: edit.look,
      look_strength: edit.lookStrength,
      adjust: edit.adjust,
      effects: edit.effects,
      custom_fx: edit.customFx,
      stabilize: edit.stabilize,
      canvas: edit.canvas,
      transition: edit.transition,
      vfade_in: edit.vfadeIn,
      vfade_out: edit.vfadeOut,
      playback: edit.playback,
      freezes: edit.freezes,
      zooms: edit.zooms,
      fx_ranges: edit.fxRanges.map((r) => ({ start: r.start, end: r.end, filters: r.filters, look: r.look, look_strength: r.lookStrength, adjust: r.adjust, effects: r.effects })),
      audio_fx: edit.audioFx,
      output: edit.output,
      overlays: overlays.map((o) => ({
        path: o.path,
        kind: o.kind === 'video' ? 'video' : 'image',
        x: o.x,
        y: o.y,
        scale: o.scale,
        opacity: o.opacity,
        start: o.start,
        end: o.end,
        rotation: o.rotation || 0,
        hflip: !!o.hflip,
        fade_in: o.fadeIn || 0,
        fade_out: o.fadeOut || 0,
        push: o.push || 0,
        push_start: o.pushStart ?? null,
        push_end: o.pushEnd ?? null,
        key_color: o.keyColor || null,
        key_similarity: o.keySimilarity ?? 0.3,
        trim_in: o.trimIn || 0,
        volume: o.volume || 0,
      })),
      texts: texts.map((t) => ({
        text: t.text,
        x: t.x,
        y: t.y,
        size: t.size,
        color: t.color,
        bold: t.bold,
        font: t.font || 'Lalezar',
        start: t.start,
        end: t.end,
        outline: t.outline ?? 3,
        outline_color: t.outlineColor || '#000000',
        box: !!t.box,
        box_color: t.boxColor || '#000000',
        box_opacity: t.boxOpacity ?? 0.85,
        anim: t.anim || 'none',
      })),
      tracks: tracks
        .filter((t) => !t.muted)
        .map((t) => ({
          path: t.path,
          start: t.start,
          trim_in: t.trimIn,
          duration: t.duration,
          volume: t.volume,
          fade_in: t.fadeIn,
          fade_out: t.fadeOut,
          loop: t.loop,
          duck: t.duck,
          duck_amount: t.duckAmount,
          speed: t.speed,
          fx: t.fx,
        })),
      task_id: taskId,
      ...extra,
  })

  /**
   * Tell Auto Edit how its result ended up (what was kept, shortened, deleted, re-cut, re-styled), so the next edit fits this user.
   * Exporting IS the review: whichever button writes the video out (Render in Review, Export in the editor, the subtitle export)
   * calls this first. The whole edit goes along (timeline seconds, the video as clips); the server turns it back into seconds of
   * the file and compares it with the edit it made. Nothing is sent unless the video on screen is still the one that job produced:
   * an export of any other video, or of an already exported file loaded back in, has none of the job's pictures in it and would
   * read as "the user deleted everything".
   */
  const reportReview = () => {
    if (!reviewJobId || !currentVideo) return
    let reviewed: string[] = []
    try {
      reviewed = JSON.parse(localStorage.getItem('vse:review-video') || '[]')
    } catch {
      /* non-fatal */
    }
    if (!reviewed.includes(currentVideo)) return
    void sendOutcome(
      reviewJobId,
      overlays.filter((o) => o.ai && !o.ai.stamp_of).map((o) => ({ id: o.id, start: o.start, end: o.end, scale: o.scale })),
      edit.zooms.map((z) => ({ start: z.start, end: z.end })),
      {
        captions: captions.map((c) => ({ id: c.id, start: c.start, end: c.end, text: c.text, words: c.words.map((w) => ({ id: w.id, text: w.text, start: w.start, end: w.end, is_important: !!w.is_important })) })),
        overlays: overlays.map((o) => ({ id: o.id, start: o.start, end: o.end, scale: o.scale, kind: o.kind, ai: o.ai })),
        tracks: tracks.map((t) => ({ id: t.id, kind: t.kind, name: t.name, volume: t.volume, muted: t.muted })),
        edit: { zooms: edit.zooms.map((z) => ({ start: z.start, end: z.end })), clips: mainClips(edit.clips).map((c) => ({ kind: c.kind, start: c.start, srcIn: c.srcIn, srcOut: c.srcOut, speed: c.speed, path: c.path })) },
        preset: selectedPreset,
      },
    )
  }

  const handleExportEdit = async () => {
    if (!currentVideo) return
    reportReview()
    setIsProcessing(true)
    const taskId = `task_edit_${Date.now()}`
    const timingChanged =
      edit.trimStart > 0.05 ||
      edit.trimEnd < duration - 0.05 ||
      edit.cuts.length > 0 ||
      edit.freezes.length > 0 ||
      edit.playback !== 'normal' ||
      Math.abs(edit.speed - 1) > 0.001
    const isVideoOut = edit.output.format === 'mp4' || edit.output.format === 'webm'
    listenToProgress(taskId, (finished) => {
      if (finished.error) {
        toast.error(`Edit export failed: ${finished.error}`)
      } else if (finished.output_path && isVideoOut) {
        // The export baked pictures/titles/music into the file and (maybe)
        // changed the timeline, so reload it with the edit state cleared.
        handleLoadVideoPath(finished.output_path, { keepCaptions: !timingChanged })
        toast.success('Edit exported and loaded — share it from the Share tab')
      } else if (finished.output_name) {
        toast.success(`Saved ${finished.output_name} — download or share it from the Share tab`)
      }
    })
    try {
      const res = await fetch('/api/edit/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(exportBody(taskId)),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(errorText(err, 'Edit export failed'))
      }
    } catch (err) {
      setIsProcessing(false)
      toast.error(`Edit export error: ${err}`)
    }
  }

  /** Load a finished Auto Edit job into the studio so it can be reviewed and edited by hand. */
  const openReview = async (jobId: string) => {
    try {
      const project = await getJSON<{
        video: string
        captions: Caption[]
        overlays: PictureOverlay[]
        texts: TextOverlay[]
        tracks: AudioTrack[]
        edit: Partial<EditState>
        preset?: SubtitlePreset
      }>(`/api/auto/jobs/${jobId}/project`)
      await handleLoadVideoPath(project.video, { keepEdits: true, keepCaptions: true, silent: true })
      // An Auto Edit result describes the video in seconds of the file; the editor works in timeline seconds.
      const info = await postJSON<{ duration: number; has_audio: boolean; width: number; height: number; path: string }>('/api/media/info', { path: project.video })
      const file: SourceFile = { path: info.path, url: streamUrl(info.path), name: info.path.split('/').pop() || 'video', duration: info.duration, hasAudio: info.has_audio, width: info.width, height: info.height }
      resetDoc(
        migrateProject(
          {
            captions: project.captions || [],
            overlays: project.overlays || [],
            texts: project.texts || [],
            tracks: normaliseTracks(project.tracks),
            edit: mergeEdit(project.edit || {}),
          },
          file,
        ),
      )
      setMediaDuration(info.duration)
      setActiveCaptionId(project.captions?.[0]?.id ?? null)
      if (project.preset) setSelectedPreset(project.preset)
      setAnalysis(null)
      setVision(null)
      setFinalVideo(null)
      setReviewJobId(jobId)
      try {
        localStorage.setItem('vse:review-job', jobId)
        localStorage.setItem('vse:review-video', JSON.stringify([project.video, info.path, videoPathRef.current]))
      } catch {
        /* non-fatal */
      }
      setActiveTab('review')
      setMobileView('review')
      toast.success('Auto Edit result opened. Check the flagged items, then Render.')
    } catch (err) {
      toast.error(`Could not open the result: ${err}`)
    }
  }

  /** Render the current state to a new file: edit, pictures, music and the subtitles, all in one pass. */
  const handleRenderFinal = async () => {
    if (!currentVideo) return
    reportReview()
    setIsRenderingFinal(true)
    const taskId = `task_edit_${Date.now()}`
    listenToProgress(taskId, (finished) => {
      setIsRenderingFinal(false)
      if (finished.error) toast.error(`Render failed: ${finished.error}`)
      else if (finished.output_path) {
        setFinalVideo({ url: streamUrl(finished.output_path, Date.now()), name: finished.output_name || 'video.mp4' })
        toast.success('Rendered. Watch it below or download it.')
      }
    })
    try {
      const res = await fetch('/api/edit/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(exportBody(taskId, { subtitles: { captions, preset: selectedPreset } })),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(errorText(err, 'Render failed'))
      }
    } catch (err) {
      setIsRenderingFinal(false)
      toast.error(`Render error: ${err}`)
    }
  }

  // Start Final Render / Export
  const handleStartRender = async (mode: 'hardsub' | 'softsub' | 'srt' | 'ass') => {
    if (mode === 'srt' || mode === 'ass') {
      try {
        const res = await fetch('/api/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ captions, preset: selectedPreset, format: mode }),
        })
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }))
          throw new Error(errorText(err, 'Subtitle export failed'))
        }
        const data = await res.json()
        const blob = new Blob([data.content], { type: data.mime })
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = data.filename
        a.click()
        URL.revokeObjectURL(url)
        setIsExportModal(false)
        toast.success(`${mode.toUpperCase()} file downloaded`)
      } catch (err) {
        toast.error(`Export failed: ${err}`)
      }
      return
    }

    if (!currentVideo) return
    reportReview()
    const taskId = `task_render_${Date.now()}`
    listenToProgress(taskId)

    try {
      // The subtitles are drawn in the same pass as the whole edit (cuts, clips, pictures, zooms, music), on the timeline they were made on.
      // Burning them onto the original file instead would ignore every cut and put each subtitle at the wrong second.
      const res = await fetch('/api/edit/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(exportBody(taskId, { subtitles: { captions, preset: selectedPreset } })),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(errorText(err, 'Render failed to start'))
      }
    } catch (err) {
      setIsProcessing(false)
      toast.error(`Render error: ${err}`)
    }
  }

  const hiddenFileInput = (
    <>
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileUpload}
        accept="video/*"
        className="hidden"
      />
      {/* Files for a new video track above the main one (Add → Video on a new track) */}
      <input
        type="file"
        ref={layerInputRef}
        accept="video/*,image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? [])
          e.target.value = ''
          void (async () => {
            for (const file of files) {
              try {
                const item = await importFile(file)
                setMedia((list) => (list.some((m) => m.path === item.path) ? list : [...list, item]))
                await addMedia(item, 'layer', layerAt.current)
              } catch (err) {
                toast.error(`Could not add ${file.name}: ${err instanceof Error ? err.message : err}`)
              }
            }
          })()
        }}
      />
      {/* Picture picker used by the Analyze tab ("cover this pause with a picture") */}
      <input
        type="file"
        ref={imageInputRef}
        accept="image/png,image/jpeg,image/webp,image/gif"
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) void handleAddImages(e.target.files, pendingImageRange.current)
          pendingImageRange.current = null
          e.target.value = ''
        }}
      />
    </>
  )

  // Drags and sliders send many small updates; `coalesce` folds them into one undo step.
  const updateOverlay = (id: string, patch: Partial<PictureOverlay>, opts?: { coalesce?: boolean }) =>
    setOverlays((items) => {
      // A "do not" mark sits exactly on its picture: it takes the picture's place, size and end, and never starts before it.
      const { x, y, scale, opacity, end, start } = patch
      const follow = Object.fromEntries(Object.entries({ x, y, scale, opacity, end }).filter(([, v]) => v !== undefined)) as Partial<PictureOverlay>
      return items.map((item) => {
        if (item.id === id) return { ...item, ...patch }
        if (item.ai?.stamp_of !== id) return item
        const moved = { ...item, ...follow }
        return start !== undefined && moved.start < start ? { ...moved, start } : moved
      })
    }, opts)
  const updateText = (id: string, patch: Partial<TextOverlay>, opts?: { coalesce?: boolean }) =>
    setTexts((items) => items.map((item) => (item.id === id ? { ...item, ...patch } : item)), opts)

  // The frame is the shape of the first video clip, as in the export.
  const first = mainClips(edit.clips).find((c) => c.kind !== 'image')
  const canvasDims = first && first.width > 0 ? { w: first.width, h: first.height } : metadata ? { w: metadata.width, h: metadata.height } : null

  // ── Studio tab ──
  const select = (sel: StudioSelection) => {
    setSelection(sel)
    setPinned(sel?.kind === 'caption')
    if (sel?.kind === 'caption') setActiveCaptionId(sel.id)
    if (sel) setStudioPane('edit')
  }
  const followPlayhead = () => {
    setPinned(false)
    setSelection(null)
  }
  const keptEnd = edit.trimEnd > edit.trimStart ? edit.trimEnd : duration
  const studioCtx: StudioCtx = {
    videoPath: currentVideo,
    duration: keptEnd,
    currentTime,
    seek: seekTo,
    frame: canvasDims ?? { w: 1080, h: 1920 },
    language,
    preset: selectedPreset,
    presets,
    captions,
    setCaptions,
    mapTranscript: (list) => captionsToTimeline(list, mapFromClips(mainClips(docRef.current.edit.clips), videoPathRef.current || '')),
    activeCaptionId,
    selection,
    select,
    pinned,
    followPlayhead,
    focusNonce,
    edit,
    patchEdit,
    setClips: (next, opts) => setClips(next, opts),
    onAction: (action) => timelineAction(action),
    media,
    importMedia: (files) => void importMedia(files),
    addMedia: (item, lane) => void addMedia(item, lane, currentTime),
    pauseLearning,
    memoryTick,
    applyMemory: () => void applyMemoryNow(),
    tidyScan,
    tidyApply,
    speakersScan,
    cleaning,
    runCleanup: (kind, config, label) => void runCleanup(kind, config, label),
    previewCleanup,
    revertCleanup: (id) => void revertCleanup(id),
    draft: draft ? { name: draft.name, state: draftState } : null,
    saveDraft: () => (draft ? void saveDraft().catch(() => undefined) : setDraftsOpen(true)),
    openDrafts: () => setDraftsOpen(true),
    addSound: (sound, start) => handleAddTrack({ path: sound.path, url: sound.url, name: sound.name, kind: 'voice', mediaDuration: sound.duration, start: start ?? currentTime }),
    removeMedia: (id) => setMedia((list) => list.filter((m) => m.id !== id)),
    mediaDuration: duration,
    tracks,
    updateTrack,
    removeTrack,
    overlays,
    addPicture: (o) => {
      const id = uid('pic')
      setOverlays((cur) => [...cur, { ...o, id }])
      return id
    },
    updateOverlay,
    removeOverlay: (id) => setOverlays((items) => items.filter((item) => item.id !== id)),
    duplicateOverlay,
    reorderOverlay,
    texts,
    addText: () => handleAddText(),
    updateText,
    removeText: (id) => setTexts((items) => items.filter((item) => item.id !== id)),
    doubtful,
    setDoubtful,
    fixed,
    setFixed,
    batches,
    setBatches,
    fastTranscribe: handleTranscribe,
    isTranscribing,
    progress,
    autoCorrect: handleAutoCorrect,
    isNormalizing,
    openEmoji: (word, captionId) => {
      setSelectedEmojiWord({ word, capId: captionId })
      setIsEmojiModal(true)
    },
    openTab: (tab) => {
      setActiveTab(tab)
      if (tab === 'editor') setMobileView('presets')
    },
    openModels: () => {
      setActiveTab('models')
      setMobileView('models')
    },
    openMusic: () => setLibrary({ open: true, tab: 'music' }),
    addZoomHere: () => {
      const start = Math.max(0, Math.min(currentTime, Math.max(0, keptEnd - 0.5)))
      const end = Math.min(keptEnd || start + 2, start + 2)
      setEdit((prev) => ({ ...prev, zooms: [...prev.zooms, { start, end, amount: 0.5 }] }))
      toast.success('Zoom added here. Change it in the Edit tab.')
    },
    addImagesFromFiles: () => {
      pendingImageRange.current = null
      imageInputRef.current?.click()
    },
    render: handleRenderFinal,
    rendering: isRenderingFinal,
    finalVideo,
  }

  const doubtfulIds = useMemo(() => new Set(doubtful.map((d) => d.caption_id)), [doubtful])

  const player = (
    <VideoPlayer
      videoPath={currentVideo}
      captions={captions}
      preset={selectedPreset}
      onUpdatePreset={(upd) => setSelectedPreset({ ...selectedPreset, ...upd })}
      currentTime={currentTime}
      setCurrentTime={setCurrentTime}
      duration={duration}
      clips={edit.clips}
      canvasDims={canvasDims}
      controlRef={playerControl}
      videoRef={videoRef}
      volumeGain={edit.volume}
      onVolumeGain={(v) => patchEdit({ volume: v })}
      overlays={overlays}
      onMoveOverlay={(id, x, y) => updateOverlay(id, { x, y }, { coalesce: true })}
      edit={edit}
      texts={texts}
      onMoveText={(id, x, y) => updateText(id, { x, y }, { coalesce: true })}
      onEditPatch={patchEdit}
      tracks={tracks}
      selection={selection}
      onSelect={select}
      onMoveSubtitleAlone={(id, pct) =>
        setCaptions((cs) => cs.map((c) => (c.id === id ? { ...c, look: { ...(c.look || {}), position_from_bottom_pct: pct } } : c)), { coalesce: true })
      }
      onScaleOverlay={(id, scale) => updateOverlay(id, { scale }, { coalesce: true })}
    />
  )

  // ── The timeline: editing like a desktop video editor ──
  const setClips = (next: Clip[] | ((prev: Clip[]) => Clip[]), opts?: { coalesce?: boolean }) =>
    setEdit((e) => ({ ...e, clips: typeof next === 'function' ? next(e.clips) : next }), opts)

  /**
   * Replace the main track and, when the edit is "linked", move everything else with the time that was taken out or put in
   * (subtitles, pictures, titles, sounds, zooms, filters, markers). One undo step.
   */
  const changeTrack = (next: Clip[], opts?: { removed?: [number, number]; inserted?: [number, number] }) =>
    patchDoc((d) => {
      // The new track goes in first, so the clips on the upper tracks move with the time that was taken out or put in as well.
      let rest = { captions: d.captions, overlays: d.overlays, texts: d.texts, tracks: d.tracks, edit: { ...d.edit, clips: next } }
      const total = timelineEnd(d.edit.clips)
      if (d.edit.linked && opts?.removed) rest = rippleRemove(rest, opts.removed[0], opts.removed[1], total)
      if (d.edit.linked && opts?.inserted) rest = rippleInsert(rest, opts.inserted[0], opts.inserted[1], total)
      return { ...d, ...rest }
    })

  /** Remove whatever is picked, whichever kind it is. `ripple` closes the gap on the main track even with the magnet off. */
  const deleteSelection = (ripple = false) => {
    if (!selection) return
    const { kind, id } = selection
    if (kind === 'overlay') setOverlays((items) => items.filter((x) => x.id !== id))
    else if (kind === 'text') setTexts((items) => items.filter((x) => x.id !== id))
    else if (kind === 'caption') setCaptions((cs) => cs.filter((c) => c.id !== id))
    else if (kind === 'track') removeTrack(id)
    else if (kind === 'zoom') setEdit((p) => ({ ...p, zooms: p.zooms.filter((_, i) => String(i) !== id) }))
    else if (kind === 'fx') setEdit((p) => ({ ...p, fxRanges: p.fxRanges.filter((r) => r.id !== id) }))
    else if (kind === 'marker') setEdit((p) => ({ ...p, markers: p.markers.filter((m) => m.id !== id) }))
    else if (kind === 'transition') setClips((list) => list.map((c) => (c.id === id ? { ...c, transition: undefined } : c)))
    else if (kind === 'clip') {
      const c = edit.clips.find((x) => x.id === id)
      if (!c) return
      if (trackOf(c) > 0) setClips((list) => removeClips(list, [id], ripple, false))
      else {
        if (mainClips(edit.clips).length === 1) return void toast.info('A video needs at least one clip. Add another first, or just trim this one.')
        const closes = edit.magnet || ripple
        changeTrack(removeClips(edit.clips, [id], ripple, edit.magnet), closes ? { removed: [c.start, clipEnd(c)] } : undefined)
      }
    } else return
    setSelection(null)
    setPinned(false)
  }

  /** Cut one picked item (or the clips under the playhead) in two at the playhead. */
  const splitSelection = () => {
    const t = currentTime
    const sel = selection
    const inside = (a: number, b: number) => t > a + 0.1 && t < b - 0.1
    if (sel?.kind === 'caption') return handleSplitCaption()
    if (sel?.kind === 'overlay') {
      const o = overlays.find((x) => x.id === sel.id)
      if (!o || !inside(o.start, o.end)) return void toast.info('Move the playhead inside the picture to split it')
      const id = uid('pic')
      setOverlays((list) => list.flatMap((x) => (x.id === o.id ? [{ ...x, end: t, fadeOut: 0 }, { ...x, id, start: t, fadeIn: 0, trimIn: x.kind === 'video' ? (x.trimIn || 0) + (t - x.start) : x.trimIn }] : [x])))
      return select({ kind: 'overlay', id })
    }
    if (sel?.kind === 'text') {
      const o = texts.find((x) => x.id === sel.id)
      if (!o || !inside(o.start, o.end)) return void toast.info('Move the playhead inside the title to split it')
      const id = uid('txt')
      setTexts((list) => list.flatMap((x) => (x.id === o.id ? [{ ...x, end: t }, { ...x, id, start: t }] : [x])))
      return select({ kind: 'text', id })
    }
    if (sel?.kind === 'track') {
      const o = tracks.find((x) => x.id === sel.id)
      const length = o ? (o.duration > 0 ? o.duration : Math.max(0.1, o.mediaDuration - o.trimIn) / Math.max(0.1, o.speed)) : 0
      if (!o || !inside(o.start, o.start + length)) return void toast.info('Move the playhead inside the sound to split it')
      const id = uid('trk')
      setTracks((list) => list.flatMap((x) => (x.id === o.id ? [{ ...x, duration: t - o.start, fadeOut: 0 }, { ...x, id, start: t, trimIn: o.trimIn + (t - o.start) * o.speed, duration: o.duration > 0 ? o.duration - (t - o.start) : 0, fadeIn: 0 }] : [x])))
      return select({ kind: 'track', id })
    }
    if (sel?.kind === 'zoom' || sel?.kind === 'fx') {
      const range1 = sel.kind === 'zoom' ? edit.zooms[Number(sel.id)] : edit.fxRanges.find((r) => r.id === sel.id)
      if (!range1 || !inside(range1.start, range1.end)) return void toast.info('Move the playhead inside it to split it')
      if (sel.kind === 'zoom') setEdit((p) => ({ ...p, zooms: p.zooms.flatMap((z, i) => (String(i) === sel.id ? [{ ...z, end: t }, { ...z, start: t }] : [z])) }))
      else setEdit((p) => ({ ...p, fxRanges: p.fxRanges.flatMap((r) => (r.id === sel.id ? [{ ...r, end: t }, { ...r, id: uid('fx'), start: t }] : [r])) }))
      return
    }
    // A clip is picked: only that clip is cut. Nothing picked: every clip under the playhead is.
    const ids = sel?.kind === 'clip' ? [sel.id] : undefined
    const result = splitAt(edit.clips, t, ids)
    if (result.count === 0) return void toast.info(ids ? 'Move the playhead inside the picked clip to split it' : 'Move the playhead onto a clip to split it')
    setClips(result.clips)
    const right = result.clips.find((c) => Math.abs(c.start - t) < 0.02 && (!ids || c.id !== ids[0]))
    if (right && sel?.kind === 'clip') setSelection({ kind: 'clip', id: right.id })
  }

  const mergeSelection = () => {
    if (selection?.kind === 'caption' || !selection) handleMergeCaption()
  }

  const duplicateSelection = () => {
    if (!selection) return
    const { kind, id } = selection
    if (kind === 'overlay') duplicateOverlay(id)
    else if (kind === 'clip') {
      const r = duplicateClip(edit.clips, id, edit.magnet)
      const c = edit.clips.find((x) => x.id === id)
      changeTrack(r.clips, c && trackOf(c) === 0 ? { inserted: [clipEnd(c), clipLength(c)] } : undefined)
      setSelection({ kind: 'clip', id: r.id })
    } else if (kind === 'caption') {
      const src = captions.find((c) => c.id === id)
      if (src) {
        const copy = duplicateCaption(src)
        setCaptions((cs) => cs.flatMap((c) => (c.id === src.id ? [c, copy] : [c])))
        select({ kind: 'caption', id: copy.id })
      }
    } else if (kind === 'text') {
      const t = texts.find((x) => x.id === id)
      if (t) {
        const copy = { ...t, id: uid('txt'), start: t.end, end: Math.min(keptEnd, t.end + (t.end - t.start)) }
        setTexts((list) => [...list, copy])
        select({ kind: 'text', id: copy.id })
      }
    } else if (kind === 'track') {
      const t = tracks.find((x) => x.id === id)
      if (t) {
        const copy = { ...t, id: uid('trk'), start: t.start + Math.max(0.5, t.duration || 1) }
        setTracks((list) => [...list, copy])
        select({ kind: 'track', id: copy.id })
      }
    } else if (kind === 'zoom') {
      const z = edit.zooms[Number(id)]
      if (z) setEdit((p) => ({ ...p, zooms: [...p.zooms, { ...z, start: z.end, end: Math.min(keptEnd, z.end + (z.end - z.start)) }] }))
    } else if (kind === 'fx') {
      const r = edit.fxRanges.find((x) => x.id === id)
      if (r) {
        const copy = { ...r, id: uid('fx'), start: r.end, end: Math.min(keptEnd, r.end + (r.end - r.start)) }
        setEdit((p) => ({ ...p, fxRanges: [...p.fxRanges, copy] }))
        select({ kind: 'fx', id: copy.id })
      }
    }
  }

  const copySelection = () => {
    if (!selection) return
    const { kind, id } = selection
    const pick = (): unknown | undefined =>
      kind === 'clip' ? edit.clips.find((x) => x.id === id) : kind === 'overlay' ? overlays.find((x) => x.id === id) : kind === 'text' ? texts.find((x) => x.id === id)
        : kind === 'track' ? tracks.find((x) => x.id === id) : kind === 'caption' ? captions.find((x) => x.id === id) : undefined
    const item = pick()
    if (!item) return
    clipboard.current = { kind: kind as 'clip', items: [item] }
    toast.info('Copied. Move the playhead and press Ctrl+V.')
  }

  const pasteAtPlayhead = () => {
    const board = clipboard.current
    if (!board) return void toast.info('Nothing copied yet')
    const t = currentTime
    if (board.kind === 'clip') {
      const r = pasteClips(edit.clips, board.items as Clip[], t, edit.magnet)
      const added = mainClips(board.items as Clip[]).reduce((s, c) => s + clipLength(c), 0)
      changeTrack(r.clips, added > 0 ? { inserted: [t, added] } : undefined)
      if (r.ids[0]) setSelection({ kind: 'clip', id: r.ids[0] })
    } else if (board.kind === 'overlay') {
      const o = board.items[0] as PictureOverlay
      const id = uid('pic')
      setOverlays((list) => [...list, { ...o, id, start: t, end: t + (o.end - o.start) }])
      select({ kind: 'overlay', id })
    } else if (board.kind === 'text') {
      const o = board.items[0] as TextOverlay
      const id = uid('txt')
      setTexts((list) => [...list, { ...o, id, start: t, end: t + (o.end - o.start) }])
      select({ kind: 'text', id })
    } else if (board.kind === 'track') {
      const o = board.items[0] as AudioTrack
      const id = uid('trk')
      setTracks((list) => [...list, { ...o, id, start: t }])
      select({ kind: 'track', id })
    } else {
      const c = board.items[0] as Caption
      const moved = captionsToTimeline([c], { at: (x: number) => x - c.start + t, kept: () => true })
      const copy = { ...moved[0], id: `${c.id}_p${Date.now().toString(36)}`, words: moved[0].words.map((w, i) => ({ ...w, id: `p${Date.now().toString(36)}_${i}` })) }
      setCaptions((cs) => [...cs, copy].sort((a, b) => a.start - b.start))
      select({ kind: 'caption', id: copy.id })
    }
  }

  /** Cut the sound of the picked video clip loose, so it can be moved, trimmed and mixed on its own. */
  const detachAudio = async () => {
    const c = selection?.kind === 'clip' ? edit.clips.find((x) => x.id === selection.id) : clipAt(edit.clips, currentTime)
    if (!c || c.kind !== 'video' || !c.hasAudio) return void toast.info('Pick a video clip that has sound')
    if (c.reverse) return void toast.info('The sound of a backwards clip cannot be detached yet')
    try {
      const out = await postJSON<{ path: string; url: string; name: string; duration: number }>('/api/media/extract-audio', { path: c.path, start: c.srcIn, end: c.srcOut })
      await handleAddTrack({ path: out.path, url: out.url, name: `${c.name} (sound)`, kind: 'audio', mediaDuration: out.duration, start: c.start, speed: c.speed, volume: c.volume, duration: clipLength(c) })
      setClips((list) => list.map((x) => (x.id === c.id ? { ...x, muted: true } : x)))
      toast.success('Sound detached to its own track. The clip is muted.')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Could not detach the sound')
    }
  }

  /** Everything the timeline asks for (its Add menu, the selection bar, the buttons and the keyboard). */
  const timelineAction = (action: TimelineAction) => {
    switch (action.type) {
      case 'split':
        splitSelection()
        break
      case 'merge':
        mergeSelection()
        break
      case 'copy':
        copySelection()
        break
      case 'paste':
        pasteAtPlayhead()
        break
      case 'cut': {
        const r = removeRange(edit.clips, action.start, action.end, true, edit.magnet)
        if (r.removed <= 0) return void toast.info('Nothing to cut there')
        changeTrack(r.clips, { removed: [action.start, action.end] })
        toast.success(`Cut out ${(action.end - action.start).toFixed(1)} s. Ctrl+Z puts it back.`)
        break
      }
      case 'keep': {
        const end = timelineEnd(edit.clips)
        patchDoc((d) => {
          let rest = { captions: d.captions, overlays: d.overlays, texts: d.texts, tracks: d.tracks, edit: d.edit }
          if (d.edit.linked) {
            if (action.end < end) rest = rippleRemove(rest, action.end, end, end)
            if (action.start > 0) rest = rippleRemove(rest, 0, action.start, end)
          }
          return { ...d, ...rest, edit: { ...rest.edit, clips: keepRange(d.edit.clips, action.start, action.end) } }
        })
        toast.success('Kept only the selection')
        break
      }
      case 'filter': {
        const id = uid('fx')
        setEdit((p) => ({ ...p, fxRanges: [...p.fxRanges, { id, start: action.start, end: action.end, filters: { contrast: 1.1, saturation: 1.25 }, look: 'none', lookStrength: 1 }] }))
        select({ kind: 'fx', id })
        break
      }
      case 'zoom': {
        const index = edit.zooms.length
        setEdit((p) => ({ ...p, zooms: [...p.zooms, { start: action.start, end: action.end, amount: 0.5 }] }))
        select({ kind: 'zoom', id: String(index) })
        break
      }
      case 'freeze': {
        const r = freezeFrame(edit.clips, action.at, 1.5, edit.magnet)
        if (!r) return void toast.info('Move the playhead onto a video clip to freeze its picture')
        changeTrack(r.clips, { inserted: [action.at, 1.5] })
        setSelection({ kind: 'clip', id: r.id })
        break
      }
      case 'marker': {
        const id = uid('mk')
        setEdit((p) => ({ ...p, markers: [...p.markers, { id, t: action.at, label: '', color: '#fb7185' }].sort((a, b) => a.t - b.t) }))
        setSelection({ kind: 'marker', id })
        break
      }
      case 'title':
        select({ kind: 'text', id: handleAddText(undefined, { start: action.start, end: action.end }) })
        break
      case 'picture':
        pendingImageRange.current = { start: action.start, end: action.end }
        imageInputRef.current?.click()
        break
      case 'ai-picture':
        seekTo(action.at)
        setActiveTab('studio')
        setMobileView('studio')
        break
      case 'audio':
        setLibrary({ open: true, tab: 'music' })
        break
      case 'voice':
        setRecording(action.at)
        break
      case 'layer':
        layerAt.current = action.at
        layerInputRef.current?.click()
        break
      case 'detach':
        void detachAudio()
        break
      case 'reverse':
        if (selection?.kind === 'clip') setClips((list) => list.map((c) => (c.id === selection.id && c.kind === 'video' ? { ...c, reverse: !c.reverse } : c)))
        break
      case 'delete':
        deleteSelection()
        break
      case 'ripple-delete':
        deleteSelection(true)
        break
      case 'duplicate':
        duplicateSelection()
        break
      case 'studio':
        setActiveTab('studio')
        setMobileView('studio')
        break
    }
  }

  /** Put a media item on the main track (between clips with the magnet, otherwise at `at`) or on top of the video. */
  const addMedia = async (item: MediaItem, lane: 'video' | 'overlay' | 'audio' | 'layer', at: number, track?: number) => {
    if (item.kind === 'audio' || lane === 'audio') {
      await handleAddTrack({ path: item.path, url: item.url, name: item.name, kind: 'audio', mediaDuration: item.duration, start: at })
      return toast.success('Sound added')
    }
    if (lane === 'overlay') {
      const id = uid('pic')
      const length = item.kind === 'image' ? 4 : Math.min(item.duration, Math.max(0.5, keptEnd - at))
      const fields = placementFields('card', canvasDims ?? { w: 1080, h: 1920 }, item.width, item.height)
      setOverlays((cur) => [...cur, { id, kind: item.kind === 'video' ? 'video' : 'image', path: item.path, url: item.url, name: item.name, ...fields, opacity: 1, start: at, end: at + length, trimIn: 0, volume: 0, mediaDuration: item.duration }])
      return select({ kind: 'overlay', id })
    }
    const clip = clipFromMedia(item, at)
    if (lane === 'layer' || (track ?? 0) > 0) {
      // A track above the main one: placed freely, on top of what is there, and nothing else moves.
      const n = track && track > 0 ? track : freeTrack(edit.clips, at, clipLength(clip))
      const layered = { ...clip, track: n }
      setClips((list) => insertClip(list, layered, at, false))
      return setSelection({ kind: 'clip', id: clip.id })
    }
    const list = insertClip(edit.clips, clip, at, edit.magnet)
    changeTrack(list, { inserted: [at, clipLength(clip)] })
    setSelection({ kind: 'clip', id: clip.id })
  }

  /** Bring files into the media list (and optionally straight onto the main track). */
  const importMedia = async (files: FileList | File[], onto?: 'end') => {
    for (const file of Array.from(files)) {
      try {
        const item = await importFile(file)
        setMedia((list) => (list.some((m) => m.path === item.path) ? list : [...list, item]))
        if (onto === 'end') await addMedia(item, item.kind === 'audio' ? 'audio' : 'video', timelineEnd(mainClips(docRef.current.edit.clips)))
      } catch (err) {
        toast.error(`Could not import ${file.name}: ${err instanceof Error ? err.message : err}`)
      }
    }
  }

  /** Something dragged from a Create panel, the Studio or the media list landed on the timeline at `time`. */
  const dropAsset = (asset: DragAsset, time: number, lane: Lane | null, track = 0) => {
    const end = Math.min(keptEnd || time + 4, time + 4)
    if (asset.type === 'media') return void addMedia(asset.item, asset.item.kind === 'audio' || lane === 'audio' ? 'audio' : lane === 'video' ? 'video' : lane === 'pictures' ? 'overlay' : 'video', time, track)
    if (asset.type === 'image') {
      if (lane === 'video') {
        const item: MediaItem = { id: asset.path, path: asset.path, url: asset.url, name: asset.name, kind: 'image', duration: 0, hasAudio: false, width: asset.width ?? 1080, height: asset.height ?? 1920 }
        return void addMedia(item, 'video', time, track)
      }
      if (asset.sharpen) {
        const variant = { path: asset.path, url: asset.url, prompt: asset.prompt ?? asset.name, seed: 0, score: asset.score ?? 0.8, answers: {}, failed: [], passed: true, judged: false, attempt: 0, model: '', width: asset.width ?? 0, height: asset.height ?? 0 }
        void addVariant(studioCtx, variant, asset.name, 'cutaway', 4, asset.style ?? 'auto', time)
        return
      }
      const fields = placementFields('cutaway', canvasDims ?? { w: 1080, h: 1920 }, asset.width ?? 0, asset.height ?? 0)
      const id = uid('pic')
      setOverlays((cur) => [...cur, { id, kind: 'image', path: asset.path, url: asset.url, name: asset.name, ...fields, opacity: 1, start: time, end: Math.max(time + 0.5, end), fadeIn: 0.3, fadeOut: 0.3 }])
      select({ kind: 'overlay', id })
      toast.success('Picture added where you dropped it')
    } else if (asset.type === 'audio') {
      void handleAddTrack({ path: asset.path, url: asset.url, name: asset.name, kind: asset.kind, mediaDuration: asset.duration, credit: asset.credit, start: time })
      toast.success('Sound added where you dropped it')
    } else {
      select({ kind: 'text', id: handleAddText({ text: asset.text, size: 9, color: '#FFFFFF', outline: 4, anim: 'pop', y: 20 }, { start: time, end: Math.max(time + 0.5, end - 1) }) })
    }
  }

  const timeline = (
    <Timeline
      videoPath={currentVideo}
      edit={edit}
      onEditPatch={patchEdit}
      onClips={setClips}
      captions={captions}
      onUpdateCaptions={setCaptions}
      currentTime={currentTime}
      onSeek={seekTo}
      duration={duration}
      waveform={waveform}
      activeCaptionId={activeCaptionId}
      tracks={tracks}
      onUpdateTrack={updateTrack}
      overlays={overlays}
      texts={texts}
      onUpdateOverlay={updateOverlay}
      onUpdateText={updateText}
      analysis={analysis}
      selected={selection}
      onSelect={select}
      doubtful={doubtfulIds}
      onAction={timelineAction}
      onDropAsset={dropAsset}
      tool={tool}
      onTool={setTool}
      range={range}
      onRange={setRange}
      playing={playerControl.current?.isPlaying() ?? false}
    />
  )

  // ── Keyboard: Premiere and CapCut keys ──
  keyHandler.current = (e: KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault()
      if (!currentVideo) return
      if (draft) void saveDraft().catch(() => undefined)
      else setDraftsOpen(true)
      return
    }
    const el = e.target as HTMLElement | null
    if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
    const mod = e.ctrlKey || e.metaKey
    const k = e.key.toLowerCase()
    if (mod && k === 'z') {
      e.preventDefault()
      return e.shiftKey ? handleRedo() : handleUndo()
    }
    if (mod && k === 'y') {
      e.preventDefault()
      return handleRedo()
    }
    if (!currentVideo || ['auto', 'share', 'models'].includes(activeTab)) return
    const sorted = byStart(edit.clips)
    const points = editPoints(sorted)
    const frame = 1 / 30
    const go = (t: number) => seekTo(Math.max(0, Math.min(timelineEnd(edit.clips), t)))
    const stop = () => e.preventDefault()
    if (mod && (k === 'b' || k === 'k')) { stop(); return splitSelection() }
    if (!mod && !e.altKey && k === 's') { stop(); return splitSelection() }
    if (mod && k === 'j') { stop(); return mergeSelection() }
    if (!mod && !e.altKey && k === 'v') { stop(); return setTool('select') }
    if (!mod && !e.altKey && k === 'c') { stop(); return setTool(tool === 'blade' ? 'select' : 'blade') }
    if (!mod && !e.altKey && k === 'y') { stop(); return setTool(tool === 'slip' ? 'select' : 'slip') }
    if (!mod && !e.altKey && k === 'n') { stop(); return setTool(tool === 'roll' ? 'select' : 'roll') }
    if (!mod && !e.altKey && k === 'u') { stop(); return setTool(tool === 'slide' ? 'select' : 'slide') }
    if (!mod && !e.altKey && k === 'm') { stop(); return timelineAction({ type: 'marker', at: currentTime }) }
    if (mod && k === 'c') { stop(); return copySelection() }
    if (mod && k === 'x') { stop(); copySelection(); return deleteSelection() }
    if (mod && k === 'v') { stop(); return pasteAtPlayhead() }
    if (mod && k === 'd' && !e.shiftKey) { stop(); return duplicateSelection() }
    if ((mod && e.shiftKey && k === 'd') || (e.shiftKey && (k === 'delete' || k === 'backspace'))) { stop(); return deleteSelection(true) }
    if (!mod && (k === 'delete' || k === 'backspace') && selection) { stop(); return deleteSelection() }
    if (!mod && !e.altKey && k === 'i') { stop(); return setRange({ start: currentTime, end: Math.max(currentTime + 0.1, range?.end ?? timelineEnd(edit.clips)) }) }
    if (!mod && !e.altKey && k === 'o') { stop(); return setRange({ start: Math.min(range?.start ?? 0, currentTime - 0.1), end: currentTime }) }
    if (!mod && !e.altKey && k === 'x') { stop(); const c = clipAt(sorted, currentTime); return c ? select({ kind: 'clip', id: c.id }) : undefined }
    if (!mod && !e.altKey && (k === 'q' || k === 'w')) {
      stop()
      if (selection && selection.kind !== 'clip') {
        // For anything but a clip, Q / W set the picked item's start / end to the playhead.
        const t = currentTime
        const cut = (a: number, b: number) => (k === 'q' ? { start: Math.min(t, b - 0.1), end: b } : { start: a, end: Math.max(t, a + 0.1) })
        if (selection.kind === 'overlay') setOverlays((l) => l.map((x) => (x.id === selection.id ? { ...x, ...cut(x.start, x.end) } : x)))
        else if (selection.kind === 'text') setTexts((l) => l.map((x) => (x.id === selection.id ? { ...x, ...cut(x.start, x.end) } : x)))
        else if (selection.kind === 'caption') setCaptions((l) => l.map((x) => (x.id === selection.id ? retime(x, k === 'q' ? 'start' : 'end', t) : x)))
        return
      }
      const target = selection?.kind === 'clip' ? edit.clips.find((c) => c.id === selection.id) : clipAt(sorted, currentTime)
      if (!target) return
      const t = currentTime
      if (t <= target.start + 0.1 || t >= clipEnd(target) - 0.1) return void toast.info('Move the playhead inside the clip')
      const next = trimToPlayhead(edit.clips, t, k === 'q' ? 'before' : 'after', edit.magnet)
      const removed: [number, number] = k === 'q' ? [target.start, t] : [t, clipEnd(target)]
      changeTrack(next, edit.magnet ? { removed } : undefined)
      return
    }
    if (k === 'arrowup') { stop(); const p = previousEdit(points, currentTime); return p !== null ? go(p) : go(0) }
    if (k === 'arrowdown') { stop(); const p = nextEdit(points, currentTime); return p !== null ? go(p) : go(timelineEnd(edit.clips)) }
    if (k === 'home') { stop(); return go(0) }
    if (k === 'end') { stop(); return go(timelineEnd(edit.clips)) }
    if (e.altKey && (k === 'arrowleft' || k === 'arrowright') && selection) {
      stop()
      const d = (k === 'arrowleft' ? -1 : 1) * frame * (e.shiftKey ? 5 : 1)
      const { kind, id } = selection
      if (kind === 'clip') setClips((l) => nudgeClip(l, id, d, edit.magnet), { coalesce: true })
      else if (kind === 'overlay') setOverlays((l) => l.map((x) => (x.id === id ? { ...x, start: Math.max(0, x.start + d), end: x.end + d } : x)), { coalesce: true })
      else if (kind === 'text') setTexts((l) => l.map((x) => (x.id === id ? { ...x, start: Math.max(0, x.start + d), end: x.end + d } : x)), { coalesce: true })
      else if (kind === 'track') setTracks((l) => l.map((x) => (x.id === id ? { ...x, start: Math.max(0, x.start + d) } : x)), { coalesce: true })
      else if (kind === 'caption') setCaptions((l) => l.map((x) => (x.id === id ? { ...x, start: Math.max(0, x.start + d), end: x.end + d, words: x.words.map((w) => ({ ...w, start: w.start + d, end: w.end + d })) } : x)), { coalesce: true })
      return
    }
    if (activeTab !== 'studio') return
    // Studio-only: move between subtitles and edit them.
    const list = captionsRef.current
    const currentId = pinned && selection?.kind === 'caption' ? selection.id : activeCaptionId
    const at = list.findIndex((c) => c.id === currentId)
    const goTo = (i: number) => {
      const c = list[i]
      if (!c) return
      select({ kind: 'caption', id: c.id })
      seekTo(c.start)
    }
    if (e.key === '[' && !mod) { stop(); goTo(Math.max(0, at - 1)) }
    else if (e.key === ']' && !mod) { stop(); goTo(Math.min(list.length - 1, at + 1)) }
    else if (k === 'enter' && !mod) { stop(); setFocusNonce((n) => n + 1) }
    else if (k === 'escape') { followPlayhead(); setTool('select'); setRange(null) }
  }

  // ── AI helpers shared by several tabs ──
  const transcriptText = captions.map((c) => c.text).join(' ')
  const openModels = () => {
    setActiveTab('models')
    setMobileView('models')
  }
  const goCreate = (section: CreateSection) => {
    setCreateSection(section)
    setActiveTab('create')
    setMobileView('create')
  }
  const applyLook = (lookId: string) => {
    patchEdit({ look: lookId, lookStrength: 1 })
    toast.success(`Applied the ${lookId} look`)
  }
  const makeMusic = (styleId: string) => {
    setMusicStyle(styleId)
    goCreate('music')
  }
  const makeImage = (prompt: string, at?: number) => {
    imageAt.current = typeof at === 'number' ? at : null
    setImagePrefill({ prompt, nonce: Date.now() })
    goCreate('images')
  }
  const useGeneratedImage = (img: { path: string; name: string }, mode: 'layer' | 'cover') => {
    const start = imageAt.current ?? currentTime
    imageAt.current = null
    handleAddLayer({
      kind: 'image', path: img.path, url: mediaUrl(img.path), name: img.name,
      x: 50, y: 50, scale: mode === 'cover' ? 100 : 40, opacity: 1, start, end: start + (mode === 'cover' ? 3 : 4),
      fadeIn: mode === 'cover' ? 0.2 : 0, fadeOut: mode === 'cover' ? 0.2 : 0,
    })
    toast.success('Added to the Layers tab')
  }
  const addTitle = (text: string) => handleAddText({ text, size: 9, color: '#FFFFFF', outline: 4, anim: 'pop', y: 20 })

  const presetGallery = (
    <PresetGallery
      presets={presets}
      selectedPreset={selectedPreset}
      onSelectPreset={(p) => setSelectedPreset(p)}
      onSaveCustomPreset={(p) => {
        setPresets([p, ...presets])
        setSelectedPreset(p)
        fetch('/api/presets', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(p) })
      }}
      onDeleteCustomPreset={(id) => {
        setPresets(presets.filter((p) => p.id !== id))
        fetch(`/api/presets/${id}`, { method: 'DELETE' })
      }}
      onUpdatePresetField={(field, val) => setSelectedPreset({ ...selectedPreset, [field]: val })}
    />
  )

  const inspector = (
    <SubtitleInspector
      captions={captions}
      onUpdateCaptions={setCaptions}
      onEditText={handleEditCaptionText}
      activeCaptionId={activeCaptionId}
      onSelectCaption={setActiveCaptionId}
      onSeek={seekTo}
      onOpenEmojiPicker={(w, capId) => {
        setSelectedEmojiWord({ word: w, capId })
        setIsEmojiModal(true)
      }}
      onAutoEmojis={handleAutoEmojis}
      onAutoCorrect={handleAutoCorrect}
      isNormalizing={isNormalizing}
      extraTools={
        <AiSubtitlePanel
          captions={captions}
          onUpdateCaptions={setCaptions}
          language={language}
          videoPath={currentVideo}
          onSelectCaption={setActiveCaptionId}
          onSeek={seekTo}
          onOpenModels={openModels}
        />
      }
    />
  )

  const qualityPanel = (
    <QualityPanel
      report={qualityReport}
      videoPath={currentVideo}
      onRunEnhance={handleRunEnhance}
      onRunCompress={handleRunCompress}
      onGeneratePreview={handleGeneratePreview}
      onAudioPreview={handleAudioPreview}
      isProcessing={isProcessing}
    />
  )

  const autoPanel = (
    <AutoPanel
      currentVideo={currentVideo}
      language={language}
      presets={presets}
      jobId={autoJobId}
      onJob={setAutoJobId}
      onOpenVideo={() => setIsOpenLocalModal(true)}
      onUpload={() => fileInputRef.current?.click()}
      onOpenModels={openModels}
      onReview={(id) => void openReview(id)}
    />
  )

  const sharePanel = (
    <SharePanel
      onOpenInEditor={(path) => {
        void handleLoadVideoPath(path)
        setActiveTab('edit')
        setMobileView('edit')
      }}
    />
  )

  // The tool panel shown to the left of the player for the editing tabs.
  const toolPanel = (tab: StudioTab | MobileView): React.ReactNode => {
    switch (tab) {
      case 'review':
        return (
          <ReviewPanel
            jobId={reviewJobId}
            captions={captions}
            onUpdateCaptions={handleEditCaptionText}
            overlays={overlays}
            onUpdateOverlay={updateOverlay}
            onRemoveOverlay={(id) => setOverlays((items) => items.filter((item) => item.id !== id && item.ai?.stamp_of !== id))}
            onSeek={seekTo}
            onSeekSource={(t) => seekTo(currentVideo ? mapFromClips(edit.clips, currentVideo).at(t) : t)}
            onCutSource={cutSourceRange}
            onRestoreSource={restoreSourceRange}
            onRender={() => void handleRenderFinal()}
            isRendering={isRenderingFinal}
            finalVideo={finalVideo}
            onBack={() => {
              setActiveTab('auto')
              setMobileView('auto')
            }}
          />
        )
      case 'agent':
        return (
          <div className="panel-in flex-1 min-w-0 overflow-y-auto p-4 md:p-6" data-testid="agent-panel">
            <div className="mx-auto max-w-[1180px] grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
              <AgentChat project={agentProject} duration={duration} videoPath={currentVideo} onApply={applyAgentProject}
                onUndo={handleUndo} onOpenModels={() => setActiveTab('models')} />
              <CoverPanel />
            </div>
          </div>
        )
      case 'edit':
        return (
          <EditPanel
            duration={duration}
            currentTime={currentTime}
            getSourceSize={() => ({
              w: videoRef.current?.videoWidth || metadata?.width || 0,
              h: videoRef.current?.videoHeight || metadata?.height || 0,
            })}
            edit={edit}
            overlays={overlays}
            texts={texts}
            tracks={tracks}
            onEditPatch={patchEdit}
            onExport={handleExportEdit}
            onSnapshot={handleSnapshot}
            isProcessing={isProcessing}
          />
        )
      case 'layers':
        return (
          <LayersPanel
            duration={duration}
            currentTime={currentTime}
            texts={texts}
            overlays={overlays}
            onAddText={(preset) => handleAddText(preset)}
            onUpdateText={updateText}
            onRemoveText={(id) => setTexts((items) => items.filter((item) => item.id !== id))}
            onAddImages={(files) => void handleAddImages(files)}
            onAddLayer={handleAddLayer}
            onUpdateOverlay={updateOverlay}
            onRemoveOverlay={(id) => setOverlays((items) => items.filter((item) => item.id !== id))}
            onReorderOverlay={reorderOverlay}
            onDuplicateOverlay={duplicateOverlay}
          />
        )
      case 'audio':
        return (
          <AudioPanel
            edit={edit}
            onEditPatch={patchEdit}
            tracks={tracks}
            onAddTrack={(t) => void handleAddTrack(t)}
            onUpdateTrack={updateTrack}
            onRemoveTrack={removeTrack}
            onOpenLibrary={(tab) => setLibrary({ open: true, tab })}
            currentTime={currentTime}
            duration={duration}
            onPlayVideo={playVideo}
          />
        )
      case 'effects':
        return (
          <EffectsPanel edit={edit} onEditPatch={patchEdit} grabFrame={grabFrame} videoKey={currentVideo} currentTime={currentTime}>
            <CustomEffects edit={edit} onEditPatch={patchEdit} videoPath={currentVideo} currentTime={currentTime} />
          </EffectsPanel>
        )
      case 'create':
        return (
          <CreatePanel
            section={createSection}
            onSection={setCreateSection}
            videoSeconds={edit.trimEnd > edit.trimStart ? edit.trimEnd - edit.trimStart : duration}
            analysis={analysis}
            brief={vision?.brief ?? null}
            transcript={transcriptText}
            musicStyle={musicStyle}
            imagePrefill={imagePrefill}
            onAddTrack={handleLibraryPick}
            onUseImage={useGeneratedImage}
            onMakeMusic={makeMusic}
            onMakeImage={(prompt) => makeImage(prompt)}
            onApplyLook={applyLook}
            onAddTitle={addTitle}
            onOpenModels={openModels}
            onOpenLibrary={() => setLibrary({ open: true, tab: 'music' })}
          />
        )
      case 'analyze':
        return (
          <AnalyzePanel
            videoPath={currentVideo}
            analysis={analysis}
            onAnalysis={setAnalysis}
            edit={edit}
            onEditPatch={patchEdit}
            onSeek={seekTo}
            onAddTitle={(start, end) =>
              handleAddText({ text: 'صبر کن تا آخرش!', size: 9, color: '#FFE600', outline: 5, anim: 'pop', y: 18 }, { start, end })
            }
            onAddImageAt={(start, end) => {
              pendingImageRange.current = { start, end }
              imageInputRef.current?.click()
            }}
            onOpenMusic={() => setLibrary({ open: true, tab: 'music' })}
            vision={vision}
            onVision={setVision}
            duration={duration}
            language={language}
            transcript={transcriptText}
            onApplyLook={applyLook}
            onMakeMusic={makeMusic}
            onMakeImage={makeImage}
            onUseVideo={(path, timingChanged) => void handleLoadVideoPath(path, { keepCaptions: !timingChanged })}
            onOpenModels={openModels}
          />
        )
      default:
        return null
    }
  }

  const sharedModals = (
    <>
      <SetupWelcome language={language} onOpenModels={openModels} />
      {recording !== null && (
        <VoiceRecorder
          startAt={recording}
          onClose={() => setRecording(null)}
          onDone={(file, at) => {
            void handleAddTrack({ path: file.path, url: file.url, name: file.name, kind: 'voice', mediaDuration: file.seconds, start: at })
            toast.success('Voice-over added at the playhead')
          }}
        />
      )}
      <DraftsModal
        open={draftsOpen}
        onClose={() => setDraftsOpen(false)}
        current={draft}
        canSave={!!currentVideo}
        onSaveNew={(name) => saveDraft(true, name)}
        onSaveCurrent={() => saveDraft()}
        onOpen={openDraft}
        onUnlink={(id) => setDraft((d) => (d && d.id === id ? null : d))}
      />
      <OpenLocalModal
        isOpen={isOpenLocalModal}
        onClose={() => setIsOpenLocalModal(false)}
        onLoadPath={handleLoadVideoPath}
      />
      <EmojiPickerModal
        isOpen={isEmojiModal}
        onClose={() => setIsEmojiModal(false)}
        word={selectedEmojiWord?.word || null}
        captionId={selectedEmojiWord?.capId || null}
        onSelectEmoji={(capId, wordId, emoji) => {
          const updated = captions.map((c) => {
            if (c.id !== capId) return c
            const words = c.words.map((w) => (w.id === wordId ? { ...w, emoji } : w))
            return { ...c, words }
          })
          setCaptions(updated)
        }}
      />
      <ExportModal
        isOpen={isExportModal}
        onClose={() => setIsExportModal(false)}
        onStartRender={handleStartRender}
        progress={progress}
      />
      <MusicLibrary
        isOpen={library.open}
        initialTab={library.tab}
        aiTab={
          <MusicGenerator
            videoSeconds={edit.trimEnd > edit.trimStart ? edit.trimEnd - edit.trimStart : duration}
            analysis={analysis}
            brief={vision?.brief ?? null}
            transcript={transcriptText}
            onAddTrack={handleLibraryPick}
            onOpenModels={() => {
              setLibrary((l) => ({ ...l, open: false }))
              openModels()
            }}
            presetStyle={musicStyle}
          />
        }
        onClose={() => setLibrary((l) => ({ ...l, open: false }))}
        onPick={handleLibraryPick}
      />
    </>
  )

  // ── Mobile single-column layout (phones / narrow viewports) ──
  if (isMobile) {
    return renderMobile()
  }

  function renderMobile() {
    const showPlayer = mobileView !== 'quality' && mobileView !== 'share' && mobileView !== 'models' && mobileView !== 'auto' && mobileView !== 'agent'

    const navItems = [
      { id: 'auto', label: 'Auto', Icon: Zap },
      { id: 'agent', label: 'Assistant', Icon: MessageSquareText },
      { id: 'review', label: 'Review', Icon: ClipboardCheck },
      { id: 'studio', label: 'Studio', Icon: Clapperboard },
      { id: 'presets', label: 'Styles', Icon: Sparkles },
      { id: 'captions', label: 'Captions', Icon: Captions },
      { id: 'timeline', label: 'Timeline', Icon: Clock },
      { id: 'edit', label: 'Edit', Icon: Film },
      { id: 'layers', label: 'Layers', Icon: Layers },
      { id: 'audio', label: 'Audio', Icon: Music },
      { id: 'effects', label: 'Effects', Icon: Wand2 },
      { id: 'analyze', label: 'Analyze', Icon: ScanSearch },
      { id: 'quality', label: 'Quality', Icon: SlidersHorizontal },
      { id: 'create', label: 'Create', Icon: Lightbulb },
      { id: 'models', label: 'AI Models', Icon: Brain },
      { id: 'share', label: 'Share', Icon: Share2 },
    ] as const

    const menuBtn = (label: string, Icon: typeof Upload, onClick: () => void, disabled = false) => (
      <button
        onClick={() => { setMobileMenuOpen(false); onClick() }}
        disabled={disabled}
        className={`flex items-center gap-2 px-3 py-2 rounded-lg text-sm text-left w-full transition ${
          disabled ? 'text-ink-600 cursor-not-allowed' : 'text-ink-200 hover:bg-ink-800'
        }`}
      >
        <Icon className="w-4 h-4 text-signal-400" />
        {label}
      </button>
    )

    return (
      <div className="app-shell flex flex-col h-[100dvh] w-screen overflow-hidden text-ink-100 relative">
        {hiddenFileInput}

        {/* Mobile top bar */}
        <header className="h-14 shrink-0 chrome-bar border-b px-3 flex items-center justify-between z-30">
          <div className="flex items-center gap-2 min-w-0">
            <BrandMark size={28} className="shrink-0" />
            <Wordmark className="inline-flex min-w-0 [&>span]:text-[20px]" />
            {isTranscribing && <span className="text-[10px] text-emerald-400 animate-pulse ml-1">transcribing…</span>}
          </div>
          <div className="flex items-center gap-1">
            <button onClick={handleUndo} disabled={!history.canUndo} className={`p-2 rounded-lg ${history.canUndo ? 'text-ink-200 hover:bg-ink-800' : 'text-ink-600'}`} aria-label="Undo">
              <Undo2 className="w-4 h-4" />
            </button>
            <button onClick={handleRedo} disabled={!history.canRedo} className={`p-2 rounded-lg ${history.canRedo ? 'text-ink-200 hover:bg-ink-800' : 'text-ink-600'}`} aria-label="Redo">
              <Redo2 className="w-4 h-4" />
            </button>
            <button onClick={() => setMobileMenuOpen((v) => !v)} className="p-2 rounded-lg text-ink-200 hover:bg-ink-800" aria-label="Menu">
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </header>

        {mobileMenuOpen && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setMobileMenuOpen(false)} />
            <div className="absolute top-14 right-2 z-50 w-56 glass modal-pop rounded-xl p-1.5 flex flex-col gap-0.5">
              {menuBtn('Open Path', FolderOpen, () => setIsOpenLocalModal(true))}
              {menuBtn('Upload Video', Upload, () => fileInputRef.current?.click())}
              {menuBtn('Drafts', Save, () => setDraftsOpen(true))}
              {menuBtn(isTranscribing ? 'Transcribing…' : 'Transcribe', Mic, handleTranscribe, !currentVideo || isTranscribing)}
              <LookPicker variant="row" />
              {menuBtn('Export Subtitled Video', Download, () => { setProgress(null); setIsExportModal(true) }, !currentVideo)}
            </div>
          </>
        )}

        {showPlayer && (
          <div className="shrink-0 h-[40vh] border-b border-ink-750 relative">
            {player}
          </div>
        )}

        <div className="flex-1 min-h-0 overflow-hidden flex flex-col">
          {mobileView === 'auto' && autoPanel}
          {mobileView === 'studio' && (
            <div className="flex-1 min-h-0 flex flex-col">
              <div className="shrink-0 flex gap-1 p-1.5 border-b border-ink-800">
                {(['make', 'edit'] as const).map((pane) => (
                  <button
                    key={pane}
                    onClick={() => setStudioPane(pane)}
                    className={`flex-1 py-1.5 rounded-md text-xs font-semibold ${studioPane === pane ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300'}`}
                  >
                    {pane === 'make' ? 'Make & add' : 'Edit the picked item'}
                  </button>
                ))}
              </div>
              <div className="flex-1 min-h-0 overflow-hidden flex flex-col">
                {studioPane === 'make' ? <StudioTools ctx={studioCtx} /> : <StudioInspector ctx={studioCtx} />}
              </div>
            </div>
          )}
          {mobileView === 'presets' && presetGallery}
          {mobileView === 'captions' && inspector}
          {mobileView === 'timeline' && timeline}
          {(['review', 'edit', 'layers', 'audio', 'effects', 'analyze', 'create'] as const).includes(mobileView as 'edit') && toolPanel(mobileView)}
          {mobileView === 'agent' && toolPanel('agent')}
          {mobileView === 'models' && <ModelsPanel />}
          {mobileView === 'quality' && qualityPanel}
          {mobileView === 'share' && sharePanel}
        </div>

        {/* Bottom navigation (scrolls sideways on narrow phones) */}
        <nav className="shrink-0 chrome-bar border-t flex items-stretch overflow-x-auto z-30">
          {navItems.map(({ id, label, Icon }) => {
            const active = mobileView === id
            return (
              <button
                key={id}
                onClick={() => setMobileView(id)}
                className={`min-w-[64px] flex-1 flex flex-col items-center justify-center gap-0.5 py-2 transition ${
                  active ? 'text-signal-400' : 'text-ink-500'
                }`}
              >
                <Icon className={`w-5 h-5 ${active ? '' : 'opacity-80'}`} />
                <span className="text-[10px] font-medium">{label}</span>
              </button>
            )
          })}
        </nav>

        {sharedModals}
        <ToastHost />
      </div>
    )
  }

  const panel = toolPanel(activeTab)

  return (
    <div className="app-shell desktop-studio flex flex-col h-screen w-screen overflow-hidden text-ink-100 select-none">
      {hiddenFileInput}

      {/* Top Studio Header */}
      <Header
        currentVideo={currentVideo}
        metadata={metadata}
        onUploadClick={() => fileInputRef.current?.click()}
        onOpenLocalClick={() => setIsOpenLocalModal(true)}
        onTranscribeClick={handleTranscribe}
        onExportClick={() => {
          setProgress(null)
          setIsExportModal(true)
        }}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        isTranscribing={isTranscribing}
        onUndo={handleUndo}
        onRedo={handleRedo}
        canUndo={history.canUndo}
        canRedo={history.canRedo}
        onDraftsClick={() => setDraftsOpen(true)}
        onPairPhone={() => setActiveTab('share')}
        draft={draft ? { name: draft.name, state: draftState } : null}
      />

      {/* Main Workspace Stage */}
      <div className="flex-1 flex overflow-hidden relative">
        {activeTab === 'auto' ? (
          autoPanel
        ) : activeTab === 'studio' ? (
          <>
            <StudioTools ctx={studioCtx} />
            {player}
            <StudioInspector ctx={studioCtx} />
          </>
        ) : activeTab === 'editor' ? (
          <>
            {presetGallery}
            {player}
            {inspector}
          </>
        ) : activeTab === 'agent' ? (
          panel
        ) : activeTab === 'enhance' ? (
          qualityPanel
        ) : activeTab === 'share' ? (
          sharePanel
        ) : activeTab === 'models' ? (
          <ModelsPanel />
        ) : (
          <>
            {panel}
            {player}
          </>
        )}
      </div>

      {/* Bottom Multitrack Waveform & Caption Timeline */}
      {activeTab !== 'share' && activeTab !== 'models' && activeTab !== 'auto' && timeline}

      {sharedModals}
      <ToastHost />
    </div>
  )
}

/** The studio, wrapped so every panel shares one copy of the AI hub state. */
export default function Root() {
  return (
    <AiProvider>
      <SpokenLanguageProvider>
        <App />
      </SpokenLanguageProvider>
    </AiProvider>
  )
}
