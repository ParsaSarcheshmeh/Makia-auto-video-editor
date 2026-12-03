import React, { useEffect, useRef, useState } from 'react'
import {
  Play,
  Pause,
  Volume2,
  VolumeX,
  Move,
  ShieldAlert,
  ChevronLeft,
  ChevronRight
} from 'lucide-react'
import { DEFAULT_ADJUST } from '../../types'
import type { AudioTrack, Caption, Clip, EditState, PictureOverlay, StudioSelection, SubtitlePreset, TextOverlay } from '../../types'
import { previewFilter, useEffectsCatalog } from '../../lib/catalog'
import { useTrackPlayback } from '../Audio/useTrackPlayback'
import { blendAt, clipEnd, sourceTime } from '../../lib/clips'
import { clipTransformStyle, transformAt } from '../../lib/motion'
import { usePreviewProxies } from './usePreviewProxies'
import { usePlayback } from './usePlayback'
import { TestCard } from '../Brand'
import { FollowerVideo } from './Follower'
import { LayerStack, blendStyles, maskStyle } from './ClipLayers'
import type { PlayerControl } from './usePlayback'

interface VideoPlayerProps {
  videoPath: string | null
  captions: Caption[]
  preset: SubtitlePreset
  onUpdatePreset: (updated: Partial<SubtitlePreset>) => void
  currentTime: number
  setCurrentTime: (time: number) => void
  /** Length of the whole timeline (seconds). */
  duration: number
  /** The main track, and the size of the frame it is shown in. */
  clips: Clip[]
  canvasDims: { w: number; h: number } | null
  controlRef?: React.MutableRefObject<PlayerControl | null>
  videoRef: React.RefObject<HTMLVideoElement | null>
  volumeGain: number
  onVolumeGain: (value: number) => void
  overlays: PictureOverlay[]
  onMoveOverlay: (id: string, x: number, y: number) => void
  edit: EditState
  texts: TextOverlay[]
  onMoveText: (id: string, x: number, y: number) => void
  onEditPatch: (patch: Partial<EditState>) => void
  tracks?: AudioTrack[]
  /** Studio tab: what is being edited, so it can be outlined, and how to change it from the preview. */
  selection?: StudioSelection
  onSelect?: (selection: StudioSelection) => void
  /** Hold Shift while dragging a subtitle to move only that subtitle (it gets its own position). */
  onMoveSubtitleAlone?: (captionId: string, pctFromBottom: number) => void
  onScaleOverlay?: (id: string, scale: number) => void
}

/** `#RRGGBB` plus an opacity as a CSS colour. */
const withAlpha = (hex: string | undefined, alpha: number) => {
  const c = (hex || '#000000').replace('#', '')
  const full = c.length === 3 ? c.split('').map((x) => x + x).join('') : c.padEnd(6, '0').slice(0, 6)
  const n = parseInt(full, 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${Math.max(0, Math.min(1, alpha))})`
}

/**
 * Height of one text line as a multiple of the font size, per bundled font. The export draws subtitles with
 * libass, whose font size is that line height; a browser's font size is the em. Dividing by this makes the
 * preview as big as the export.
 */
const FONT_CELL_RATIO: Record<string, number> = { Lalezar: 1.567, Vazirmatn: 1.709, Anton: 1.733, 'Bebas Neue': 1.3, Montserrat: 1.562 }
const cellRatio = (face?: string) => FONT_CELL_RATIO[face || ''] ?? 1.6

/** Subtitles are drawn this much bigger than the size in their style; backend/ass_engine.py (SUBTITLE_SIZE_BOOST) uses the same number so the export matches. */
const SUBTITLE_SIZE_BOOST = 1.4
const NEUTRAL_FILTERS = { brightness: 0, contrast: 1, saturation: 1, blur: 0, grayscale: 0, vignette: 0 }

const CANVAS_RATIO: Record<string, number> = {
  '9:16': 9 / 16, '16:9': 16 / 9, '1:1': 1, '4:5': 4 / 5, '4:3': 4 / 3, '3:4': 3 / 4, '21:9': 21 / 9,
}

/** Opacity/transform for a title's in-animation at `p` seconds after it starts. */
function textAnimStyle(anim: string | undefined, p: number, total: number): React.CSSProperties {
  const k = Math.max(0, Math.min(1, p / 0.45))
  const ease = 1 - Math.pow(1 - k, 3)
  const outK = Math.max(0, Math.min(1, (total - p) / 0.35))
  switch (anim) {
    case 'fade':
      return { opacity: Math.min(ease, outK) }
    case 'pop': {
      const sc = k < 0.6 ? (k / 0.6) * 1.18 : 1.18 - ((k - 0.6) / 0.4) * 0.18
      return { transform: `scale(${sc})` }
    }
    case 'slide_up':
      return { opacity: Math.min(ease, outK), transform: `translateY(${(1 - ease) * 40}px)` }
    case 'slide_down':
      return { opacity: Math.min(ease, outK), transform: `translateY(${-(1 - ease) * 40}px)` }
    case 'zoom':
      return { opacity: Math.min(ease * 2, outK, 1), transform: `scale(${0.4 + 0.6 * ease})` }
    case 'spin':
      return { transform: `rotate(${-180 * (1 - ease)}deg) scale(${0.2 + 0.8 * ease})` }
    case 'blink':
      return { opacity: Math.floor(p / 0.25) % 2 === 1 ? 0 : 1 }
    default:
      return {}
  }
}

const isRTL = (text: string) => /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text)
const clampPct = (v: number) => Math.max(0, Math.min(100, v))

export const VideoPlayer: React.FC<VideoPlayerProps> = ({
  videoPath,
  captions,
  preset,
  onUpdatePreset,
  currentTime,
  setCurrentTime,
  duration,
  clips: timelineClips,
  canvasDims,
  controlRef,
  videoRef,
  volumeGain,
  onVolumeGain,
  overlays,
  onMoveOverlay,
  edit,
  texts,
  onMoveText,
  tracks = [],
  selection = null,
  onSelect,
  onMoveSubtitleAlone,
  onScaleOverlay,
}) => {
  const catalog = useEffectsCatalog()
  const clips = usePreviewProxies(timelineClips)       // the preview plays seek-friendly copies once they are ready (see usePreviewProxies)
  const playback = usePlayback({ clips, total: duration, currentTime, setCurrentTime, videoRef, fps: 30 })
  const { isPlaying, control, clip: activeClip } = playback
  if (controlRef) controlRef.current = control
  useTrackPlayback(currentTime, isPlaying, tracks, videoPath)
  const [volume, setVolume] = useState<number>(volumeGain)

  useEffect(() => {
    setVolume(volumeGain)
  }, [volumeGain])
  const [isMuted, setIsMuted] = useState<boolean>(false)
  const [showSafeZones, setShowSafeZones] = useState<boolean>(false)
  const [isDraggingBox, setIsDraggingBox] = useState<boolean>(false)
  const videoDims = canvasDims
  const [stageSize, setStageSize] = useState<{ w: number; h: number } | null>(null)

  const containerRef = useRef<HTMLDivElement>(null)

  // The stage is what the frame must fit into; measure it so crop/rotate
  // previews can be pixel-exact instead of approximated by object-fit.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const update = () =>
      setStageSize({ w: Math.max(80, el.clientWidth - 24), h: Math.max(80, el.clientHeight - 24) })
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [videoPath])

  const stepFrame = (frames: number) => control.step(frames)
  const togglePlay = () => control.toggle()

  // Premiere-style transport keys: Space, J / K / L (K held with J or L steps a frame), arrows for frames.
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) return
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (e.code === 'Space') {
        e.preventDefault()
        togglePlay()
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault()
        stepFrame(e.shiftKey ? -5 : -1)
      } else if (e.code === 'ArrowRight') {
        e.preventDefault()
        stepFrame(e.shiftKey ? 5 : 1)
      } else if (e.code === 'KeyJ') {
        e.preventDefault()
        control.shuttle('back')
      } else if (e.code === 'KeyK') {
        e.preventDefault()
        control.shuttle('stop')
      } else if (e.code === 'KeyL') {
        e.preventDefault()
        control.shuttle('forward')
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  })

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => control.seek(parseFloat(e.target.value))

  // Robust active caption resolution: handles exact range + micro-pauses between sentences
  let activeCaption: Caption | null = null
  if (captions.length > 0) {
    for (let i = 0; i < captions.length; i++) {
      const c = captions[i]
      const nextStart = i + 1 < captions.length ? captions[i + 1].start : c.end + 0.45
      if (currentTime >= c.start && currentTime < nextStart) {
        activeCaption = c
        break
      }
    }
  }

  // Robust active word index resolution: moves smoothly through words
  let activeWordIndex = 0
  if (activeCaption && activeCaption.words.length > 0) {
    const words = activeCaption.words
    if (currentTime <= words[0].start) {
      activeWordIndex = 0
    } else if (currentTime >= words[words.length - 1].start) {
      activeWordIndex = words.length - 1
    } else {
      for (let i = 0; i < words.length; i++) {
        const w = words[i]
        const nextStart = i + 1 < words.length ? words[i + 1].start : activeCaption.end
        if (currentTime >= w.start && currentTime < nextStart) {
          activeWordIndex = i
          break
        }
      }
    }
  }

  // Drag subtitle vertical position % (pointer events → works with touch too)
  const handleSubtitlePointerDown = (e: React.PointerEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (activeCaption) onSelect?.({ kind: 'caption', id: activeCaption.id })
    const alone = e.shiftKey && !!activeCaption && !!onMoveSubtitleAlone
    const aloneId = activeCaption?.id ?? ''
    setIsDraggingBox(true)
    const target = e.currentTarget as HTMLElement
    try { target.setPointerCapture(e.pointerId) } catch { /* older browsers */ }

    const handleMove = (me: PointerEvent) => {
      if (!containerRef.current) return
      const rect = containerRef.current.getBoundingClientRect()
      const relY = me.clientY - rect.top
      const pctFromBottom = Math.max(5, Math.min(85, ((rect.height - relY) / rect.height) * 100))
      if (alone) onMoveSubtitleAlone?.(aloneId, Math.round(pctFromBottom))
      else onUpdatePreset({ position_from_bottom_pct: Math.round(pctFromBottom) })
    }

    const handleUp = () => {
      setIsDraggingBox(false)
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', handleUp)
    }

    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', handleUp)
  }

  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60)
    const s = Math.floor(sec % 60)
    const ms = Math.floor((sec % 1) * 10)
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}.${ms}`
  }

  const gainNode = useRef<GainNode | null>(null)
  const audioContext = useRef<AudioContext | null>(null)

  useEffect(() => {
    return () => {
      if (audioContext.current && audioContext.current.state !== 'closed') {
        audioContext.current.close().catch(() => {})
        audioContext.current = null
        gainNode.current = null
      }
    }
  }, [])

  // The sound level of the clip showing now (pictures, held frames and gaps are silent).
  // A clip from an older project may carry no level at all: NaN would reach the element and throw.
  const clipLevel = activeClip && Number.isFinite(activeClip.volume) ? activeClip.volume : 1
  const clipGain = activeClip && activeClip.kind === 'video' && !activeClip.muted ? Math.min(4, clipLevel) : 0
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const wanted = isMuted ? 0 : volume * clipGain
    if (audioContext.current && gainNode.current) {
      // Once the element is routed through Web Audio, the element volume must
      // stay at 1 — otherwise the gain and the element multiply (double scale).
      gainNode.current.gain.value = wanted
      video.volume = 1
      void audioContext.current.resume().catch(() => {})
      return
    }
    if (wanted <= 1) {
      video.volume = wanted
      return
    }
    try {
      const Context = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      if (!Context) {
        video.volume = Math.min(1, wanted)
        return
      }
      const context = new Context()
      const source = context.createMediaElementSource(video)
      const gain = context.createGain()
      source.connect(gain)
      gain.connect(context.destination)
      gain.gain.value = wanted
      audioContext.current = context
      gainNode.current = gain
      video.volume = 1
      void context.resume().catch(() => {})
    } catch (e) {
      console.warn('Web Audio amplification failed to initialize:', e)
      video.volume = Math.min(1, wanted)
    }
  }, [volume, isMuted, clipGain, videoPath, videoRef])

  // ── Frame geometry ──
  // content = the cropped + rotated picture; canvas = the exported frame
  // (same as content unless an aspect-ratio canvas is chosen). Overlays and
  // titles are positioned in % of the canvas, exactly like the export.
  const crop = edit.crop
  const swap = edit.rotate === 90 || edit.rotate === 270
  const canvasRatio = CANVAS_RATIO[edit.canvas?.ratio ?? 'original']
  let frameW = 0
  let frameH = 0
  let contentW = 0
  let contentH = 0
  let boxW = 0
  let boxH = 0
  let hasCanvas = false
  if (videoDims && stageSize && videoDims.w > 0 && videoDims.h > 0) {
    const cw = (videoDims.w * crop.w) / 100
    const ch = (videoDims.h * crop.h) / 100
    const fw = swap ? ch : cw
    const fh = swap ? cw : ch
    hasCanvas = !!canvasRatio && Math.abs(fw / fh - canvasRatio) > 0.01
    const aspect = hasCanvas ? canvasRatio : fw / fh
    const scale = Math.min(stageSize.w / aspect, stageSize.h)
    frameW = Math.round(scale * aspect)
    frameH = Math.round(scale)
    const fill = edit.canvas?.fit === 'fill'
    const s2 = hasCanvas ? (fill ? Math.max(frameW / fw, frameH / fh) : Math.min(frameW / fw, frameH / fh)) : frameW / fw
    contentW = Math.round(fw * s2)
    contentH = Math.round(fh * s2)
    boxW = swap ? contentH : contentW
    boxH = swap ? contentW : contentH
  }
  const pixelFrame = frameW > 8 && frameH > 8
  const look = edit.filters
  // A filter on part of the video is laid over the whole-video look while the playhead is inside it, as in the export.
  const rangeFilter = (edit.fxRanges || [])
    .filter((r) => currentTime >= r.start && currentTime <= r.end)
    .map((r) => previewFilter({ ...edit, filters: { ...NEUTRAL_FILTERS, ...r.filters }, look: r.look, lookStrength: r.lookStrength, adjust: { ...DEFAULT_ADJUST, ...(r.adjust || {}) }, effects: r.effects || {} }, catalog))
    .join(' ')
  const cssFilter = [previewFilter(edit, catalog), rangeFilter].filter(Boolean).join(' ')

  // Punch-in zoom moments, eased like the export (0.25 s ramps unless the zoom says otherwise), toward the face when it names one.
  let zoom = 1
  let zoomX = 0.5
  let zoomY = 0.5
  for (const z of edit.zooms || []) {
    if (currentTime < z.start || currentTime > z.end) continue
    const ramp = z.ramp ?? 0.25
    // Same rules as the export (backend/effects.py): an Auto Edit framing shot never snaps, and every ramp is eased.
    const auto = (z as { kind?: string }).kind === 'shot'
    let rIn = Math.max(0.02, z.ramp_in ?? ramp)
    let rOut = Math.max(0.02, z.ramp_out ?? ramp)
    if (auto && rIn < 0.1 && z.start > 0.1) rIn = 0.3
    if (auto && rOut < 0.1) rOut = 0.3
    rIn = Math.min(rIn, (z.end - z.start) / 2)
    rOut = Math.min(rOut, (z.end - z.start) / 2)
    const ease = (v: number) => { const c = Math.min(1, Math.max(0, v)); return c * c * (3 - 2 * c) }
    const k = ease((currentTime - z.start) / rIn) * ease((z.end - currentTime) / rOut)
    zoom += (0.05 + z.amount * 0.4) * Math.max(0, k)
    if (z.fx !== undefined && z.fy !== undefined) {
      zoomX = z.fx
      zoomY = z.fy
    }
  }

  // The clip showing now: its own filters, and where it sits in the frame (the export does the same).
  const frameAspect = boxW > 0 && boxH > 0 ? boxW / boxH : videoDims && videoDims.w > 0 && videoDims.h > 0 ? videoDims.w / videoDims.h : 9 / 16
  const styleAtPlayhead = (clip: typeof activeClip): React.CSSProperties => {
    const ct = clip ? transformAt(clip, currentTime) : undefined
    const clipCss = clip
      ? previewFilter({ ...edit, filters: { ...NEUTRAL_FILTERS, ...clip.filters }, look: clip.look, lookStrength: clip.lookStrength, adjust: { ...DEFAULT_ADJUST, ...(clip.adjust || {}) }, effects: {} }, catalog)
      : ''
    return {
      objectFit: 'contain',
      filter: [cssFilter, clipCss].filter(Boolean).join(' ') || undefined,
      opacity: ct?.opacity ?? 1,
      transform: ct && clip ? clipTransformStyle(ct, clip, boxW, frameAspect) : undefined,
      visibility: clip ? 'visible' : 'hidden',
      ...(clip ? maskStyle(clip.mask, clip, frameAspect) : {}),
    }
  }
  const clipLook = styleAtPlayhead(activeClip)
  // A blending transition (dissolve, wipe, push...) at the playhead: the picture on the other side of the cut is drawn too.
  const blend = blendAt(clips, currentTime)
  const mainIsIncoming = !!blend && currentTime >= blend.to.start
  const blendCss = blend ? blendStyles(blend.type, blend.progress) : null
  const partner = blend ? (mainIsIncoming ? blend.from : blend.to) : null
  const partnerTime = !blend || !partner
    ? 0
    : mainIsIncoming
      ? Math.min(partner.sourceDuration || Infinity, partner.srcOut + (currentTime - clipEnd(partner)) * partner.speed)
      : Math.max(0, partner.srcIn + (currentTime - partner.start) * partner.speed)
  const mainBlend: React.CSSProperties = blendCss ? { ...(mainIsIncoming ? blendCss.to : blendCss.from), zIndex: mainIsIncoming ? 2 : 1 } : {}
  const withBlend = (base: React.CSSProperties, extra: React.CSSProperties): React.CSSProperties => ({
    ...base,
    ...extra,
    transform: [base.transform, extra.transform].filter((v) => v && v !== 'translateZ(0)').join(' ') || base.transform,
    opacity: (typeof base.opacity === 'number' ? base.opacity : 1) * (typeof extra.opacity === 'number' ? extra.opacity : 1),
  })
  const cropStyle: React.CSSProperties = pixelFrame ? {
    position: 'absolute',
    width: `${10000 / crop.w}%`,
    height: `${10000 / crop.h}%`,
    left: `${(-crop.x * 100) / crop.w}%`,
    top: `${(-crop.y * 100) / crop.h}%`,
  } : {}
  const videoStyle: React.CSSProperties = pixelFrame
    ? { ...cropStyle, ...clipLook }
    : { ...clipLook, transform: clipLook.transform ?? 'translateZ(0)' }

  const startDrag = (
    event: React.PointerEvent,
    onMove: (x: number, y: number) => void,
  ) => {
    event.preventDefault()
    event.stopPropagation()
    const frame = (event.currentTarget as HTMLElement).parentElement
    if (!frame) return
    try { (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId) } catch { /* noop */ }
    const move = (pointer: PointerEvent) => {
      const rect = frame.getBoundingClientRect()
      onMove(clampPct(((pointer.clientX - rect.left) / rect.width) * 100), clampPct(((pointer.clientY - rect.top) / rect.height) * 100))
    }
    const up = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }

  const streamUrl = playback.src || (activeClip && activeClip.kind !== 'image' ? activeClip.url : '') || (videoPath ? `/api/media/stream?path=${encodeURIComponent(videoPath)}` : '')
  const visibleOverlays = overlays.filter((item) => currentTime >= item.start && currentTime <= item.end)
  const layerOpacity = (item: PictureOverlay) => {
    let o = item.opacity
    if (item.fadeIn) o *= Math.min(1, (currentTime - item.start) / item.fadeIn)
    if (item.fadeOut) o *= Math.min(1, (item.end - currentTime) / item.fadeOut)
    return Math.max(0, o)
  }
  /** How big a still picture is drawn right now compared with its own size (its slow move: see `push` in the types). */
  const layerPush = (item: PictureOverlay) => {
    if (!item.push || item.kind === 'video') return 1
    const from = item.pushStart ?? item.start
    const to = Math.max(from + 0.05, item.pushEnd ?? item.end)
    const along = Math.min(1, Math.max(0, (currentTime - from) / (to - from)))
    return 1 + Math.abs(item.push) * (item.push > 0 ? along : 1 - along)
  }
  const visibleTexts = texts.filter((item) => currentTime >= item.start && currentTime <= item.end)

  const videoEl = (
    <video
      ref={videoRef}
      src={streamUrl}
      className={pixelFrame ? undefined : 'max-h-[calc(100vh-280px)] object-contain'}
      style={{ ...withBlend(videoStyle, mainBlend), ...(activeClip?.kind === 'image' ? { visibility: 'hidden' } : {}) }}
      onLoadedMetadata={playback.onReady}
      onLoadedData={playback.onReady}
      playsInline
    />
  )
  // A picture clip is shown over the (hidden) video element.
  const imageEl =
    activeClip?.kind === 'image' ? (
      <img src={activeClip.url} alt="" draggable={false} className="pointer-events-none" style={{ ...withBlend(videoStyle, mainBlend), objectFit: 'contain' }} />
    ) : null
  // The other side of a blending transition, laid over (or under) the main picture while it lasts.
  const ghostBase: React.CSSProperties = pixelFrame ? cropStyle : { position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }
  const ghostStyle: React.CSSProperties = partner && blendCss
    ? { ...withBlend({ ...ghostBase, ...styleAtPlayhead(partner) }, mainIsIncoming ? blendCss.from : blendCss.to), zIndex: mainIsIncoming ? 1 : 2, pointerEvents: 'none' }
    : {}
  const ghostEl =
    partner && blend ? (
      partner.kind === 'video' ? (
        <FollowerVideo src={partner.url} time={partnerTime} playing={isPlaying} rate={partner.speed} style={ghostStyle} />
      ) : (
        <img src={partner.url} alt="" draggable={false} style={ghostStyle} />
      )
    ) : null

  return (
    <div className="flex-1 flex flex-col bg-transparent relative overflow-hidden h-full">
      {/* Video Viewport Stage */}
      <div
        ref={containerRef}
        className="flex-1 flex items-center justify-center p-3 relative isolate overflow-hidden select-none"
      >
        {videoPath ? (
          <div
            className={
              pixelFrame
                ? 'relative overflow-hidden monitor bg-black cursor-pointer'
                : 'relative max-h-full max-w-full flex items-center justify-center monitor overflow-hidden bg-black cursor-pointer'
            }
            style={
              pixelFrame
                ? { width: frameW, height: frameH, background: hasCanvas && edit.canvas.bg === 'color' ? edit.canvas.color : '#000' }
                : undefined
            }
            onClick={togglePlay}
          >
            {/* Canvas background: blurred copy of the clip behind a "fit" picture */}
            {pixelFrame && hasCanvas && edit.canvas.fit === 'fit' && edit.canvas.bg === 'blur' && (
              <FollowerVideo
                src={streamUrl}
                time={activeClip ? sourceTime(activeClip, currentTime) : 0}
                playing={isPlaying}
                className="absolute inset-0 w-full h-full object-cover pointer-events-none"
                style={{ filter: `blur(${8 + edit.canvas.blur * 24}px) brightness(0.9)`, transform: 'scale(1.1)' }}
              />
            )}
            {/* Source frame: cropped, rotated, flipped, color-graded */}
            <div
              className={
                pixelFrame
                  ? 'absolute overflow-hidden'
                  : 'relative max-h-full max-w-full flex items-center justify-center'
              }
              style={
                pixelFrame
                  ? {
                      width: boxW,
                      height: boxH,
                      left: '50%',
                      top: '50%',
                      transformOrigin: `${zoomX * 100}% ${zoomY * 100}%`,
                      transform: `translate(-50%, -50%) scale(${zoom}) rotate(${edit.rotate}deg) scaleX(${edit.hflip ? -1 : 1}) scaleY(${edit.vflip ? -1 : 1})`,
                    }
                  : undefined
              }
            >
              {videoEl}
              {imageEl}
              {ghostEl}
              <LayerStack
                clips={clips}
                time={currentTime}
                playing={isPlaying}
                frameAspect={frameAspect}
                frameWidth={boxW}
                filterFor={(c) => previewFilter({ ...edit, filters: { ...NEUTRAL_FILTERS, ...c.filters }, look: c.look, lookStrength: c.lookStrength, adjust: { ...DEFAULT_ADJUST, ...(c.adjust || {}) }, effects: {} }, catalog)}
                masterMuted={isMuted}
                masterVolume={volume}
                selectedId={selection?.kind === 'clip' ? selection.id : null}
              />
            </div>

            {/* Vignette */}
            {look.vignette > 0.01 && (
              <div
                className="absolute inset-0 pointer-events-none z-10"
                style={{
                  background: `radial-gradient(ellipse at center, rgba(0,0,0,0) 40%, rgba(0,0,0,${(0.75 * look.vignette).toFixed(3)}) 100%)`,
                }}
              />
            )}

            {visibleOverlays.map((item) => {
              const picked = selection?.kind === 'overlay' && selection.id === item.id
              const style: React.CSSProperties = {
                left: `${item.x}%`,
                top: `${item.y}%`,
                width: `${item.scale}%`,
                opacity: layerOpacity(item),
                transform: `translate(-50%, -50%) rotate(${item.rotation || 0}deg) scale(${layerPush(item)}) scaleX(${item.hflip ? -1 : 1})`,
                touchAction: 'none',
                outline: picked ? '2px solid var(--color-signal-400)' : undefined,
                outlineOffset: picked ? 1 : undefined,
              }
              const grab = (event: React.PointerEvent) => {
                onSelect?.({ kind: 'overlay', id: item.id })
                startDrag(event, (x, y) => onMoveOverlay(item.id, x, y))
              }
              // Drag the corner to resize: the picture is centred, so the width grows by twice the distance moved.
              const resize = (event: React.PointerEvent) => {
                event.preventDefault()
                event.stopPropagation()
                const x0 = event.clientX
                const s0 = item.scale
                try { (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId) } catch { /* noop */ }
                const move = (pointer: PointerEvent) => {
                  if (frameW > 0) onScaleOverlay?.(item.id, Math.max(3, Math.min(400, Math.round(s0 + ((pointer.clientX - x0) * 2 * 100) / frameW))))
                }
                const up = () => {
                  window.removeEventListener('pointermove', move)
                  window.removeEventListener('pointerup', up)
                }
                window.addEventListener('pointermove', move)
                window.addEventListener('pointerup', up)
              }
              const handle = picked && onScaleOverlay && (
                <div
                  onPointerDown={resize}
                  style={{ touchAction: 'none' }}
                  className="absolute -right-2 -bottom-2 w-4 h-4 rounded-full bg-signal-500 border-2 border-white shadow cursor-nwse-resize"
                  title="Drag to resize"
                />
              )
              if (item.kind === 'video') {
                return (
                  <div key={item.id} onPointerDown={grab} onClick={(e) => e.stopPropagation()} style={style} className="absolute z-20 cursor-move select-none">
                    <FollowerVideo
                      src={item.url}
                      time={(item.trimIn || 0) + (currentTime - item.start)}
                      playing={isPlaying}
                      volume={item.volume || 0}
                      className="w-full h-auto pointer-events-none rounded-sm"
                    />
                    {handle}
                  </div>
                )
              }
              return (
                <div key={item.id} onPointerDown={grab} onClick={(e) => e.stopPropagation()} style={style} className="absolute z-20 cursor-move select-none">
                  <img src={item.url} alt={item.name} draggable={false} className="w-full h-auto block pointer-events-none" />
                  {handle}
                </div>
              )
            })}

            {visibleTexts.map((item) => {
              const px = Math.max(8, (item.size / 100) * frameH)
              // Animate only during playback; while paused show the settled title so it can be edited.
              const anim = isPlaying ? textAnimStyle(item.anim, currentTime - item.start, item.end - item.start) : {}
              const outline = ((item.outline ?? 3) * frameH) / 720
              const words = item.text.split(' ')
              const shown =
                item.anim === 'typewriter' && isPlaying
                  ? words.slice(0, Math.max(1, Math.ceil(((currentTime - item.start) / Math.max(0.2, Math.min((item.end - item.start) * 0.7, 0.18 * words.length))) * words.length))).join(' ')
                  : item.text
              return (
                <div
                  key={item.id}
                  onPointerDown={(event) => {
                    onSelect?.({ kind: 'text', id: item.id })
                    startDrag(event, (x, y) => onMoveText(item.id, x, y))
                  }}
                  onClick={(e) => e.stopPropagation()}
                  dir={isRTL(item.text) ? 'rtl' : 'ltr'}
                  style={{
                    outline: selection?.kind === 'text' && selection.id === item.id ? '2px solid #e879f9' : undefined,
                    outlineOffset: 2,
                    left: `${item.x}%`,
                    top: `${item.y}%`,
                    transform: 'translate(-50%, -50%)',
                    touchAction: 'none',
                    // Wrap like libass does: at the frame width minus its side margins.
                    width: 'max-content',
                    maxWidth: frameW > 0 ? frameW * 0.95 : undefined,
                  }}
                  className="absolute z-30 cursor-move select-none"
                >
                  <div
                    style={{
                      ...anim,
                      color: item.color,
                      fontFamily: `'${item.font || 'Lalezar'}', Lalezar, Vazirmatn, sans-serif`,
                      fontWeight: item.bold ? 700 : 400,
                      fontSize: `${px}px`,
                      lineHeight: 1.25,
                      whiteSpace: 'pre-line',
                      textAlign: 'center',
                      padding: item.box ? `${px * 0.12}px ${px * 0.3}px` : undefined,
                      borderRadius: item.box ? px * 0.12 : undefined,
                      background: item.box
                        ? `${item.boxColor || '#000000'}${Math.round((item.boxOpacity ?? 0.85) * 255).toString(16).padStart(2, '0')}`
                        : undefined,
                      WebkitTextStroke: !item.box && outline > 0.2 ? `${Math.min(outline, px * 0.15)}px ${item.outlineColor || '#000'}` : undefined,
                      paintOrder: 'stroke fill',
                      textShadow: item.box ? undefined : '0 2px 8px rgba(0,0,0,0.6)',
                    }}
                  >
                    {shown}
                  </div>
                </div>
              )
            })}

            {/* Play Button Overlay (when paused) */}
            {!isPlaying && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/20 pointer-events-none transition-opacity z-40">
                <div className="w-14 h-14 rounded-full bg-signal-600/90 text-white flex items-center justify-center shadow-xl backdrop-blur-sm">
                  <Play className="w-6 h-6 ml-0.5 fill-current" />
                </div>
              </div>
            )}

            {/* TikTok / Reels Safe Zones Guide */}
            {showSafeZones && (
              <div className="absolute inset-0 pointer-events-none border-2 border-signal-500/40 z-40 flex flex-col justify-between p-4">
                <div className="w-full bg-signal-500/10 border border-dashed border-signal-400/40 text-[10px] text-signal-300 font-mono py-1 text-center rounded">
                  Top Header & Search Safe Zone (15%)
                </div>
                <div className="flex justify-between items-end">
                  <div className="w-3/4 bg-signal-500/10 border border-dashed border-signal-400/40 text-[10px] text-signal-300 font-mono py-6 text-center rounded">
                    Bottom Caption & Audio Title Zone (20%)
                  </div>
                  <div className="w-16 bg-signal-500/10 border border-dashed border-signal-400/40 text-[10px] text-signal-300 font-mono py-12 text-center rounded">
                    Icons
                  </div>
                </div>
              </div>
            )}

            {/* Interactive Live Subtitle Overlay */}
            {activeCaption && (() => {
              // A caption's own look replaces the global style for this caption only (the export does the same).
              const P: SubtitlePreset = activeCaption.look ? { ...preset, ...activeCaption.look } : preset
              const picked = selection?.kind === 'caption' && selection.id === activeCaption.id
              // Everything below is in pixels of a 1080-wide frame, shrunk to the preview's frame so it matches the export.
              const sc = pixelFrame ? frameW / 1080 : 0.45
              const halo = P.glow_color && (P.glow_strength || 0) > 0 ? `0 0 ${(P.glow_strength || 0) * sc}px ${P.glow_color}, 0 0 ${(P.glow_strength || 0) * sc * 2}px ${P.glow_color}` : ''
              const plate = !!P.plate_enabled
              return (
                <div
                  onPointerDown={handleSubtitlePointerDown}
                  onClick={(e) => e.stopPropagation()} // Don't trigger play/pause when dragging subtitles
                  style={{
                    bottom: `${P.position_from_bottom_pct}%`,
                    cursor: isDraggingBox ? 'grabbing' : 'grab',
                    touchAction: 'none',
                  }}
                  className="absolute inset-x-0 flex justify-center items-center z-[35] pointer-events-auto transition-transform duration-75"
                >
                  <div className="relative group px-4 py-2 flex flex-col items-center justify-center" style={picked ? { outline: '1.5px dashed var(--color-signal-400)', outlineOffset: -2, borderRadius: 10 } : undefined}>
                    {/* Subtle drag handle indicator on hover */}
                    <div className="absolute -top-3 left-1/2 -translate-x-1/2 opacity-0 group-hover:opacity-100 bg-signal-600 text-white rounded-full p-0.5 shadow transition">
                      <Move className="w-3 h-3" />
                    </div>

                    <div
                      dir={isRTL(activeCaption.text) ? 'rtl' : 'ltr'}
                      className="flex items-center flex-wrap justify-center text-center relative"
                      style={{
                        direction: isRTL(activeCaption.text) ? 'rtl' : 'ltr',
                        fontFamily: P.font_family,
                        fontWeight: P.font_weight,
                        fontSize: `${(P.font_size * SUBTITLE_SIZE_BOOST * sc) / cellRatio(P.font_family)}px`,
                        lineHeight: P.line_spacing * cellRatio(P.font_family),
                        columnGap: P.word_spacing * sc,
                        textTransform: (P.text_transform as React.CSSProperties['textTransform']) || 'none',
                        ...(plate
                          ? {
                              background: withAlpha(P.plate_color, P.plate_opacity ?? 0.6),
                              borderRadius: (P.plate_radius ?? 24) * sc,
                              padding: `${(P.plate_padding_y ?? 20) * sc}px ${(P.plate_padding_x ?? 36) * sc}px`,
                              border: (P.plate_border_width ?? 0) > 0 ? `${(P.plate_border_width ?? 0) * sc}px solid ${P.plate_border_color || '#FFFFFF'}` : undefined,
                            }
                          : {}),
                      }}
                    >
                      {activeCaption.words.map((w, idx) => {
                        const isActive = idx === activeWordIndex
                        const isImp = w.is_important
                        const hasEmoji = P.emoji_enabled && w.emoji

                        // Color calculations
                        const textColor = isActive
                          ? w.custom_color || (P.box_enabled ? P.box_active_text_color : P.active_color)
                          : isImp
                          ? P.important_color
                          : P.primary_color

                        const boxColor = isImp ? P.box_important_color || P.box_color : P.box_color
                        const shadow = !isActive && P.shadow_size > 0 ? `${2 * sc}px ${2 * sc}px ${P.shadow_size * sc * 0.9}px ${P.shadow_color}` : ''
                        const glowing = [shadow, halo].filter(Boolean).join(', ')

                        return (
                          <span
                            key={w.id || idx}
                            className={`relative inline-flex items-center justify-center transition-all ${isActive ? 'animate-sub-pop' : ''}`}
                            style={{
                              color: textColor,
                              fontFamily: isImp ? P.important_font_family || 'Lalezar' : P.font_family,
                              fontSize: isImp ? `${((P.important_font_size || P.font_size) * SUBTITLE_SIZE_BOOST * sc) / cellRatio(P.important_font_family || 'Lalezar')}px` : undefined,
                              WebkitTextStroke: !isActive && P.outline_width > 0 ? `${P.outline_width * sc * 0.8}px ${P.outline_color}` : 'none',
                              textShadow: glowing || 'none',
                            }}
                          >
                            {/* Active Shifting Box / Pill */}
                            {isActive && P.box_enabled && (
                              <span
                                className="absolute inset-0 -z-10 shadow-lg"
                                style={{
                                  backgroundColor: boxColor,
                                  opacity: P.box_opacity,
                                  borderRadius: `${P.box_corner_radius * sc}px`,
                                  padding: `${P.box_padding_y * sc * 0.55}px ${P.box_padding_x * sc * 0.67}px`,
                                  margin: `-${P.box_padding_y * sc * 0.55}px -${P.box_padding_x * sc * 0.67}px`,
                                }}
                              />
                            )}

                            {/* Floating Emoji Badge */}
                            {isActive && hasEmoji && (
                              <span
                                className="absolute -top-7 left-1/2 -translate-x-1/2 text-xl pointer-events-none animate-emoji-bounce"
                                style={{ filter: 'drop-shadow(0 2px 4px rgba(0,0,0,0.5))' }}
                              >
                                {w.emoji}
                              </span>
                            )}

                            {w.text}
                          </span>
                        )
                      })}
                    </div>
                    {P.accent_enabled && (
                      <div
                        className="rounded-full"
                        style={{ width: '90%', height: Math.max(2, (P.accent_height ?? 8) * sc), marginTop: 6 + (P.accent_height ?? 8) * sc * 0.5, background: P.accent_color || '#FFE600' }}
                      />
                    )}
                  </div>
                </div>
              )
            })()}
          </div>
        ) : (
          <div className="flex flex-col items-center text-center w-full max-w-md px-2">
            <TestCard>
              <span className="font-mono text-[11px] tracking-[0.3em] text-ink-300">
                NO SIGNAL<span className="inline-block w-[0.55em] h-[1em] -mb-[0.15em] ml-1 bg-signal-400 caret-blink" />
              </span>
            </TestCard>
            <h3 className="h-title mt-5 mb-1.5">No video loaded</h3>
            <p className="text-xs text-ink-400 leading-relaxed">
              Open a video file from your computer or provide a file path to start generating subtitles and enhancements.
            </p>
          </div>
        )}
      </div>

      {/* Media Controls Bar */}
      <div className="h-12 chrome-bar border-t px-2 sm:px-4 flex items-center justify-between gap-2 sm:gap-4 select-none shrink-0 z-20">
        {/* Playback Transport */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => stepFrame(-1)}
            className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white transition"
            title="Step back 1 frame (Left Arrow)"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>

          <button
            onClick={togglePlay}
            disabled={!videoPath}
            className="w-8 h-8 rounded-full bg-signal-600 hover:bg-signal-500 text-white flex items-center justify-center transition shadow-md shadow-signal-600/30"
            title="Play / Pause (Space)"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
          </button>

          <button
            onClick={() => stepFrame(1)}
            className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white transition"
            title="Step forward 1 frame (Right Arrow)"
          >
            <ChevronRight className="w-4 h-4" />
          </button>

          <div className="font-mono text-xs text-ink-300 ml-2 whitespace-nowrap">
            <span className="text-ink-50 font-semibold">{formatTime(currentTime)}</span>
            <span className="text-ink-500"> / {formatTime(duration)}</span>
          </div>
        </div>

        {/* Scrubber Bar */}
        <div className="flex-1 max-w-xl mx-1 sm:mx-4 flex items-center min-w-[60px]">
          <input
            type="range"
            min={0}
            max={duration > 0 ? duration : 100}
            step={0.01}
            value={currentTime}
            onChange={handleSeek}
            aria-label="Playback position"
            aria-valuetext={`${formatTime(currentTime)} of ${formatTime(duration)}`}
            dir="ltr"
            style={{ '--track-progress': `${duration > 0 ? Math.min(100, Math.max(0, currentTime / duration * 100)) : 0}%` } as React.CSSProperties}
            disabled={!videoPath}
            className="studio-glass-range w-full h-1.5 bg-ink-800 rounded-lg appearance-none cursor-pointer accent-signal-500"
          />
        </div>

        {/* Viewport Utilities & Safe Zones */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowSafeZones(!showSafeZones)}
            className={`px-2 py-1 rounded text-xs font-medium hidden sm:flex items-center gap-1 transition ${
              showSafeZones
                ? 'bg-signal-600/20 text-signal-400 border border-signal-500/40'
                : 'text-ink-400 hover:text-ink-200 hover:bg-ink-800'
            }`}
            title="Toggle TikTok / Reels Safe-Zone Guides"
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Safe Zones</span>
          </button>

          {playback.rate !== 1 && (
            <span className="px-2 py-1 rounded text-xs font-mono font-semibold text-amber-300 bg-amber-500/10" title="J / L change the speed, K stops">
              {playback.rate > 0 ? `${playback.rate}×` : `◀ ${-playback.rate}×`}
            </span>
          )}

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => {
                const nextMuted = !isMuted
                setIsMuted(nextMuted)
                if (videoRef.current) videoRef.current.muted = nextMuted
              }}
              className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white transition"
              title="Mute preview"
            >
              {isMuted || volume === 0 ? (
                <VolumeX className="w-4 h-4 text-rose-400" />
              ) : (
                <Volume2 className="w-4 h-4" />
              )}
            </button>
            <input
              type="range"
              min={0}
              max={4}
              step={0.05}
              value={isMuted ? 0 : volume}
              onChange={(e) => {
                const v = parseFloat(e.target.value)
                setVolume(v)
                onVolumeGain(v)
                setIsMuted(v === 0)
              }}
              className="hidden sm:block w-16 h-1 bg-ink-800 rounded-lg appearance-none cursor-pointer accent-signal-500"
              title="Preview & export volume (up to 400%)"
            />
            <span className="hidden sm:inline w-9 text-[10px] font-mono text-ink-400">{Math.round((isMuted ? 0 : volume) * 100)}%</span>
          </div>
        </div>
      </div>
    </div>
  )
}
