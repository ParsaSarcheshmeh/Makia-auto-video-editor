import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeftRight, AudioLines, Captions as CaptionsIcon, ChevronDown, Film, Flag, Gauge, GitMerge, Hand, Image as ImageIcon, Layers, Magnet, Maximize2, MousePointer2, MoveHorizontal, Music, Plus, Scissors, Sparkles, Type, X, ZoomIn, ZoomOut,
} from 'lucide-react'
import type { Analysis, AudioTrack, Caption, Clip, EditState, PictureOverlay, StudioSelection, TextOverlay } from '../../types'
import { hasAsset, readAsset } from '../../lib/assets'
import type { DragAsset } from '../../lib/assets'
import { retime, shift } from '../../lib/captions'
import { byStart, clipEnd, clipLength, MAX_TRACK, moveClip, rollEdit, slideClip, slipClip, splitAt, trackOf, trimEdge } from '../../lib/clips'
import { keyTimes } from '../../lib/motion'
import { ClipThumbs } from './ClipThumbs'
import { ItemBar } from './ItemBar'
import { formatRuler, normalizeRange, packRows, rulerStep, snapTime } from './model'
import type { Span } from './model'

/** What the timeline can ask the app to do, in one list so the app answers in one place. */
export type TimelineAction =
  | { type: 'cut' | 'keep' | 'filter' | 'zoom' | 'title' | 'picture'; start: number; end: number }
  | { type: 'freeze' | 'ai-picture' | 'audio' | 'marker' | 'voice' | 'layer'; at: number }
  | { type: 'delete' | 'ripple-delete' | 'duplicate' | 'studio' | 'split' | 'merge' | 'detach' | 'copy' | 'paste' | 'reverse' }

export type Tool = 'select' | 'blade' | 'slip' | 'roll' | 'slide'
export type Lane = 'video' | 'effects' | 'sound' | 'subtitles' | 'pictures' | 'audio'

interface TimelineProps {
  videoPath: string | null
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  /** Change the main track. Pass `coalesce` while dragging so the whole drag is one undo step. */
  onClips: (next: Clip[] | ((prev: Clip[]) => Clip[]), opts?: { coalesce?: boolean }) => void
  captions: Caption[]
  onUpdateCaptions: (updated: Caption[]) => void
  currentTime: number
  onSeek: (time: number) => void
  /** Length of the timeline in seconds. */
  duration: number
  waveform: number[]
  activeCaptionId: string | null
  tracks: AudioTrack[]
  onUpdateTrack: (id: string, patch: Partial<AudioTrack>) => void
  overlays: PictureOverlay[]
  texts: TextOverlay[]
  onUpdateOverlay: (id: string, patch: Partial<PictureOverlay>, opts?: { coalesce?: boolean }) => void
  onUpdateText: (id: string, patch: Partial<TextOverlay>, opts?: { coalesce?: boolean }) => void
  analysis?: Analysis | null
  selected: StudioSelection
  onSelect: (selection: StudioSelection) => void
  doubtful?: Set<string>
  onAction: (action: TimelineAction) => void
  onDropAsset: (asset: DragAsset, time: number, lane: Lane | null, track: number) => void
  tool: Tool
  onTool: (tool: Tool) => void
  range: Span | null
  onRange: (range: Span | null) => void
  playing: boolean
}

const GUTTER = 104
const VIDEO_H = 58
const UPPER_H = 44
const LANE_H = 22
const HEIGHT_KEY = 'vse:timeline-h'
const isRTL = (text: string) => /[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]/.test(text)
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** Seconds a sound covers on the timeline. */
const trackSpan = (t: AudioTrack, total: number) => {
  const usable = Math.max(0.1, (t.mediaDuration || 0) - t.trimIn) / Math.max(0.1, t.speed)
  return t.duration > 0 ? t.duration : t.loop ? Math.max(0, total - t.start) : usable
}

const TRACK_COLORS: Record<AudioTrack['kind'], string> = {
  music: 'from-emerald-600/85 to-emerald-700/85 border-emerald-400/60',
  sfx: 'from-yellow-600/85 to-amber-700/85 border-yellow-300/60',
  voice: 'from-rose-600/85 to-rose-700/85 border-rose-300/60',
  audio: 'from-ink-600/85 to-ink-700/85 border-ink-300/60',
}

/** A row of the timeline: a fixed label on the left and the lane itself, which scrolls sideways with the time. */
/** The colour that marks each kind of lane in the timeline, so a long project can be read at a glance. */
const LANE_TINT: Record<Lane, string> = {
  video: 'bg-ink-400',
  effects: 'bg-signal-400',
  sound: 'bg-emerald-400',
  subtitles: 'bg-signal-400',
  pictures: 'bg-amber-400',
  audio: 'bg-signal-400',
}

const Row: React.FC<{ id: Lane; label: string; icon: React.ReactNode; height: number; width: number; count?: number; children: React.ReactNode; highlight?: boolean; track?: number }> = ({
  id, label, icon, height, width, count, children, highlight, track,
}) => (
  <div className="flex" style={{ height }}>
    <div className="sticky left-0 z-30 shrink-0 bg-ink-950 border-r border-b border-ink-800 flex items-center gap-1.5 pl-3 pr-2 text-[10px] font-semibold text-ink-400 select-none" style={{ width: GUTTER }}>
      <span className={`absolute left-0 inset-y-1.5 w-[3px] rounded-r-full opacity-80 ${LANE_TINT[id]}`} />
      <span className="text-ink-500">{icon}</span>
      <span className="truncate">{label}</span>
      {count ? <span className="ml-auto font-mono text-ink-600">{count}</span> : null}
    </div>
    <div data-lane={id} data-track={track} className={`relative shrink-0 border-b border-ink-800/70 ${highlight ? 'bg-signal-500/5' : ''}`} style={{ width }}>
      {children}
    </div>
  </div>
)

const ToolButton: React.FC<{ active: boolean; onClick: () => void; title: string; children: React.ReactNode }> = ({ active, onClick, title, children }) => (
  <button onClick={onClick} title={title} aria-pressed={active} className={`timeline-tool p-1.5 rounded ${active ? 'bg-signal-500/30 text-signal-100 ring-1 ring-signal-400/60' : 'text-ink-400 hover:text-white hover:bg-ink-800'}`}>
    {children}
  </button>
)

export const Timeline: React.FC<TimelineProps> = (props) => {
  const {
    videoPath, edit, onEditPatch, onClips, captions, onUpdateCaptions, currentTime, onSeek, duration, waveform, activeCaptionId, tracks, onUpdateTrack, overlays, texts,
    onUpdateOverlay, onUpdateText, analysis = null, selected, onSelect, doubtful, onAction, onDropAsset, tool, onTool, range, onRange, playing,
  } = props
  const everyClip = useMemo(() => byStart(edit.clips), [edit.clips])
  const clips = useMemo(() => everyClip.filter((c) => trackOf(c) === 0), [everyClip])
  const upperClips = useMemo(() => everyClip.filter((c) => trackOf(c) > 0), [everyClip])
  const [clipDragging, setClipDragging] = useState(false)
  const total = Math.max(duration || 1, 1)
  const magnet = edit.magnet
  const scroller = useRef<HTMLDivElement>(null)
  const rulerRef = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)
  const [pps, setPps] = useState(40)
  const ppsRef = useRef(pps)
  ppsRef.current = pps
  const fitted = useRef(false)
  const [snapOn, setSnapOn] = useState(true)
  const [dropAt, setDropAt] = useState<number | null>(null)
  const [bladeAt, setBladeAt] = useState<number | null>(null)
  const [menu, setMenu] = useState(false)
  const [height, setHeight] = useState(() => {
    try {
      return clamp(Number(localStorage.getItem(HEIGHT_KEY)) || Math.min(320, Math.round(window.innerHeight * 0.44)), 200, 680)
    } catch {
      return 290
    }
  })
  const width = total * pps

  const fit = useCallback(() => {
    const box = scroller.current
    if (!box) return
    setPps(clamp((box.clientWidth - GUTTER - 24) / total, 2, 600))
    box.scrollLeft = 0
  }, [total])
  useEffect(() => {
    if (duration > 0 && !fitted.current) {
      fitted.current = true
      fit()
    }
  }, [duration, fit])
  useEffect(() => {
    fitted.current = false
  }, [videoPath])

  // Ctrl / ⌘ + wheel zooms around the pointer; a plain wheel scrolls (up/down through lanes, Shift for sideways).
  useEffect(() => {
    const box = scroller.current
    if (!box) return
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return
      e.preventDefault()
      const rect = box.getBoundingClientRect()
      const x = e.clientX - rect.left
      const t = (x + box.scrollLeft - GUTTER) / ppsRef.current
      const next = clamp(ppsRef.current * Math.exp(-e.deltaY * 0.0022), 2, 600)
      setPps(next)
      box.scrollLeft = Math.max(0, t * next + GUTTER - x)
    }
    box.addEventListener('wheel', onWheel, { passive: false })
    return () => box.removeEventListener('wheel', onWheel)
  }, [])

  // + / - zoom, \ fits (the same keys as Premiere and CapCut).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      if (e.key === '=' || e.key === '+') setPps((p) => clamp(p * 1.4, 2, 600))
      else if (e.key === '-' && !e.ctrlKey && !e.metaKey) setPps((p) => clamp(p / 1.4, 2, 600))
      else if (e.key === '\\' || ((e.ctrlKey || e.metaKey) && e.key === '0')) {
        e.preventDefault()
        fit()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [fit])

  // Follow the playhead while it plays.
  useEffect(() => {
    const box = scroller.current
    if (!box || dragging.current) return
    const x = currentTime * pps
    const view = box.clientWidth - GUTTER
    if (x > box.scrollLeft + view * 0.92 || x < box.scrollLeft) box.scrollLeft = Math.max(0, x - view * 0.2)
  }, [currentTime, pps])

  const timeFrom = (clientX: number) => {
    const rect = rulerRef.current?.getBoundingClientRect()
    return rect ? (clientX - rect.left) / pps : 0
  }

  // ── snapping ──
  const targets = useMemo(() => {
    const list: { key: string; t: number }[] = [{ key: 'z', t: 0 }, { key: 'z', t: total }, { key: 'head', t: currentTime }]
    everyClip.forEach((c) => list.push({ key: `clip:${c.id}`, t: c.start }, { key: `clip:${c.id}`, t: clipEnd(c) }))
    edit.markers.forEach((m) => list.push({ key: `marker:${m.id}`, t: m.t }))
    edit.zooms.forEach((z, i) => list.push({ key: `zoom:${i}`, t: z.start }, { key: `zoom:${i}`, t: z.end }))
    edit.fxRanges.forEach((r) => list.push({ key: `fx:${r.id}`, t: r.start }, { key: `fx:${r.id}`, t: r.end }))
    captions.forEach((c) => list.push({ key: `caption:${c.id}`, t: c.start }, { key: `caption:${c.id}`, t: c.end }))
    overlays.forEach((o) => list.push({ key: `overlay:${o.id}`, t: o.start }, { key: `overlay:${o.id}`, t: o.end }))
    texts.forEach((o) => list.push({ key: `text:${o.id}`, t: o.start }, { key: `text:${o.id}`, t: o.end }))
    tracks.forEach((o) => list.push({ key: `track:${o.id}`, t: o.start }))
    return list
  }, [total, currentTime, everyClip, edit.markers, edit.zooms, edit.fxRanges, captions, overlays, texts, tracks])
  const snapT = (t: number, ignore: string, ev?: { shiftKey: boolean }) =>
    snapOn && !ev?.shiftKey ? snapTime(t, targets.filter((x) => x.key !== ignore).map((x) => x.t), 9 / pps) : t
  /** Snap a moving bar by whichever of its two edges is closest to something. */
  const snapSpan = (start: number, end: number, ignore: string, ev?: { shiftKey: boolean }) => {
    const a = snapT(start, ignore, ev) - start
    const b = snapT(end, ignore, ev) - end
    return Math.abs(a) <= Math.abs(b) && a !== 0 ? a : b
  }

  /** Follow the pointer until it is released. `move` gets the time moved so far; clicks right after a drag are ignored. */
  const drag = (e: React.PointerEvent, move: (dt: number, ev: PointerEvent) => void, end?: (moved: boolean, ev: PointerEvent) => void) => {
    e.preventDefault()
    e.stopPropagation()
    const x0 = e.clientX
    let moved = false
    const onMove = (p: PointerEvent) => {
      if (!moved && Math.abs(p.clientX - x0) < 3) return
      moved = true
      dragging.current = true
      move((p.clientX - x0) / ppsRef.current, p)
    }
    const onUp = (p: PointerEvent) => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      end?.(moved, p)
      window.setTimeout(() => {
        dragging.current = false
      }, 0)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  const scrub = (e: React.PointerEvent) => {
    e.preventDefault()
    if (e.shiftKey) {
      const t0 = clamp(timeFrom(e.clientX), 0, total)
      drag(e, (_dt, ev) => {
        const t = clamp(snapT(timeFrom(ev.clientX), '', ev), 0, total)
        onRange({ start: Math.min(t0, t), end: Math.max(t0, t) })
      })
      return
    }
    dragging.current = true
    const seek = (clientX: number, shiftKey = false) => onSeek(clamp(snapT(timeFrom(clientX), 'head', { shiftKey }), 0, total))
    seek(e.clientX, e.shiftKey)
    const onMove = (p: PointerEvent) => seek(p.clientX, p.shiftKey)
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.setTimeout(() => {
        dragging.current = false
      }, 0)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  /** Generic bar: drag the body to move, the edges to change start / end. `put` writes the new span back. */
  const bar = (key: string, span: Span, put: (start: number, end: number) => void, opts: { min?: number } = {}) => {
    const min = opts.min ?? 0.15
    const body = (e: React.PointerEvent) => {
      const o = { ...span }
      drag(e, (dt, ev) => {
        let s = o.start + dt
        let en = o.end + dt
        const d = snapSpan(s, en, key, ev)
        s += d
        en += d
        const len = o.end - o.start
        if (s < 0) [s, en] = [0, len]
        put(s, en)
      })
    }
    const edge = (which: 'start' | 'end') => (e: React.PointerEvent) => {
      const o = { ...span }
      drag(e, (dt, ev) => {
        if (which === 'start') put(clamp(snapT(o.start + dt, key, ev), 0, o.end - min), o.end)
        else put(o.start, Math.max(o.start + min, snapT(o.end + dt, key, ev)))
      })
    }
    return { body, edge }
  }

  // ── what is on the lanes ──
  const layers = [
    ...overlays.map((o) => ({ kind: 'overlay' as const, id: o.id, start: o.start, end: o.end, label: o.name, thumb: o.kind === 'video' ? '' : o.url, tone: 'bg-amber-500/80 border-amber-300/70' })),
    ...texts.map((t) => ({ kind: 'text' as const, id: t.id, start: t.start, end: t.end, label: t.text, thumb: '', tone: 'bg-signal-500/80 border-signal-300/70' })),
  ]
  const packedLayers = packRows(layers)
  const layerRows = Math.max(1, ...packedLayers.map((p) => p.row + 1))
  const fxItems = [
    ...edit.zooms.map((z, i) => ({ kind: 'zoom' as const, id: String(i), start: z.start, end: z.end, label: `Zoom +${Math.round((0.05 + z.amount * 0.4) * 100)}%`, tone: 'bg-ink-500/80 border-ink-300/70' })),
    ...edit.fxRanges.map((r) => ({ kind: 'fx' as const, id: r.id, start: r.start, end: r.end, label: r.name || (r.look !== 'none' ? `Filter · ${r.look}` : 'Filter'), tone: 'bg-ink-500/80 border-ink-300/70' })),
  ]
  const packedFx = packRows(fxItems)
  const fxRows = Math.max(1, ...packedFx.map((p) => p.row + 1))

  const is = (kind: string, id: string) => selected?.kind === kind && selected.id === id
  const pick = (kind: NonNullable<StudioSelection>['kind'], id: string) => (e: React.MouseEvent) => {
    e.stopPropagation()
    if (dragging.current) return
    onSelect({ kind, id })
  }

  // ── the video tracks ──
  /** The video track whose row is under the pointer (0 is the main track), or null when it is over something else. */
  const trackUnder = (clientY: number): number | null => {
    const rows = scroller.current?.querySelectorAll<HTMLElement>('[data-track]')
    if (!rows) return null
    for (const row of Array.from(rows)) {
      const r = row.getBoundingClientRect()
      if (clientY >= r.top && clientY < r.bottom) return Number(row.dataset.track)
    }
    return null
  }

  const clipDrag = (c: Clip, mode: 'move' | 'start' | 'end') => (e: React.PointerEvent) => {
    if (e.altKey && mode === 'move') {
      const t0 = clamp(timeFrom(e.clientX), 0, total)
      drag(e, (_dt, ev) => {
        const t = clamp(snapT(timeFrom(ev.clientX), '', ev), 0, total)
        onRange({ start: Math.min(t0, t), end: Math.max(t0, t) })
      })
      return
    }
    if (tool === 'blade') {
      e.stopPropagation()
      e.preventDefault()
      const t = clamp(snapT(timeFrom(e.clientX), `clip:${c.id}`, e), 0, total)
      onClips((list) => (e.shiftKey ? splitAt(list, t).clips : splitAt(list, t, [c.id]).clips))
      return
    }
    const base = edit.clips
    const key = `clip:${c.id}`
    const o = c
    if (mode === 'move' && tool === 'slip') {
      drag(e, (dt) => onClips(base.map((x) => (x.id === c.id ? slipClip(o, -dt) : x)), { coalesce: true }))
      return
    }
    if (tool === 'slide') {
      if (mode === 'move') drag(e, (dt) => onClips(slideClip(base, c.id, dt), { coalesce: true }))
      return
    }
    if (tool === 'roll') {
      // Grab the end of a clip to move the cut between it and the next one; grab its start to move the cut before it.
      if (mode === 'end') drag(e, (dt) => onClips(rollEdit(base, c.id, dt), { coalesce: true }))
      else if (mode === 'start') {
        const before = base.filter((x) => trackOf(x) === trackOf(c) && Math.abs(clipEnd(x) - c.start) < 0.02)[0]
        if (before) drag(e, (dt) => onClips(rollEdit(base, before.id, dt), { coalesce: true }))
      }
      return
    }
    setClipDragging(true)
    drag(
      e,
      (dt, ev) => {
        if (mode === 'move') {
          let s = o.start + dt
          s += snapSpan(s, s + clipLength(o), key, ev)
          const to = trackUnder(ev.clientY)
          onClips(moveClip(base, c.id, Math.max(0, s), magnet, to ?? undefined), { coalesce: true })
        } else if (mode === 'start') onClips(trimEdge(base, c.id, 'start', snapT(o.start + dt, key, ev), magnet), { coalesce: true })
        else onClips(trimEdge(base, c.id, 'end', snapT(clipEnd(o) + dt, key, ev), magnet), { coalesce: true })
      },
      () => setClipDragging(false),
    )
  }

  const emptyDrag = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget) return
    if (tool === 'blade') return
    const t0 = clamp(timeFrom(e.clientX), 0, total)
    drag(
      e,
      (_dt, ev) => {
        const t = clamp(snapT(timeFrom(ev.clientX), '', ev), 0, total)
        onRange({ start: Math.min(t0, t), end: Math.max(t0, t) })
      },
      (moved) => {
        if (!moved) {
          onRange(null)
          onSeek(t0)
          onSelect(null)
        }
      },
    )
  }
  const cleanRange = range && normalizeRange(range.start, range.end, total)

  // ── subtitles ──
  const captionBlock = (cap: Caption, mode: 'move' | 'start' | 'end') => (e: React.PointerEvent) => {
    const o = { ...cap }
    const key = `caption:${cap.id}`
    drag(e, (dt, ev) => {
      let next: Caption
      if (mode === 'move') {
        let d = dt
        d += snapSpan(o.start + d, o.end + d, key, ev)
        next = shift(o, d)
      } else if (mode === 'start') next = retime(o, 'start', clamp(snapT(o.start + dt, key, ev), 0, o.end - 0.15))
      else next = retime(o, 'end', Math.max(o.start + 0.15, snapT(o.end + dt, key, ev)))
      onUpdateCaptions(captions.map((c) => (c.id === cap.id ? next : c)))
    })
  }

  // ── added sound ──
  const trackBar = (t: AudioTrack, mode: 'move' | 'start' | 'end') => (e: React.PointerEvent) => {
    const o = { ...t }
    const span0 = trackSpan(o, total)
    const key = `track:${t.id}`
    drag(e, (dt, ev) => {
      if (mode === 'move') {
        const d = snapT(o.start + dt, key, ev) - o.start
        onUpdateTrack(t.id, { start: Math.max(0, o.start + d) })
      } else if (mode === 'start') {
        const s = clamp(snapT(o.start + dt, key, ev), 0, o.start + span0 - 0.2)
        const d = s - o.start
        onUpdateTrack(t.id, { start: s, trimIn: Math.max(0, o.trimIn + d * o.speed), duration: o.duration > 0 ? Math.max(0.1, o.duration - d) : o.duration })
      } else {
        const en = Math.max(o.start + 0.2, snapT(o.start + span0 + dt, key, ev))
        onUpdateTrack(t.id, { duration: Math.max(0.1, en - o.start) })
      }
    })
  }

  // ── markers ──
  const markerDrag = (id: string, t0: number) => (e: React.PointerEvent) =>
    drag(e, (dt, ev) => onEditPatch({ markers: edit.markers.map((m) => (m.id === id ? { ...m, t: clamp(snapT(t0 + dt, `marker:${id}`, ev), 0, total) } : m)) }))

  // ── dropping things from the AI panels and the media list ──
  const laneOf = (e: React.DragEvent): Lane | null => ((e.target as HTMLElement).closest('[data-lane]') as HTMLElement | null)?.dataset.lane as Lane | null
  const trackOfDrop = (e: React.DragEvent): number => Number(((e.target as HTMLElement).closest('[data-track]') as HTMLElement | null)?.dataset.track ?? 0)
  const onDragOver = (e: React.DragEvent) => {
    if (!hasAsset(e)) return
    e.preventDefault()
    e.dataTransfer.dropEffect = 'copy'
    setDropAt(clamp(snapT(timeFrom(e.clientX), '', e), 0, total))
  }
  const onDrop = (e: React.DragEvent) => {
    const asset = readAsset(e)
    setDropAt(null)
    if (!asset) return
    e.preventDefault()
    onDropAsset(asset, clamp(snapT(timeFrom(e.clientX), '', e), 0, total), laneOf(e), trackOfDrop(e))
  }

  const resize = (e: React.PointerEvent) => {
    e.preventDefault()
    const y0 = e.clientY
    const h0 = height
    const move = (p: PointerEvent) => setHeight(clamp(h0 - (p.clientY - y0), 200, 680))
    const up = (p: PointerEvent) => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      try {
        localStorage.setItem(HEIGHT_KEY, String(clamp(h0 - (p.clientY - y0), 200, 680)))
      } catch {
        /* non-fatal */
      }
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }

  const step = rulerStep(pps)
  const marks: number[] = []
  for (let s = 0; s <= total + 1e-6; s += step) marks.push(Math.round(s * 1000) / 1000)
  const playheadX = GUTTER + currentTime * pps
  const zoomPercent = (Math.log(pps / 2) / Math.log(300)) * 100
  const here = (secs: number) => ({ start: clamp(currentTime, 0, Math.max(0, total - 0.5)), end: clamp(currentTime + secs, 0.5, total) })
  const rangeOrHere = (secs: number) => (cleanRange ? cleanRange : here(secs))

  const addItems: { label: string; hint: string; icon: React.ReactNode; run: () => void }[] = [
    { label: 'AI picture', hint: 'Describe it in the Studio', icon: <Sparkles className="w-3.5 h-3.5 text-signal-300" />, run: () => onAction({ type: 'ai-picture', at: currentTime }) },
    { label: 'Video on a new track', hint: 'Picture in picture, blending, masks', icon: <Layers className="w-3.5 h-3.5 text-signal-300" />, run: () => onAction({ type: 'layer', at: currentTime }) },
    { label: 'Picture from file', hint: 'On top of the video', icon: <ImageIcon className="w-3.5 h-3.5 text-amber-300" />, run: () => onAction({ type: 'picture', ...rangeOrHere(4) }) },
    { label: 'Title', hint: 'Text over the video', icon: <Type className="w-3.5 h-3.5 text-signal-300" />, run: () => onAction({ type: 'title', ...rangeOrHere(3) }) },
    { label: 'Filter on a part', hint: 'Colour, blur, black & white…', icon: <Film className="w-3.5 h-3.5 text-ink-300" />, run: () => onAction({ type: 'filter', ...rangeOrHere(3) }) },
    { label: 'Zoom in', hint: 'A punch-in on a moment', icon: <ZoomIn className="w-3.5 h-3.5 text-ink-300" />, run: () => onAction({ type: 'zoom', ...rangeOrHere(2) }) },
    { label: 'Freeze frame', hint: 'Hold the picture at the playhead', icon: <Magnet className="w-3.5 h-3.5 text-signal-300" />, run: () => onAction({ type: 'freeze', at: currentTime }) },
    { label: 'Marker', hint: 'Flag this moment (M)', icon: <Flag className="w-3.5 h-3.5 text-rose-300" />, run: () => onAction({ type: 'marker', at: currentTime }) },
    { label: 'Music or sound', hint: 'Open the library', icon: <Music className="w-3.5 h-3.5 text-emerald-300" />, run: () => onAction({ type: 'audio', at: currentTime }) },
    { label: 'Record a voice-over', hint: 'From the microphone, at the playhead', icon: <AudioLines className="w-3.5 h-3.5 text-rose-300" />, run: () => onAction({ type: 'voice', at: currentTime }) },
  ]

  /** One clip's bar: its thumbnails, badges, keyframe diamonds, trim handles and (on the main track) the transition button. */
  const renderClip = (c: Clip, top: number, h: number, prev: Clip | null | undefined) => {
    const len = clipLength(c)
    const picked = is('clip', c.id)
    const touches = !!prev && Math.abs(clipEnd(prev) - c.start) < 0.02
    const keys = keyTimes(c)
    const cursor = tool === 'blade' ? 'cursor-crosshair' : tool === 'slip' || tool === 'slide' ? 'cursor-ew-resize' : 'cursor-grab active:cursor-grabbing'
    return (
      <React.Fragment key={c.id}>
        <div
          onPointerDown={clipDrag(c, 'move')}
          onClick={pick('clip', c.id)}
          className={`group absolute rounded overflow-hidden border-2 ${picked ? 'border-signal-300 z-10' : trackOf(c) > 0 ? 'border-signal-500/70 hover:border-signal-300' : 'border-ink-600 hover:border-ink-400'} ${cursor} ${c.kind === 'freeze' ? 'bg-signal-900/50' : 'bg-ink-800'}`}
          style={{ left: c.start * pps, top, width: Math.max(8, len * pps), height: h, touchAction: 'none' }}
          title={`${c.name} · ${len.toFixed(1)}s${c.speed !== 1 ? ` · ${c.speed}×` : ''}${c.curve?.length ? ' · speed ramp' : ''}${c.reverse ? ' · backwards' : ''}`}
        >
          <ClipThumbs clip={c} pps={pps} height={h - 4} />
          <div className="absolute inset-x-0 top-0 px-1.5 py-0.5 text-[10px] font-semibold text-white bg-gradient-to-b from-black/70 to-transparent flex items-center gap-1 pointer-events-none">
            <span className="truncate">{c.kind === 'freeze' ? 'Freeze' : c.name}</span>
            {c.curve?.length ? <span className="px-1 rounded bg-orange-500 text-black shrink-0">ramp</span> : c.speed !== 1 && <span className="px-1 rounded bg-amber-500 text-black font-mono shrink-0">{c.speed}×</span>}
            {c.reverse && <span className="px-1 rounded bg-ink-500 text-black shrink-0">◀</span>}
            {(c.look !== 'none' || Object.keys(c.filters).length > 0) && <span className="text-ink-300 shrink-0">fx</span>}
            {c.mask && <span className="text-signal-300 shrink-0">mask</span>}
            {c.blend && c.blend !== 'normal' && <span className="text-signal-300 shrink-0">{c.blend}</span>}
            {c.muted && <span className="text-rose-300 shrink-0">muted</span>}
          </div>
          {keys.map((k) => (
            <button
              key={k}
              onPointerDown={(e) => e.stopPropagation()}
              onClick={(e) => {
                e.stopPropagation()
                onSelect({ kind: 'clip', id: c.id })
                onSeek(c.start + k)
              }}
              className="absolute bottom-0.5 -ml-1 w-2 h-2 rotate-45 bg-amber-300 border border-black/60 z-20 hover:bg-white"
              style={{ left: k * pps }}
              title={`Keyframe at ${k.toFixed(2)} s`}
              aria-label={`Keyframe at ${k.toFixed(2)} seconds`}
            />
          ))}
          <div onPointerDown={clipDrag(c, 'start')} className="absolute left-0 inset-y-0 w-2 cursor-ew-resize bg-white/0 group-hover:bg-ink-8000 z-10" title={tool === 'roll' ? 'Drag to move the cut before this clip' : 'Drag to trim the start'} />
          <div onPointerDown={clipDrag(c, 'end')} className="absolute right-0 inset-y-0 w-2 cursor-ew-resize bg-white/0 group-hover:bg-ink-8000 z-10" title={tool === 'roll' ? 'Drag to move the cut after this clip' : 'Drag to trim the end'} />
        </div>
        {touches && (
          <button
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation()
              onSelect({ kind: 'transition', id: c.id })
            }}
            className={`absolute z-20 -ml-2.5 top-[22px] w-5 h-5 rounded-full border flex items-center justify-center text-[9px] font-bold ${c.transition && c.transition.type !== 'none' ? 'bg-signal-500 border-white text-white' : 'bg-ink-900/90 border-ink-500 text-ink-300 hover:bg-ink-700'} ${is('transition', c.id) ? 'ring-2 ring-white' : ''}`}
            style={{ left: c.start * pps }}
            title={c.transition && c.transition.type !== 'none' ? `Transition: ${c.transition.type}` : 'Add a transition between these clips'}
          >
            {c.transition && c.transition.type !== 'none' ? '✦' : '+'}
          </button>
        )}
      </React.Fragment>
    )
  }

  const usedTop = upperClips.reduce((m, c) => Math.max(m, trackOf(c)), 0)
  const upperRows = Math.min(MAX_TRACK, usedTop + 1)

  return (
    <div className="studio-timeline bg-ink-950 border-t border-ink-750 flex flex-col select-none shrink-0 z-10 relative" style={{ height }}>
      <div onPointerDown={resize} className="absolute -top-1 inset-x-0 h-2 cursor-ns-resize z-40 group" title="Drag to make the timeline taller or shorter">
        <div className="mx-auto mt-0.5 w-12 h-1 rounded-full bg-ink-700 group-hover:bg-signal-400 transition" />
      </div>

      {/* Toolbar */}
      <div className="h-9 chrome-bar border-b px-2.5 flex items-center gap-1 text-xs text-ink-400 shrink-0 overflow-x-auto">
        <ToolButton active={tool === 'select'} onClick={() => onTool('select')} title="Select (V): click, drag to move, drag the edges to trim"><MousePointer2 className="w-3.5 h-3.5" /></ToolButton>
        <ToolButton active={tool === 'blade'} onClick={() => onTool('blade')} title="Blade (C): click a clip to cut it there (Shift cuts every clip)"><Scissors className="w-3.5 h-3.5" /></ToolButton>
        <ToolButton active={tool === 'slip'} onClick={() => onTool('slip')} title="Slip (Y): drag inside a clip to choose which part of the footage it shows"><Hand className="w-3.5 h-3.5" /></ToolButton>
        <ToolButton active={tool === 'roll'} onClick={() => onTool('roll')} title="Rolling edit (N): drag the edge between two clips to move the cut; the total length stays the same"><ArrowLeftRight className="w-3.5 h-3.5" /></ToolButton>
        <ToolButton active={tool === 'slide'} onClick={() => onTool('slide')} title="Slide (U): drag a clip between its neighbours; it shows the same footage and they make room"><MoveHorizontal className="w-3.5 h-3.5" /></ToolButton>
        <div className="h-4 w-px bg-ink-800 mx-1" />
        <button onClick={() => onAction({ type: 'split' })} className="px-2 py-1 rounded hover:bg-ink-800 text-ink-300 hover:text-white flex items-center gap-1 whitespace-nowrap" title="Split the picked clip (or the clip under the playhead) at the playhead (S, Ctrl+B)">
          <Scissors className="w-3.5 h-3.5 text-signal-400" /> Split
        </button>
        <button onClick={() => onAction({ type: 'delete' })} className="px-2 py-1 rounded hover:bg-ink-800 text-ink-300 hover:text-white whitespace-nowrap" title="Delete the picked item (Delete). With the magnet the gap closes.">Delete</button>
        <button onClick={() => onAction({ type: 'merge' })} className="p-1.5 rounded hover:bg-ink-800 text-ink-300 hover:text-white" title="Join the picked subtitle with the next one (Ctrl+J)"><GitMerge className="w-3.5 h-3.5 text-emerald-400" /></button>
        <div className="h-4 w-px bg-ink-800 mx-1" />
        <div className="relative">
          <button onClick={() => setMenu((v) => !v)} className="px-2.5 py-1 rounded bg-signal-600 hover:bg-signal-500 text-white font-semibold flex items-center gap-1" aria-expanded={menu}>
            <Plus className="w-3.5 h-3.5" /> Add <ChevronDown className="w-3 h-3" />
          </button>
          {menu && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setMenu(false)} />
              <div className="absolute bottom-full mb-1 left-0 z-50 w-64 glass rounded-xl shadow-black/60 p-1 max-h-[60vh] overflow-y-auto">
                {addItems.map((item) => (
                  <button key={item.label} onClick={() => { setMenu(false); item.run() }} className="w-full flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg hover:bg-ink-800 text-left">
                    {item.icon}
                    <span className="flex-1 min-w-0">
                      <span className="block text-[12px] text-ink-100 leading-tight">{item.label}</span>
                      <span className="block text-[10px] text-ink-500 leading-tight">{item.hint}</span>
                    </span>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
        <div className="flex-1" />
        <span className="font-mono text-[11px] text-ink-500 hidden xl:inline whitespace-nowrap mr-1">{clips.length + upperClips.length} clips · {captions.length} subtitles · {layers.length} layers</span>
        <button onClick={() => onEditPatch({ magnet: !magnet })} className={`px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap ${magnet ? 'bg-emerald-500/20 text-emerald-200' : 'hover:bg-ink-800 text-ink-400'}`} title="Main-track magnet: clips stay end to end and gaps close by themselves (ripple). Off: clips stay where you put them.">
          <Gauge className="w-3.5 h-3.5" /> Magnet
        </button>
        <button onClick={() => setSnapOn((v) => !v)} className={`px-2 py-1 rounded flex items-center gap-1 whitespace-nowrap ${snapOn ? 'bg-signal-500/20 text-signal-200' : 'hover:bg-ink-800 text-ink-400'}`} title="Snap to the playhead and to the edges of other items (hold Shift to skip once)">
          <Magnet className="w-3.5 h-3.5" /> Snap
        </button>
        <button onClick={fit} className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white" title="Fit the whole timeline in view (\)"><Maximize2 className="w-3.5 h-3.5" /></button>
        <button onClick={() => setPps((p) => clamp(p / 1.4, 2, 600))} className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white" title="Zoom out (-, Ctrl + wheel)"><ZoomOut className="w-3.5 h-3.5" /></button>
        <input type="range" min={0} max={100} value={zoomPercent}
          onChange={(e) => setPps(2 * Math.pow(300, Number(e.target.value) / 100))}
          style={{ '--track-progress': `${zoomPercent}%` } as React.CSSProperties}
          className="studio-glass-range timeline-zoom w-20 h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500"
          aria-label="Timeline zoom" aria-valuetext={`${Math.round(pps)} pixels per second`} dir="ltr" />
        <button onClick={() => setPps((p) => clamp(p * 1.4, 2, 600))} className="p-1.5 rounded hover:bg-ink-800 text-ink-400 hover:text-white" title="Zoom in (+, Ctrl + wheel)"><ZoomIn className="w-3.5 h-3.5" /></button>
      </div>

      {/* Selection range and the picked item */}
      {cleanRange ? (
        <div className="h-8 px-3 flex items-center gap-1.5 text-[11px] bg-signal-500/10 border-b border-signal-500/30 shrink-0 overflow-x-auto">
          <span className="font-mono text-signal-200 whitespace-nowrap">
            {cleanRange.start.toFixed(1)}s – {cleanRange.end.toFixed(1)}s <span className="text-signal-300/70">({(cleanRange.end - cleanRange.start).toFixed(1)}s)</span>
          </span>
          {[
            ['Cut out', 'cut', 'text-rose-300'],
            ['Keep only', 'keep', 'text-emerald-300'],
            ['Filter', 'filter', 'text-ink-300'],
            ['Zoom', 'zoom', 'text-ink-300'],
            ['Title', 'title', 'text-signal-300'],
            ['Picture', 'picture', 'text-amber-300'],
          ].map(([label, type, tone]) => (
            <button
              key={type}
              onClick={() => {
                onAction({ type: type as 'cut', start: cleanRange.start, end: cleanRange.end })
                if (type === 'cut' || type === 'keep') onRange(null)
              }}
              className={`px-2 py-0.5 rounded bg-ink-800 hover:bg-ink-700 whitespace-nowrap ${tone}`}
            >
              {label}
            </button>
          ))}
          <button onClick={() => onSeek(cleanRange.start)} className="px-2 py-0.5 rounded hover:bg-ink-800 text-ink-300 whitespace-nowrap">Go to start</button>
          <button onClick={() => onRange(null)} className="ml-auto p-1 rounded hover:bg-ink-800 text-ink-400" aria-label="Clear the selection"><X className="w-3.5 h-3.5" /></button>
        </div>
      ) : (
        selected && <ItemBar selected={selected} edit={edit} onEditPatch={onEditPatch} onClips={onClips} captions={captions} onUpdateCaptions={onUpdateCaptions} tracks={tracks} onUpdateTrack={onUpdateTrack} overlays={overlays} onUpdateOverlay={onUpdateOverlay} texts={texts} onUpdateText={onUpdateText} total={total} onAction={onAction} />
      )}

      {/* Lanes */}
      <div ref={scroller} className="flex-1 overflow-auto relative" onDragOver={onDragOver} onDragLeave={() => setDropAt(null)} onDrop={onDrop}>
        <div className="relative" style={{ width: GUTTER + width }}>
          {/* Ruler */}
          <div className="flex sticky top-0 z-40" style={{ height: 26 }}>
            <div className="sticky left-0 z-50 shrink-0 bg-ink-950 border-r border-b border-ink-800 flex items-center px-2 text-[10px] font-mono text-ink-400" style={{ width: GUTTER }}>
              {currentTime.toFixed(2)}s
            </div>
            <div ref={rulerRef} onPointerDown={scrub} className="relative shrink-0 border-b border-ink-800 bg-ink-950 cursor-col-resize text-[10px] font-mono text-ink-500" style={{ width }} title="Click or drag to move the playhead. Shift + drag selects a stretch.">
              {marks.map((s) => (
                <div key={s} style={{ left: s * pps }} className="absolute top-0 bottom-0 border-l border-ink-700/80 pl-1 flex items-center pointer-events-none">
                  {formatRuler(s, step)}
                </div>
              ))}
              {cleanRange && <div className="absolute inset-y-0 bg-signal-400/30 pointer-events-none" style={{ left: cleanRange.start * pps, width: (cleanRange.end - cleanRange.start) * pps }} />}
              {edit.markers.map((m) => (
                <div
                  key={m.id}
                  onPointerDown={(e) => {
                    e.stopPropagation()
                    markerDrag(m.id, m.t)(e)
                  }}
                  onClick={(e) => {
                    e.stopPropagation()
                    if (dragging.current) return
                    onSeek(m.t)
                    onSelect({ kind: 'marker', id: m.id })
                  }}
                  className={`absolute top-0 -ml-1.5 cursor-pointer ${is('marker', m.id) ? 'drop-shadow-[0_0_3px_white]' : ''}`}
                  style={{ left: m.t * pps, color: m.color }}
                  title={m.label || 'Marker'}
                >
                  <Flag className="w-3 h-3 fill-current" />
                </div>
              ))}
            </div>
          </div>

          {/* Video tracks above the main one, highest first */}
          {Array.from({ length: upperRows }, (_, k) => upperRows - k).map((n) => (
            <Row key={`track${n}`} id="video" track={n} label={`Video ${n + 1}`} icon={<Layers className="w-3.5 h-3.5" />} height={upperClips.some((c) => trackOf(c) === n) ? UPPER_H + 6 : 26} width={width} count={upperClips.filter((c) => trackOf(c) === n).length} highlight={dropAt !== null || clipDragging}>
              <div className="absolute inset-0" onPointerDown={emptyDrag} style={{ cursor: tool === 'blade' ? 'crosshair' : 'default' }}>
                {upperClips.filter((c) => trackOf(c) === n).length === 0 && <span className="absolute left-3 top-1 text-[10px] text-ink-500 whitespace-nowrap pointer-events-none">Drop a video or picture here, or drag a clip up from the main track</span>}
                {upperClips.filter((c) => trackOf(c) === n).map((c) => renderClip(c, 2, UPPER_H, null))}
              </div>
            </Row>
          ))}

          {/* Main video track */}
          <Row id="video" track={0} label="Video" icon={<Film className="w-3.5 h-3.5" />} height={VIDEO_H + 8} width={width} count={clips.length} highlight={dropAt !== null || clipDragging}>
            <div
              className="absolute inset-0"
              onPointerDown={emptyDrag}
              onPointerMove={(e) => tool === 'blade' && setBladeAt(clamp(timeFrom(e.clientX), 0, total))}
              onPointerLeave={() => setBladeAt(null)}
              style={{ cursor: tool === 'blade' ? 'crosshair' : 'default' }}
            >
              {clips.length === 0 && <span className="absolute left-3 top-4 text-[11px] text-ink-500 whitespace-nowrap pointer-events-none">Drop a video here, or choose one from the media list in the Studio</span>}
              {clips.map((c, i) => renderClip(c, 4, VIDEO_H, clips[i - 1]))}
              {cleanRange && <div className="absolute top-1 bg-signal-400/30 border-x-2 border-signal-200 pointer-events-none" style={{ left: cleanRange.start * pps, width: (cleanRange.end - cleanRange.start) * pps, height: VIDEO_H }} />}
              {bladeAt !== null && tool === 'blade' && <div className="absolute inset-y-0 w-px bg-rose-400 pointer-events-none z-20" style={{ left: bladeAt * pps }} />}
            </div>
          </Row>

          {/* Zooms and filters */}
          <Row id="effects" label="Effects" icon={<Sparkles className="w-3.5 h-3.5" />} height={fxRows * LANE_H + 6} width={width} count={fxItems.length}>
            {fxItems.length === 0 && <span className="absolute left-2 top-1 text-[10px] text-ink-500 whitespace-nowrap pointer-events-none">Select a stretch (Shift + drag on the ruler), then Filter or Zoom</span>}
            {packedFx.map(({ row, item }) => {
              const key = `${item.kind}:${item.id}`
              const put = (s: number, en: number) => {
                if (item.kind === 'zoom') onEditPatch({ zooms: edit.zooms.map((z, i) => (String(i) === item.id ? { ...z, start: s, end: en } : z)) })
                else onEditPatch({ fxRanges: edit.fxRanges.map((r) => (r.id === item.id ? { ...r, start: s, end: en } : r)) })
              }
              const parts = bar(key, item, put)
              return (
                <div
                  key={key}
                  onPointerDown={parts.body}
                  onClick={pick(item.kind, item.id)}
                  className={`absolute rounded-sm border text-[9px] text-white px-1.5 truncate cursor-grab leading-none flex items-center ${item.tone} ${is(item.kind, item.id) ? 'ring-2 ring-white z-10' : ''}`}
                  style={{ left: item.start * pps, width: Math.max(14, (item.end - item.start) * pps), top: 3 + row * LANE_H, height: LANE_H - 3, touchAction: 'none' }}
                >
                  <div onPointerDown={parts.edge('start')} className="absolute left-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40" />
                  <span className="truncate pointer-events-none">{item.label}</span>
                  <div onPointerDown={parts.edge('end')} className="absolute right-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40" />
                </div>
              )
            })}
          </Row>

          {/* Sound of the video */}
          <Row id="sound" label="Sound" icon={<AudioLines className="w-3.5 h-3.5" />} height={40} width={width}>
            <div className="absolute inset-0 bg-ink-900 overflow-hidden">
              {analysis?.audio.silences.map((sl, i) => (
                <div key={`sil${i}`} className="absolute inset-y-0 bg-rose-500/10 pointer-events-none" style={{ left: sl.start * pps, width: Math.max(1, (sl.end - sl.start) * pps) }} />
              ))}
              {clips.map((c) => {
                if (c.kind !== 'video' || !c.hasAudio) return null
                const slice =
                  waveform.length > 0 && c.path === videoPath && c.sourceDuration > 0
                    ? waveform.slice(Math.floor((c.srcIn / c.sourceDuration) * waveform.length), Math.ceil((c.srcOut / c.sourceDuration) * waveform.length))
                    : []
                const level = Math.min(1, c.volume)
                return (
                  <div key={c.id} className={`absolute inset-y-0.5 rounded-sm bg-signal-500/10 ${c.muted ? 'opacity-25' : ''}`} style={{ left: c.start * pps, width: clipLength(c) * pps }}>
                    {slice.length > 0 ? (
                      <svg viewBox={`0 0 ${slice.length} 40`} preserveAspectRatio="none" className="w-full h-full pointer-events-none">
                        {(c.reverse ? [...slice].reverse() : slice).map((peak, idx) => {
                          const h = Math.max(1, peak * 36 * level)
                          return <rect key={idx} x={idx} y={(40 - h) / 2} width={0.7} height={h} style={{ fill: 'var(--color-signal-400)' }} fillOpacity={0.85} />
                        })}
                      </svg>
                    ) : (
                      <div className="absolute inset-x-0 top-1/2 h-px bg-signal-400/50" />
                    )}
                  </div>
                )
              })}
              {clips.length === 0 && <span className="absolute left-2 top-3 text-[10px] text-ink-500 font-mono whitespace-nowrap pointer-events-none">The sound of the video appears here</span>}
            </div>
          </Row>

          {/* Subtitles */}
          <Row id="subtitles" label="Subtitles" icon={<CaptionsIcon className="w-3.5 h-3.5" />} height={48} width={width} count={captions.length}>
            {captions.map((cap) => {
              const isActive = activeCaptionId === cap.id || (currentTime >= cap.start && currentTime <= cap.end)
              const picked = is('caption', cap.id)
              return (
                <div
                  key={cap.id}
                  onPointerDown={captionBlock(cap, 'move')}
                  onClick={(e) => {
                    e.stopPropagation()
                    if (dragging.current) return
                    onSelect({ kind: 'caption', id: cap.id })
                    onSeek(cap.start)
                  }}
                  style={{ left: cap.start * pps, width: Math.max(26, (cap.end - cap.start) * pps), touchAction: 'none' }}
                  className={`group lift absolute top-1 bottom-1 rounded-md px-2 py-0.5 text-xs flex flex-col justify-center overflow-hidden shadow-sm border cursor-grab active:cursor-grabbing ${
                    isActive ? 'tl-block-active border-signal-400/70 text-white z-10' : 'tl-block border-ink-700/70 text-ink-300 hover:border-ink-500'
                  } ${picked ? 'ring-2 ring-signal-300 z-20' : ''}`}
                >
                  <div onPointerDown={captionBlock(cap, 'start')} style={{ touchAction: 'none' }} className="absolute left-0 top-0 bottom-0 w-2.5 cursor-ew-resize bg-white/0 group-hover:bg-white/30 rounded-l" title="Drag to change the start" />
                  <div dir={isRTL(cap.text) ? 'rtl' : 'ltr'} className={`truncate font-medium text-[11px] leading-tight pointer-events-none ${isRTL(cap.text) ? 'text-right' : 'text-left'}`}>
                    {cap.text}
                  </div>
                  <div className="text-[9px] text-ink-400 font-mono mt-0.5 pointer-events-none flex items-center gap-1">
                    {(cap.end - cap.start).toFixed(2)}s
                    {cap.look && <span className="text-signal-300" title="Has its own look">✦</span>}
                    {doubtful?.has(cap.id) && <span className="w-1.5 h-1.5 rounded-full bg-amber-400" title="Has a doubtful word" />}
                  </div>
                  <div onPointerDown={captionBlock(cap, 'end')} style={{ touchAction: 'none' }} className="absolute right-0 top-0 bottom-0 w-2.5 cursor-ew-resize bg-white/0 group-hover:bg-white/30 rounded-r" title="Drag to change the end" />
                </div>
              )
            })}
          </Row>

          {/* Pictures and titles */}
          <Row id="pictures" label="Pictures" icon={<ImageIcon className="w-3.5 h-3.5" />} height={layerRows * LANE_H + 6} width={width} count={layers.length} highlight={dropAt !== null}>
            {layers.length === 0 && <span className="absolute left-2 top-1 text-[10px] text-ink-500 whitespace-nowrap pointer-events-none">Drop an AI picture or a title here, or use Add</span>}
            {packedLayers.map(({ row, item: l }) => {
              const key = `${l.kind}:${l.id}`
              const parts = bar(key, l, (s, en) => (l.kind === 'text' ? onUpdateText(l.id, { start: s, end: en }, { coalesce: true }) : onUpdateOverlay(l.id, { start: s, end: en }, { coalesce: true })))
              return (
                <div
                  key={key}
                  onPointerDown={parts.body}
                  onClick={pick(l.kind, l.id)}
                  style={{ left: l.start * pps, width: Math.max(16, (l.end - l.start) * pps), top: 3 + row * LANE_H, height: LANE_H - 3, touchAction: 'none' }}
                  className={`absolute rounded-sm border text-[9px] text-white pr-1 truncate cursor-grab leading-none flex items-center gap-1 overflow-hidden ${l.tone} ${is(l.kind, l.id) ? 'ring-2 ring-white z-10' : ''}`}
                  title={`${l.label} · click to edit, drag to move, drag the edges to stretch`}
                >
                  <div onPointerDown={parts.edge('start')} className="absolute left-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40 z-10" />
                  {l.thumb && <img src={l.thumb} alt="" draggable={false} className="h-full w-5 object-cover shrink-0 pointer-events-none" />}
                  <span className="truncate pointer-events-none pl-1">{l.label}</span>
                  <div onPointerDown={parts.edge('end')} className="absolute right-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40 z-10" />
                </div>
              )
            })}
          </Row>

          {/* Added sound */}
          <Row id="audio" label="Music & sounds" icon={<Music className="w-3.5 h-3.5" />} height={Math.max(1, tracks.length) * 26 + 4} width={width} count={tracks.length} highlight={dropAt !== null}>
            {tracks.length === 0 && <span className="absolute left-2 top-1.5 text-[10px] text-ink-500 whitespace-nowrap pointer-events-none">Drop a song here, or Add → Music or sound</span>}
            {tracks.map((t, row) => {
              const span = Math.max(0.1, trackSpan(t, total))
              return (
                <div
                  key={t.id}
                  onPointerDown={trackBar(t, 'move')}
                  onClick={pick('track', t.id)}
                  style={{ left: t.start * pps, width: Math.max(14, span * pps), top: 2 + row * 26, height: 24, touchAction: 'none' }}
                  className={`group absolute rounded bg-gradient-to-r border text-[10px] text-white px-2 truncate cursor-grab leading-none flex items-center gap-1 overflow-hidden ${TRACK_COLORS[t.kind]} ${t.muted ? 'opacity-40' : ''} ${is('track', t.id) ? 'ring-2 ring-white z-10' : ''}`}
                  title={`${t.name} · drag to move, drag the edges to trim`}
                >
                  <div onPointerDown={trackBar(t, 'start')} className="absolute left-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 group-hover:bg-white/40 z-10" />
                  <div className="absolute inset-x-0 bottom-0 bg-white/25 pointer-events-none" style={{ height: `${Math.min(100, t.volume * 60)}%`, opacity: 0.35 }} />
                  <Music className="w-3 h-3 shrink-0 pointer-events-none" />
                  <span className="truncate pointer-events-none">{t.name}</span>
                  <div onPointerDown={trackBar(t, 'end')} className="absolute right-0 inset-y-0 w-1.5 cursor-ew-resize bg-white/0 group-hover:bg-white/40 z-10" />
                </div>
              )
            })}
          </Row>

          {dropAt !== null && <div className="absolute top-0 bottom-0 w-px border-l-2 border-dashed border-signal-300 z-30 pointer-events-none" style={{ left: GUTTER + dropAt * pps }} />}

          {/* Playhead */}
          <div style={{ left: playheadX }} className={`playhead absolute top-0 bottom-0 w-0.5 z-20 pointer-events-none ${playing ? 'opacity-90' : ''}`}>
            <div className="playhead w-2.5 h-2.5 rounded-full -ml-1 -mt-0.5" />
          </div>
        </div>
      </div>
    </div>
  )
}
