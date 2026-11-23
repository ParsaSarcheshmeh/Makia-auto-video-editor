import React from 'react'
import { Copy, ExternalLink, Trash2, Volume2, VolumeX } from 'lucide-react'
import { retime } from '../../lib/captions'
import { clipLength, moveClip, setSpeed } from '../../lib/clips'
import { useEffectsCatalog } from '../../lib/catalog'
import type { AudioTrack, Caption, Clip, EditState, PictureOverlay, StudioSelection, TextOverlay } from '../../types'
import { NumberField } from '../ui'
import { Select } from '../Select'
import type { TimelineAction } from './Timeline'

/** The speeds offered for a clip; a clip already at another speed gets its own entry too. */
const SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 8]

interface Props {
  selected: NonNullable<StudioSelection>
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  onClips: (next: Clip[] | ((prev: Clip[]) => Clip[]), opts?: { coalesce?: boolean }) => void
  captions: Caption[]
  onUpdateCaptions: (next: Caption[]) => void
  tracks: AudioTrack[]
  onUpdateTrack: (id: string, patch: Partial<AudioTrack>) => void
  overlays: PictureOverlay[]
  onUpdateOverlay: (id: string, patch: Partial<PictureOverlay>, opts?: { coalesce?: boolean }) => void
  texts: TextOverlay[]
  onUpdateText: (id: string, patch: Partial<TextOverlay>, opts?: { coalesce?: boolean }) => void
  total: number
  onAction: (action: TimelineAction) => void
}

const field = 'w-[4.5rem] bg-ink-950 border border-ink-700 rounded px-1.5 py-0.5 text-[11px] font-mono text-center'

const Num: React.FC<{ label: string; value: number; max: number; sibling?: number; isStart?: boolean; onChange: (v: number) => void }> = ({ label, value, max, sibling, isStart, onChange }) => (
  <label className="flex items-center gap-1 text-ink-500 whitespace-nowrap">
    {label}
    <NumberField value={value} min={0} max={max} step={0.1} sibling={sibling} isStart={isStart} onChange={onChange} className={field} />
  </label>
)

const Slide: React.FC<{ label: string; value: number; min: number; max: number; step: number; show: string; onChange: (v: number) => void }> = ({ label, value, min, max, step, show, onChange }) => (
  <label className="flex items-center gap-1.5 text-ink-500 whitespace-nowrap">
    {label}
    <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(parseFloat(e.target.value))} className="w-24 accent-signal-500" />
    <span className="font-mono text-ink-300 w-10">{show}</span>
  </label>
)

/** A one-line editor for whatever is picked on the timeline: its name, its times and the one or two controls that matter most. */
export const ItemBar: React.FC<Props> = ({ selected, edit, onEditPatch, onClips, captions, onUpdateCaptions, tracks, onUpdateTrack, overlays, onUpdateOverlay, texts, onUpdateText, total, onAction }) => {
  const catalog = useEffectsCatalog()
  const { kind, id } = selected
  let title = ''
  let body: React.ReactNode = null

  if (kind === 'caption') {
    const c = captions.find((x) => x.id === id)
    if (!c) return null
    title = `Subtitle · ${c.text.length > 28 ? `${c.text.slice(0, 28)}…` : c.text}`
    body = (
      <>
        <Num label="From" value={c.start} max={total} sibling={c.end} isStart onChange={(v) => onUpdateCaptions(captions.map((x) => (x.id === id ? retime(x, 'start', v) : x)))} />
        <Num label="To" value={c.end} max={total} sibling={c.start} onChange={(v) => onUpdateCaptions(captions.map((x) => (x.id === id ? retime(x, 'end', v) : x)))} />
      </>
    )
  } else if (kind === 'overlay') {
    const o = overlays.find((x) => x.id === id)
    if (!o) return null
    title = o.name
    body = (
      <>
        <Num label="From" value={o.start} max={total} sibling={o.end} isStart onChange={(v) => onUpdateOverlay(id, { start: v })} />
        <Num label="To" value={o.end} max={total} sibling={o.start} onChange={(v) => onUpdateOverlay(id, { end: v })} />
        <Slide label="Opacity" value={o.opacity} min={0.05} max={1} step={0.05} show={`${Math.round(o.opacity * 100)}%`} onChange={(v) => onUpdateOverlay(id, { opacity: v }, { coalesce: true })} />
        <Slide label="Size" value={Math.min(250, o.scale)} min={3} max={250} step={1} show={`${Math.round(o.scale)}%`} onChange={(v) => onUpdateOverlay(id, { scale: v }, { coalesce: true })} />
      </>
    )
  } else if (kind === 'text') {
    const t = texts.find((x) => x.id === id)
    if (!t) return null
    title = `Title · ${t.text.slice(0, 24)}`
    body = (
      <>
        <input value={t.text} dir="auto" onChange={(e) => onUpdateText(id, { text: e.target.value }, { coalesce: true })} className="w-44 bg-ink-950 border border-ink-700 rounded px-1.5 py-0.5 text-[11px]" aria-label="Title text" />
        <Num label="From" value={t.start} max={total} sibling={t.end} isStart onChange={(v) => onUpdateText(id, { start: v })} />
        <Num label="To" value={t.end} max={total} sibling={t.start} onChange={(v) => onUpdateText(id, { end: v })} />
      </>
    )
  } else if (kind === 'track') {
    const t = tracks.find((x) => x.id === id)
    if (!t) return null
    title = t.name
    body = (
      <>
        <Num label="Starts" value={t.start} max={total} onChange={(v) => onUpdateTrack(id, { start: v })} />
        <Slide label="Volume" value={Math.min(2, t.volume)} min={0} max={2} step={0.05} show={`${Math.round(t.volume * 100)}%`} onChange={(v) => onUpdateTrack(id, { volume: v })} />
        <button onClick={() => onUpdateTrack(id, { muted: !t.muted })} className={`p-1 rounded ${t.muted ? 'text-rose-300 bg-rose-500/15' : 'text-ink-300 hover:bg-ink-800'}`} title={t.muted ? 'Muted' : 'Mute'}>
          {t.muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
        </button>
        <label className="flex items-center gap-1 text-ink-400 whitespace-nowrap"><input type="checkbox" className="accent-signal-500" checked={t.loop} onChange={(e) => onUpdateTrack(id, { loop: e.target.checked })} /> Loop</label>
        <label className="flex items-center gap-1 text-ink-400 whitespace-nowrap" title="Turn it down while the voice speaks"><input type="checkbox" className="accent-signal-500" checked={t.duck} onChange={(e) => onUpdateTrack(id, { duck: e.target.checked })} /> Duck under voice</label>
      </>
    )
  } else if (kind === 'zoom') {
    const i = Number(id)
    const z = edit.zooms[i]
    if (!z) return null
    const set = (patch: Partial<typeof z>) => onEditPatch({ zooms: edit.zooms.map((x, k) => (k === i ? { ...x, ...patch } : x)) })
    title = 'Zoom in'
    body = (
      <>
        <Num label="From" value={z.start} max={total} sibling={z.end} isStart onChange={(v) => set({ start: v })} />
        <Num label="To" value={z.end} max={total} sibling={z.start} onChange={(v) => set({ end: v })} />
        <Slide label="Amount" value={z.amount} min={0} max={1} step={0.05} show={`+${Math.round((0.05 + z.amount * 0.4) * 100)}%`} onChange={(v) => set({ amount: v })} />
      </>
    )
  } else if (kind === 'fx') {
    const r = edit.fxRanges.find((x) => x.id === id)
    if (!r) return null
    const set = (patch: Partial<typeof r>) => onEditPatch({ fxRanges: edit.fxRanges.map((x) => (x.id === id ? { ...x, ...patch } : x)) })
    title = r.name || 'Filter'
    body = (
      <>
        <Num label="From" value={r.start} max={total} sibling={r.end} isStart onChange={(v) => set({ start: v })} />
        <Num label="To" value={r.end} max={total} sibling={r.start} onChange={(v) => set({ end: v })} />
        <Select value={r.look} onChange={(v) => set({ look: v })} className="bg-ink-950 border border-ink-700 rounded px-1 py-0.5 text-[11px] text-ink-200" ariaLabel="Look"
          options={[{ value: 'none', label: 'No look' }, ...(catalog?.looks ?? []).map((l) => ({ value: l.id, label: l.name }))]} />
        <Slide label="Strength" value={r.lookStrength} min={0} max={1} step={0.05} show={`${Math.round(r.lookStrength * 100)}%`} onChange={(v) => set({ lookStrength: v })} />
        <Slide label="Colour" value={r.filters.saturation ?? 1} min={0} max={2} step={0.05} show={`${Math.round((r.filters.saturation ?? 1) * 100)}%`} onChange={(v) => set({ filters: { ...r.filters, saturation: v } })} />
      </>
    )
  } else if (kind === 'clip') {
    const c = edit.clips.find((x) => x.id === id)
    if (!c) return null
    const patchClip = (patch: Partial<Clip>, coalesce = false) => onClips((list) => list.map((x) => (x.id === id ? { ...x, ...patch } : x)), coalesce ? { coalesce: true } : undefined)
    title = c.kind === 'freeze' ? 'Freeze frame' : c.name
    body = (
      <>
        <Num label="Starts" value={c.start} max={total} onChange={(v) => onClips((list) => moveClip(list, id, v, edit.magnet))} />
        <span className="text-ink-500 whitespace-nowrap">lasts <b className="text-ink-300 font-mono">{clipLength(c).toFixed(2)}s</b></span>
        {c.kind === 'video' && (
          <label className="flex items-center gap-1 text-ink-500 whitespace-nowrap">
            Speed
            <Select value={c.speed} onChange={(v) => onClips((list) => setSpeed(list, id, v, edit.magnet))} className="bg-ink-950 border border-ink-700 rounded px-1 py-0.5 text-[11px] text-ink-200" ariaLabel="Speed"
              options={SPEEDS.concat(!SPEEDS.includes(c.speed) ? [c.speed] : []).sort((a, b) => a - b).map((s) => ({ value: s, label: `${s}×` }))} />
          </label>
        )}
        {c.kind === 'video' && c.hasAudio && <Slide label="Volume" value={Math.min(2, c.volume)} min={0} max={2} step={0.05} show={`${Math.round(c.volume * 100)}%`} onChange={(v) => patchClip({ volume: v }, true)} />}
        {c.kind === 'video' && c.hasAudio && (
          <button onClick={() => patchClip({ muted: !c.muted })} className={`p-1 rounded ${c.muted ? 'text-rose-300 bg-rose-500/15' : 'text-ink-300 hover:bg-ink-800'}`} title={c.muted ? 'Sound is off' : 'Turn the sound off'}>
            {c.muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
        )}
        {c.kind === 'video' && <label className="flex items-center gap-1 text-ink-400 whitespace-nowrap"><input type="checkbox" className="accent-signal-500" checked={c.reverse} onChange={(e) => patchClip({ reverse: e.target.checked })} /> Backwards</label>}
        <Slide label="Opacity" value={c.transform.opacity} min={0} max={1} step={0.05} show={`${Math.round(c.transform.opacity * 100)}%`} onChange={(v) => patchClip({ transform: { ...c.transform, opacity: v } }, true)} />
      </>
    )
  } else if (kind === 'transition') {
    const c = edit.clips.find((x) => x.id === id)
    if (!c) return null
    title = 'Transition'
    body = (
      <>
        <Select value={c.transition?.type ?? 'none'} onChange={(v) => onClips((list) => list.map((x) => (x.id === id ? { ...x, transition: { type: v, duration: x.transition?.duration ?? 0.4 } } : x)))} className="bg-ink-950 border border-ink-700 rounded px-1 py-0.5 text-[11px] text-ink-200" ariaLabel="Transition"
          options={(catalog?.transitions ?? [{ id: 'none', name: 'None' }]).map((t) => ({ value: t.id, label: t.name }))} />
        <span className="text-ink-500">between “{c.name}” and the clip before it</span>
      </>
    )
  } else if (kind === 'marker') {
    const m = edit.markers.find((x) => x.id === id)
    if (!m) return null
    const setMarker = (patch: Partial<typeof m>) => onEditPatch({ markers: edit.markers.map((x) => (x.id === id ? { ...x, ...patch } : x)) })
    title = 'Marker'
    body = (
      <>
        <input value={m.label} onChange={(e) => setMarker({ label: e.target.value })} placeholder="Note" dir="auto" className="w-44 bg-ink-950 border border-ink-700 rounded px-1.5 py-0.5 text-[11px]" aria-label="Marker note" />
        <Num label="At" value={m.t} max={total} onChange={(v) => setMarker({ t: v })} />
        <input type="color" value={m.color} onChange={(e) => setMarker({ color: e.target.value })} className="w-6 h-5 bg-transparent border border-ink-700 rounded cursor-pointer" aria-label="Marker colour" />
      </>
    )
  } else {
    title = 'Video'
    body = <span className="text-ink-500">Pick a clip on the video track to edit it.</span>
  }

  return (
    <div className="min-h-8 px-3 py-1 flex items-center gap-3 text-[11px] bg-ink-900/70 border-b border-ink-800 shrink-0 overflow-x-auto">
      <span className="font-semibold text-ink-200 max-w-[14rem] truncate" dir="auto" title={title}>{title}</span>
      {body}
      <span className="flex-1" />
      {kind !== 'video' && kind !== 'transition' && (
        <>
          {['overlay', 'caption', 'zoom', 'fx', 'clip'].includes(kind) && (
            <button onClick={() => onAction({ type: 'duplicate' })} className="p-1 rounded hover:bg-ink-800 text-ink-300" title="Duplicate (Ctrl+D)"><Copy className="w-3.5 h-3.5" /></button>
          )}
          <button onClick={() => onAction({ type: 'delete' })} className="p-1 rounded hover:bg-rose-500/20 text-ink-300 hover:text-rose-300" title="Delete (Delete key)"><Trash2 className="w-3.5 h-3.5" /></button>
        </>
      )}
      <button onClick={() => onAction({ type: 'studio' })} className="px-2 py-0.5 rounded bg-ink-800 hover:bg-ink-700 text-ink-200 flex items-center gap-1 whitespace-nowrap"><ExternalLink className="w-3 h-3" /> All options</button>
    </div>
  )
}
