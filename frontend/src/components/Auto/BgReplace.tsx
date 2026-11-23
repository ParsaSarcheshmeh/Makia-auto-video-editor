import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Loader2, Shirt, SlidersHorizontal, Sparkles, Square } from 'lucide-react'
import { backdropIdeas, getBackdrops, paintBackdrop, tryBackdrops, type Backdrop } from '../../lib/auto'
import { toast } from '../../lib/toast'
import { BgTuneModal } from './BgTuneModal'
import { Select } from '../Select'

interface Props {
  /** The master switch: off keeps the room as filmed, whatever background was chosen before (it is remembered for next time). */
  enabled: boolean
  onEnabled: (on: boolean) => void
  /** The id of the chosen background, or "" when none is chosen yet. */
  value: string
  onChange: (id: string) => void
  /** How far out of focus the background is drawn (the `backdrop_blur` option). */
  blur: number
  onBlur: (v: number) => void
  /** The video "Try on" and "Tune" work on; without one the backgrounds are shown on their own. */
  video: string | null
  language: string
  /** A job is running: trying on, tuning and painting wait until it has finished. */
  busy: boolean
}

type Vary = 'seeds' | 'words' | 'both'
const FOCUS: { id: number; label: string }[] = [{ id: 0.6, label: 'Nearly sharp' }, { id: 1.6, label: 'A little soft' }, { id: 3.2, label: 'Soft' }]

/**
 * BG Replace: put another room behind the presenter.
 *
 * - The switch: off (the default) hides everything below it and the job never touches the room. The last background chosen is
 *   kept, so turning it back on brings it back.
 * - The tiles: the pictures in the `backdrops` folder; one of them is the room put behind the presenter.
 * - "Try on this video" lays the presenter (with the chair, the table and what is on it) over every background, so the choice
 *   is made looking at the real result. Those pictures belong to one video and one focus setting and are dropped when either changes.
 * - "Tune what stays" opens the window where things are marked to keep or to remove (BgTuneModal).
 * - "Make backgrounds" paints new ones (after a Stop the picture model unloads by itself a minute and a half later): from a description (the same words painted several times, or reworded by the AI model
 *   into different rooms of that kind, or both), or, with the description left empty, rooms the model proposes from what the
 *   video is about and what was chosen before. They are painted one at a time and appear as they finish; Stop ends after the
 *   one being painted.
 */
export const BgReplace: React.FC<Props> = ({ enabled, onEnabled, value, onChange, blur, onBlur, video, language, busy }) => {
  const [items, setItems] = useState<Backdrop[]>([])
  const [ready, setReady] = useState(true)
  const [tried, setTried] = useState<{ video: string; blur: number; items: Backdrop[] } | null>(null)
  const [working, setWorking] = useState('')
  const [tuning, setTuning] = useState(false)
  const [making, setMaking] = useState(false)
  const [text, setText] = useState('')
  const [count, setCount] = useState(3)
  const [vary, setVary] = useState<Vary>('both')
  const stop = useRef(false)

  const load = useCallback(async () => {
    try {
      const got = await getBackdrops()
      setItems(got.items)
      setReady(got.ready)
    } catch {
      setItems([])
    }
  }, [])

  useEffect(() => {
    if (enabled) void load()
  }, [load, enabled])

  const shown = tried && tried.video === video && tried.blur === blur ? items.map((b) => tried.items.find((t) => t.id === b.id) ?? b) : items

  const tryOn = async () => {
    if (!video) return
    setWorking('Trying them on')
    try {
      const got = await tryBackdrops(video, blur)
      setTried({ video, blur, items: got.items })
    } catch (err) {
      toast.error(String(err instanceof Error ? err.message : err))
    } finally {
      setWorking('')
    }
  }

  const make = async () => {
    stop.current = false
    setWorking(text.trim() ? 'Writing the rooms' : 'Thinking of rooms for this video')
    try {
      const got = await backdropIdeas({ video_path: video || undefined, text: text.trim(), count, vary, language })
      if (got.note) toast.info(got.note)
      let made = 0
      for (let i = 0; i < got.ideas.length && !stop.current; i++) {
        setWorking(`Painting ${i + 1} of ${got.ideas.length}: ${got.ideas[i].name}`)
        const last = i === got.ideas.length - 1
        const b = await paintBackdrop(got.ideas[i], last)
        setItems((list) => [...list.filter((x) => x.id !== b.id), b])
        made++
        if (made === 1) onChange(b.id)
      }
      setTried(null)
      await load()
      if (made) toast.success(`${made} background${made === 1 ? '' : 's'} added.`)
    } catch (err) {
      toast.error(String(err instanceof Error ? err.message : err))
      await load()
    } finally {
      setWorking('')
    }
  }

  const tile = (id: string, label: string, url: string | null, hint?: string) => (
    <button
      key={id}
      type="button"
      role="radio"
      aria-checked={value === id}
      onClick={() => onChange(id)}
      title={hint || label}
      className={`relative rounded-lg overflow-hidden border-2 aspect-[9/16] bg-ink-800 transition ${value === id ? 'border-signal-400 ring-2 ring-signal-400/40' : 'border-ink-700 hover:border-ink-500'}`}
    >
      {url ? <img src={url} alt={label} loading="lazy" className="absolute inset-0 w-full h-full object-cover" /> : <span className="absolute inset-0 grid place-items-center text-[10px] text-ink-400 px-1 text-center">{label}</span>}
      <span className="absolute bottom-0 inset-x-0 bg-black/60 text-[9px] text-ink-100 px-1 py-0.5 truncate">{label}</span>
    </button>
  )

  const blocked = busy || working !== ''
  const smallBtn = 'inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border border-ink-700 text-ink-300 hover:text-white hover:border-ink-500 disabled:opacity-40'

  const toggle = (
    <button type="button" role="switch" aria-checked={enabled} aria-label="Replace the background" onClick={() => onEnabled(!enabled)}
      className={`w-8 h-[18px] rounded-full shrink-0 relative transition ${enabled ? 'bg-signal-500' : 'bg-ink-700'}`}>
      <span className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white transition-all ${enabled ? 'left-[16px]' : 'left-[2px]'}`} />
    </button>
  )

  if (!enabled) {
    return (
      <div className="px-2 space-y-1">
        <div className="flex items-center gap-3">
          {toggle}
          <div className="text-xs text-ink-100 font-medium flex-1">BG Replace</div>
        </div>
        <div className="text-[10px] text-ink-500 leading-snug pl-11">Off: the room stays exactly as filmed and no background model runs.</div>
      </div>
    )
  }

  return (
    <div className="px-2 space-y-2">
      <div className="flex flex-wrap items-center gap-1.5">
        {toggle}
        <div className="text-xs text-ink-100 font-medium flex-1 min-w-[90px] ml-1.5">BG Replace</div>
        <button type="button" onClick={() => void tryOn()} disabled={!video || blocked || !ready || items.length === 0} title={video ? 'Shows you in front of every background, using a frame of the open video' : 'Open a video first'} className={smallBtn}>
          <Shirt className="w-3 h-3" /> Try on this video
        </button>
        <button type="button" onClick={() => setTuning(true)} disabled={!video || blocked || !ready} title={video ? 'Mark things to keep in front of the background, or to remove with the wall' : 'Open a video first'} className={smallBtn}>
          <SlidersHorizontal className="w-3 h-3" /> Tune what stays
        </button>
        <button type="button" onClick={() => setMaking((v) => !v)} disabled={busy} aria-expanded={making} className={smallBtn}>
          <Sparkles className="w-3 h-3" /> Make backgrounds
        </button>
      </div>
      {!ready && <div className="text-[10px] text-amber-400">The models that cut you out of the picture are not installed (AI Models, Subject tools).</div>}

      {making && (
        <div className="rounded-lg border border-ink-700 p-2 space-y-2">
          <textarea dir="auto" value={text} onChange={(e) => setText(e.target.value)} rows={2} aria-label="What the background should be"
            placeholder="Describe the background you want, in any language. Leave it empty and the AI proposes rooms that suit this video and what you chose before."
            className="w-full bg-ink-950 border border-ink-700 rounded-md px-2 py-1 text-[11px] text-ink-100 placeholder:text-ink-600 resize-none" />
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <label className="flex items-center gap-1.5 text-[10px] text-ink-400">How many
              <Select value={count} onChange={setCount} ariaLabel="How many" className="bg-ink-950 border border-ink-700 rounded px-1 py-0.5 text-[11px] text-ink-100"
                options={[1, 2, 3, 4, 5, 6].map((n) => ({ value: n, label: String(n) }))} />
            </label>
            {text.trim() && (
              <div className="flex items-center gap-1" role="radiogroup" aria-label="How they differ">
                <span className="text-[10px] text-ink-400 mr-0.5">They differ by</span>
                {([['seeds', 'chance only', 'The same words painted again: the same room, seen a little differently'], ['words', 'AI rewording', 'The AI model writes your description out as different rooms of that kind'], ['both', 'both', 'Reworded by the AI model and painted with different chance']] as [Vary, string, string][]).map(([id, label, hint]) => (
                  <button key={id} type="button" role="radio" aria-checked={vary === id} title={hint} onClick={() => setVary(id)}
                    className={`px-2 py-0.5 rounded text-[10px] border ${vary === id ? 'bg-signal-500/20 border-signal-400 text-white' : 'border-ink-700 text-ink-400 hover:text-white'}`}>{label}</button>
                ))}
              </div>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button type="button" onClick={() => void make()} disabled={blocked} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium bg-signal-500 text-white disabled:opacity-40">
              <Sparkles className="w-3 h-3" /> {text.trim() ? `Paint ${count}` : `Suggest ${count} for this video`}
            </button>
            {working.startsWith('Painting') && (
              <button type="button" onClick={() => { stop.current = true }} className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] border border-ink-700 text-ink-300 hover:text-white"><Square className="w-3 h-3" /> Stop after this one</button>
            )}
            <span className="text-[10px] text-ink-500">About 45 s each.</span>
          </div>
        </div>
      )}

      {working && <div className="flex items-center gap-1.5 text-[11px] text-signal-300" role="status"><Loader2 className="w-3 h-3 animate-spin" />{working}</div>}

      {!value && <div className="text-[10px] text-amber-300">Pick a background below, or turn BG Replace off. Until one is picked the room stays as filmed.</div>}
      <div className="grid grid-cols-4 sm:grid-cols-6 gap-1.5" role="radiogroup" aria-label="Background">
        {shown.map((b) => tile(b.id, b.name, b.url, b.scene))}
      </div>
      {ready && items.length === 0 && <div className="text-[10px] text-ink-500">No backgrounds yet: put pictures in the <code>backdrops</code> folder or use Make backgrounds.</div>}

      {value && (
        <div className="flex flex-wrap items-center gap-1" role="radiogroup" aria-label="How sharp the background is">
          <span className="text-[10px] text-ink-400 mr-1">Background focus</span>
          {FOCUS.map((f) => (
            <button key={f.id} type="button" role="radio" aria-checked={Math.abs(blur - f.id) < 0.05} onClick={() => onBlur(f.id)}
              className={`px-2 py-0.5 rounded text-[10px] border ${Math.abs(blur - f.id) < 0.05 ? 'bg-signal-500/20 border-signal-400 text-white' : 'border-ink-700 text-ink-400 hover:text-white'}`}>{f.label}</button>
          ))}
        </div>
      )}
      <div className="text-[10px] text-ink-500 leading-snug">
        Only the wall and what hangs on it are replaced. You, your chair, the table and what is on it stay, unless you mark them otherwise in Tune. It needs a camera that stands still, and adds about two and a half minutes per minute of video.
      </div>

      {tuning && video && <BgTuneModal video={video} backdrop={value} blur={blur} language={language} onClose={() => { setTuning(false); setTried(null) }} />}
    </div>
  )
}
