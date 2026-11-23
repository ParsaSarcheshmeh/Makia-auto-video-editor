import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, Eraser, Loader2, RotateCcw, Undo2, X } from 'lucide-react'
import { tuneBackdrop, type BackdropTune } from '../../lib/auto'
import { toast } from '../../lib/toast'

interface Props {
  video: string
  /** The background the result is shown over ("" shows it over a plain colour). */
  backdrop: string
  blur: number
  language: string
  onClose: () => void
}

/**
 * The tune window of BG Replace: say what stays in front of the new background and what goes with the wall.
 *
 * The picture is one frame of the video with the background already replaced. Three ways to correct it, all sent to the
 * server, which answers with the whole state (marks + a fresh picture), so the window never guesses:
 *   - click a thing: the server outlines what is under the pointer and keeps or removes it (the tool chosen above the picture)
 *   - drag a box around it: the same, limited to the box (for a thing a click outlines too widely)
 *   - describe it in words, in any language: "keep the painting, remove the blue box"
 * A drag shorter than 2% of the picture counts as a click. Holding "Show the original" shows the frame as filmed, to find
 * things that are already gone. Marks are stored per video on the server and used by the next Auto Edit of it.
 */
export const BgTuneModal: React.FC<Props> = ({ video, backdrop, blur, language, onClose }) => {
  const [state, setState] = useState<BackdropTune | null>(null)
  const [busy, setBusy] = useState<string>('Looking at the video (about a quarter of a minute)')
  const [mode, setMode] = useState<'keep' | 'remove'>('remove')
  const [text, setText] = useState('')
  const [original, setOriginal] = useState(false)
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const img = useRef<HTMLImageElement>(null)

  const step = useCallback(
    async (body: Omit<Parameters<typeof tuneBackdrop>[0], 'video_path' | 'backdrop' | 'blur'>, label: string) => {
      setBusy(label)
      try {
        const next = await tuneBackdrop({ video_path: video, backdrop, blur, language, ...body })
        setState(next)
        next.notes.forEach((n) => toast.info(n))
      } catch (err) {
        toast.error(String(err instanceof Error ? err.message : err))
        if (body.action === 'open') onClose()
      } finally {
        setBusy('')
      }
    },
    [video, backdrop, blur, language, onClose],
  )

  useEffect(() => {
    void step({ action: 'open' }, 'Looking at the video (about a quarter of a minute)')
  }, [step])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  /** Where the pointer is on the picture, 0..1 across and down. */
  const at = (e: React.PointerEvent) => {
    const r = img.current!.getBoundingClientRect()
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) }
  }

  const down = (e: React.PointerEvent) => {
    if (busy || !state) return
    const p = at(e)
    ;(e.target as Element).setPointerCapture(e.pointerId)
    setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y })
  }
  const move = (e: React.PointerEvent) => {
    if (!drag) return
    const p = at(e)
    setDrag({ ...drag, x1: p.x, y1: p.y })
  }
  const up = () => {
    if (!drag) return
    const d = drag
    setDrag(null)
    const wide = Math.abs(d.x1 - d.x0) > 0.02 || Math.abs(d.y1 - d.y0) > 0.02
    if (wide) void step({ action: 'box', mode, x: d.x0, y: d.y0, x2: d.x1, y2: d.y1 }, mode === 'keep' ? 'Keeping what is in the box' : 'Removing what is in the box')
    else void step({ action: 'click', mode, x: d.x0, y: d.y0 }, mode === 'keep' ? 'Keeping it' : 'Removing it')
  }

  const describe = () => {
    if (!text.trim()) return
    void step({ action: 'text', text }, 'Finding what you described (up to half a minute)').then(() => setText(''))
  }

  const toolCls = (on: boolean, tone: string) => `inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition ${on ? tone : 'border-ink-700 text-ink-400 hover:text-white'}`

  // Drawn straight under <body>: the panel this is opened from blurs what is behind it, and a blurred box becomes the frame of
  // reference for `fixed` children, which would pin the window to that panel instead of the screen.
  return createPortal(
    <div className="fixed inset-0 z-[70] flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-3" role="dialog" aria-modal="true" aria-label="Tune what stays in front of the background" onClick={onClose}>
      <div className="glass modal-pop rounded-2xl w-full max-w-4xl max-h-[94vh] flex flex-col md:flex-row gap-4 p-4 overflow-auto" onClick={(e) => e.stopPropagation()}>
        <div className="relative shrink-0 mx-auto select-none" style={{ touchAction: 'none' }}>
          {state ? (
            <img
              ref={img}
              src={original ? state.frame : state.preview}
              alt="A frame of your video with the background replaced"
              draggable={false}
              onPointerDown={down}
              onPointerMove={move}
              onPointerUp={up}
              onPointerCancel={() => setDrag(null)}
              className={`block max-h-[80vh] w-auto rounded-xl border border-ink-700 ${busy ? 'opacity-60' : 'cursor-crosshair'}`}
            />
          ) : (
            <div className="w-[300px] h-[533px] rounded-xl border border-ink-700 bg-ink-900" />
          )}
          {drag && (Math.abs(drag.x1 - drag.x0) > 0.02 || Math.abs(drag.y1 - drag.y0) > 0.02) && (
            <div
              className={`absolute border-2 pointer-events-none rounded ${mode === 'keep' ? 'border-emerald-400 bg-emerald-400/15' : 'border-rose-400 bg-rose-400/15'}`}
              style={{ left: `${Math.min(drag.x0, drag.x1) * 100}%`, top: `${Math.min(drag.y0, drag.y1) * 100}%`, width: `${Math.abs(drag.x1 - drag.x0) * 100}%`, height: `${Math.abs(drag.y1 - drag.y0) * 100}%` }}
            />
          )}
          {busy && (
            <div className="absolute inset-0 grid place-items-center pointer-events-none">
              <div className="flex items-center gap-2 bg-black/80 text-ink-100 text-xs rounded-lg px-3 py-2"><Loader2 className="w-4 h-4 animate-spin" />{busy}</div>
            </div>
          )}
        </div>

        <div className="flex-1 min-w-[240px] flex flex-col gap-3">
          <div className="flex items-start gap-2">
            <div className="flex-1">
              <div className="text-sm font-semibold text-white">Tune what stays</div>
              <div className="text-[11px] text-ink-400 leading-snug">Choose a tool, then click a thing in the picture or drag a box around it. Or describe it below.</div>
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="p-1 rounded-md text-ink-400 hover:text-white hover:bg-white/10"><X className="w-4 h-4" /></button>
          </div>

          <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="What a click does">
            <button type="button" role="radio" aria-checked={mode === 'keep'} onClick={() => setMode('keep')} className={toolCls(mode === 'keep', 'bg-emerald-500/20 border-emerald-400 text-white')}><Check className="w-3.5 h-3.5" /> Keep this</button>
            <button type="button" role="radio" aria-checked={mode === 'remove'} onClick={() => setMode('remove')} className={toolCls(mode === 'remove', 'bg-rose-500/20 border-rose-400 text-white')}><Eraser className="w-3.5 h-3.5" /> Remove this</button>
          </div>

          <div>
            <label htmlFor="bg-describe" className="block text-[11px] text-ink-400 mb-1">Or say it in your own words</label>
            <textarea id="bg-describe" dir="auto" rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Keep the painting on the wall, remove the blue box"
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); describe() } }}
              className="w-full bg-ink-950 border border-ink-700 rounded-lg px-2.5 py-1.5 text-xs text-ink-100 placeholder:text-ink-600 resize-none" />
            <button type="button" onClick={describe} disabled={!!busy || !text.trim()} className="mt-1 px-3 py-1.5 rounded-lg text-xs font-medium bg-signal-500 text-white disabled:opacity-40">Do it</button>
          </div>

          <div className="flex-1 min-h-[60px]">
            <div className="text-[11px] text-ink-400 mb-1">Your marks{state?.marks.length ? ` (${state.marks.length})` : ''}</div>
            {state && state.marks.length === 0 && <div className="text-[11px] text-ink-600">None yet. The picture shows what the AI decided by itself.</div>}
            <ul className="space-y-1 max-h-40 overflow-auto">
              {state?.marks.map((m, i) => (
                <li key={i} className="flex items-center gap-2 text-[11px] text-ink-200">
                  <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${m.mode === 'keep' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}`}>{m.mode === 'keep' ? 'keep' : 'remove'}</span>
                  <span className="truncate">{m.label === 'clicked' ? 'a thing you clicked' : m.label === 'boxed' ? 'what you boxed' : m.label}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="flex flex-wrap gap-2">
            <button type="button" disabled={!!busy || !state?.marks.length} onClick={() => void step({ action: 'undo' }, 'Undoing')} className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs border border-ink-700 text-ink-300 hover:text-white disabled:opacity-40"><Undo2 className="w-3.5 h-3.5" /> Undo</button>
            <button type="button" disabled={!!busy || !state?.marks.length} onClick={() => void step({ action: 'reset' }, 'Starting over')} className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs border border-ink-700 text-ink-300 hover:text-white disabled:opacity-40"><RotateCcw className="w-3.5 h-3.5" /> Start over</button>
            <button type="button" disabled={!state} onPointerDown={() => setOriginal(true)} onPointerUp={() => setOriginal(false)} onPointerLeave={() => setOriginal(false)}
              onKeyDown={(e) => e.key === ' ' && setOriginal(true)} onKeyUp={() => setOriginal(false)}
              className="px-2.5 py-1.5 rounded-lg text-xs border border-ink-700 text-ink-300 hover:text-white disabled:opacity-40">Hold to see the original</button>
            <button type="button" onClick={onClose} className="ml-auto px-4 py-1.5 rounded-lg text-xs font-medium bg-signal-500 text-white">Done</button>
          </div>
        </div>
      </div>
    </div>,
    document.body,
  )
}
