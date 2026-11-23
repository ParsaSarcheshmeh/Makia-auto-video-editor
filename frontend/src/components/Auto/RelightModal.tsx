import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Loader2, RotateCcw, Wand2, X } from 'lucide-react'
import { NEUTRAL_LIGHT, relightPreview, type Light } from '../../lib/auto'
import { toast } from '../../lib/toast'

interface Props {
  video: string
  /** The background the frame is shown over ("" for the room as filmed): the light is laid on top of it, as in the finished video. */
  backdrop: string
  blur: number
  /** The settings to start from (the job's own, when it has some). */
  initial: Partial<Light>
  /** Start by letting the server choose (the section was on "Automatic"). */
  startAuto: boolean
  onSave: (light: Light) => void
  onClose: () => void
}

const TINTS = ['#FFFFFF', '#FFD9A8', '#FFB45E', '#A9CCFF', '#6FA5FF', '#FF8FB8', '#7FE0C8']
/** The pad covers light from 120 degrees left to 120 degrees right, and from 60 degrees below eye level to 85 above. */
const AZ = 120
const HI = 85
const LO = -60

const Range: React.FC<{ label: string; hint?: string; value: number; min: number; max: number; onChange: (v: number) => void }> = ({ label, hint, value, min, max, onChange }) => (
  <label className="block" title={hint}>
    <span className="flex justify-between text-[11px] text-ink-400"><span>{label}</span><span className="tabular-nums text-ink-500">{value.toFixed(2)}</span></span>
    <input type="range" min={min} max={max} step={0.01} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-signal-400" />
  </label>
)

const Tint: React.FC<{ label: string; value: string; onChange: (v: string) => void }> = ({ label, value, onChange }) => (
  <div>
    <div className="text-[11px] text-ink-400 mb-1">{label}</div>
    <div className="flex items-center gap-1.5">
      {TINTS.map((c) => (
        <button key={c} type="button" aria-label={`${label} ${c}`} aria-pressed={value.toUpperCase() === c} onClick={() => onChange(c)}
          className={`w-5 h-5 rounded-full border-2 ${value.toUpperCase() === c ? 'border-white' : 'border-ink-600'}`} style={{ background: c }} />
      ))}
      <input type="color" value={value} onChange={(e) => onChange(e.target.value.toUpperCase())} aria-label={`${label}: any colour`} className="w-6 h-6 bg-transparent border-0 p-0 cursor-pointer" />
    </div>
  </div>
)

/**
 * The Relight window: one frame of the video, and the light on it.
 *
 * The round pad places the key light: drag the dot left or right for the side it comes from, up or down for how high it is
 * (the middle is the camera's own position, slightly above eye level). Every change is sent to the server a third of a second
 * after the last one, and the picture is replaced by the frame lit that way; nothing is simulated in the browser, so what is
 * seen is what the finished video gets. "Let the AI choose" measures the video and moves the controls to what it picked,
 * listing its reasons; they stay ordinary settings to push further.
 */
export const RelightModal: React.FC<Props> = ({ video, backdrop, blur, initial, startAuto, onSave, onClose }) => {
  const [light, setLight] = useState<Light>({ ...NEUTRAL_LIGHT, ...initial })
  const [shot, setShot] = useState<{ preview: string; before: string } | null>(null)
  const [reasons, setReasons] = useState<string[]>([])
  const [busy, setBusy] = useState('Looking at the video (about a quarter of a minute)')
  const [before, setBefore] = useState(false)
  const pad = useRef<HTMLDivElement>(null)
  const turn = useRef(0)          // only the answer to the newest request is shown

  const ask = useCallback(
    async (mode: 'auto' | 'custom', next: Light, label: string) => {
      const mine = ++turn.current
      setBusy(label)
      try {
        const got = await relightPreview({ video_path: video, mode, light: next, backdrop, blur })
        if (mine !== turn.current) return
        setShot({ preview: got.preview, before: got.before })
        if (mode === 'auto') {
          setLight(got.light)
          setReasons(got.reasons)
        }
      } catch (err) {
        if (mine !== turn.current) return
        toast.error(String(err instanceof Error ? err.message : err))
        if (!shot) onClose()
      } finally {
        if (mine === turn.current) setBusy('')
      }
    },
    // `shot` is only read to decide whether a first failure closes the window
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [video, backdrop, blur, onClose],
  )

  useEffect(() => {
    void ask(startAuto ? 'auto' : 'custom', { ...NEUTRAL_LIGHT, ...initial }, 'Looking at the video (about a quarter of a minute)')
    // once, when the window opens
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const timer = useRef<number | undefined>(undefined)
  const change = (patch: Partial<Light>) => {
    const next = { ...light, ...patch }
    setLight(next)
    setReasons([])
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => void ask('custom', next, 'Lighting'), 330)
  }

  const fromPad = (e: React.PointerEvent) => {
    const r = pad.current!.getBoundingClientRect()
    const x = Math.min(1, Math.max(-1, ((e.clientX - r.left) / r.width) * 2 - 1))
    const y = Math.min(1, Math.max(-1, ((e.clientY - r.top) / r.height) * 2 - 1))
    change({ azimuth: Math.round(x * AZ), height: Math.round(y < 0 ? -y * HI : y * LO), key: light.key < 0.05 ? 0.5 : light.key })
  }
  const dotX = 50 + (light.azimuth / AZ) * 50
  const dotY = 50 - (light.height >= 0 ? light.height / HI : -light.height / LO) * 50

  return createPortal(
    <div className="fixed inset-0 z-[70] flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-3" role="dialog" aria-modal="true" aria-label="Relight" onClick={onClose}>
      <div className="glass modal-pop rounded-2xl w-full max-w-4xl max-h-[94vh] flex flex-col md:flex-row gap-4 p-4 overflow-auto" onClick={(e) => e.stopPropagation()}>
        <div className="relative shrink-0 mx-auto select-none">
          {shot ? <img src={before ? shot.before : shot.preview} alt="A frame of your video with the new light" draggable={false} className={`block max-h-[80vh] w-auto rounded-xl border border-ink-700 ${busy ? 'opacity-80' : ''}`} />
            : <div className="w-[300px] h-[533px] rounded-xl border border-ink-700 bg-ink-900" />}
          {busy && <div className="absolute top-2 left-2 flex items-center gap-2 bg-black/80 text-ink-100 text-[11px] rounded-lg px-2.5 py-1.5"><Loader2 className="w-3.5 h-3.5 animate-spin" />{busy}</div>}
        </div>

        <div className="flex-1 min-w-[260px] flex flex-col gap-3">
          <div className="flex items-start gap-2">
            <div className="flex-1">
              <div className="text-sm font-semibold text-white">Relight</div>
              <div className="text-[11px] text-ink-400 leading-snug">Drag the dot to move the light. The picture shows the real result.</div>
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="p-1 rounded-md text-ink-400 hover:text-white hover:bg-white/10"><X className="w-4 h-4" /></button>
          </div>

          <div className="flex gap-3">
            <div ref={pad} role="slider" tabIndex={0} aria-label="Where the key light comes from" aria-valuetext={`${light.azimuth} degrees to the side, ${light.height} degrees up`}
              onPointerDown={(e) => { (e.target as Element).setPointerCapture(e.pointerId); fromPad(e) }}
              onPointerMove={(e) => e.buttons === 1 && fromPad(e)}
              onKeyDown={(e) => {
                const d = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key]
                if (d) { e.preventDefault(); change({ azimuth: Math.max(-AZ, Math.min(AZ, light.azimuth + d[0])), height: Math.max(LO, Math.min(HI, light.height + d[1])) }) }
              }}
              className="relative w-32 h-32 shrink-0 rounded-full border border-ink-600 bg-[radial-gradient(circle,#2a2d3c_0%,#14151c_70%)] cursor-crosshair touch-none">
              <span className="absolute left-1/2 top-1/2 w-1.5 h-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink-500" />
              <span className="absolute w-4 h-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow" style={{ left: `${dotX}%`, top: `${dotY}%`, background: light.key_colour }} />
              <span className="absolute inset-x-0 -bottom-4 text-center text-[9px] text-ink-500">left · camera · right</span>
            </div>
            <div className="flex-1 space-y-2">
              <Range label="Key light" hint="The main light: it brightens what faces it and dims what faces away" value={light.key} min={0} max={1.5} onChange={(v) => change({ key: v })} />
              <Tint label="Its colour" value={light.key_colour} onChange={(v) => change({ key_colour: v })} />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-2 pt-2">
            <Range label="Edge light from behind" hint="A coloured edge on the side away from the key: separates you from the background" value={light.rim} min={0} max={1.5} onChange={(v) => change({ rim: v })} />
            <Tint label="Its colour" value={light.rim_colour} onChange={(v) => change({ rim_colour: v })} />
            <Range label="Soften harsh shadows" hint="Evens out deep shadows on the face without flattening its detail" value={light.shadows} min={0} max={1} onChange={(v) => change({ shadows: v })} />
            <Range label="Brightness" hint="Exposure of you only, in stops: +1 is twice the light" value={light.exposure} min={-1} max={1} onChange={(v) => change({ exposure: v })} />
            <Range label="Cooler / warmer" hint="Colour of the light on you: left is bluer, right is more orange" value={light.warmth} min={-1} max={1} onChange={(v) => change({ warmth: v })} />
            <Range label="Background darker / brighter" hint="Everything that is not you" value={light.background} min={-1} max={1} onChange={(v) => change({ background: v })} />
          </div>

          {reasons.length > 0 && (
            <ul className="text-[11px] text-ink-400 list-disc pl-4 space-y-0.5">
              {reasons.map((r) => <li key={r}>{r}</li>)}
            </ul>
          )}

          <div className="flex flex-wrap gap-2 mt-auto pt-1">
            <button type="button" disabled={!!busy} onClick={() => void ask('auto', light, 'Measuring the light')} className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs border border-signal-400/60 text-signal-200 hover:text-white disabled:opacity-40"><Wand2 className="w-3.5 h-3.5" /> Let the AI choose</button>
            <button type="button" onClick={() => change({ ...NEUTRAL_LIGHT })} className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs border border-ink-700 text-ink-300 hover:text-white"><RotateCcw className="w-3.5 h-3.5" /> No light</button>
            <button type="button" disabled={!shot} onPointerDown={() => setBefore(true)} onPointerUp={() => setBefore(false)} onPointerLeave={() => setBefore(false)}
              className="px-2.5 py-1.5 rounded-lg text-xs border border-ink-700 text-ink-300 hover:text-white disabled:opacity-40">Hold to see it unlit</button>
            <button type="button" onClick={() => { onSave(light); onClose() }} className="ml-auto px-4 py-1.5 rounded-lg text-xs font-medium bg-signal-500 text-white">Use this light</button>
          </div>
        </div>
      </div>
    </div>,
    document.body,
  )
}
