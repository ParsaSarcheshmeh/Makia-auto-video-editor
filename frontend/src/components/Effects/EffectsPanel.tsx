import React, { useEffect, useState } from 'react'
import { Palette, SlidersHorizontal, Wand2, Clapperboard, RefreshCw, RotateCcw, ZoomIn, Plus, Trash2 } from 'lucide-react'
import type { EditAdjust, EditState } from '../../types'
import { DEFAULT_ADJUST } from '../../types'
import { useEffectsCatalog } from '../../lib/catalog'
import { fmtTime } from '../../lib/timing'
import { Chip, PanelShell, Section, Slider } from '../ui'

interface EffectsPanelProps {
  edit: EditState
  onEditPatch: (patch: Partial<EditState>) => void
  /** Grab the current video frame as a small data URL (for look thumbnails). */
  grabFrame: () => string | null
  videoKey: string | null
  currentTime: number
  /** Extra sections shown after the built-in ones (custom and AI effects). */
  children?: React.ReactNode
}

const pct = (v: number) => `${Math.round(v * 100)}%`
const signed = (v: number, scale = 100) => `${v >= 0 ? '+' : ''}${Math.round(v * scale)}`

/**
 * Looks (one-tap grades), fine colour adjustments, stylised effects and
 * transitions. Every control writes into EditState; the player shows a CSS
 * approximation and the export renders the real ffmpeg filters.
 */
export const EffectsPanel: React.FC<EffectsPanelProps> = ({ edit, onEditPatch, grabFrame, videoKey, currentTime, children }) => {
  const catalog = useEffectsCatalog()
  const [thumb, setThumb] = useState<string | null>(null)
  const [lookGroup, setLookGroup] = useState<string>('All')

  // Refresh the look thumbnails whenever a different clip is loaded; the
  // first frame may still be decoding, so retry a few times until it exists.
  useEffect(() => {
    let tries = 0
    let timer = 0
    const attempt = () => {
      const img = grabFrame()
      if (img) setThumb(img)
      else if (tries++ < 10) timer = window.setTimeout(attempt, 500)
    }
    timer = window.setTimeout(attempt, 300)
    return () => window.clearTimeout(timer)
    // grabFrame reads a ref; re-run only per clip.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [videoKey])

  const f = edit.filters
  const a = edit.adjust
  const patchFilters = (key: keyof EditState['filters'], v: number) => onEditPatch({ filters: { ...f, [key]: v } })
  const patchAdjust = (key: keyof EditAdjust, v: number) => onEditPatch({ adjust: { ...a, [key]: v } })
  const setEffect = (id: string, v: number) => {
    const next = { ...edit.effects }
    if (v <= 0.001) delete next[id]
    else next[id] = v
    onEditPatch({ effects: next })
  }

  const looks = catalog?.looks ?? []
  const groups = ['All', ...Array.from(new Set(looks.map((l) => l.group)))]
  const shownLooks = lookGroup === 'All' ? looks : looks.filter((l) => l.group === lookGroup)
  const effects = catalog?.video_effects ?? []
  const effectGroups = Array.from(new Set(effects.map((e) => e.group)))
  const activeFx = Object.keys(edit.effects).length

  return (
    <PanelShell>
      <Section
        icon={<Palette className="w-4 h-4" />}
        title="Looks"
        accent="text-pink-400"
        right={
          <button onClick={() => setThumb(grabFrame())} className="text-ink-500 hover:text-white" title="Refresh previews from the current frame">
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        }
      >
        <div className="flex flex-wrap gap-1 mt-2">
          {groups.map((g) => (
            <Chip key={g} active={lookGroup === g} onClick={() => setLookGroup(g)}>
              {g}
            </Chip>
          ))}
        </div>
        <div className="grid grid-cols-3 gap-1.5 mt-2">
          {shownLooks.map((look) => {
            const active = edit.look === look.id
            return (
              <button
                key={look.id}
                onClick={() => onEditPatch({ look: look.id })}
                className={`rounded-lg overflow-hidden border text-left transition ${
                  active ? 'border-pink-400 ring-2 ring-pink-500/40' : 'border-ink-800 hover:border-ink-600'
                }`}
              >
                <div
                  className="h-14 bg-gradient-to-br from-sky-700 via-amber-500 to-rose-600 bg-cover bg-center"
                  style={{ backgroundImage: thumb ? `url(${thumb})` : undefined, filter: look.css || undefined }}
                />
                <div className={`px-1 py-0.5 text-[9px] truncate ${active ? 'bg-signal-600 text-white' : 'bg-ink-900 text-ink-300'}`}>
                  {look.name}
                </div>
              </button>
            )
          })}
        </div>
        {edit.look !== 'none' && (
          <Slider
            label="Look strength"
            value={pct(edit.lookStrength)}
            min={0}
            max={1}
            step={0.05}
            v={edit.lookStrength}
            onChange={(v) => onEditPatch({ lookStrength: v })}
            accent="fuchsia"
          />
        )}
      </Section>

      <Section
        icon={<SlidersHorizontal className="w-4 h-4" />}
        title="Adjust"
        accent="text-violet-400"
        right={
          <button
            onClick={() =>
              onEditPatch({
                adjust: { ...DEFAULT_ADJUST },
                filters: { brightness: 0, contrast: 1, saturation: 1, blur: 0, grayscale: 0, vignette: 0 },
              })
            }
            className="text-ink-500 hover:text-white"
            title="Reset all adjustments"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        }
      >
        <Slider label="Brightness" value={signed(f.brightness)} min={-0.5} max={0.5} step={0.01} v={f.brightness} onChange={(v) => patchFilters('brightness', v)} accent="violet" onReset={() => patchFilters('brightness', 0)} />
        <Slider label="Contrast" value={f.contrast.toFixed(2)} min={0.5} max={2} step={0.01} v={f.contrast} onChange={(v) => patchFilters('contrast', v)} accent="violet" onReset={() => patchFilters('contrast', 1)} />
        <Slider label="Saturation" value={f.saturation.toFixed(2)} min={0} max={2.5} step={0.01} v={f.saturation} onChange={(v) => patchFilters('saturation', v)} accent="violet" onReset={() => patchFilters('saturation', 1)} />
        <Slider label="Vibrance" value={signed(a.vibrance)} min={-1} max={1} step={0.02} v={a.vibrance} onChange={(v) => patchAdjust('vibrance', v)} accent="violet" onReset={() => patchAdjust('vibrance', 0)} />
        <Slider label="Temperature (cool ↔ warm)" value={signed(a.temperature)} min={-1} max={1} step={0.02} v={a.temperature} onChange={(v) => patchAdjust('temperature', v)} accent="amber" onReset={() => patchAdjust('temperature', 0)} />
        <Slider label="Tint (green ↔ magenta)" value={signed(a.tint)} min={-1} max={1} step={0.02} v={a.tint} onChange={(v) => patchAdjust('tint', v)} accent="fuchsia" onReset={() => patchAdjust('tint', 0)} />
        <Slider label="Hue shift" value={`${Math.round(a.hue)}°`} min={-180} max={180} step={1} v={a.hue} onChange={(v) => patchAdjust('hue', v)} accent="violet" onReset={() => patchAdjust('hue', 0)} />
        <Slider label="Highlights" value={signed(a.highlights)} min={-1} max={1} step={0.02} v={a.highlights} onChange={(v) => patchAdjust('highlights', v)} accent="violet" onReset={() => patchAdjust('highlights', 0)} />
        <Slider label="Shadows" value={signed(a.shadows)} min={-1} max={1} step={0.02} v={a.shadows} onChange={(v) => patchAdjust('shadows', v)} accent="violet" onReset={() => patchAdjust('shadows', 0)} />
        <Slider label="Gamma" value={a.gamma.toFixed(2)} min={0.5} max={2} step={0.01} v={a.gamma} onChange={(v) => patchAdjust('gamma', v)} accent="violet" onReset={() => patchAdjust('gamma', 1)} />
        <Slider label="Fade (matte)" value={pct(a.fade)} min={0} max={1} step={0.02} v={a.fade} onChange={(v) => patchAdjust('fade', v)} accent="violet" onReset={() => patchAdjust('fade', 0)} />
        <Slider label="Sharpen" value={pct(a.sharpen)} min={0} max={1} step={0.02} v={a.sharpen} onChange={(v) => patchAdjust('sharpen', v)} accent="violet" onReset={() => patchAdjust('sharpen', 0)} />
        <Slider label="Blur" value={`${f.blur.toFixed(0)}px`} min={0} max={20} step={1} v={f.blur} onChange={(v) => patchFilters('blur', v)} accent="violet" onReset={() => patchFilters('blur', 0)} />
        <Slider label="Black & white" value={pct(f.grayscale)} min={0} max={1} step={0.01} v={f.grayscale} onChange={(v) => patchFilters('grayscale', v)} accent="violet" onReset={() => patchFilters('grayscale', 0)} />
        <Slider label="Vignette" value={pct(f.vignette)} min={0} max={1} step={0.01} v={f.vignette} onChange={(v) => patchFilters('vignette', v)} accent="violet" onReset={() => patchFilters('vignette', 0)} />
      </Section>

      <Section
        icon={<Wand2 className="w-4 h-4" />}
        title="Effects"
        accent="text-cyan-400"
        right={
          activeFx > 0 ? (
            <button onClick={() => onEditPatch({ effects: {} })} className="text-[10px] text-ink-500 hover:text-white font-normal">
              clear {activeFx}
            </button>
          ) : undefined
        }
      >
        {effectGroups.map((g) => (
          <div key={g} className="mt-2">
            <p className="eyebrow mb-1">{g}</p>
            <div className="grid grid-cols-2 gap-1.5">
              {effects
                .filter((e) => e.group === g)
                .map((e) => {
                  const v = edit.effects[e.id] ?? 0
                  return (
                    <div
                      key={e.id}
                      className={`rounded-lg border px-2 py-1.5 transition ${v > 0 ? 'border-cyan-500/60 bg-cyan-500/10' : 'border-ink-800'}`}
                    >
                      <button onClick={() => setEffect(e.id, v > 0 ? 0 : 0.6)} className="w-full text-left text-[11px] font-semibold text-ink-200 flex justify-between">
                        {e.name}
                        <span className="text-[9px] font-mono text-cyan-300">{v > 0 ? pct(v) : 'off'}</span>
                      </button>
                      {v > 0 && (
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={v}
                          onChange={(ev) => setEffect(e.id, parseFloat(ev.target.value))}
                          className="w-full accent-cyan-500"
                        />
                      )}
                    </div>
                  )
                })}
            </div>
          </div>
        ))}
        <p className="text-[10px] text-ink-500 mt-2">Motion effects (zoom, shake) and textures render fully in the export.</p>
      </Section>

      <Section icon={<ZoomIn className="w-4 h-4" />} title="Zoom moments" accent="text-teal-300">
        <button
          onClick={() => onEditPatch({ zooms: [...edit.zooms, { start: currentTime, end: currentTime + 2, amount: 0.5 }] })}
          className="mt-2 w-full py-1.5 rounded-lg bg-teal-500/15 border border-teal-500/40 text-[11px] font-semibold text-teal-200 hover:bg-signal-500/25 flex items-center justify-center gap-1"
        >
          <Plus className="w-3.5 h-3.5" /> Punch-in zoom at playhead
        </button>
        <div className="mt-2 space-y-1.5">
          {edit.zooms.map((z, i) => (
            <div key={i} className="rounded-lg border border-ink-800 px-2 py-1">
              <div className="flex items-center gap-2 text-[10px]">
                <span className="font-mono text-teal-300">
                  {fmtTime(z.start)} → {fmtTime(z.end)}
                </span>
                <span className="flex-1" />
                <button onClick={() => onEditPatch({ zooms: edit.zooms.filter((_, j) => j !== i) })} className="text-ink-500 hover:text-rose-400">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <Slider label="Length" value={`${(z.end - z.start).toFixed(1)}s`} min={0.4} max={10} step={0.1} v={z.end - z.start} onChange={(v) => onEditPatch({ zooms: edit.zooms.map((x, j) => (j === i ? { ...x, end: x.start + v } : x)) })} accent="cyan" />
                <Slider label="Amount" value={`+${Math.round(5 + z.amount * 40)}%`} min={0} max={1} step={0.05} v={z.amount} onChange={(v) => onEditPatch({ zooms: edit.zooms.map((x, j) => (j === i ? { ...x, amount: v } : x)) })} accent="cyan" />
              </div>
            </div>
          ))}
          {edit.zooms.length === 0 && <p className="text-[10px] text-ink-500">Zoom in on a punchline or key moment — or let Analyze add them.</p>}
        </div>
      </Section>

      <Section icon={<Clapperboard className="w-4 h-4" />} title="Transitions" accent="text-amber-400">
        <p className="text-[11px] text-ink-400 mt-2">At every cut</p>
        <div className="flex flex-wrap gap-1 mt-1">
          {(catalog?.transitions ?? []).map((t) => (
            <Chip key={t.id} active={edit.transition === t.id} onClick={() => onEditPatch({ transition: t.id })}>
              {t.name}
            </Chip>
          ))}
        </div>
        {edit.cuts.length === 0 && edit.transition !== 'none' && (
          <p className="text-[10px] text-amber-300/80 mt-1">Add cuts (Edit tab or Analyze → remove silences) to see them.</p>
        )}
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Fade in from black" value={`${edit.vfadeIn.toFixed(1)}s`} min={0} max={5} step={0.1} v={edit.vfadeIn} onChange={(v) => onEditPatch({ vfadeIn: v })} accent="amber" />
          <Slider label="Fade out to black" value={`${edit.vfadeOut.toFixed(1)}s`} min={0} max={5} step={0.1} v={edit.vfadeOut} onChange={(v) => onEditPatch({ vfadeOut: v })} accent="amber" />
        </div>
      </Section>
      {children}
    </PanelShell>
  )
}
