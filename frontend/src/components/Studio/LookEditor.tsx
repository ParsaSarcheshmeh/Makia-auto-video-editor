import React, { useEffect, useMemo, useState } from 'react'
import { Heart, Loader2, Paintbrush, RotateCcw, Sparkles, Trash2, Wand2 } from 'lucide-react'
import { sameLook } from '../../lib/captions'
import { deleteSavedLook, getSavedLooks, previewLook, saveLook, useManualTask } from '../../lib/manual'
import type { LookResult, LookVariant, SavedLook } from '../../lib/manual'
import { toast } from '../../lib/toast'
import type { Caption, CaptionLook, SubtitlePreset } from '../../types'
import { Badge, inputCls, selectCls } from '../AI/aiUi'
import { Select } from '../Select'
import { Slider, Toggle, btn } from '../ui'
import type { StudioCtx } from './types'
import { Block, ColorField, Seg, TaskLine } from './ui'

type Scope = 'this' | 'from' | 'all'

const EXAMPLES = ['neon pink glow on a dark panel', 'bold yellow with a thick black outline', 'clean white text on a soft dark panel with a thin gold border', 'کادر قرمز با نوشته سفید و سایه', 'calm, small, cinematic']
const ANIMATIONS: Record<string, string> = {
  shifting_box: 'Pill follows the voice', bouncy_pop: 'Bouncy pop', karaoke_fill: 'Karaoke fill', hormozi_flash: 'Flash', mrbeast: 'Explosive pop', ali_abdaal: 'Soft glass',
  neon_glow: 'Neon pulse', underline: 'Underline', typewriter: 'Typewriter', tilt_3d: '3D tilt', cinematic: 'Cinematic fade', pastel: 'Pastel', comic: 'Comic', glow_wave: 'Glow wave', single_word: 'One word at a time',
}
const FONTS = ['Vazirmatn', 'Lalezar', 'Anton', 'Bebas Neue', 'Montserrat']
/** The style fields a ready-made style copies onto a subtitle (its position and line length stay as they are). */
const STYLE_KEYS: (keyof SubtitlePreset)[] = [
  'font_family', 'font_weight', 'font_size', 'important_font_family', 'important_font_weight', 'important_font_size', 'text_transform', 'primary_color', 'active_color', 'important_color',
  'outline_width', 'outline_color', 'shadow_size', 'shadow_color', 'glow_color', 'box_enabled', 'box_color', 'box_active_text_color', 'box_important_color', 'box_opacity',
  'box_corner_radius', 'box_padding_x', 'box_padding_y', 'animation_type', 'pop_scale', 'pop_duration',
]

const withoutLook = (c: Caption): Caption => {
  const copy = { ...c }
  delete copy.look
  return copy
}

const readLabel = (r: { waiting: number; spoken: number }) => {
  const worst = Math.min(r.waiting, r.spoken)
  return worst >= 4.5 ? { text: 'Easy to read', tone: 'emerald' as const } : worst >= 3 ? { text: 'Readable', tone: 'amber' as const } : { text: 'Hard to read', tone: 'rose' as const }
}

/** Give one subtitle (or many) its own look: describe it, pick a ready one, or tune it by hand. */
export const LookEditor: React.FC<{ ctx: StudioCtx; cap: Caption }> = ({ ctx, cap }) => {
  const [description, setDescription] = useState('')
  const [scope, setScope] = useState<Scope>('this')
  const [saved, setSaved] = useState<SavedLook[]>([])
  const [fine, setFine] = useState(false)
  const [outcome, setOutcome] = useState<{ capId: string; description: string; res: LookResult } | null>(null)
  const [preview, setPreview] = useState({ url: '', busy: false })
  const task = useManualTask<LookResult>()
  const full: SubtitlePreset = useMemo(() => ({ ...ctx.preset, ...(cap.look || {}) }), [ctx.preset, cap.look])
  const own = !!cap.look && Object.keys(cap.look).length > 0
  const inside = ctx.currentTime >= cap.start && ctx.currentTime <= cap.end

  useEffect(() => {
    getSavedLooks().then(setSaved).catch(() => undefined)
  }, [])

  const apply = (look: CaptionLook, to: Scope = scope) => {
    ctx.setCaptions((cs) => {
      const first = cs.findIndex((c) => c.id === cap.id)
      return cs.map((c, i) => (c.id === cap.id || to === 'all' || (to === 'from' && i >= first) ? { ...c, look: { ...look } } : c))
    })
    toast.success(to === 'this' ? 'Look applied to this subtitle' : to === 'from' ? 'Look applied from here to the end' : 'Look applied to every subtitle')
  }
  const patch = (changes: CaptionLook) =>
    ctx.setCaptions((cs) => cs.map((c) => (c.id === cap.id ? { ...c, look: { ...(c.look || {}), ...changes } } : c)), { coalesce: true })
  const reset = (to: Scope = 'this') =>
    ctx.setCaptions((cs) => {
      const first = cs.findIndex((c) => c.id === cap.id)
      return cs.map((c, i) => (c.id === cap.id || to === 'all' || (to === 'from' && i >= first) ? withoutLook(c) : c))
    })

  const design = async () => {
    if (!ctx.videoPath || !description.trim()) return
    const res = await task.run('/api/manual/look/design', {
      video_path: ctx.videoPath, caption: cap, preset: ctx.preset, description, at: inside ? ctx.currentTime : undefined, language: ctx.language,
    })
    if (res) setOutcome({ capId: cap.id, description, res })
  }

  const readyStyle = (id: string) => {
    const p = ctx.presets.find((x) => x.id === id)
    if (!p) return
    const look: Record<string, unknown> = { plate_enabled: false, accent_enabled: false, glow_strength: 0 }
    for (const k of STYLE_KEYS) if (p[k] !== undefined) look[k] = p[k]
    apply(look as CaptionLook)
  }

  const keep = async (v: LookVariant) => {
    const name = window.prompt('Name this look', v.name)
    if (!name) return
    try {
      await saveLook(name, v.look)
      setSaved(await getSavedLooks())
      toast.success('Saved to your looks')
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not save')
    }
  }
  const forget = async (id: string) => {
    try {
      await deleteSavedLook(id)
      setSaved((s) => s.filter((x) => x.id !== id))
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'Could not delete')
    }
  }

  // Exact picture of the line while tuning: drawn by the same engine that burns the final video.
  useEffect(() => {
    if (!fine || !ctx.videoPath) return
    let cancelled = false
    setPreview((p) => ({ ...p, busy: true }))
    const timer = window.setTimeout(() => {
      previewLook({ video_path: ctx.videoPath as string, caption: cap, preset: ctx.preset, look: cap.look || {}, at: inside ? ctx.currentTime : undefined })
        .then((r) => !cancelled && setPreview({ url: `${r.url}&v=${Date.now()}`, busy: false }))
        .catch(() => !cancelled && setPreview((p) => ({ ...p, busy: false })))
    }, 700)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
    // The preview follows the look and the words, not every tick of the playhead.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fine, cap.look, cap.words, cap.id, ctx.preset, ctx.videoPath])

  const shown = outcome && outcome.capId === cap.id ? outcome : null
  const presetGroups = useMemo(() => {
    const groups = new Map<string, SubtitlePreset[]>()
    for (const p of ctx.presets) groups.set(p.category, [...(groups.get(p.category) || []), p])
    return [...groups.entries()]
  }, [ctx.presets])
  const num = (k: keyof SubtitlePreset, fallback = 0) => Number(full[k] ?? fallback)
  const onoff = (k: keyof SubtitlePreset) => !!full[k]

  return (
    <Block
      icon={<Paintbrush className="w-4 h-4" />}
      title="Look of this subtitle"
      hint={own ? 'This subtitle has its own look' : `Follows the main style «${ctx.preset.name}»`}
      right={
        own ? (
          <button onClick={() => reset()} className="flex items-center gap-1 text-[10px] text-ink-400 hover:text-white" title="Go back to the main style">
            <RotateCcw className="w-3 h-3" /> Reset
          </button>
        ) : (
          <button onClick={() => ctx.openTab('editor')} className="text-[10px] text-signal-300 hover:text-white">
            Main style →
          </button>
        )
      }
    >
      <div className="flex items-center gap-2 text-[11px] text-ink-400">
        <span className="shrink-0">Apply to</span>
        <Seg value={scope} onChange={(v) => setScope(v as Scope)} options={[{ id: 'this', label: 'This one' }, { id: 'from', label: 'From here on' }, { id: 'all', label: 'All subtitles' }]} />
      </div>

      <textarea
        className={`${inputCls} h-16 resize-none`}
        dir="auto"
        value={description}
        onChange={(e) => setDescription(e.target.value)}
        onKeyDown={(e) => {
          if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') void design()
        }}
        placeholder="Describe the look, in any language: colours, glow, a panel behind it…"
        maxLength={300}
      />
      {!description && (
        <div className="flex flex-wrap gap-1">
          {EXAMPLES.map((x) => (
            <button key={x} onClick={() => setDescription(x)} dir="auto" className="px-2 py-0.5 rounded-full bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-300 truncate max-w-full">
              {x}
            </button>
          ))}
        </div>
      )}
      <button onClick={() => void design()} disabled={!description.trim() || task.running || !ctx.videoPath} className={`${btn.primary} w-full py-2 text-xs flex items-center justify-center gap-1.5`}>
        {task.running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
        {task.running ? 'Designing…' : 'Design 3 looks'}
      </button>
      <TaskLine task={task} onDismiss={task.clearError} />

      {shown && (
        <div className="space-y-2">
          <p className="text-[10px] text-ink-500 leading-snug">
            {shown.res.engine === 'ai' ? 'Designed by the AI model and drawn by the video engine, so this is exactly what the export shows.' : 'No AI model was available: made from the words in your description.'}
          </p>
          {shown.res.variants.map((v, i) => {
            const read = readLabel(v.readability)
            return (
              <div key={`${v.preview_url}_${i}`} className="rounded-xl border border-ink-800 bg-ink-925 overflow-hidden">
                <img src={v.preview_url} alt={`Look: ${v.name}`} className="w-full block" loading="lazy" />
                <div className="p-2 space-y-1.5">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="text-[12px] font-bold text-white" dir="auto">{v.name}</span>
                    <Badge tone={read.tone} title={`Contrast ${v.readability.waiting}:1 for waiting words, ${v.readability.spoken}:1 for the spoken word`}>{read.text}</Badge>
                    {Object.entries(v.checks).map(([k, p]) => (
                      <Badge key={k} tone={p >= 0.6 ? 'emerald' : p >= 0.35 ? 'amber' : 'rose'} title={`The AI is ${Math.round(p * 100)}% sure: ${k}`}>
                        {p >= 0.5 ? '✓' : '?'} {k}
                      </Badge>
                    ))}
                  </div>
                  {v.notes.length > 0 && <p className="text-[10px] text-ink-500">{v.notes.join(' · ')}</p>}
                  <div className="flex gap-1.5">
                    <button onClick={() => apply(v.look)} className={`${btn.primary} flex-1 py-1.5 text-[11px]`}>
                      Use {scope === 'this' ? 'here' : scope === 'from' ? 'from here' : 'on all'}
                    </button>
                    <button onClick={() => void keep(v)} className={`${btn.soft} px-2.5 py-1.5 text-[11px] flex items-center gap-1`} title="Save to your looks">
                      <Heart className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}

      {saved.length > 0 && (
        <div>
          <div className="eyebrow mb-1">My looks</div>
          <div className="flex flex-wrap gap-1">
            {saved.map((s) => (
              <span key={s.id} className={`inline-flex items-center rounded-md border text-[11px] ${sameLook(cap.look, s.look) ? 'border-signal-400 bg-signal-500/20 text-white' : 'border-ink-700 bg-ink-800 text-ink-200'}`}>
                <button onClick={() => apply(s.look)} className="px-2 py-0.5 hover:text-white" dir="auto" title="Apply">
                  {s.name}
                </button>
                <button onClick={() => void forget(s.id)} className="pr-1.5 text-ink-500 hover:text-rose-400" aria-label={`Delete ${s.name}`}>
                  <Trash2 className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        </div>
      )}

      <Select className={selectCls} value="" onChange={readyStyle} ariaLabel="Use a ready-made style" placeholder="Use a ready-made style…"
        options={presetGroups.flatMap(([group, list]) => list.map((p) => ({ value: p.id, label: p.name, group })))} />

      <button onClick={() => setFine((v) => !v)} className={`${btn.soft} w-full py-1.5 text-[11px] flex items-center justify-center gap-1.5`} aria-expanded={fine}>
        <Sparkles className="w-3.5 h-3.5 text-amber-300" /> {fine ? 'Hide' : 'Fine-tune by hand'}
      </button>

      {fine && (
        <div className="space-y-3 rounded-xl border border-ink-800 p-2.5">
          <div className="relative rounded-lg overflow-hidden bg-black/50 min-h-[60px]">
            {preview.url && <img src={preview.url} alt="Exact preview of this subtitle" className="w-full block" />}
            {preview.busy && (
              <div className="absolute top-1 right-1 flex items-center gap-1 text-[10px] text-ink-200 bg-black/60 rounded px-1.5 py-0.5">
                <Loader2 className="w-3 h-3 animate-spin" /> drawing
              </div>
            )}
          </div>

          <Group title="Text">
            <div className="grid grid-cols-2 gap-1.5">
              <Select className={selectCls} value={full.font_family} onChange={(v) => patch({ font_family: v })} ariaLabel="Font" labelStyle={{ fontFamily: full.font_family }}
                options={FONTS.map((f) => ({ value: f, label: f, style: { fontFamily: f } }))} />
              <Select className={selectCls} value={full.font_weight} onChange={(v) => patch({ font_weight: v })} ariaLabel="Weight"
                options={['Regular', 'Bold', 'Black'].map((f) => ({ value: f, label: f }))} />
            </div>
            <Slider label="Size" value={`${Math.round(num('font_size', 78))}`} min={48} max={130} step={1} v={num('font_size', 78)} onChange={(v) => patch({ font_size: v, important_font_size: Math.round(v * 1.15) })} />
            <ColorField label="Words waiting" value={full.primary_color} onChange={(v) => patch({ primary_color: v })} />
            <ColorField label="Word being spoken" value={full.active_color} onChange={(v) => patch({ active_color: v })} />
            <ColorField label="Big key words" value={full.important_color} onChange={(v) => patch({ important_color: v })} />
            <Seg value={full.text_transform || 'none'} onChange={(v) => patch({ text_transform: v })} options={[{ id: 'none', label: 'Normal' }, { id: 'uppercase', label: 'CAPITALS' }]} />
          </Group>

          <Group title="Outline & shadow">
            <Slider label="Outline" value={num('outline_width').toFixed(1)} min={0} max={10} step={0.5} v={num('outline_width')} onChange={(v) => patch({ outline_width: v })} />
            <ColorField label="Outline colour" value={full.outline_color} onChange={(v) => patch({ outline_color: v })} fallback="#000000" />
            <Slider label="Shadow" value={num('shadow_size').toFixed(1)} min={0} max={10} step={0.5} v={num('shadow_size')} onChange={(v) => patch({ shadow_size: v })} />
          </Group>

          <Group title="Glow">
            <Slider label="Strength" value={num('glow_strength').toFixed(0)} min={0} max={16} step={1} v={num('glow_strength')} onChange={(v) => patch({ glow_strength: v, glow_color: v > 0 ? full.glow_color || full.active_color : null })} />
            {num('glow_strength') > 0 && <ColorField label="Glow colour" value={full.glow_color} onChange={(v) => patch({ glow_color: v })} />}
          </Group>

          <Group title="Pill behind the spoken word">
            <Toggle checked={onoff('box_enabled')} onChange={(v) => patch({ box_enabled: v })} label="Show the pill" />
            {onoff('box_enabled') && (
              <>
                <ColorField label="Pill colour" value={full.box_color} onChange={(v) => patch({ box_color: v })} />
                <ColorField label="Text on the pill" value={full.box_active_text_color} onChange={(v) => patch({ box_active_text_color: v })} fallback="#000000" />
                <Slider label="Opacity" value={`${Math.round(num('box_opacity', 1) * 100)}%`} min={0.2} max={1} step={0.05} v={num('box_opacity', 1)} onChange={(v) => patch({ box_opacity: v })} />
                <Slider label="Roundness" value={num('box_corner_radius').toFixed(0)} min={0} max={40} step={1} v={num('box_corner_radius')} onChange={(v) => patch({ box_corner_radius: v })} />
              </>
            )}
          </Group>

          <Group title="Panel behind the whole line">
            <Toggle checked={onoff('plate_enabled')} onChange={(v) => patch({ plate_enabled: v })} label="Show a panel" />
            {onoff('plate_enabled') && (
              <>
                <ColorField label="Panel colour" value={full.plate_color} onChange={(v) => patch({ plate_color: v })} fallback="#0B1020" />
                <Slider label="Opacity" value={`${Math.round(num('plate_opacity', 0.6) * 100)}%`} min={0.1} max={1} step={0.05} v={num('plate_opacity', 0.6)} onChange={(v) => patch({ plate_opacity: v })} />
                <Slider label="Roundness" value={num('plate_radius', 24).toFixed(0)} min={0} max={80} step={1} v={num('plate_radius', 24)} onChange={(v) => patch({ plate_radius: v })} />
                <Slider label="Space around the text" value={num('plate_padding_x', 36).toFixed(0)} min={0} max={100} step={2} v={num('plate_padding_x', 36)} onChange={(v) => patch({ plate_padding_x: v, plate_padding_y: Math.round(v * 0.55) })} />
                <Slider label="Border" value={num('plate_border_width').toFixed(1)} min={0} max={12} step={0.5} v={num('plate_border_width')} onChange={(v) => patch({ plate_border_width: v })} />
                {num('plate_border_width') > 0 && <ColorField label="Border colour" value={full.plate_border_color} onChange={(v) => patch({ plate_border_color: v })} />}
              </>
            )}
          </Group>

          <Group title="Bar under the line">
            <Toggle checked={onoff('accent_enabled')} onChange={(v) => patch({ accent_enabled: v })} label="Show a bar" />
            {onoff('accent_enabled') && (
              <>
                <ColorField label="Bar colour" value={full.accent_color} onChange={(v) => patch({ accent_color: v })} fallback="#FFE600" />
                <Slider label="Thickness" value={num('accent_height', 8).toFixed(0)} min={2} max={24} step={1} v={num('accent_height', 8)} onChange={(v) => patch({ accent_height: v })} />
              </>
            )}
          </Group>

          <Group title="Motion & place">
            <Select className={selectCls} value={full.animation_type} onChange={(v) => patch({ animation_type: v })} ariaLabel="Motion"
              options={Object.entries(ANIMATIONS).map(([id, label]) => ({ value: id, label }))} />
            <Slider label="Height from the bottom" value={`${Math.round(num('position_from_bottom_pct', 13))}%`} min={8} max={85} step={1} v={num('position_from_bottom_pct', 13)} onChange={(v) => patch({ position_from_bottom_pct: v })} />
            <Slider label="Words per line" value={num('max_words_per_line', 4).toFixed(0)} min={1} max={6} step={1} v={num('max_words_per_line', 4)} onChange={(v) => patch({ max_words_per_line: v })} />
          </Group>
          <p className="text-[10px] text-ink-500">Tip: hold Shift while dragging the subtitle on the video to move only this one.</p>
        </div>
      )}
    </Block>
  )
}

const Group: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <div className="space-y-1.5">
    <div className="eyebrow">{title}</div>
    {children}
  </div>
)
