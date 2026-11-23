import React from 'react'
import { Trash2, Type } from 'lucide-react'
import type { TextAnim, TextOverlay } from '../../types'
import { NumberField, Slider, Toggle, btn } from '../ui'
import { inputCls, selectCls } from '../AI/aiUi'
import { Select } from '../Select'
import type { StudioCtx } from './types'
import { Block, ColorField, Seg } from './ui'

const FONTS = ['Lalezar', 'Vazirmatn', 'Anton', 'Bebas Neue', 'Montserrat']
const ANIMS: { id: TextAnim; label: string }[] = [
  { id: 'none', label: 'None' }, { id: 'fade', label: 'Fade' }, { id: 'pop', label: 'Pop' }, { id: 'slide_up', label: 'Slide up' }, { id: 'slide_down', label: 'Slide down' },
  { id: 'zoom', label: 'Zoom' }, { id: 'spin', label: 'Spin' }, { id: 'typewriter', label: 'Word by word' }, { id: 'blink', label: 'Blink' },
]

/** Edit a title on the video. */
export const TitleInspector: React.FC<{ ctx: StudioCtx; t: TextOverlay }> = ({ ctx, t }) => {
  const patch = (changes: Partial<TextOverlay>, coalesce = false) => ctx.updateText(t.id, changes, coalesce ? { coalesce: true } : undefined)
  const limit = ctx.duration > 0 ? ctx.duration : Number.POSITIVE_INFINITY
  return (
    <div className="space-y-3">
      <Block icon={<Type className="w-4 h-4" />} title="Title">
        <textarea className={`${inputCls} h-16 resize-none`} dir="auto" value={t.text} onChange={(e) => patch({ text: e.target.value }, true)} placeholder="Title text (any language, right-to-left too)" aria-label="Title text" />
        <div className="grid grid-cols-2 gap-1.5">
          <Select className={selectCls} value={t.font || 'Lalezar'} onChange={(v) => patch({ font: v })} ariaLabel="Font" labelStyle={{ fontFamily: t.font || 'Lalezar' }}
            options={FONTS.map((f) => ({ value: f, label: f, style: { fontFamily: f } }))} />
          <button onClick={() => patch({ bold: !t.bold })} className={`rounded-lg text-[11px] font-bold ${t.bold ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-400'}`}>Bold</button>
        </div>
        <ColorField label="Text colour" value={t.color} onChange={(v) => patch({ color: v })} />
        <Slider label="Size" value={`${t.size.toFixed(1)}%`} min={2} max={24} step={0.5} v={t.size} onChange={(v) => patch({ size: v }, true)} accent="fuchsia" />
        <Toggle checked={!!t.box} onChange={(v) => patch({ box: v })} label="Background box" />
        {t.box ? (
          <>
            <ColorField label="Box colour" value={t.boxColor || '#000000'} onChange={(v) => patch({ boxColor: v })} fallback="#000000" />
            <Slider label="Box opacity" value={`${Math.round((t.boxOpacity ?? 0.85) * 100)}%`} min={0.1} max={1} step={0.05} v={t.boxOpacity ?? 0.85} onChange={(v) => patch({ boxOpacity: v }, true)} accent="fuchsia" />
          </>
        ) : (
          <>
            <ColorField label="Outline colour" value={t.outlineColor || '#000000'} onChange={(v) => patch({ outlineColor: v })} fallback="#000000" />
            <Slider label="Outline" value={`${(t.outline ?? 3).toFixed(0)}`} min={0} max={12} step={1} v={t.outline ?? 3} onChange={(v) => patch({ outline: v }, true)} accent="fuchsia" />
          </>
        )}
        <Seg value={t.anim || 'none'} onChange={(v) => patch({ anim: v as TextAnim })} options={ANIMS.map((a) => ({ id: a.id, label: a.label }))} />
        <p className="text-[10px] text-ink-500">Drag the title on the video to place it.</p>
      </Block>
      <Block title="When it shows" hint={`${(t.end - t.start).toFixed(1)} seconds`}>
        <div className="grid grid-cols-2 gap-2">
          {(['start', 'end'] as const).map((field) => (
            <div key={field} className="space-y-1">
              <div className="text-[10px] text-ink-500 flex justify-between">
                <span>{field === 'start' ? 'From' : 'To'}</span>
                <button onClick={() => patch(field === 'start' ? { start: Math.min(ctx.currentTime, t.end - 0.2) } : { end: Math.max(ctx.currentTime, t.start + 0.2) })} className="text-signal-300 hover:text-white">= playhead</button>
              </div>
              <NumberField value={field === 'start' ? t.start : t.end} min={0} max={limit} step={0.1} sibling={field === 'start' ? t.end : t.start} isStart={field === 'start'} onChange={(v) => patch({ [field]: v })} className="w-full bg-ink-950 border border-ink-700 rounded px-1.5 py-1 text-[11px] text-center font-mono" />
            </div>
          ))}
        </div>
      </Block>
      <button onClick={() => { ctx.removeText(t.id); ctx.select(null) }} className={`${btn.soft} w-full py-1.5 text-[11px] text-rose-300 flex items-center justify-center gap-1`}><Trash2 className="w-3.5 h-3.5" /> Delete this title</button>
    </div>
  )
}
