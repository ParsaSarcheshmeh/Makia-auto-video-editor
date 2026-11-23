import React, { useState } from 'react'
import {
  Type,
  ImagePlus,
  Smile,
  Film,
  Trash2,
  Plus,
  ChevronUp,
  ChevronDown,
  Copy,
  Clock,
  Loader2,
} from 'lucide-react'
import type { PictureOverlay, TextAnim, TextOverlay } from '../../types'
import { postJSON, uploadFile } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Chip, Empty, NumberField, PanelShell, Section, Slider, Toggle } from '../ui'
import { Select } from '../Select'
import { BADGES, EMOJI_STICKERS, SHAPES, badgeSticker, emojiSticker, shapeSticker } from './stickers'
import type { ShapeId } from './stickers'

interface LayersPanelProps {
  duration: number
  currentTime: number
  texts: TextOverlay[]
  overlays: PictureOverlay[]
  onAddText: (preset?: Partial<TextOverlay>) => void
  onUpdateText: (id: string, patch: Partial<TextOverlay>) => void
  onRemoveText: (id: string) => void
  onAddImages: (files: FileList) => void
  onAddLayer: (layer: Omit<PictureOverlay, 'id' | 'start' | 'end'> & { start?: number; end?: number }) => void
  onUpdateOverlay: (id: string, patch: Partial<PictureOverlay>) => void
  onRemoveOverlay: (id: string) => void
  onReorderOverlay: (id: string, dir: -1 | 1) => void
  onDuplicateOverlay: (id: string) => void
}

const FONTS = ['Lalezar', 'Vazirmatn', 'Anton', 'Bebas Neue', 'Montserrat']
const ANIMS: { id: TextAnim; label: string }[] = [
  { id: 'none', label: 'None' },
  { id: 'fade', label: 'Fade' },
  { id: 'pop', label: 'Pop' },
  { id: 'slide_up', label: 'Slide up' },
  { id: 'slide_down', label: 'Slide down' },
  { id: 'zoom', label: 'Zoom' },
  { id: 'spin', label: 'Spin' },
  { id: 'typewriter', label: 'Word by word' },
  { id: 'blink', label: 'Blink' },
]

/** Quick title styles, in the spirit of CapCut / Reels text templates. */
const TEXT_PRESETS: { label: string; preset: Partial<TextOverlay> }[] = [
  { label: 'Big hook', preset: { text: 'صبر کن تا آخرش!', size: 9, color: '#FFE600', outline: 5, anim: 'pop', y: 18 } },
  { label: 'Boxed', preset: { text: 'Title', size: 6, color: '#FFFFFF', box: true, boxColor: '#E11D48', anim: 'slide_up', y: 80 } },
  { label: 'Clean', preset: { text: 'Caption', size: 5, color: '#FFFFFF', outline: 2, font: 'Vazirmatn', anim: 'fade', y: 85 } },
  { label: 'Cinema', preset: { text: 'THE END', size: 7, color: '#F1F5F9', font: 'Bebas Neue', outline: 0, anim: 'zoom', y: 50 } },
  { label: 'Label', preset: { text: 'NEW', size: 5, color: '#111111', box: true, boxColor: '#FACC15', font: 'Anton', anim: 'spin', y: 12, x: 80 } },
  { label: 'Typewriter', preset: { text: 'one word at a time', size: 5.5, color: '#FFFFFF', anim: 'typewriter', y: 70 } },
]

export const LayersPanel: React.FC<LayersPanelProps> = ({
  duration,
  currentTime,
  texts,
  overlays,
  onAddText,
  onUpdateText,
  onRemoveText,
  onAddImages,
  onAddLayer,
  onUpdateOverlay,
  onRemoveOverlay,
  onReorderOverlay,
  onDuplicateOverlay,
}) => {
  const [busy, setBusy] = useState<string | null>(null)
  const [shapeColor, setShapeColor] = useState('#FACC15')
  const [stickerTab, setStickerTab] = useState<'emoji' | 'badges' | 'shapes'>('emoji')
  const timeMax = duration > 0 ? duration : Number.POSITIVE_INFINITY

  const addSticker = async (key: string, make: () => Promise<Blob>, name: string) => {
    setBusy(key)
    try {
      const blob = await make()
      const up = await uploadFile(blob, `sticker_${Date.now()}.png`)
      onAddLayer({
        kind: 'sticker',
        path: up.file_path,
        url: `/api/media/stream?path=${encodeURIComponent(up.file_path)}`,
        name,
        x: 50,
        y: 40,
        scale: 22,
        opacity: 1,
      })
    } catch (err) {
      toast.error(`Sticker failed: ${err instanceof Error ? err.message : err}`)
    } finally {
      setBusy(null)
    }
  }

  const addVideoLayer = async (file: File) => {
    setBusy('video')
    try {
      const up = await uploadFile(file)
      const info = await postJSON<{ duration: number; has_audio: boolean }>('/api/media/info', { path: up.file_path })
      const length = Math.max(0.5, Math.min(info.duration || 5, Math.max(0.5, (duration || info.duration) - currentTime)))
      onAddLayer({
        kind: 'video',
        path: up.file_path,
        url: `/api/media/stream?path=${encodeURIComponent(up.file_path)}`,
        name: file.name,
        x: 72,
        y: 28,
        scale: 40,
        opacity: 1,
        trimIn: 0,
        volume: 0,
        mediaDuration: info.duration,
        start: currentTime,
        end: currentTime + length,
      })
      toast.success('Video layer added — drag it on the preview')
    } catch (err) {
      toast.error(`Could not add the video: ${err instanceof Error ? err.message : err}`)
    } finally {
      setBusy(null)
    }
  }

  const timeFields = (start: number, end: number, onChange: (p: { start?: number; end?: number }) => void) => (
    <div className="grid grid-cols-[1fr_1fr_auto] gap-2 items-end">
      <label className="text-[10px] text-ink-500">
        From
        <NumberField value={start} min={0} max={timeMax} sibling={end} isStart onChange={(v) => onChange({ start: v })} className="mt-1 w-full bg-ink-850 rounded px-1.5 py-1 text-[11px]" />
      </label>
      <label className="text-[10px] text-ink-500">
        To
        <NumberField value={end} min={0} max={timeMax} sibling={start} onChange={(v) => onChange({ end: v })} className="mt-1 w-full bg-ink-850 rounded px-1.5 py-1 text-[11px]" />
      </label>
      <button
        onClick={() => onChange({ start: currentTime, end: currentTime + Math.max(0.5, end - start) })}
        className="p-1.5 rounded bg-ink-800 text-ink-400 hover:text-white"
        title="Move to playhead"
      >
        <Clock className="w-3.5 h-3.5" />
      </button>
    </div>
  )

  return (
    <PanelShell wide>
      {/* Titles */}
      <Section icon={<Type className="w-4 h-4" />} title="Text" accent="text-fuchsia-400">
        <div className="grid grid-cols-3 gap-1 mt-2">
          {TEXT_PRESETS.map((p) => (
            <button
              key={p.label}
              onClick={() => onAddText(p.preset)}
              className="py-1.5 rounded-lg bg-fuchsia-500/10 border border-fuchsia-500/30 text-[10px] font-semibold text-fuchsia-200 hover:bg-signal-500/25 transition"
            >
              + {p.label}
            </button>
          ))}
        </div>
        <button
          onClick={() => onAddText()}
          className="mt-1.5 w-full py-1.5 rounded-lg bg-ink-800 text-[11px] font-semibold text-ink-200 hover:bg-ink-700 transition flex items-center justify-center gap-1"
        >
          <Plus className="w-3.5 h-3.5" /> Plain title at playhead
        </button>
        <div className="mt-2 space-y-2">
          {texts.map((t) => (
            <div key={t.id} className="rounded-xl border border-ink-800 p-2 space-y-1.5">
              <div className="flex items-start gap-2">
                <textarea
                  value={t.text}
                  onChange={(e) => onUpdateText(t.id, { text: e.target.value })}
                  rows={Math.min(4, t.text.split('\n').length)}
                  dir="auto"
                  className="flex-1 bg-ink-850 rounded px-2 py-1 text-[11px] resize-none"
                  placeholder="Title text (any language, right-to-left too)"
                />
                <button onClick={() => onRemoveText(t.id)} className="text-ink-500 hover:text-rose-400 mt-1" title="Delete">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="flex items-center gap-1.5">
                <Select
                  value={t.font || 'Lalezar'}
                  onChange={(v) => onUpdateText(t.id, { font: v })}
                  className="min-w-0 flex-1 bg-ink-850 border border-ink-700 rounded px-1 py-1 text-[11px] text-ink-200"
                  labelStyle={{ fontFamily: t.font }}
                  ariaLabel="Font"
                  options={FONTS.map((f) => ({ value: f, label: f, style: { fontFamily: f } }))}
                />
                <input type="color" value={t.color} onChange={(e) => onUpdateText(t.id, { color: e.target.value })} className="w-7 h-6 rounded bg-transparent border border-ink-700 cursor-pointer" title="Text colour" />
                <button
                  onClick={() => onUpdateText(t.id, { bold: !t.bold })}
                  className={`px-2 py-1 rounded text-[11px] font-bold ${t.bold ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-400'}`}
                >
                  B
                </button>
              </div>
              <Slider label="Size" value={`${t.size.toFixed(1)}%`} min={2} max={24} step={0.5} v={t.size} onChange={(v) => onUpdateText(t.id, { size: v })} accent="fuchsia" />
              <div className="flex items-center gap-2">
                <Toggle checked={!!t.box} onChange={(v) => onUpdateText(t.id, { box: v })} label="Background box" />
                {t.box ? (
                  <input type="color" value={t.boxColor || '#000000'} onChange={(e) => onUpdateText(t.id, { boxColor: e.target.value })} className="w-7 h-6 mt-2 rounded bg-transparent border border-ink-700 cursor-pointer" title="Box colour" />
                ) : (
                  <input type="color" value={t.outlineColor || '#000000'} onChange={(e) => onUpdateText(t.id, { outlineColor: e.target.value })} className="w-7 h-6 mt-2 rounded bg-transparent border border-ink-700 cursor-pointer" title="Outline colour" />
                )}
              </div>
              {t.box ? (
                <Slider label="Box opacity" value={`${Math.round((t.boxOpacity ?? 0.85) * 100)}%`} min={0.1} max={1} step={0.05} v={t.boxOpacity ?? 0.85} onChange={(v) => onUpdateText(t.id, { boxOpacity: v })} accent="fuchsia" />
              ) : (
                <Slider label="Outline" value={`${(t.outline ?? 3).toFixed(0)}`} min={0} max={12} step={1} v={t.outline ?? 3} onChange={(v) => onUpdateText(t.id, { outline: v })} accent="fuchsia" />
              )}
              <div className="flex flex-wrap gap-1">
                {ANIMS.map((a) => (
                  <Chip key={a.id} active={(t.anim || 'none') === a.id} onClick={() => onUpdateText(t.id, { anim: a.id })}>
                    {a.label}
                  </Chip>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-2">
                <Slider label="X" value={`${t.x.toFixed(0)}%`} min={0} max={100} step={1} v={t.x} onChange={(v) => onUpdateText(t.id, { x: v })} accent="fuchsia" />
                <Slider label="Y" value={`${t.y.toFixed(0)}%`} min={0} max={100} step={1} v={t.y} onChange={(v) => onUpdateText(t.id, { y: v })} accent="fuchsia" />
              </div>
              {timeFields(t.start, t.end, (p) => onUpdateText(t.id, p))}
            </div>
          ))}
          {texts.length === 0 && <Empty>Titles burn in with correct shaping for every script, Persian and Arabic included. Drag them right on the video.</Empty>}
        </div>
      </Section>

      {/* Stickers */}
      <Section icon={<Smile className="w-4 h-4" />} title="Stickers" accent="text-yellow-300">
        <div className="flex gap-1 mt-2">
          {(['emoji', 'badges', 'shapes'] as const).map((tab) => (
            <Chip key={tab} active={stickerTab === tab} onClick={() => setStickerTab(tab)} className="flex-1 capitalize">
              {tab}
            </Chip>
          ))}
        </div>
        {stickerTab === 'emoji' && (
          <div className="grid grid-cols-8 gap-1 mt-2">
            {EMOJI_STICKERS.map((e) => (
              <button
                key={e}
                onClick={() => addSticker(e, () => emojiSticker(e), `Sticker ${e}`)}
                disabled={busy !== null}
                className="aspect-square rounded-md hover:bg-white/10 text-xl flex items-center justify-center disabled:opacity-40"
              >
                {busy === e ? <Loader2 className="w-4 h-4 animate-spin" /> : e}
              </button>
            ))}
          </div>
        )}
        {stickerTab === 'badges' && (
          <div className="flex flex-wrap gap-1.5 mt-2">
            {BADGES.map((b) => (
              <button
                key={b.id}
                onClick={() => addSticker(b.id, () => badgeSticker(b), b.label)}
                disabled={busy !== null}
                style={{ background: b.bg, color: b.fg }}
                className="px-2.5 py-1 rounded-full text-[11px] font-black shadow disabled:opacity-40"
              >
                {busy === b.id ? '…' : b.label}
              </button>
            ))}
          </div>
        )}
        {stickerTab === 'shapes' && (
          <div className="mt-2">
            <div className="flex items-center gap-2 mb-1.5">
              <span className="text-[10px] text-ink-500">Colour</span>
              <input type="color" value={shapeColor} onChange={(e) => setShapeColor(e.target.value)} className="w-7 h-6 rounded bg-transparent border border-ink-700 cursor-pointer" />
            </div>
            <div className="grid grid-cols-4 gap-1">
              {SHAPES.map((s) => (
                <button
                  key={s}
                  onClick={() => addSticker(s, () => shapeSticker(s as ShapeId, shapeColor), `Shape ${s}`)}
                  disabled={busy !== null}
                  className="py-1.5 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200 capitalize disabled:opacity-40"
                >
                  {busy === s ? '…' : s}
                </button>
              ))}
            </div>
          </div>
        )}
      </Section>

      {/* Pictures & video */}
      <Section icon={<ImagePlus className="w-4 h-4" />} title="Pictures & video layers" accent="text-amber-400">
        <div className="grid grid-cols-2 gap-1.5 mt-2">
          <label className="px-2 py-1.5 rounded-lg bg-ink-800 text-[11px] text-center cursor-pointer hover:bg-ink-700 flex items-center justify-center gap-1">
            <ImagePlus className="w-3.5 h-3.5 text-amber-400" /> Add pictures
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,image/gif"
              multiple
              className="hidden"
              onChange={(event) => {
                if (event.target.files?.length) onAddImages(event.target.files)
                event.target.value = ''
              }}
            />
          </label>
          <label className="px-2 py-1.5 rounded-lg bg-ink-800 text-[11px] text-center cursor-pointer hover:bg-ink-700 flex items-center justify-center gap-1">
            {busy === 'video' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Film className="w-3.5 h-3.5 text-amber-400" />}
            Video on top
            <input
              type="file"
              accept="video/*"
              className="hidden"
              disabled={busy !== null}
              onChange={(event) => {
                const file = event.target.files?.[0]
                if (file) addVideoLayer(file)
                event.target.value = ''
              }}
            />
          </label>
        </div>
        <div className="mt-3 space-y-3">
          {overlays.map((item, idx) => (
            <div key={item.id} className="rounded-xl border border-ink-800 p-2 space-y-1.5">
              <div className="flex items-center gap-2">
                {item.kind === 'video' ? (
                  <video src={item.url} muted className="w-9 h-9 object-cover bg-black rounded" />
                ) : (
                  <img src={item.url} alt="" className="w-9 h-9 object-contain bg-black/60 rounded" />
                )}
                <span className="flex-1 truncate text-[11px] text-ink-300">
                  <span className="text-[9px] uppercase text-amber-400 mr-1">{item.kind || 'image'}</span>
                  {item.name}
                </span>
                <button onClick={() => onReorderOverlay(item.id, 1)} disabled={idx === overlays.length - 1} className="text-ink-500 hover:text-white disabled:opacity-30" title="Bring forward">
                  <ChevronUp className="w-3.5 h-3.5" />
                </button>
                <button onClick={() => onReorderOverlay(item.id, -1)} disabled={idx === 0} className="text-ink-500 hover:text-white disabled:opacity-30" title="Send backward">
                  <ChevronDown className="w-3.5 h-3.5" />
                </button>
                <button onClick={() => onDuplicateOverlay(item.id)} className="text-ink-500 hover:text-white" title="Duplicate">
                  <Copy className="w-3.5 h-3.5" />
                </button>
                <button onClick={() => onRemoveOverlay(item.id)} className="text-ink-500 hover:text-rose-400" title="Delete">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <Slider label="Size" value={`${item.scale}%`} min={3} max={120} step={1} v={item.scale} onChange={(v) => onUpdateOverlay(item.id, { scale: v })} accent="amber" />
                <Slider label="Opacity" value={`${Math.round(item.opacity * 100)}%`} min={0.05} max={1} step={0.05} v={item.opacity} onChange={(v) => onUpdateOverlay(item.id, { opacity: v })} accent="amber" />
                <Slider label="Rotate" value={`${Math.round(item.rotation || 0)}°`} min={-180} max={180} step={1} v={item.rotation || 0} onChange={(v) => onUpdateOverlay(item.id, { rotation: v })} accent="amber" onReset={() => onUpdateOverlay(item.id, { rotation: 0 })} />
                <label className="flex items-center gap-1.5 text-[11px] text-ink-400 mt-5">
                  <input type="checkbox" checked={!!item.hflip} onChange={(e) => onUpdateOverlay(item.id, { hflip: e.target.checked })} className="accent-amber-500" />
                  Mirror
                </label>
                <Slider label="Fade in" value={`${(item.fadeIn || 0).toFixed(1)}s`} min={0} max={3} step={0.1} v={item.fadeIn || 0} onChange={(v) => onUpdateOverlay(item.id, { fadeIn: v })} accent="amber" />
                <Slider label="Fade out" value={`${(item.fadeOut || 0).toFixed(1)}s`} min={0} max={3} step={0.1} v={item.fadeOut || 0} onChange={(v) => onUpdateOverlay(item.id, { fadeOut: v })} accent="amber" />
              </div>
              <div className="flex items-center gap-2">
                <Toggle
                  checked={!!item.keyColor}
                  onChange={(v) => onUpdateOverlay(item.id, { keyColor: v ? '#00FF00' : null })}
                  label="Green screen"
                  hint="Makes one colour see-through."
                />
                {item.keyColor && (
                  <input type="color" value={item.keyColor} onChange={(e) => onUpdateOverlay(item.id, { keyColor: e.target.value })} className="w-7 h-6 mt-2 rounded bg-transparent border border-ink-700 cursor-pointer" />
                )}
              </div>
              {item.keyColor && (
                <Slider label="Key tolerance" value={`${Math.round((item.keySimilarity ?? 0.3) * 100)}%`} min={0.02} max={0.8} step={0.01} v={item.keySimilarity ?? 0.3} onChange={(v) => onUpdateOverlay(item.id, { keySimilarity: v })} accent="emerald" />
              )}
              {item.kind === 'video' && (
                <div className="grid grid-cols-2 gap-2">
                  <Slider label="Its sound" value={`${Math.round((item.volume || 0) * 100)}%`} min={0} max={2} step={0.05} v={item.volume || 0} onChange={(v) => onUpdateOverlay(item.id, { volume: v })} accent="emerald" />
                  <Slider
                    label="Start inside clip"
                    value={`${(item.trimIn || 0).toFixed(1)}s`}
                    min={0}
                    max={Math.max(0.1, (item.mediaDuration || 10) - 0.5)}
                    step={0.1}
                    v={item.trimIn || 0}
                    onChange={(v) => onUpdateOverlay(item.id, { trimIn: v })}
                    accent="amber"
                  />
                </div>
              )}
              {timeFields(item.start, item.end, (p) => onUpdateOverlay(item.id, p))}
            </div>
          ))}
          {overlays.length === 0 && <Empty>Add a photo, logo, sticker or a second video (picture-in-picture), then drag it on the preview.</Empty>}
        </div>
      </Section>
    </PanelShell>
  )
}
